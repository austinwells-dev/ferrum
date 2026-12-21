//! Sparse attention (qwen4exp QSA) consistency: the logits after a long
//! prompt must not depend on how it was fed. Runs IDS (one token id per
//! line, past 2,051 tokens so the indexer selects) as
//!
//!   1. prompt chunks of the model's size,
//!   2. chunks up to 64 tokens before the end, then one token at a time,
//!   3. chunks up to 2,040 tokens, then one token at a time across the
//!      dense limit (slow: one forward per token),
//!
//! and compares the final logits of each with (1): the arg-max must agree
//! and the cosine pass 0.95 (single-token forwards take other kernels, and
//! an expert router at a near-tie then picks another expert: the same
//! prompt below the dense limit is printed for scale). Then
//! 8 greedy tokens from a fresh session must equal those of a session that
//! resumes the prompt at token 1,000 from a different conversation.
//!
//!   cargo run --release --example hybrid_qsa_check -- MODEL.gguf IDS [--skip-slow]
use ferrum::{
    MetalDevice, Result,
    hybrid::{
        self, HybridModel, HybridState, Output, Produced,
        session::{SamplingParams, Session},
    },
};

fn logits(p: Produced) -> Vec<f32> {
    match p {
        Produced::Logits(l) => l,
        _ => panic!("expected logits"),
    }
}

fn feed(
    model: &HybridModel,
    d: &MetalDevice,
    state: &mut HybridState,
    ids: &[u32],
    one_by_one_from: usize,
) -> Result<Vec<f32>> {
    let start = state.len();
    let split = one_by_one_from.max(start).min(ids.len());
    let mut last = None;
    if split > start {
        let out = if split == ids.len() {
            Output::Logits
        } else {
            Output::None
        };
        last = Some(model.forward(d, state, &ids[start..split], out)?);
    }
    for i in split..ids.len() {
        let out = if i + 1 == ids.len() {
            Output::Logits
        } else {
            Output::None
        };
        last = Some(model.forward(d, state, &ids[i..=i], out)?);
    }
    Ok(logits(last.expect("tokens to feed")))
}

fn compare(name: &str, a: &[f32], b: &[f32]) -> bool {
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .map(|(i, _)| i)
    };
    let same = argmax(a) == argmax(b);
    println!(
        "{name:<40} cosine {cos:.6}  arg-max {:?} vs {:?}",
        argmax(a),
        argmax(b)
    );
    same && cos > 0.95
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: hybrid_qsa_check MODEL.gguf IDS [--skip-slow]");
        std::process::exit(2);
    }
    let skip_slow = args.iter().any(|a| a == "--skip-slow");
    let ids: Vec<u32> = std::fs::read_to_string(&args[2])
        .expect("IDS")
        .split_whitespace()
        .map(|v| v.parse().expect("token id"))
        .collect();
    let d = MetalDevice::new()?;
    let loaded = hybrid::load(&d, &args[1], 512, 1)?;
    let model = &loaded.model;
    let mut state = HybridState::new(&d, &model.config, ids.len() + 64, model.max_forward_rows())?;
    let n = ids.len();
    let base = feed(model, &d, &mut state, &ids, n)?;
    let mut ok = true;

    // The same below the dense limit: what decode and prefill kernels
    // differ by anyway.
    state.reset();
    let dense = feed(model, &d, &mut state, &ids[..2000], 2000)?;
    state.reset();
    let dense_tail = feed(model, &d, &mut state, &ids[..2000], 2000 - 64)?;
    compare("2000 tokens: chunks, then 64 single", &dense_tail, &dense);

    state.reset();
    let tail = feed(model, &d, &mut state, &ids, n - 64)?;
    ok &= compare("chunks, then 64 single tokens", &tail, &base);

    if !skip_slow && n > 2040 {
        state.reset();
        let across = feed(model, &d, &mut state, &ids, 2040)?;
        ok &= compare("chunks to 2040, then single tokens", &across, &base);
    }

    // A session that resumes at 1,000 tokens from a conversation that went
    // elsewhere (block keys pooled from the replaced rows must not survive)
    // generates what a fresh one does.
    let greedy = SamplingParams::default();
    let eos: &[u32] = &[];
    let mut fresh = Session::new(&d, model, n + 64, 0)?;
    let a = fresh.generate(&d, model, &ids, 8, &greedy, eos, &mut |_| Ok(true))?;
    drop(fresh);
    let mut cached = Session::new(&d, model, n + 64, 2)?;
    let mut other = ids[..1000].to_vec();
    other.extend(ids[1000..].iter().rev());
    cached.set_checkpoint(1000, true);
    cached.generate(&d, model, &other, 1, &greedy, eos, &mut |_| Ok(true))?;
    let b = cached.generate(&d, model, &ids, 8, &greedy, eos, &mut |_| Ok(true))?;
    let base_top = base
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.total_cmp(y.1))
        .map(|(i, _)| i as u32);
    println!(
        "{:<40} fresh {:?} | resumed at {} {:?}",
        "greedy 8 after the prompt", a.tokens, b.reused_tokens, b.tokens
    );
    ok &= a.tokens == b.tokens && a.tokens.first().copied() == base_top && b.reused_tokens == 1000;

    println!("{}", if ok { "consistent" } else { "INCONSISTENT" });
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
