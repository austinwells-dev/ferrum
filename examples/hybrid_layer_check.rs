//! Compare Ferrum's activations, layer by layer, with llama.cpp's on the same
//! prompt, to find the first operation that disagrees.
//!
//! 1. Reference: `tools/llama_dump/build.sh LLAMA_CPP_DIR`, then
//!    `ferrum-llama-dump MODEL.gguf REF_DIR --prompt TEXT --filter REGEX`.
//! 2. Ours: `FERRUM_HYBRID_DUMP_DIR=OUT cargo run --release --example
//!    hybrid_layer_check -- MODEL.gguf REF_DIR [--min-cosine 0.999]
//!    [--skip PREFIX,...]`, with OUT empty or absent.
//! 3. Two dumps already written (llama.cpp's CPU against its Metal backend,
//!    say, for the noise floor): `--no-run`, with FERRUM_HYBRID_DUMP_DIR
//!    naming the first.
//!
//! Runs REF_DIR/ids.txt as one forward, then prints for every tensor of the
//! reference index (in evaluation order) the cosine similarity, relative L2
//! error and max abs difference, marks the first one under `--min-cosine`,
//! compares the logits (`result_output`) and their arg-max per position, and
//! exits 1 if any tensor fails.
use ferrum::{
    MetalDevice, Result,
    hybrid::{self, HybridState, layer_check},
};
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "usage: FERRUM_HYBRID_DUMP_DIR=OUT hybrid_layer_check MODEL.gguf REF_DIR [--min-cosine C] [--skip PREFIX,...]"
        );
        std::process::exit(2);
    }
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let min_cosine: f64 = flag("--min-cosine").map_or(0.999, |v| v.parse().expect("--min-cosine"));
    assert!((0.0..=1.0).contains(&min_cosine));
    let skip: Vec<String> = flag("--skip")
        .map(|v| v.split(',').map(String::from).collect())
        .unwrap_or_default();
    let Some(ours) = std::env::var_os("FERRUM_HYBRID_DUMP_DIR").map(PathBuf::from) else {
        eprintln!("set FERRUM_HYBRID_DUMP_DIR to an empty directory for Ferrum's dump");
        std::process::exit(2);
    };
    let no_run = args.iter().any(|a| a == "--no-run");
    if !no_run && ours.join("index.tsv").exists() {
        eprintln!(
            "{} already holds a dump; use an empty directory",
            ours.display()
        );
        std::process::exit(2);
    }
    let reference = PathBuf::from(&args[2]);
    let ids: Vec<u32> = std::fs::read_to_string(reference.join("ids.txt"))
        .expect("REF_DIR/ids.txt")
        .split_whitespace()
        .map(|v| v.parse().expect("token id"))
        .collect();
    if let Some(n) = flag("--decode") {
        let n: usize = n.parse().expect("--decode N");
        return decode_check(&args[1], &reference, &ids, n, min_cosine);
    }

    let reference_index = layer_check::read_index(&reference)?;
    let output = reference_index.iter().find(|e| e.name == "result_output");
    let (logits, vocab) = match no_run {
        true => {
            let index = layer_check::read_index(&ours)?;
            match index.iter().find(|e| e.name == "result_output") {
                Some(e) if output.is_some_and(|r| r.dims != e.dims) => {
                    return Err(ferrum::Error::Config("logit shapes differ".into()));
                }
                Some(e) => (layer_check::read_values(&ours, e)?, e.dims[0]),
                None => (Vec::new(), 1),
            }
        }
        false => {
            // Long prompts are dumped without their logits (`result_output`):
            // the head then runs on the last row only.
            let with_logits = output.is_some();
            let device = MetalDevice::new()?;
            let logit_rows = if with_logits { ids.len() } else { 1 };
            let loaded = hybrid::load(&device, &args[1], ids.len(), logit_rows)?;
            let model = &loaded.model;
            let mut state = HybridState::new(
                &device,
                &model.config,
                ids.len() + 64,
                model.max_forward_rows(),
            )?;
            match with_logits {
                true => (
                    model.forward_all_logits(&device, &mut state, &ids)?,
                    model.config.vocab,
                ),
                false => {
                    model.forward(&device, &mut state, &ids, hybrid::Output::None)?;
                    (Vec::new(), 1)
                }
            }
        }
    };

    let rows = if reference_index
        .iter()
        .all(|e| e.name == "result_output" || skip.iter().any(|p| e.name.starts_with(p)))
        && output.is_some()
    {
        Vec::new()
    } else {
        layer_check::compare_dirs(&ours, &reference, &|n| {
            n == "result_output" || skip.iter().any(|p| n.starts_with(p.as_str()))
        })?
    };
    let mut failed = None;
    let mut missing = 0;
    println!(
        "{:<28} {:>10} {:>10} {:>12}",
        "tensor", "cosine", "rel L2", "max |diff|"
    );
    for (i, r) in rows.iter().enumerate() {
        let Some(a) = r.agreement else {
            failed.get_or_insert(i);
            eprintln!("missing {}", r.name);
            missing += 1;
            continue;
        };
        let mark = match r.passes(min_cosine) {
            true => "",
            false => {
                failed.get_or_insert(i);
                "  <-- FAIL"
            }
        };
        let size = r
            .size_mismatch
            .map_or(String::new(), |(o, f)| format!("  (size {o} vs {f})"));
        println!(
            "{:<28} {:>10.6} {:>10.2e} {:>12.4e}{mark}{size}",
            r.name, a.cosine, a.rel_l2, a.max_abs
        );
    }
    if let Some(e) = output {
        if ids.is_empty()
            || vocab == 0
            || e.dims != [vocab, ids.len(), 1, 1]
            || logits.len() != vocab * ids.len()
        {
            return Err(ferrum::Error::Config("missing or malformed logits".into()));
        }
        let reference_logits = layer_check::read_values(&reference, e)?;
        let a = layer_check::agreement(&logits, &reference_logits);
        let (same, n) = layer_check::top1_agreement(&logits, &reference_logits, vocab);
        println!(
            "{:<28} {:>10.6} {:>10.2e} {:>12.4e}  top-1 {same}/{n}",
            "result_output", a.cosine, a.rel_l2, a.max_abs
        );
        if !layer_check::logits_pass(&logits, &reference_logits, vocab, min_cosine) {
            failed.get_or_insert(rows.len());
        }
    }
    println!(
        "{} tensors compared, {missing} in the reference only, {} tokens",
        rows.len() - missing,
        ids.len()
    );
    match failed {
        Some(i) => {
            println!(
                "first failure: {} (min cosine {min_cosine})",
                rows.get(i).map_or("result_output", |r| r.name.as_str())
            );
            std::process::exit(1);
        }
        None => println!("all within min cosine {min_cosine}"),
    }
    Ok(())
}

/// `--decode N`: the prompt but its last N tokens in one forward, then those
/// one at a time (the decode kernels), each row's logits against the
/// reference's.
fn decode_check(
    model: &str,
    reference: &std::path::Path,
    ids: &[u32],
    n: usize,
    min_cosine: f64,
) -> Result<()> {
    let index = layer_check::read_index(reference)?;
    let e = index
        .iter()
        .find(|e| e.name == "result_output")
        .expect("the reference has logits");
    let all = layer_check::read_values(reference, e)?;
    let vocab = e.dims[0];
    if n == 0 || n > ids.len() || e.dims != [vocab, ids.len(), 1, 1] {
        return Err(ferrum::Error::Config(
            "invalid decode length or reference shape".into(),
        ));
    }
    let mut passed = true;
    let device = MetalDevice::new()?;
    let loaded = hybrid::load(&device, model, ids.len(), 1)?;
    let model = &loaded.model;
    let mut state = HybridState::new(
        &device,
        &model.config,
        ids.len() + 64,
        model.max_forward_rows(),
    )?;
    let split = ids.len() - n;
    if split > 0 {
        model.forward(&device, &mut state, &ids[..split], hybrid::Output::None)?;
    }
    let mut same = 0;
    for (i, &id) in ids.iter().enumerate().skip(split) {
        let hybrid::Produced::Logits(l) =
            model.forward(&device, &mut state, &[id], hybrid::Output::Logits)?
        else {
            unreachable!("asked for logits")
        };
        let r = &all[i * vocab..(i + 1) * vocab];
        let a = layer_check::agreement(&l, r);
        let (top, _) = layer_check::top1_agreement(&l, r, vocab);
        passed &= layer_check::logits_pass(&l, r, vocab, min_cosine);
        same += top;
        println!("row {i:4}  cosine {:.6}  top-1 {}", a.cosine, top == 1);
    }
    println!("decode top-1 {same}/{n}");
    if !passed || same != n {
        std::process::exit(1);
    }
    Ok(())
}
