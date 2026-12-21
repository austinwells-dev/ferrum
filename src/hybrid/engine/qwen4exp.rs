//! The qwen4exp (Qwen3.8-Flash-Next) layer stack: four residual streams
//! joined by hyper-connections, and the n-gram embedding on layer 1. The
//! token mixers and experts are the Qwen3.5 ones of the parent module.
//!
//! Per layer, with `res` the `streams × hidden` residual of each row:
//!   (layer 1) res += ple(res)
//!   x = mix(res, hc[0]); res = write(res, mixer(x), inject)
//!   x = mix(res, hc[1]); res = write(res, moe(x), inject)
//! and before the head, x = mix(res, hc_head) in place of the output norm.
//! `mix` normalizes each stream, gates it with `up(silu(down(·) / streams))`
//! and averages the streams; `write` adds the sublayer output to stream `s`
//! scaled by `2 sigmoid(inject_s / streams)`.
use super::*;
use crate::hybrid::{
    ple,
    weights::{HcWeights, MtpWeights, PleWeights},
};

pub(crate) struct HcScratch {
    res: Tensor,
    xn: Tensor,
    gate: Tensor,
    lo: Tensor,
    inject: Tensor,
    key: Tensor,
    value: Tensor,
    gated: Tensor,
    normed: Tensor,
}

impl HcScratch {
    pub(crate) fn new(d: &MetalDevice, c: &HybridConfig, chunk: usize) -> Result<Option<Self>> {
        let Some(q) = &c.qwen4exp else {
            return Ok(None);
        };
        let f = |dims: &[usize]| Tensor::zeros_resident(d, dims, DType::F32);
        let wide = q.hc_streams * c.hidden;
        Ok(Some(Self {
            res: f(&[chunk, wide])?,
            xn: f(&[chunk, wide])?,
            gate: f(&[chunk, wide])?,
            lo: f(&[chunk, q.hc_low_rank])?,
            inject: f(&[chunk, q.hc_streams])?,
            key: f(&[chunk, wide])?,
            value: f(&[chunk, c.hidden])?,
            gated: f(&[chunk, wide])?,
            normed: f(&[chunk, wide])?,
        }))
    }

    pub(crate) fn byte_size(&self) -> usize {
        [
            &self.res,
            &self.xn,
            &self.gate,
            &self.lo,
            &self.inject,
            &self.key,
            &self.value,
            &self.gated,
            &self.normed,
        ]
        .iter()
        .map(|t| page(t.byte_size()))
        .sum()
    }
}

/// `dst[0..m] = src[0..m]`, rows of `width`.
fn copy_wide(d: &MetalDevice, src: &Tensor, dst: &Tensor, m: usize, width: usize) -> Result<()> {
    d.dispatch_hybrid(
        "h_copy_rows",
        &[src.binding()],
        &[dst.binding()],
        &Params::default()
            .u(m)?
            .u(width)?
            .u(width)?
            .u(width)?
            .u(0)?
            .0,
        [(m * width).div_ceil(256), 1, 1],
        [256, 1, 1],
        0,
    )
}

/// Width of the n-gram conv input of one row (zero without hyper-connections).
pub(crate) fn ple_width(c: &HybridConfig) -> usize {
    c.qwen4exp.as_ref().map_or(0, |q| q.hc_streams * c.hidden)
}

/// `HcScratch` bytes for prompt chunks of `chunk` rows (zero without
/// hyper-connections).
pub(crate) fn scratch_bytes(c: &HybridConfig, chunk: usize) -> usize {
    let Some(q) = &c.qwen4exp else {
        return 0;
    };
    let wide = chunk * q.hc_streams * c.hidden;
    let f32s = |n: usize| page(n * 4);
    6 * f32s(wide)
        + f32s(chunk * q.hc_low_rank)
        + f32s(chunk * q.hc_streams)
        + f32s(chunk * c.hidden)
}

/// The n-gram embedding's conv history (zero without one).
pub(crate) fn ple_state_bytes(c: &HybridConfig) -> usize {
    match &c.qwen4exp {
        Some(q) if !q.ple.layers.is_empty() => {
            page((q.ple.conv_kernel - 1) * q.ple.ngram * q.hc_streams * c.hidden * 4)
        }
        _ => 0,
    }
}

impl HybridModel {
    /// The layer stack of a hyper-connection model over `m` rows of `x0`
    /// (embeddings); leaves the head's mix of the final residual in `xn`.
    /// A verify (`spec` set) tapes what `commit` replays and leaves the
    /// recurrent state and the n-gram context as they were.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_layers(
        &self,
        d: &MetalDevice,
        s: &Scratch,
        state: &mut HybridState,
        tokens: &[u32],
        x0: &Tensor,
        xn: &Tensor,
        mix: &Tensor,
        m: usize,
        pos: usize,
        rope: &RopePlan,
        verify: bool,
        spec: Option<&Spec>,
    ) -> Result<()> {
        let c = &self.config;
        let q = c.qwen4exp.as_ref().expect("hyper-connection geometry");
        let hs = s.hc.as_ref().expect("hyper-connection scratch");
        let (h, streams) = (c.hidden, q.hc_streams);
        let wide = streams * h;
        let res = rows(&hs.res, 0, m, wide)?;
        let hc = Params::default().u(h)?.u(streams)?.u(m)?.0;
        d.dispatch_hybrid(
            "h_hc_expand",
            &[x0.binding()],
            &[res.binding()],
            &hc,
            [(m * h).div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
        )?;
        // The n-gram rows depend only on the tokens: gather them up front.
        let emb = match &self.weights.ple_table {
            Some(table) if !q.ple.layers.is_empty() => {
                let ids = ple::rows(&q.ple, &state.ple_tokens, tokens);
                let mut values = vec![0f32; ids.len() * q.ple.row_dim];
                table.gather(&ids, &mut values)?;
                Some(Tensor::from_f32(
                    d,
                    [m, q.ple.heads() * q.ple.row_dim],
                    DType::F32,
                    &values,
                )?)
            }
            _ => None,
        };
        if let Some(emb) = &emb {
            self.dump_named(d, "ple_embd", emb)?;
        }
        // Sparse attention once a row sees more blocks than it keeps. Block
        // keys at or past `pos` were pooled from rows this forward replaces.
        let ix = q.indexer;
        let qsa = qsa::QsaPass {
            sparse: pos + m > qsa::dense_limit(&ix),
            pooled: state.pooled_blocks.min(pos / ix.block),
        };
        if qsa.sparse && rope.tree.is_some() {
            return Err(Error::Config(format!(
                "a draft-tree verify past {} positions needs tree-aware sparse attention",
                qsa::dense_limit(&ix)
            )));
        }
        for (i, layer) in self.weights.layers.iter().enumerate() {
            let pair = layer
                .hc
                .as_ref()
                .expect("every layer has hyper-connections");
            if let (Some(p), Some(emb)) = (&layer.ple, &emb) {
                let tape = match (verify, spec) {
                    (true, Some(sp)) => sp.tape_ple.as_ref(),
                    _ => None,
                };
                self.ple_add(d, hs, p, state, emb, &res, m, tape)?;
                self.dump(d, "ple_gated_value", i, &rows(&hs.gated, 0, m, wide)?)?;
            }
            self.hc_mix(d, hs, &pair[0], &res, xn, m, Some(i))?;
            self.dump(d, "hc_mixed", i, &rows(xn, 0, m, h)?)?;
            match &layer.mixer {
                Mixer::Attention(a) => {
                    let sparse = match &a.indexer {
                        Some(w) => {
                            self.qsa_select(d, s, w, state, i, xn, m, pos, rope, qsa)?;
                            qsa.sparse
                        }
                        None => false,
                    };
                    let (Some(kc), Some(vc)) = (&state.k[i], &state.v[i]) else {
                        return Err(Error::Config("attention layer without a K/V cache".into()));
                    };
                    self.attention_with(
                        d,
                        s,
                        a,
                        kc,
                        vc,
                        state.ring[i],
                        i,
                        xn,
                        mix,
                        m,
                        pos,
                        rope,
                        sparse,
                    )?;
                    self.dump(d, "attn_output", i, &rows(mix, 0, m, h)?)?;
                }
                Mixer::Delta(w) => {
                    let tape = match (verify, spec) {
                        (true, Some(sp)) => {
                            let r = sp.recurrent_index[i].expect("delta layer is recurrent");
                            Some((&sp.tape_qkv[r], &sp.tape_g[r], &sp.tape_b[r]))
                        }
                        _ => None,
                    };
                    self.delta(d, s, w, state, i, xn, mix, m, tape, None)?;
                    self.dump(d, "linear_attn_out", i, &rows(mix, 0, m, h)?)?;
                }
                Mixer::ShortConv(_) => {
                    return Err(Error::Config(
                        "short convolutions have no hyper-connections".into(),
                    ));
                }
            }
            self.hc_write(d, hs, mix, &res, m)?;
            self.dump(d, "hc_combine", i, &res)?;
            self.hc_mix(d, hs, &pair[1], &res, xn, m, Some(i))?;
            self.dump(d, "hc_mixed", i, &rows(xn, 0, m, h)?)?;
            match &layer.ffn {
                Ffn::Moe(f) => self.moe_ffn(d, s, f, Some(i), xn, mix, m)?,
                Ffn::Dense(f) => self.dense_ffn(d, s, f, xn, mix, m)?,
            }
            self.dump(d, "ffn_out", i, &rows(mix, 0, m, h)?)?;
            self.hc_write(d, hs, mix, &res, m)?;
            self.dump(d, "hc_combine", i, &res)?;
            self.dump(d, "l_last", i, &res)?;
            // Drafters read the mean of the streams a layer leaves.
            if let Some(sp) = spec
                && let Some(features) = &sp.features
                && let Some(column) = sp.aux.iter().position(|&l| l == i)
            {
                let mean = rows(&hs.value, 0, m, h)?;
                d.dispatch_hybrid(
                    "h_hc_mean",
                    &[res.binding()],
                    &[mean.binding()],
                    &hc,
                    [(m * h).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                )?;
                self.capture(d, &mean, features, column, m)?;
            }
        }
        // MTP reads the residual before the head's mix (llama.cpp's `h_nextn`).
        if let Some(hidden) = spec.and_then(|sp| sp.hidden.as_ref()) {
            copy_wide(d, &res, hidden, m, wide)?;
        }
        let head = self.weights.hc_head.as_ref().expect("head mixer");
        self.hc_mix(d, hs, head, &res, xn, m, None)?;
        self.dump_named(d, "result_norm", &rows(xn, 0, m, h)?)?;
        match verify {
            // `commit` appends the accepted ones.
            true => state.ple_pending = tokens.to_vec(),
            false => state.push_ple_tokens(tokens),
        }
        // A verify's rows may not be kept: its block keys are not trusted.
        state.pooled_blocks = match qsa.sparse && !verify {
            true => (pos + m) / ix.block,
            false => qsa.pooled,
        };
        Ok(())
    }

    /// `out = mix(res, w)`; `hs.inject` takes the write weights when `w` has them.
    /// `layer` names the dumps (`None`: the head's mix).
    #[allow(clippy::too_many_arguments)]
    fn hc_mix(
        &self,
        d: &MetalDevice,
        hs: &HcScratch,
        w: &HcWeights,
        res: &Tensor,
        out: &Tensor,
        m: usize,
        layer: Option<usize>,
    ) -> Result<()> {
        let c = &self.config;
        let q = c.qwen4exp.as_ref().expect("hyper-connection geometry");
        let (h, streams) = (c.hidden, q.hc_streams);
        let wide = streams * h;
        let name = |n: &str| match layer {
            Some(l) => format!("{n}-{l}"),
            None => n.to_string(),
        };
        let xn = rows(&hs.xn, 0, m, wide)?;
        let lo = rows(&hs.lo, 0, m, q.hc_low_rank)?;
        let gate = rows(&hs.gate, 0, m, wide)?;
        d.dispatch_hybrid(
            "h_group_rmsnorm",
            &[res.binding(), w.norm.binding()],
            &[xn.binding()],
            &Params::default()
                .u(h)?
                .f(c.eps)
                .u(m * streams)?
                .u(streams)?
                .0,
            [m * streams, 1, 1],
            [256, 1, 1],
            0,
        )?;
        self.dump_named(d, &name("hc_norm"), &xn)?;
        Self::project(d, &w.down, &xn, m, &lo)?;
        let n = m * q.hc_low_rank;
        d.dispatch_hybrid(
            "h_scaled_silu",
            &[],
            &[lo.binding()],
            &Params::default().u(n)?.f(1. / streams as f32).0,
            [n.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
        )?;
        Self::project(d, &w.up, &lo, m, &gate)?;
        self.dump_named(d, &name("hc_gate"), &gate)?;
        d.dispatch_hybrid(
            "h_hc_mix",
            &[xn.binding(), gate.binding()],
            &[out.binding()],
            &Params::default().u(h)?.u(streams)?.u(m)?.0,
            [(m * h).div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
        )?;
        if let Some(inject) = &w.inject {
            let out = rows(&hs.inject, 0, m, streams)?;
            Self::project(d, inject, &xn, m, &out)?;
            self.dump_named(d, &name("hc_inject"), &out)?;
        }
        Ok(())
    }

    /// `res = write(res, out, hs.inject)`.
    fn hc_write(
        &self,
        d: &MetalDevice,
        hs: &HcScratch,
        out: &Tensor,
        res: &Tensor,
        m: usize,
    ) -> Result<()> {
        let c = &self.config;
        let streams = c.qwen4exp.as_ref().expect("geometry").hc_streams;
        d.dispatch_hybrid(
            "h_hc_write",
            &[out.binding(), rows(&hs.inject, 0, m, streams)?.binding()],
            &[res.binding()],
            &Params::default().u(c.hidden)?.u(streams)?.u(m)?.0,
            [(m * c.hidden).div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
        )
    }

    /// The n-gram embedding block: `res += gated value + silu(conv(norm))`.
    /// With `tape` (a verify) the conv inputs go there and the history is
    /// left for `commit_ple`.
    #[allow(clippy::too_many_arguments)]
    fn ple_add(
        &self,
        d: &MetalDevice,
        hs: &HcScratch,
        p: &PleWeights,
        state: &HybridState,
        emb: &Tensor,
        res: &Tensor,
        m: usize,
        tape: Option<&Tensor>,
    ) -> Result<()> {
        let c = &self.config;
        let q = c.qwen4exp.as_ref().expect("geometry");
        let (h, streams) = (c.hidden, q.hc_streams);
        let wide = streams * h;
        let key = rows(&hs.key, 0, m, wide)?;
        let value = rows(&hs.value, 0, m, h)?;
        let gated = rows(&hs.gated, 0, m, wide)?;
        let normed = rows(&hs.normed, 0, m, wide)?;
        let hist = state.ple.as_ref().expect("n-gram conv history");
        Self::project(d, &p.key, emb, m, &key)?;
        Self::project(d, &p.value, emb, m, &value)?;
        d.dispatch_hybrid(
            "h_ple_gate",
            &[
                key.binding(),
                res.binding(),
                value.binding(),
                p.norm_key.binding(),
                p.norm_query.binding(),
                p.norm_conv.binding(),
            ],
            &[gated.binding(), normed.binding()],
            &Params::default().u(h)?.u(streams)?.u(m)?.f(c.eps).0,
            [m * streams, 1, 1],
            [256, 1, 1],
            0,
        )?;
        d.dispatch_hybrid(
            "h_ple_conv",
            &[normed.binding(), gated.binding(), p.conv.binding()],
            &[hist.binding(), res.binding()],
            &Params::default()
                .u(wide)?
                .u(m)?
                .u(q.ple.conv_kernel)?
                .u(q.ple.ngram)?
                .u(usize::from(tape.is_some()))?
                .0,
            [wide.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
        )?;
        match tape {
            Some(tape) => copy(d, &normed, &rows(tape, 0, m, wide)?),
            None => Ok(()),
        }
    }

    /// Commit `n` rows of a verify to the n-gram conv history and context.
    pub(super) fn commit_ple(
        &self,
        d: &MetalDevice,
        spec: &Spec,
        state: &mut HybridState,
        n: usize,
    ) -> Result<()> {
        let (Some(tape), Some(q)) = (&spec.tape_ple, &self.config.qwen4exp) else {
            return Ok(());
        };
        let wide = q.hc_streams * self.config.hidden;
        let hist = state.ple.as_ref().expect("n-gram conv history");
        d.dispatch_hybrid(
            "h_ple_push",
            &[rows(tape, 0, n, wide)?.binding()],
            &[hist.binding()],
            &Params::default()
                .u(wide)?
                .u(n)?
                .u((q.ple.conv_kernel - 1) * q.ple.ngram)?
                .0,
            [wide.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
        )?;
        let accepted: Vec<u32> = state.ple_pending.drain(..).take(n).collect();
        state.push_ple_tokens(&accepted);
        Ok(())
    }
}

/// `tape_ple` rows for verifies of `rows` (zero without an n-gram embedding).
pub(crate) fn ple_tape_bytes(c: &HybridConfig, rows: usize) -> usize {
    match &c.qwen4exp {
        Some(q) if !q.ple.layers.is_empty() => page(rows * q.hc_streams * c.hidden * 4),
        _ => 0,
    }
}

impl HybridModel {
    /// The qwen4exp MTP block over `m` rows at `pos`: token ids `ids` and
    /// residuals `h` (`[m, streams × hidden]`, the target's or the previous
    /// draft step's), attending to `k`/`v`. Per stream, `eh_proj` maps
    /// `[enorm(e) ; hnorm(h_s)]` to a new residual (built in `cat`, `[m ×
    /// streams, 2 × hidden]`); the hyper-connection mixes run attention and
    /// the block's experts on it. Returns the head's input (`[m, hidden]`)
    /// and the residual the next step reads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mtp_hc_block(
        &self,
        d: &MetalDevice,
        s: &Scratch,
        w: &MtpWeights,
        ids: &Tensor,
        h: &Tensor,
        cat: &Tensor,
        k: &Tensor,
        v: &Tensor,
        pos: usize,
        m: usize,
        rope: &RopePlan,
    ) -> Result<(Tensor, Tensor)> {
        let c = &self.config;
        let q = c.qwen4exp.as_ref().expect("hyper-connection geometry");
        let mix_w = w.hc.as_ref().expect("a hyper-connection MTP block");
        let hs = s.hc.as_ref().expect("hyper-connection scratch");
        let (hd, streams) = (c.hidden, q.hc_streams);
        let wide = streams * hd;
        let x0 = rows(&s.x[0], 0, m, hd)?;
        let xn = rows(&s.xn, 0, m, hd)?;
        let mix = rows(&s.mix, 0, m, hd)?;
        let hn = rows(&hs.xn, 0, m, wide)?;
        let res = rows(&hs.res, 0, m, wide)?;
        Self::get_rows(d, &self.weights.embedding, ids, &x0)?;
        self.rmsnorm(d, &x0, &w.enorm, &xn, m)?;
        d.dispatch_hybrid(
            "h_group_rmsnorm",
            &[h.binding(), w.hnorm.binding()],
            &[hn.binding()],
            &Params::default()
                .u(hd)?
                .f(c.eps)
                .u(m * streams)?
                .u(streams)?
                .0,
            [m * streams, 1, 1],
            [256, 1, 1],
            0,
        )?;
        // Row (t, s) of `cat` is [e_t ; hnorm(h_t)_s].
        let cat = rows(cat, 0, m * streams, 2 * hd)?;
        for st in 0..streams {
            for (src, src_stride, at) in [
                (&xn, hd, 0),
                (&hn.view(st * hd, [(m - 1) * wide + hd])?, wide, hd),
            ] {
                d.dispatch_hybrid(
                    "h_copy_rows",
                    &[src.binding()],
                    &[cat.binding()],
                    &Params::default()
                        .u(m)?
                        .u(hd)?
                        .u(src_stride)?
                        .u(streams * 2 * hd)?
                        .u(st * 2 * hd + at)?
                        .0,
                    [(m * hd).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                )?;
            }
        }
        Self::project(
            d,
            &w.eh_proj,
            &cat,
            m * streams,
            &res.view(0, [m * streams, hd])?,
        )?;
        self.hc_mix(d, hs, &mix_w.attn, &res, &xn, m, None)?;
        self.attention_with(
            d,
            s,
            &w.attention,
            k,
            v,
            0,
            c.layers,
            &xn,
            &mix,
            m,
            pos,
            rope,
            false,
        )?;
        self.hc_write(d, hs, &mix, &res, m)?;
        self.hc_mix(d, hs, &mix_w.ffn, &res, &xn, m, None)?;
        match &w.ffn {
            Ffn::Moe(f) => self.moe_ffn(d, s, f, None, &xn, &mix, m)?,
            Ffn::Dense(f) => self.dense_ffn(d, s, f, &xn, &mix, m)?,
        }
        self.hc_write(d, hs, &mix, &res, m)?;
        self.hc_mix(d, hs, &mix_w.head, &res, &xn, m, None)?;
        Ok((xn, res))
    }
}
