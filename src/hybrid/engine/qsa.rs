//! qwen4exp sparse attention (QSA), after llama.cpp's `build_qsa_sel`: past
//! `dense_limit` positions, each full-attention query attends only to the
//! cells of the `top` blocks of `block` cells its indexer scores highest, plus
//! the incomplete block it sits in (`shaders/qsa.metal` has the formulas).
//!
//! State per attention layer: the indexer's raw key of every cell, in the
//! K/V cache's format (so sessions and tree commits carry it like K), and the
//! block keys, which are pooled lazily: `HybridState::pooled_blocks` counts
//! the blocks whose key is current. A forward at `pos` trusts only the blocks
//! wholly below `pos`, and a verify leaves the mark where it found it, since
//! its rows may not be kept.
use super::*;
use crate::hybrid::config::IndexerConfig;
use crate::hybrid::weights::IndexerWeights;

/// Query rows scored at a time: the score buffer holds this many rows of
/// one score per block of the context.
pub(crate) const SCORE_ROWS: usize = 64;

/// Threadgroup bytes of `h_qsa_attn`: queries, a 32-key K or V tile, scores,
/// probabilities and the rescale diagonal.
const ATTN_SHARED: usize = (8 * 256 + 32 * 256) * 2 + 8 * 32 * 4 + 8 * 32 * 2 + 64 * 4;

/// Each query row's selection is `top` blocks; the slot count bounds a split.
fn top_blocks(ix: &IndexerConfig) -> usize {
    ix.top_k / ix.block
}

/// Positions (one past the last query's) up to which every query sees at
/// most `top` blocks, so attends to every cell: QSA is dense attention.
pub(crate) fn dense_limit(ix: &IndexerConfig) -> usize {
    top_blocks(ix) * ix.block + ix.block - 1
}

/// Indexer buffers of one forward of `chunk` rows.
pub(crate) struct QsaScratch {
    q: Tensor,
    k: Tensor,
    /// `[chunk, top]` selected blocks (u32), and `[chunk]` their counts.
    sel: Tensor,
    count: Tensor,
}

impl QsaScratch {
    pub(crate) fn new(d: &MetalDevice, c: &HybridConfig, chunk: usize) -> Result<Option<Self>> {
        let Some(q) = &c.qwen4exp else {
            return Ok(None);
        };
        let ix = q.indexer;
        let f = |dims: &[usize]| Tensor::zeros_resident(d, dims, DType::F32);
        Ok(Some(Self {
            q: f(&[chunk, ix.heads * ix.key_dim])?,
            k: f(&[chunk, ix.key_dim])?,
            sel: f(&[chunk, top_blocks(&ix)])?,
            count: f(&[chunk])?,
        }))
    }

    pub(crate) fn byte_size(&self) -> usize {
        [&self.q, &self.k, &self.sel, &self.count]
            .iter()
            .map(|t| page(t.byte_size()))
            .sum()
    }
}

/// `QsaScratch` bytes for `chunk` rows (zero without an indexer).
pub(crate) fn scratch_bytes(c: &HybridConfig, chunk: usize) -> usize {
    let Some(q) = &c.qwen4exp else {
        return 0;
    };
    let ix = q.indexer;
    let f32s = |n: usize| page(n * 4);
    f32s(chunk * ix.heads * ix.key_dim)
        + f32s(chunk * ix.key_dim)
        + f32s(chunk * top_blocks(&ix))
        + f32s(chunk)
}

/// Rows of a state's raw-key caches for `capacity` positions (as K/V's).
fn cache_rows(capacity: usize) -> usize {
    capacity.next_multiple_of(32)
}

/// Indexer state for `capacity` positions: per attention layer the raw keys
/// and block keys, and one score buffer.
pub(crate) fn state_bytes(c: &HybridConfig, capacity: usize) -> usize {
    let Some(q) = &c.qwen4exp else {
        return 0;
    };
    let ix = q.indexer;
    let rows = cache_rows(capacity);
    let layer =
        page(rows * c.kv_cache.row_bytes(ix.key_dim)) + page(rows / ix.block * ix.key_dim * 4);
    c.attention_layer_count() * layer + page(SCORE_ROWS * (rows / ix.block) * 4)
}

/// Per-layer indexer caches of a new state (`None` off attention layers).
pub(crate) struct QsaState {
    pub(crate) raw: Vec<Option<Tensor>>,
    pub(crate) pooled: Vec<Option<Tensor>>,
    pub(crate) scores: Tensor,
}

pub(crate) fn new_state(
    d: &MetalDevice,
    c: &HybridConfig,
    capacity: usize,
) -> Result<Option<QsaState>> {
    let Some(q) = &c.qwen4exp else {
        return Ok(None);
    };
    let ix = q.indexer;
    let rows = cache_rows(capacity);
    let mut raw = Vec::new();
    let mut pooled = Vec::new();
    for layer in 0..c.layers {
        match c.is_attention(layer) {
            true => {
                raw.push(Some(c.kv_cache.alloc(d, rows, ix.key_dim)?));
                pooled.push(Some(Tensor::zeros_resident(
                    d,
                    [rows / ix.block, ix.key_dim],
                    DType::F32,
                )?));
            }
            false => {
                raw.push(None);
                pooled.push(None);
            }
        }
    }
    Ok(Some(QsaState {
        raw,
        pooled,
        scores: Tensor::zeros_resident(d, [SCORE_ROWS, rows / ix.block], DType::F32)?,
    }))
}

/// What a forward's QSA layers share: whether they run sparse, and the
/// block keys already current.
#[derive(Clone, Copy)]
pub(crate) struct QsaPass {
    pub(crate) sparse: bool,
    pub(crate) pooled: usize,
}

impl HybridModel {
    /// `QsaArgs` of a forward of `m` rows at `pos`.
    fn qsa_args(
        &self,
        ix: &IndexerConfig,
        layer: usize,
        m: usize,
        pos: usize,
        rope: &RopePlan,
        kv_rows: usize,
    ) -> Result<Params> {
        let c = &self.config;
        let (rope_dims, theta) = rope_of(c, attn_spec(c, layer));
        Params::default()
            .u(m)?
            .u(pos)?
            .u(ix.heads)?
            .u(ix.key_dim)?
            .u(ix.block)?
            .u(top_blocks(ix))?
            .u(rope_dims)?
            .f(theta)
            .i(rope.delta)
            .f(c.eps)
            .u(kv_rows)
    }

    /// The indexer steps of attention layer `layer` before attention: store
    /// the rows' raw keys and, when `pass.sparse`, pool the blocks this
    /// forward completes and select each row's blocks into the scratch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn qsa_select(
        &self,
        d: &MetalDevice,
        s: &Scratch,
        w: &IndexerWeights,
        state: &HybridState,
        layer: usize,
        xn: &Tensor,
        m: usize,
        pos: usize,
        rope: &RopePlan,
        pass: QsaPass,
    ) -> Result<()> {
        let c = &self.config;
        let ix = c.qwen4exp.as_ref().expect("indexer geometry").indexer;
        let qs = s.qsa.as_ref().expect("indexer scratch");
        let st = state.qsa.as_ref().expect("indexer state");
        let raw = st.raw[layer]
            .as_ref()
            .expect("attention layer has raw keys");
        let pooled = st.pooled[layer]
            .as_ref()
            .expect("attention layer has block keys");
        let kv_rows = raw.shape().dimensions()[0];
        let q8 = c.kv_cache == KvCache::Q8;
        let k = rows(&qs.k, 0, m, ix.key_dim)?;
        Self::project(d, &w.k, xn, m, &k)?;
        // `h_store_v` with one KV head of key_dim values (`AttnPrepArgs`).
        let store = Params::default()
            .u(m)?
            .u(0)?
            .u(1)?
            .u(ix.key_dim)?
            .u(0)?
            .u(pos)?
            .f(0.)
            .f(0.)
            .u(ix.key_dim)?
            .f(1.)
            .i(0)
            .u(0)?
            .u(0)?
            .u(0)?
            .u(kv_rows)?
            .u(0)?
            .u(0)?
            .u(0)?
            .u(0)?;
        d.dispatch_hybrid(
            if q8 { "h_store_v_q8" } else { "h_store_v" },
            &[k.binding()],
            &[raw.binding()],
            &store.0,
            [(m * ix.key_dim).div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
        )?;
        let dump = flags().dump || flags().dump_dir.is_some();
        if !pass.sparse && !dump {
            return Ok(());
        }
        let q = rows(&qs.q, 0, m, ix.heads * ix.key_dim)?;
        Self::project(d, &w.q, xn, m, &q)?;
        let args = self.qsa_args(&ix, layer, m, pos, rope, kv_rows)?;
        d.dispatch_hybrid(
            "h_qsa_query",
            &[w.q_norm.binding()],
            &[q.binding()],
            &args.clone().u(0)?.u(0)?.u(0)?.0,
            [ix.heads, m, 1],
            [ix.key_dim, 1, 1],
            0,
        )?;
        self.dump(d, "indexer_q", layer, &q)?;
        if !pass.sparse {
            return Ok(());
        }
        let blocks = (pos + m) / ix.block;
        if blocks > pass.pooled {
            d.dispatch_hybrid(
                if q8 { "h_qsa_pool_q8" } else { "h_qsa_pool" },
                &[raw.binding(), w.k_norm.binding()],
                &[pooled.binding()],
                &args.clone().u(pass.pooled)?.u(0)?.u(0)?.0,
                [blocks - pass.pooled, 1, 1],
                [ix.key_dim, 1, 1],
                0,
            )?;
        }
        let stride = st.scores.shape().dimensions()[1];
        let top = top_blocks(&ix);
        for row0 in (0..m).step_by(SCORE_ROWS) {
            let n = SCORE_ROWS.min(m - row0);
            let visible = (pos + row0 + n) / ix.block;
            let sub = args.clone().u(0)?.u(stride)?.u(row0)?;
            if visible > top {
                d.dispatch_hybrid(
                    "h_qsa_score",
                    &[q.binding(), pooled.binding()],
                    &[st.scores.binding()],
                    &sub.0,
                    [visible.div_ceil(64), n, 1],
                    [256, 1, 1],
                    0,
                )?;
            }
            d.dispatch_hybrid(
                "h_qsa_select",
                &[st.scores.binding()],
                &[qs.sel.binding(), qs.count.binding()],
                &sub.0,
                [n, 1, 1],
                [1024, 1, 1],
                0,
            )?;
        }
        // The selections as block numbers (llama.cpp's `indexer_top_k`).
        if let Some(dir) = &flags().dump_dir {
            d.synchronize()?;
            let ids: Vec<f32> = rows(&qs.sel, 0, m, top)?
                .to_f32()
                .iter()
                .map(|v| v.to_bits() as f32)
                .collect();
            dump_to_dir(dir, &format!("indexer_top_k-{layer}"), top, &ids)?;
        }
        Ok(())
    }

    /// Attention of `m` rows at `pos` to the slots `qsa_select` chose,
    /// in place of `flash_attention` (same inputs and output).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn qsa_flash(
        &self,
        d: &MetalDevice,
        s: &Scratch,
        q: &Tensor,
        kc: &Tensor,
        vc: &Tensor,
        qg: &Tensor,
        att: &Tensor,
        m: usize,
        pos: usize,
        gated: bool,
    ) -> Result<()> {
        let c = &self.config;
        let ix = c.qwen4exp.as_ref().expect("indexer geometry").indexer;
        let qs = s.qsa.as_ref().expect("indexer scratch");
        let group = c.heads / c.kv_heads;
        if c.head_dim != 256 {
            return Err(Error::Config(
                "sparse attention covers 256-wide heads".into(),
            ));
        }
        // A threadgroup takes up to 8 query heads of a KV head.
        let groups = c.kv_heads * group.div_ceil(8);
        let kv_rows = kc.shape().dimensions()[0];
        let most = top_blocks(&ix) * ix.block + ix.block - 1;
        // Few rows leave the GPU idle: split each row's slots.
        let splits = match m * groups {
            n if n >= 128 => 1,
            n => 128usize
                .div_ceil(n)
                .min(MAX_SPLITS * MAX_SPLIT_ROWS / (m * c.heads))
                .min(most.div_ceil(64))
                .max(1),
        };
        let per_split = most.div_ceil(splits).next_multiple_of(32);
        let splits = most.div_ceil(per_split);
        let args = Params::default()
            .u(m)?
            .u(c.heads)?
            .u(c.kv_heads)?
            .u(group)?
            .u(pos)?
            .u(c.kv_heads * c.head_dim)?
            .u(kv_rows)?
            .u(ix.block)?
            .u(top_blocks(&ix))?
            .u(per_split)?
            .u(splits)?
            .u(usize::from(gated))?;
        d.dispatch_hybrid(
            if c.kv_cache == KvCache::Q8 {
                "h_qsa_attn_q8"
            } else {
                "h_qsa_attn"
            },
            &[
                q.binding(),
                kc.binding(),
                vc.binding(),
                qg.binding(),
                qs.sel.binding(),
                qs.count.binding(),
            ],
            &[att.binding(), s.attn_partial.binding(), s.attn_ml.binding()],
            &args.0,
            [m, groups, splits],
            [32, 1, 1],
            ATTN_SHARED,
        )?;
        if splits > 1 {
            // `FaArgs` of the merge: rows, heads, splits, no sinks.
            let fa = Params::default()
                .u(m)?
                .u(c.heads)?
                .u(c.kv_heads)?
                .u(group)?
                .u(pos)?
                .u(c.kv_heads * c.head_dim)?
                .u(per_split)?
                .u(splits)?
                .u(kv_rows)?
                .u(c.head_dim)?
                .u(0)?
                .u(0)?
                .u(usize::from(gated))?
                .u(0)?
                .u(0)?;
            d.dispatch_hybrid(
                "h_flash_reduce",
                &[
                    s.attn_partial.binding(),
                    s.attn_ml.binding(),
                    qg.binding(),
                    qg.binding(),
                ],
                &[att.binding()],
                &fa.0,
                [m * c.heads, 1, 1],
                [c.head_dim, 1, 1],
                0,
            )?;
        }
        Ok(())
    }
}
