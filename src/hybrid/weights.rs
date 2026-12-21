//! Packed GGUF weights for the hybrid engine. Matrices keep their GGML block
//! encoding for the model lifetime and are read directly into Metal storage.
#![forbid(unsafe_code)]
use super::{
    config::{HybridConfig, Variant},
    ple::PleTable,
    stream::{PARTS, StreamedExperts},
};
use crate::{
    DType, Error, MetalDevice, Result, Tensor,
    loader::gguf::{GgufFile, block_layout},
    metal::MetalBuffer,
    tensor::PackedStorage,
};
use std::rc::Rc;

/// GGML encodings with hybrid-engine kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    F32,
    /// Only MoE routers, embeddings, LM heads and Spark's head gates load as
    /// BF16 (see `Loader::matrix_or_bf16`).
    Bf16,
    /// 64 values per block: an F16 scale, then 2-bit codes worth
    /// `scale * (code - 1)` (ISTA-DASLab's GSQ-RCO packs of Qwen3.8).
    Q2_0,
    Q4_0,
    Q5_0,
    Q8_0,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq3Xxs,
    Iq3S,
    Iq2S,
    Iq4Nl,
    Iq4Xs,
    /// 64 values per block: four UE4M3 scales (one per 16 values), then
    /// 4-bit E2M1 codes (Inkling 2's experts).
    Nvfp4,
    /// MLX affine 4-bit, group 64: each row holds its `cols / 8` code words,
    /// then its `cols / 64` bf16 scales, then as many bf16 biases
    /// (`Matrix::from_mlx`).
    Mlx4,
}

impl Format {
    fn from_type(type_id: u32) -> Option<Self> {
        Some(match type_id {
            0 => Self::F32,
            2 => Self::Q4_0,
            6 => Self::Q5_0,
            8 => Self::Q8_0,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            18 => Self::Iq3Xxs,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            40 => Self::Nvfp4,
            42 => Self::Q2_0,
            _ => return None,
        })
    }
    /// The GGML type id this format is stored as (none for MLX).
    #[cfg(test)]
    pub(crate) fn type_id(self) -> Option<u32> {
        Some(match self {
            Self::F32 => 0,
            Self::Bf16 => 30,
            Self::Q2_0 => 42,
            Self::Q4_0 => 2,
            Self::Q5_0 => 6,
            Self::Q8_0 => 8,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Iq3Xxs => 18,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Nl => 20,
            Self::Iq4Xs => 23,
            Self::Nvfp4 => 40,
            Self::Mlx4 => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::Q2_0 => "q2_0",
            Self::Q4_0 => "q4_0",
            Self::Q5_0 => "q5_0",
            Self::Q8_0 => "q8_0",
            Self::Q3K => "q3_k",
            Self::Q4K => "q4_k",
            Self::Q5K => "q5_k",
            Self::Q6K => "q6_k",
            Self::Iq3Xxs => "iq3_xxs",
            Self::Iq3S => "iq3_s",
            Self::Iq2S => "iq2_s",
            Self::Iq4Nl => "iq4_nl",
            Self::Iq4Xs => "iq4_xs",
            Self::Nvfp4 => "nvfp4",
            Self::Mlx4 => "mlx4",
        }
    }
}

/// Row-major logical `[rows, cols]` weight (GGUF dims reversed), optionally
/// stacked as `experts` equal slices along the row axis.
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub experts: usize,
    pub format: Format,
    pub row_bytes: usize,
    storage: PackedStorage,
}

impl Matrix {
    pub(crate) fn binding(&self) -> (&MetalBuffer, usize, usize) {
        self.storage.binding()
    }
    pub fn byte_size(&self) -> usize {
        self.storage.byte_len()
    }
    /// Rows of one expert slice (all rows for a plain matrix).
    pub fn expert_rows(&self) -> usize {
        self.rows / self.experts
    }
    /// The first `rows` rows, sharing storage (a draft vocabulary prefix of
    /// an LM head).
    pub(crate) fn prefix_rows(&self, rows: usize) -> Matrix {
        Matrix {
            rows: rows.min(self.rows),
            cols: self.cols,
            experts: 1,
            format: self.format,
            row_bytes: self.row_bytes,
            storage: self.storage.clone(),
        }
    }
}

pub struct AttentionWeights {
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub o: Matrix,
    /// Per-head RMS norms of Q and K (absent for Spark, which has none).
    pub q_norm: Option<Tensor>,
    pub k_norm: Option<Tensor>,
    /// Per-head sink logits, for layers whose `AttnSpec::sinks` is set.
    pub sinks: Option<Tensor>,
    /// Spark's `[heads, hidden]` output gate: each head's attention output is
    /// scaled by sigmoid(gate · attn_norm(x)).
    pub head_gate: Option<Matrix>,
    /// qwen4exp's sparse-attention indexer (`engine::qsa`).
    pub indexer: Option<IndexerWeights>,
}

/// The QSA indexer of one attention layer: `[key_dim]` raw keys and
/// `[heads, key_dim]` queries from the layer's input, and their RMS norms.
pub struct IndexerWeights {
    pub q: Matrix,
    pub k: Matrix,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

pub struct DeltaWeights {
    pub qkv: Matrix,
    pub z: Matrix,
    pub alpha: Matrix,
    pub beta: Matrix,
    pub out: Matrix,
    pub conv: Tensor,
    pub a: Tensor,
    pub dt_bias: Tensor,
    pub norm: Tensor,
}

/// LFM3 short convolution: `in_proj` is `[3H, H]` (B, C, X), `conv` is F32
/// `[H, K]` with tap `k` of channel `c` at `c * K + k` (oldest tap first),
/// and `out_proj` is `[H, H]`.
pub struct ShortConvWeights {
    pub in_proj: Matrix,
    pub conv: Tensor,
    pub out_proj: Matrix,
}

#[allow(clippy::large_enum_variant)] // one per layer; never moved in hot paths
pub enum Mixer {
    Attention(AttentionWeights),
    Delta(DeltaWeights),
    ShortConv(ShortConvWeights),
}

pub struct DenseFfn {
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

pub struct MoeFfn {
    pub router: Matrix,
    pub gate_exps: Matrix,
    pub up_exps: Matrix,
    pub down_exps: Matrix,
    /// Sigmoid gate of the shared expert (absent when `MoeConfig::shared_gate` is off).
    pub shared_gate_inp: Option<Tensor>,
    pub shared: DenseFfn,
}

#[allow(clippy::large_enum_variant)]
pub enum Ffn {
    Dense(DenseFfn),
    Moe(MoeFfn),
}

impl DenseFfn {
    fn byte_size(&self) -> usize {
        self.gate.byte_size() + self.up.byte_size() + self.down.byte_size()
    }
}

impl Ffn {
    pub fn byte_size(&self) -> usize {
        match self {
            Ffn::Dense(f) => f.byte_size(),
            Ffn::Moe(f) => {
                f.router.byte_size()
                    + f.gate_exps.byte_size()
                    + f.up_exps.byte_size()
                    + f.down_exps.byte_size()
                    + f.shared_gate_inp.as_ref().map_or(0, Tensor::byte_size)
                    + f.shared.byte_size()
            }
        }
    }
}

/// One qwen4exp hyper-connection mixer over the `streams × hidden` residual:
/// a per-stream RMSNorm with gammas `norm` (`streams × hidden`, folded to
/// `1 + w` by the converter), the low-rank gate `up(silu(down(x) / streams))`,
/// and `inject`, the `streams` weights of the residual write after the
/// sublayer (absent on the mixer before the LM head).
pub struct HcWeights {
    pub norm: Tensor,
    pub down: Matrix,
    pub up: Matrix,
    pub inject: Option<Matrix>,
}

impl HcWeights {
    fn byte_size(&self) -> usize {
        self.norm.byte_size()
            + self.down.byte_size()
            + self.up.byte_size()
            + self.inject.as_ref().map_or(0, Matrix::byte_size)
    }
}

/// The qwen4exp n-gram embedding block of one layer: `key` (`streams ×
/// hidden` rows) and `value` project the gathered n-gram rows; three
/// per-stream norms; `conv` is the F32 depthwise kernel, tap `k` of channel
/// `c` at `c * K + k` (oldest tap first).
pub struct PleWeights {
    pub key: Matrix,
    pub value: Matrix,
    pub norm_key: Tensor,
    pub norm_query: Tensor,
    pub norm_conv: Tensor,
    pub conv: Tensor,
}

impl PleWeights {
    fn byte_size(&self) -> usize {
        self.key.byte_size()
            + self.value.byte_size()
            + [
                &self.norm_key,
                &self.norm_query,
                &self.norm_conv,
                &self.conv,
            ]
            .iter()
            .map(|t| t.byte_size())
            .sum::<usize>()
    }
}

pub struct Layer {
    /// The pre-norm; on qwen4exp the hyper-connection gammas of `hc[0]`.
    pub attn_norm: Tensor,
    /// Next pre-norm fused into the residual add: Qwen's post-attention norm,
    /// or `ffn_norm` for Flint, Spark and LFM3.
    pub post_norm: Tensor,
    /// Sandwich RMSNorm of the mixer branch, before the residual add (LFM3).
    pub post_attn: Option<Tensor>,
    /// Sandwich RMSNorm of the feed-forward branch, before the residual add.
    pub post_ffw: Option<Tensor>,
    pub mixer: Mixer,
    pub ffn: Ffn,
    /// qwen4exp: the mixers before the token mixer and before the FFN.
    pub hc: Option<Box<[HcWeights; 2]>>,
    pub ple: Option<PleWeights>,
}

pub struct Weights {
    pub embedding: Matrix,
    pub output_norm: Tensor,
    pub output: Matrix,
    /// Shared RoPE frequency factors (`rope_freqs.weight`), full-attention
    /// layers only. Length `head_dim / 2`. Absent except on LFM3.
    pub rope_freqs: Option<Tensor>,
    pub layers: Vec<Layer>,
    /// qwen4exp: the mixer that stands in for the output norm.
    pub hc_head: Option<HcWeights>,
    /// qwen4exp: the routed experts, read from the file into an arena; every
    /// MoE layer's expert matrices are views of its regions.
    pub stream: Option<Rc<StreamedExperts>>,
    /// qwen4exp: the n-gram embedding table, read on the host.
    pub ple_table: Option<PleTable>,
    /// Inkling 2: its stored layers (`layers` is empty).
    pub inkling: Option<InklingWeights>,
}

/// One Inkling 2 loop controller: `z = down · [rms(x); rms(m)]`, then
/// `x - tanh(forget z) x + tanh(gain z) m`. `gain` and `forget` are F32
/// `[hidden][rank]`.
pub struct InklingController {
    pub down: Matrix,
    pub gain: Tensor,
    pub forget: Tensor,
}

/// Inputs of one Inkling 2 attention block: one RMSNorm shared by Q, K and V
/// on sliding-window layers; on full-attention layers one each, and the
/// input-dependent K and V convolution taps (`[kv_heads * 4, hidden]`).
// One per stored layer (24), so the size gap between variants costs nothing.
#[allow(clippy::large_enum_variant)]
pub enum InklingNorms {
    Sliding(Tensor),
    Global {
        q: Tensor,
        k: Tensor,
        v: Tensor,
        k_taps: Matrix,
        v_taps: Matrix,
    },
}

pub struct InklingLayer {
    /// `attn_q` and `attn_gate` interleaved per head ([q | gate] of each
    /// head, the layout of Qwen's gated query), so the attention kernels
    /// apply the output gate.
    pub qg: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub o: Matrix,
    /// Relative-position vectors (`[heads * 16, hidden]`) and the per-row
    /// sink logits (`[heads, hidden]`).
    pub rel: Matrix,
    pub sink: Matrix,
    /// Per-channel scales of the Q and relative-vector clips, and the
    /// `[extent][16]` bias table (extent: the window on sliding layers).
    pub q_clip: Tensor,
    pub rel_clip: Tensor,
    pub rel_bias: Tensor,
    /// Depthwise kernel-4 convolutions, `[channels][4]`.
    pub k_conv: Tensor,
    pub v_conv: Tensor,
    pub attn_conv: Tensor,
    pub ffn_conv: Tensor,
    pub norms: InklingNorms,
    /// Depth-attention queries of the attention input (1 sliding, 3
    /// full-attention; none on layer 0) and of the expert input.
    pub attn_query: Option<Tensor>,
    pub ffn_query: Tensor,
    pub ffn_norm: Tensor,
    pub router: Matrix,
    /// Selection-only bias added to the router's sigmoids.
    pub router_bias: Tensor,
    /// `[experts][2 * expert_ffn][hidden]`: each expert's gate rows, then its up rows.
    pub gate_up: Matrix,
    pub down: Matrix,
    /// Per-expert output scales of the NVFP4 experts (absent otherwise).
    pub gate_up_scale: Option<Tensor>,
    pub down_scale: Option<Tensor>,
    /// Looped core layers: the controllers of Q, K, V and the expert input,
    /// and their four message queries (`[4][hidden]`, same order).
    pub loop_ctrl: Option<(Box<[InklingController; 4]>, Tensor)>,
}

pub struct InklingWeights {
    pub layers: Vec<InklingLayer>,
    /// RMSNorm of token embeddings (image rows skip it).
    pub embedding_norm: Tensor,
    pub output_query: Tensor,
}

impl InklingWeights {
    fn byte_size(&self) -> usize {
        let t = |x: &Tensor| x.byte_size();
        let m = |x: &Matrix| x.byte_size();
        let mut total = t(&self.embedding_norm) + t(&self.output_query);
        for l in &self.layers {
            total += [
                &l.qg, &l.k, &l.v, &l.o, &l.rel, &l.sink, &l.router, &l.gate_up, &l.down,
            ]
            .into_iter()
            .map(m)
            .sum::<usize>();
            total += [
                &l.q_clip,
                &l.rel_clip,
                &l.rel_bias,
                &l.k_conv,
                &l.v_conv,
                &l.attn_conv,
                &l.ffn_conv,
                &l.ffn_query,
                &l.ffn_norm,
                &l.router_bias,
            ]
            .into_iter()
            .chain(&l.attn_query)
            .chain(&l.gate_up_scale)
            .chain(&l.down_scale)
            .map(t)
            .sum::<usize>();
            total += match &l.norms {
                InklingNorms::Sliding(n) => t(n),
                InklingNorms::Global {
                    q,
                    k,
                    v,
                    k_taps,
                    v_taps,
                } => t(q) + t(k) + t(v) + m(k_taps) + m(v_taps),
            };
            if let Some((ctrl, queries)) = &l.loop_ctrl {
                total += t(queries);
                total += ctrl
                    .iter()
                    .map(|c| m(&c.down) + t(&c.gain) + t(&c.forget))
                    .sum::<usize>();
            }
        }
        total
    }
}

impl Weights {
    pub fn byte_size(&self) -> usize {
        let m = |x: &Matrix| x.byte_size();
        let mut total = m(&self.embedding) + m(&self.output) + self.output_norm.byte_size();
        total += self.rope_freqs.as_ref().map_or(0, Tensor::byte_size);
        for layer in &self.layers {
            total += layer.attn_norm.byte_size() + layer.post_norm.byte_size();
            total += layer.post_attn.as_ref().map_or(0, Tensor::byte_size);
            total += layer.post_ffw.as_ref().map_or(0, Tensor::byte_size);
            total += match &layer.mixer {
                Mixer::Attention(a) => {
                    m(&a.q)
                        + m(&a.k)
                        + m(&a.v)
                        + m(&a.o)
                        + a.q_norm
                            .iter()
                            .chain(&a.k_norm)
                            .chain(&a.sinks)
                            .map(Tensor::byte_size)
                            .sum::<usize>()
                        + a.head_gate.as_ref().map_or(0, Matrix::byte_size)
                }
                Mixer::Delta(d) => {
                    m(&d.qkv)
                        + m(&d.z)
                        + m(&d.alpha)
                        + m(&d.beta)
                        + m(&d.out)
                        + d.conv.byte_size()
                        + d.a.byte_size()
                        + d.dt_bias.byte_size()
                        + d.norm.byte_size()
                }
                Mixer::ShortConv(s) => m(&s.in_proj) + s.conv.byte_size() + m(&s.out_proj),
            };
            total += layer.ffn.byte_size();
            total += layer
                .hc
                .as_ref()
                .map_or(0, |h| h[0].byte_size() + h[1].byte_size());
            total += layer.ple.as_ref().map_or(0, PleWeights::byte_size);
        }
        total += self.hc_head.as_ref().map_or(0, HcWeights::byte_size);
        total += self.inkling.as_ref().map_or(0, InklingWeights::byte_size);
        // Every layer's expert views share the arena: count it once.
        if let Some(stream) = &self.stream {
            let views: usize = self
                .layers
                .iter()
                .map(|l| match &l.ffn {
                    Ffn::Moe(f) => {
                        f.gate_exps.byte_size() + f.up_exps.byte_size() + f.down_exps.byte_size()
                    }
                    Ffn::Dense(_) => 0,
                })
                .sum();
            total = total - views + stream.arena.byte_size();
        }
        total
    }
}

struct Loader<'a> {
    device: &'a MetalDevice,
    file: &'a mut GgufFile,
    /// Load Q3_K tensors as Q6_K (`q3k_to_q6k`): only the MTP block, whose
    /// expert tensors are Q3_K in the 35B MoE GGUFs.
    q3k_as_q6k: bool,
}

impl Loader<'_> {
    fn matrix(&mut self, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
        self.matrix_or_bf16(name, rows, cols)
    }

    fn stacked(&mut self, name: &str, experts: usize, rows: usize, cols: usize) -> Result<Matrix> {
        gguf_matrix(
            self.device,
            self.file,
            name,
            experts,
            rows,
            cols,
            self.q3k_as_q6k,
        )
    }

    /// The routed and shared experts of the block whose tensor names `n` gives.
    /// With `stream`, the routed experts are views of its arena, whose
    /// experts are slots.
    fn moe(
        &mut self,
        n: &dyn Fn(&str) -> String,
        c: &HybridConfig,
        stream: Option<&StreamedExperts>,
    ) -> Result<MoeFfn> {
        let moe = c.moe.expect("expert layer carries expert geometry");
        let mut experts = |part: usize, rows: usize, cols: usize| match stream {
            Some(s) => self.arena_view(s, &n(&format!("{}.weight", PARTS[part])), part, rows, cols),
            None => self.stacked(
                &n(&format!("{}.weight", PARTS[part])),
                moe.experts,
                rows,
                cols,
            ),
        };
        let gate_exps = experts(0, moe.expert_ffn, c.hidden)?;
        let up_exps = experts(1, moe.expert_ffn, c.hidden)?;
        let down_exps = experts(2, c.hidden, moe.expert_ffn)?;
        Ok(MoeFfn {
            // `HybridConfig::from_gguf` refuses a selection bias (`exp_probs_b`).
            router: self.matrix_or_bf16(&n("ffn_gate_inp.weight"), moe.experts, c.hidden)?,
            gate_exps,
            up_exps,
            down_exps,
            shared_gate_inp: match moe.shared_gate {
                true => Some(self.vector(&n("ffn_gate_inp_shexp.weight"), c.hidden)?),
                false => None,
            },
            shared: DenseFfn {
                gate: self.matrix(&n("ffn_gate_shexp.weight"), moe.shared_ffn, c.hidden)?,
                up: self.matrix(&n("ffn_up_shexp.weight"), moe.shared_ffn, c.hidden)?,
                down: self.matrix(&n("ffn_down_shexp.weight"), c.hidden, moe.shared_ffn)?,
            },
        })
    }

    /// A plain matrix (router, embedding, LM head, head gate) that may be
    /// BF16. BF16 keeps its encoding; the BF16 kernels widen each value to F32
    /// as they read it. Other encodings load as any matrix does.
    fn matrix_or_bf16(&mut self, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
        let info = self.file.tensor(name)?.clone();
        if info.type_id != 30 {
            return self.stacked(name, 1, rows, cols);
        }
        if info.dimensions != [cols, rows]
            || info.byte_len != rows * cols * 2
            || !cols.is_multiple_of(PROJECTION_K_STEP)
        {
            return Err(Error::Weight {
                name: name.into(),
                message: format!("expected a BF16 [{rows}, {cols}] matrix"),
            });
        }
        let file = &mut *self.file;
        let storage = PackedStorage::from_reader(self.device, info.byte_len, |dst| {
            file.read_tensor_into(name, dst)
        })?;
        Ok(Matrix {
            rows,
            cols,
            experts: 1,
            format: Format::Bf16,
            row_bytes: cols * 2,
            storage,
        })
    }

    /// The QSA indexer of the layer whose tensor names `n` makes.
    fn indexer(
        &mut self,
        n: &dyn Fn(&str) -> String,
        ix: &super::config::IndexerConfig,
        hidden: usize,
    ) -> Result<IndexerWeights> {
        Ok(IndexerWeights {
            q: self.matrix_or_bf16(&n("indexer.q_proj.weight"), ix.heads * ix.key_dim, hidden)?,
            k: self.matrix_or_bf16(&n("indexer.k_proj.weight"), ix.key_dim, hidden)?,
            q_norm: self.vector(&n("indexer.q_norm.weight"), ix.key_dim)?,
            k_norm: self.vector(&n("indexer.k_norm.weight"), ix.key_dim)?,
        })
    }

    /// A row-stacked matrix (Spark's fused `attn_qkv`) split into consecutive
    /// blocks of `parts` rows, each copied into its own storage.
    fn split(&mut self, name: &str, parts: &[usize], cols: usize) -> Result<Vec<Matrix>> {
        let info = self.file.tensor(name)?.clone();
        let rows: usize = parts.iter().sum();
        let bad = |message: String| Error::Weight {
            name: name.into(),
            message,
        };
        let (format, row_bytes) = match info.type_id {
            30 => (Format::Bf16, cols * 2),
            t => {
                let format = Format::from_type(t)
                    .ok_or_else(|| bad(format!("GGML type {t} has no hybrid kernel")))?;
                let layout = block_layout(t)?;
                (format, cols / layout.elements * layout.bytes)
            }
        };
        if info.dimensions != [cols, rows] {
            return Err(bad(format!(
                "expected GGUF dims {:?}, found {:?}",
                [cols, rows],
                info.dimensions
            )));
        }
        if !cols.is_multiple_of(PROJECTION_K_STEP) || row_bytes * rows != info.byte_len {
            return Err(bad("byte length differs from geometry".into()));
        }
        let mut bytes = vec![0; info.byte_len];
        self.file.read_tensor_into(name, &mut bytes)?;
        let mut start = 0;
        parts
            .iter()
            .map(|&n| {
                let block = &bytes[start * row_bytes..(start + n) * row_bytes];
                start += n;
                Ok(Matrix {
                    rows: n,
                    cols,
                    experts: 1,
                    format,
                    row_bytes,
                    storage: PackedStorage::from_reader(self.device, block.len(), |dst| {
                        dst.copy_from_slice(block);
                        Ok(())
                    })?,
                })
            })
            .collect()
    }

    /// Part `part` of `stream`'s arena as the stacked expert matrix `name`
    /// would load as, with one expert per slot.
    fn arena_view(
        &mut self,
        stream: &StreamedExperts,
        name: &str,
        part: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Matrix> {
        let info = self.file.tensor(name)?.clone();
        let format = Format::from_type(info.type_id).ok_or_else(|| Error::Weight {
            name: name.into(),
            message: format!("GGML type {} has no hybrid kernel", info.type_id),
        })?;
        let layout = block_layout(info.type_id)?;
        let row_bytes = cols / layout.elements * layout.bytes;
        let slots = stream.arena.slots();
        if info.dimensions.len() != 3
            || info.dimensions[..2] != [cols, rows]
            || !cols.is_multiple_of(layout.elements.max(PROJECTION_K_STEP))
            || row_bytes * rows != stream.arena.part_bytes()
        {
            return Err(Error::Weight {
                name: name.into(),
                message: "streamed expert geometry differs from the arena's".into(),
            });
        }
        let (buffer, offset, len) = stream.arena.region(part);
        Ok(Matrix {
            rows: rows * slots,
            cols,
            experts: slots,
            format,
            row_bytes,
            storage: PackedStorage::region(buffer, offset, len),
        })
    }

    /// An F16 or BF16 vector widened to F32.
    fn f16_vector(&mut self, name: &str, len: usize) -> Result<Tensor> {
        let info = self.file.tensor(name)?.clone();
        let bf16 = info.type_id == 30;
        if !matches!(info.type_id, 1 | 30) || info.dimensions.iter().product::<usize>() != len {
            return Err(Error::Weight {
                name: name.into(),
                message: format!("expected {len} F16 or BF16 values"),
            });
        }
        let mut raw = vec![0u8; len * 2];
        self.file.read_tensor_into(name, &mut raw)?;
        let values: Vec<f32> = raw
            .chunks_exact(2)
            .map(|b| match bf16 {
                true => half::bf16::from_le_bytes([b[0], b[1]]).to_f32(),
                false => half::f16::from_le_bytes([b[0], b[1]]).to_f32(),
            })
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::Weight {
                name: name.into(),
                message: "non-finite value".into(),
            });
        }
        Tensor::from_f32(self.device, [len], DType::F32, &values)
    }

    /// The hyper-connection mixer `prefix` (`blk.N.hc_attn`, `output_hc`).
    fn hc(&mut self, prefix: &str, c: &HybridConfig, inject: bool) -> Result<HcWeights> {
        let q = c.qwen4exp.as_ref().expect("qwen4exp geometry");
        let wide = q.hc_streams * c.hidden;
        // Qwen4 stores `down` and `inject` as one matrix: the down rows, then
        // the inject rows (llama.cpp's `hc_*_down_inject`).
        let fused = format!("{prefix}_down_inject.weight");
        if inject && self.file.tensors().contains_key(&fused) {
            let mut parts = self.split(&fused, &[q.hc_low_rank, q.hc_streams], wide)?;
            let inject = parts.pop().expect("two parts");
            return Ok(HcWeights {
                norm: self.vector(&format!("{prefix}_norm.weight"), wide)?,
                down: parts.pop().expect("two parts"),
                up: self.hc_matrix(&format!("{prefix}_up.weight"), wide, q.hc_low_rank)?,
                inject: Some(inject),
            });
        }
        Ok(HcWeights {
            norm: self.vector(&format!("{prefix}_norm.weight"), wide)?,
            down: self.hc_matrix(&format!("{prefix}_down.weight"), q.hc_low_rank, wide)?,
            up: self.hc_matrix(&format!("{prefix}_up.weight"), wide, q.hc_low_rank)?,
            inject: match inject {
                true => Some(self.matrix_or_bf16(
                    &format!("{prefix}_inject.weight"),
                    q.hc_streams,
                    wide,
                )?),
                false => None,
            },
        })
    }

    /// A hyper-connection projection: BF16 in the file, Q8_0 on the device
    /// unless `FERRUM_HC_BF16=1`. These are read twice per layer per token, and
    /// at BF16 they were the largest share of a decode step.
    fn hc_matrix(&mut self, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
        let info = self.file.tensor(name)?.clone();
        if !quantizes_hc(&info.name, info.type_id) {
            return self.matrix_or_bf16(name, rows, cols);
        }
        if info.dimensions != [cols, rows] || info.byte_len != rows * cols * 2 {
            return Err(Error::Weight {
                name: name.into(),
                message: format!("expected a BF16 [{rows}, {cols}] matrix"),
            });
        }
        let mut bytes = vec![0u8; info.byte_len];
        self.file.read_tensor_into(name, &mut bytes)?;
        Matrix::from_bf16(self.device, rows, cols, &bytes, Format::Q8_0)
    }

    fn ple(&mut self, n: &dyn Fn(&str) -> String, c: &HybridConfig) -> Result<PleWeights> {
        let q = c.qwen4exp.as_ref().expect("qwen4exp geometry");
        let wide = q.hc_streams * c.hidden;
        let rows = q.ple.heads() * q.ple.row_dim;
        Ok(PleWeights {
            key: self.matrix_or_bf16(&n("ple_key.weight"), wide, rows)?,
            value: self.matrix_or_bf16(&n("ple_value.weight"), c.hidden, rows)?,
            norm_key: self.vector(&n("ple_norm_key.weight"), wide)?,
            norm_query: self.vector(&n("ple_norm_query.weight"), wide)?,
            norm_conv: self.vector(&n("ple_norm_conv.weight"), wide)?,
            conv: self.f16_vector(&n("ple_conv1d.weight"), wide * q.ple.conv_kernel)?,
        })
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<Tensor> {
        let info = self.file.tensor(name)?.clone();
        if matches!(info.type_id, 1 | 30) {
            return self.f16_vector(name, len);
        }
        if info.type_id != 0 || info.dimensions.iter().product::<usize>() != len {
            return Err(Error::Weight {
                name: name.into(),
                message: format!("expected {len} F32 values"),
            });
        }
        let file = &mut *self.file;
        let tensor = Tensor::from_reader(self.device, [len], DType::F32, |dst| {
            file.read_tensor_into(name, dst)
        })?;
        if tensor.to_f32().iter().any(|v| !v.is_finite()) {
            return Err(Error::Weight {
                name: name.into(),
                message: "non-finite value".into(),
            });
        }
        Ok(tensor)
    }
}

/// Load `[experts][rows][cols]` (GGUF dims `[cols, rows, experts]`) in its
/// stored encoding, or Q3_K as Q6_K with `q3k_as_q6k`.
pub(crate) fn gguf_matrix(
    device: &MetalDevice,
    file: &mut GgufFile,
    name: &str,
    experts: usize,
    rows: usize,
    cols: usize,
    q3k_as_q6k: bool,
) -> Result<Matrix> {
    let info = file.tensor(name)?.clone();
    let expected: Vec<usize> = if experts == 1 {
        vec![cols, rows]
    } else {
        vec![cols, rows, experts]
    };
    if info.dimensions != expected {
        return Err(Error::Weight {
            name: name.into(),
            message: format!(
                "expected GGUF dims {expected:?}, found {:?}",
                info.dimensions
            ),
        });
    }
    let q3k = q3k_as_q6k && info.type_id == Q3K;
    let stored = if q3k { Q6K } else { info.type_id };
    let format = Format::from_type(stored).ok_or_else(|| Error::Weight {
        name: name.into(),
        message: format!("GGML type {} has no hybrid kernel", info.type_id),
    })?;
    let layout = block_layout(info.type_id)?;
    if !cols.is_multiple_of(layout.elements) || !cols.is_multiple_of(PROJECTION_K_STEP) {
        return Err(Error::Weight {
            name: name.into(),
            message: "row width is not a whole number of blocks".into(),
        });
    }
    let mut row_bytes = cols / layout.elements * layout.bytes;
    if row_bytes * rows * experts != info.byte_len {
        return Err(Error::Weight {
            name: name.into(),
            message: "byte length differs from geometry".into(),
        });
    }
    let storage = if q3k {
        let mut q3 = vec![0; info.byte_len];
        file.read_tensor_into(name, &mut q3)?;
        row_bytes = row_bytes / Q3K_BLOCK * Q6K_BLOCK;
        PackedStorage::from_reader(device, q3.len() / Q3K_BLOCK * Q6K_BLOCK, |dst| {
            q3k_to_q6k(&q3, dst);
            Ok(())
        })?
    } else {
        PackedStorage::from_reader(device, info.byte_len, |dst| {
            file.read_tensor_into(name, dst)
        })?
    };
    Ok(Matrix {
        rows: rows * experts,
        cols,
        experts,
        format,
        row_bytes,
        storage,
    })
}

/// Projection inputs are whole 64-value steps: the narrow TensorOps tiles
/// (`h_mms_*`) read K 64 at a time with no tail, and every other projection
/// kernel's step divides 64. Block formats add their own block width.
pub(crate) const PROJECTION_K_STEP: usize = 64;

pub const Q3K: u32 = 11;
const Q6K: u32 = 14;
const Q3K_BLOCK: usize = 110;
const Q6K_BLOCK: usize = 210;

/// Bytes a stored tensor of GGML type `type_id` and `byte_len` bytes takes
/// once loaded: Q3_K grows into Q6_K (`q3k_to_q6k`).
pub(crate) fn loaded_bytes(type_id: u32, byte_len: usize) -> usize {
    match type_id {
        Q3K => byte_len / Q3K_BLOCK * Q6K_BLOCK,
        _ => byte_len,
    }
}

/// Rewrite Q3_K blocks as Q6_K blocks holding the same values. Both formats
/// weigh 16 groups of 16 as `d × scale × q`; Q3_K's 6-bit scales (−32..31)
/// fit Q6_K's 8-bit ones and its 3-bit weights (−4..3) its 6-bit ones, and
/// `d` carries over, so every product is the one Q3_K describes.
pub(crate) fn q3k_to_q6k(src: &[u8], dst: &mut [u8]) {
    for (x, y) in src
        .chunks_exact(Q3K_BLOCK)
        .zip(dst.chunks_exact_mut(Q6K_BLOCK))
    {
        // Q3_K: hmask[32], qs[64], scales[12] (sixteen 6-bit values), d.
        let (hmask, qs, packed) = (&x[..32], &x[32..96], &x[96..108]);
        let mut scales = [0i8; 16];
        for (j, s) in scales.iter_mut().enumerate() {
            let low = match j {
                0..8 => packed[j] & 0xF,
                _ => packed[j - 8] >> 4,
            };
            let high = (packed[8 + j % 4] >> (2 * (j / 4))) & 3;
            *s = (low | high << 4) as i8 - 32;
        }
        // Weight i sits at bit pair `shift` of qs[32 * half + l] and high
        // bit `bit` of hmask[l] (set means no −4 offset).
        let mut q = [0u8; 256];
        for (i, q) in q.iter_mut().enumerate() {
            let (half, rest) = (i / 128, i % 128);
            let (shift, l) = (rest / 32, rest % 32);
            let low = (qs[32 * half + l] >> (2 * shift)) & 3;
            let high = (hmask[l] >> (4 * half + shift)) & 1;
            // Q6_K stores q + 32; Q3_K's value is low − 4 + 4 × high.
            *q = low + 4 * high + 28;
        }
        // Q6_K: ql[128], qh[64], scales[16], d.
        let (ql, rest) = y.split_at_mut(128);
        let (qh, rest) = rest.split_at_mut(64);
        for half in 0..2 {
            for l in 0..32 {
                let at = |k: usize| q[128 * half + l + 32 * k];
                ql[64 * half + l] = at(0) & 0xF | (at(2) & 0xF) << 4;
                ql[64 * half + l + 32] = at(1) & 0xF | (at(3) & 0xF) << 4;
                qh[32 * half + l] =
                    at(0) >> 4 | (at(1) >> 4) << 2 | (at(2) >> 4) << 4 | (at(3) >> 4) << 6;
            }
        }
        for (s, v) in rest[..16].iter_mut().zip(scales) {
            *s = v as u8;
        }
        rest[16..18].copy_from_slice(&x[108..110]);
    }
}

pub fn load(device: &MetalDevice, file: &mut GgufFile, c: &HybridConfig) -> Result<Weights> {
    load_weights(device, file, c, true, None)
}

/// `load` with the routed experts left in the file and read into `stream`'s
/// arena as they are routed.
pub fn load_streamed(
    device: &MetalDevice,
    file: &mut GgufFile,
    c: &HybridConfig,
    stream: StreamedExperts,
    ple_table: Option<PleTable>,
) -> Result<Weights> {
    let mut w = load_weights(device, file, c, true, Some(Rc::new(stream)))?;
    if c.qwen4exp
        .as_ref()
        .is_some_and(|q| !q.ple.layers.is_empty())
        && ple_table.is_none()
    {
        return Err(Error::Config("the n-gram embedding needs its table".into()));
    }
    w.ple_table = ple_table;
    Ok(w)
}

/// Like `load` for a model that is only run for its hidden states: the LM head
/// (often the largest tensor) is not read and `output` is a one-row stand-in.
pub(crate) fn load_without_head(
    device: &MetalDevice,
    file: &mut GgufFile,
    c: &HybridConfig,
) -> Result<Weights> {
    load_weights(device, file, c, false, None)
}

fn load_weights(
    device: &MetalDevice,
    file: &mut GgufFile,
    c: &HybridConfig,
    head: bool,
    stream: Option<Rc<StreamedExperts>>,
) -> Result<Weights> {
    if c.variant == Variant::Inkling {
        if stream.is_some() || !head {
            return Err(Error::Config(
                "inkling2 loads only whole, with its experts resident".into(),
            ));
        }
        return load_inkling(device, file, c);
    }
    let qwen4exp = c.variant == Variant::Qwen4Exp;
    if qwen4exp && !head {
        return Err(Error::Config("qwen4exp loads only with its head".into()));
    }
    let mut l = Loader {
        device,
        file,
        q3k_as_q6k: false,
    };
    let embedding = l.matrix_or_bf16("token_embd.weight", c.vocab, c.hidden)?;
    // qwen4exp has no output norm: the head's hyper-connection mixer is one.
    let hc_head = match qwen4exp {
        true => Some(l.hc("output_hc", c, false)?),
        false => None,
    };
    let output_norm = match &hc_head {
        Some(h) => h.norm.clone(),
        None => l.vector("output_norm.weight", c.hidden)?,
    };
    let output = if !head {
        Matrix::bf16_with(device, 1, c.hidden, |_| Ok(()))?
    } else if l.file.tensors().contains_key("output.weight") {
        l.matrix_or_bf16("output.weight", c.vocab, c.hidden)?
    } else {
        l.matrix_or_bf16("token_embd.weight", c.vocab, c.hidden)?
    };
    let mut layers = Vec::with_capacity(c.layers);
    for i in 0..c.layers {
        let n = |s: &str| format!("blk.{i}.{s}");
        let hc = match qwen4exp {
            true => Some(Box::new([
                l.hc(&n("hc_attn"), c, true)?,
                l.hc(&n("hc_ffn"), c, true)?,
            ])),
            false => None,
        };
        let ple = match &c.qwen4exp {
            Some(q) if q.ple.layers.contains(&i) => Some(l.ple(&n, c)?),
            _ => None,
        };
        // Flint, Spark and LFM3 fuse `ffn_norm` with the residual add. Qwen
        // stores its post-attention norm there instead.
        let (attn_norm, post_norm) = match (c.variant, &hc) {
            (Variant::Qwen4Exp, Some(hc)) => (hc[0].norm.clone(), hc[1].norm.clone()),
            (Variant::Flint | Variant::Spark | Variant::Lfm3, _) => (
                l.vector(&n("attn_norm.weight"), c.hidden)?,
                l.vector(&n("ffn_norm.weight"), c.hidden)?,
            ),
            _ => (
                l.vector(&n("attn_norm.weight"), c.hidden)?,
                l.vector(&n("post_attention_norm.weight"), c.hidden)?,
            ),
        };
        // LFM3 sandwich norms sit on the branch, after the operator and
        // before the residual add. Both or neither.
        let (post_attn, post_ffw) = if c.variant == Variant::Lfm3 {
            let attn_name = n("post_attention_norm.weight");
            let ffw_name = n("post_ffw_norm.weight");
            let has_attn = l.file.tensors().contains_key(&attn_name);
            let has_ffw = l.file.tensors().contains_key(&ffw_name);
            if has_attn != has_ffw {
                return Err(Error::Weight {
                    name: format!("blk.{i}"),
                    message: "post_attention_norm and post_ffw_norm must both be present".into(),
                });
            }
            if has_attn {
                (
                    Some(l.vector(&attn_name, c.hidden)?),
                    Some(l.vector(&ffw_name, c.hidden)?),
                )
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        let has_shortconv = l
            .file
            .tensors()
            .contains_key(&n("shortconv.in_proj.weight"));
        let mixer = if c.is_attention(i) {
            if c.variant == Variant::Lfm3 && has_shortconv {
                return Err(Error::Weight {
                    name: n("shortconv.in_proj.weight"),
                    message: "attention layer also has a short convolution".into(),
                });
            }
            let q = c.heads * c.head_dim;
            let kv = c.kv_heads * c.head_dim;
            let spec = c.attn[i];
            let spark = c.variant == Variant::Spark;
            let head_gate = matches!(c.variant, Variant::Spark | Variant::Lfm3);
            let (wq, wk, wv) = if spark {
                let mut qkv = l.split(&n("attn_qkv.weight"), &[q, kv, kv], c.hidden)?;
                let wv = qkv.pop().expect("three parts");
                let wk = qkv.pop().expect("three parts");
                (qkv.pop().expect("three parts"), wk, wv)
            } else {
                (
                    l.matrix(
                        &n("attn_q.weight"),
                        if spec.gated { 2 * q } else { q },
                        c.hidden,
                    )?,
                    l.matrix(&n("attn_k.weight"), kv, c.hidden)?,
                    l.matrix(&n("attn_v.weight"), kv, c.hidden)?,
                )
            };
            Mixer::Attention(AttentionWeights {
                q: wq,
                k: wk,
                v: wv,
                o: l.matrix(&n("attn_output.weight"), c.hidden, q)?,
                q_norm: match spark {
                    true => None,
                    false => Some(l.vector(&n("attn_q_norm.weight"), c.head_dim)?),
                },
                k_norm: match spark {
                    true => None,
                    false => Some(l.vector(&n("attn_k_norm.weight"), c.head_dim)?),
                },
                sinks: match spec.sinks {
                    true => Some(l.vector(&n("attn_sinks.weight"), c.heads)?),
                    false => None,
                },
                head_gate: match head_gate {
                    true => Some(l.matrix_or_bf16(&n("attn_gate.weight"), c.heads, c.hidden)?),
                    false => None,
                },
                indexer: match &c.qwen4exp {
                    Some(q) => Some(l.indexer(&n, &q.indexer, c.hidden)?),
                    None => None,
                },
            })
        } else if c.variant == Variant::Lfm3 {
            if l.file.tensors().contains_key(&n("attn_q.weight")) {
                return Err(Error::Weight {
                    name: n("attn_q.weight"),
                    message: "short-conv layer also has attention".into(),
                });
            }
            Mixer::ShortConv(ShortConvWeights {
                in_proj: l.matrix(&n("shortconv.in_proj.weight"), 3 * c.hidden, c.hidden)?,
                conv: l.vector(&n("shortconv.conv.weight"), c.hidden * c.conv_kernel)?,
                out_proj: l.matrix(&n("shortconv.out_proj.weight"), c.hidden, c.hidden)?,
            })
        } else {
            let v_heads = c.ssm_v_heads;
            // Qwen4 fuses qkv with the output gate z, and beta with alpha:
            // one matrix each, rows in that order.
            let (qkv, z) = match l.file.tensors().contains_key(&n("attn_qkv_gate.weight")) {
                true => {
                    let mut p = l.split(
                        &n("attn_qkv_gate.weight"),
                        &[c.conv_channels(), c.ssm_value_dim()],
                        c.hidden,
                    )?;
                    let z = p.pop().expect("two parts");
                    (p.pop().expect("two parts"), z)
                }
                false => (
                    l.matrix(&n("attn_qkv.weight"), c.conv_channels(), c.hidden)?,
                    l.matrix(&n("attn_gate.weight"), c.ssm_value_dim(), c.hidden)?,
                ),
            };
            let (beta, alpha) = match l.file.tensors().contains_key(&n("ssm_beta_alpha.weight")) {
                true => {
                    let mut p =
                        l.split(&n("ssm_beta_alpha.weight"), &[v_heads, v_heads], c.hidden)?;
                    let alpha = p.pop().expect("two parts");
                    (p.pop().expect("two parts"), alpha)
                }
                false => (
                    l.matrix(&n("ssm_beta.weight"), v_heads, c.hidden)?,
                    l.matrix(&n("ssm_alpha.weight"), v_heads, c.hidden)?,
                ),
            };
            Mixer::Delta(DeltaWeights {
                qkv,
                z,
                alpha,
                beta,
                out: l.matrix(&n("ssm_out.weight"), c.hidden, c.ssm_value_dim())?,
                conv: l.vector(&n("ssm_conv1d.weight"), c.conv_channels() * c.conv_kernel)?,
                a: l.vector(&n("ssm_a"), v_heads)?,
                dt_bias: l.vector(&n("ssm_dt.bias"), v_heads)?,
                norm: l.vector(&n("ssm_norm.weight"), c.ssm_head_dim)?,
            })
        };
        let ffn = if c.dense_ffn(i) {
            Ffn::Dense(DenseFfn {
                gate: l.matrix(&n("ffn_gate.weight"), c.ffn, c.hidden)?,
                up: l.matrix(&n("ffn_up.weight"), c.ffn, c.hidden)?,
                down: l.matrix(&n("ffn_down.weight"), c.hidden, c.ffn)?,
            })
        } else {
            Ffn::Moe(l.moe(&n, c, stream.as_deref())?)
        };
        layers.push(Layer {
            attn_norm,
            post_norm,
            post_attn,
            post_ffw,
            mixer,
            ffn,
            hc,
            ple,
        });
    }
    let rope_freqs = if c.variant == Variant::Lfm3 {
        Some(l.vector("rope_freqs.weight", c.head_dim / 2)?)
    } else {
        None
    };
    Ok(Weights {
        embedding,
        output_norm,
        output,
        rope_freqs,
        layers,
        hc_head,
        stream,
        ple_table: None,
        inkling: None,
    })
}

impl Loader<'_> {
    /// Two `[heads * head_dim, cols]` matrices of one encoding interleaved per
    /// head: head h's rows of `a`, then its rows of `b`.
    fn interleave_heads(
        &mut self,
        a: &str,
        b: &str,
        heads: usize,
        head_dim: usize,
        cols: usize,
    ) -> Result<Matrix> {
        let rows = heads * head_dim;
        let ia = self.file.tensor(a)?.clone();
        let ib = self.file.tensor(b)?.clone();
        let bad = |name: &str, message: &str| Error::Weight {
            name: name.into(),
            message: message.into(),
        };
        if ia.dimensions != [cols, rows] || ib.dimensions != [cols, rows] {
            return Err(bad(b, "expected two [heads * head_dim, hidden] matrices"));
        }
        if ia.type_id != ib.type_id {
            return Err(bad(b, "encoding differs from the query's"));
        }
        let format = Format::from_type(ia.type_id)
            .ok_or_else(|| bad(a, "GGML type has no hybrid kernel"))?;
        let row_bytes = ia.byte_len / rows;
        if row_bytes * rows != ia.byte_len || !cols.is_multiple_of(PROJECTION_K_STEP) {
            return Err(bad(a, "byte length differs from geometry"));
        }
        let mut qa = vec![0; ia.byte_len];
        let mut qb = vec![0; ib.byte_len];
        self.file.read_tensor_into(a, &mut qa)?;
        self.file.read_tensor_into(b, &mut qb)?;
        let block = head_dim * row_bytes;
        let storage = PackedStorage::from_reader(self.device, 2 * ia.byte_len, |dst| {
            for (h, out) in dst.chunks_exact_mut(2 * block).enumerate() {
                out[..block].copy_from_slice(&qa[h * block..(h + 1) * block]);
                out[block..].copy_from_slice(&qb[h * block..(h + 1) * block]);
            }
            Ok(())
        })?;
        Ok(Matrix {
            rows: 2 * rows,
            cols,
            experts: 1,
            format,
            row_bytes,
            storage,
        })
    }

    /// An optional F32 vector.
    fn vector_if(&mut self, name: &str, len: usize) -> Result<Option<Tensor>> {
        match self.file.tensors().contains_key(name) {
            true => self.vector(name, len).map(Some),
            false => Ok(None),
        }
    }

    fn inkling_layer(&mut self, c: &HybridConfig, i: usize) -> Result<InklingLayer> {
        let ink = c.inkling.as_ref().expect("inkling geometry");
        let moe = c.moe.expect("inkling experts");
        let n = |s: &str| format!("blk.{i}.{s}");
        let (h, q, kv, r) = (
            c.hidden,
            c.heads * c.head_dim,
            c.kv_heads * c.head_dim,
            c.heads * ink.rel_len,
        );
        // Every visit of a layer has its first visit's window.
        let window = c.attn[ink.visit_of(i)].window;
        let sliding = window.is_some();
        // Sliding layers bias distances inside their window only.
        let extent = window.unwrap_or(ink.rel_extent);
        let norms = match sliding {
            true => InklingNorms::Sliding(self.vector(&n("attn_norm.weight"), h)?),
            false => InklingNorms::Global {
                q: self.vector(&n("attn_q_inp_norm.weight"), h)?,
                k: self.vector(&n("attn_k_inp_norm.weight"), h)?,
                v: self.vector(&n("attn_v_inp_norm.weight"), h)?,
                k_taps: self.matrix_or_bf16(&n("attn_k_conv_proj.weight"), c.kv_heads * 4, h)?,
                v_taps: self.matrix_or_bf16(&n("attn_v_conv_proj.weight"), c.kv_heads * 4, h)?,
            },
        };
        let queries = if sliding { 1 } else { 3 };
        let attn_query = match i {
            0 => None,
            _ => Some(self.vector(&n("attn_res_query.weight"), queries * h)?),
        };
        let core = (ink.core_start..ink.core_end).contains(&i);
        let loop_ctrl = match core {
            false => None,
            true => {
                let mut ctrl = |part: &str| -> Result<InklingController> {
                    Ok(InklingController {
                        down: self.matrix_or_bf16(
                            &n(&format!("loop_{part}_down.weight")),
                            ink.gate_rank,
                            2 * h,
                        )?,
                        gain: self
                            .vector(&n(&format!("loop_{part}_gain.weight")), h * ink.gate_rank)?,
                        forget: self
                            .vector(&n(&format!("loop_{part}_forget.weight")), h * ink.gate_rank)?,
                    })
                };
                let ctrl = Box::new([ctrl("attn")?, ctrl("k")?, ctrl("v")?, ctrl("mlp")?]);
                Some((
                    ctrl,
                    Tensor::zeros_resident(self.device, [4 * h], DType::F32)?,
                ))
            }
        };
        Ok(InklingLayer {
            qg: self.interleave_heads(
                &n("attn_q.weight"),
                &n("attn_gate.weight"),
                c.heads,
                c.head_dim,
                h,
            )?,
            k: self.matrix(&n("attn_k.weight"), kv, h)?,
            v: self.matrix(&n("attn_v.weight"), kv, h)?,
            o: self.matrix(&n("attn_output.weight"), h, q)?,
            rel: self.matrix(&n("attn_rel.weight"), r, h)?,
            sink: self.matrix_or_bf16(&n("attn_sink_proj.weight"), c.heads, h)?,
            q_clip: self.vector(&n("attn_q_clip.weight"), q)?,
            rel_clip: self.vector(&n("attn_rel_clip.weight"), r)?,
            rel_bias: self.vector(&n("attn_rel_bias.weight"), extent * ink.rel_len)?,
            k_conv: self.vector(&n("attn_k_conv.weight"), kv * 4)?,
            v_conv: self.vector(&n("attn_v_conv.weight"), kv * 4)?,
            attn_conv: self.vector(&n("attn_post_conv.weight"), h * 4)?,
            ffn_conv: self.vector(&n("ffn_post_conv.weight"), h * 4)?,
            norms,
            attn_query,
            ffn_query: self.vector(&n("ffn_res_query.weight"), h)?,
            ffn_norm: self.vector(&n("ffn_norm.weight"), h)?,
            router: self.matrix_or_bf16(&n("ffn_gate_inp.weight"), moe.experts, h)?,
            router_bias: self.vector(&n("exp_probs_b.bias"), moe.experts)?,
            gate_up: self.stacked(
                &n("ffn_gate_up_exps.weight"),
                moe.experts,
                2 * moe.expert_ffn,
                h,
            )?,
            down: self.stacked(&n("ffn_down_exps.weight"), moe.experts, h, moe.expert_ffn)?,
            gate_up_scale: self.vector_if(&n("ffn_gate_up_exps.scale"), moe.experts)?,
            down_scale: self.vector_if(&n("ffn_down_exps.scale"), moe.experts)?,
            loop_ctrl,
        })
    }
}

/// Inkling 2's weights: the stored layers, the padded embedding and LM head
/// (the head keeps only the `vocab` real rows), and the loop message queries
/// regrouped per core layer: layer `core_start + i` mixes its Q, K, V and
/// expert messages with rows 2i and 2i + 1 of `loop_res_query` and of
/// `loop_kv_res_query`, ordered `q[2i]`, `kv[2i]`, `kv[2i + 1]`, `q[2i + 1]`.
pub fn load_inkling(
    device: &MetalDevice,
    file: &mut GgufFile,
    c: &HybridConfig,
) -> Result<Weights> {
    let ink = c.inkling.as_ref().expect("inkling geometry");
    let h = c.hidden;
    let mut l = Loader {
        device,
        file,
        q3k_as_q6k: false,
    };
    let embedding = l.matrix_or_bf16("token_embd.weight", ink.vocab_padded, h)?;
    let output = l
        .matrix_or_bf16("output.weight", ink.vocab_padded, h)?
        .prefix_rows(c.vocab);
    let mut layers = Vec::with_capacity(ink.stored_layers);
    for i in 0..ink.stored_layers {
        layers.push(l.inkling_layer(c, i)?);
    }
    let core = ink.core_end - ink.core_start;
    let q = l.vector("loop_res_query.weight", 2 * core * h)?.to_f32();
    let kv = l.vector("loop_kv_res_query.weight", 2 * core * h)?.to_f32();
    for (i, layer) in layers[ink.core_start..ink.core_end].iter_mut().enumerate() {
        let row = |t: &[f32], r: usize| t[r * h..(r + 1) * h].to_vec();
        let values = [
            row(&q, 2 * i),
            row(&kv, 2 * i),
            row(&kv, 2 * i + 1),
            row(&q, 2 * i + 1),
        ]
        .concat();
        let (_, queries) = layer
            .loop_ctrl
            .as_mut()
            .expect("core layers have controllers");
        *queries = Tensor::from_f32(device, [4 * h], DType::F32, &values)?;
    }
    Ok(Weights {
        embedding,
        output_norm: l.vector("output_norm.weight", h)?,
        output,
        rope_freqs: None,
        layers: Vec::new(),
        hc_head: None,
        stream: None,
        ple_table: None,
        inkling: Some(InklingWeights {
            layers,
            embedding_norm: l.vector("token_embd_norm.weight", h)?,
            output_query: l.vector("output_res_query.weight", h)?,
        }),
    })
}

/// The NextN/MTP block after the trunk (`blk.{layers}`): the token embedding
/// and the previous hidden state are normalized, concatenated and projected,
/// then pass one gated-attention layer with the FFN of the trunk's kind
/// (dense, or routed experts on MoE targets); `head_norm` feeds the shared
/// LM head.
pub struct MtpWeights {
    pub eh_proj: Matrix,
    pub enorm: Tensor,
    /// Over the hidden state (with hyper-connections, per stream).
    pub hnorm: Tensor,
    /// The Qwen3.5 block's norms; a hyper-connection block has `hc` instead.
    pub head_norm: Option<Tensor>,
    pub attn_norm: Option<Tensor>,
    pub post_norm: Option<Tensor>,
    pub hc: Option<MtpHc>,
    pub attention: AttentionWeights,
    pub ffn: Ffn,
}

/// The mixes of a qwen4exp MTP block: before attention, before the FFN,
/// and before the LM head.
pub struct MtpHc {
    pub attn: HcWeights,
    pub ffn: HcWeights,
    pub head: HcWeights,
}

impl MtpWeights {
    pub fn byte_size(&self) -> usize {
        let a = &self.attention;
        self.ffn.byte_size()
            + [&self.eh_proj, &a.q, &a.k, &a.v, &a.o]
                .iter()
                .map(|m| m.byte_size())
                .sum::<usize>()
            + [&self.enorm, &self.hnorm]
                .into_iter()
                .chain(&self.head_norm)
                .chain(&self.attn_norm)
                .chain(&self.post_norm)
                .chain(&a.q_norm)
                .chain(&a.k_norm)
                .map(|t| t.byte_size())
                .sum::<usize>()
            + self.hc.as_ref().map_or(0, |h| {
                h.attn.byte_size() + h.ffn.byte_size() + h.head.byte_size()
            })
    }
}

/// Load the first MTP block, if the GGUF has one.
pub fn load_mtp(device: &MetalDevice, file: &mut GgufFile, c: &HybridConfig) -> Result<MtpWeights> {
    let i = c.layers;
    let n = |s: &str| format!("blk.{i}.{s}");
    if !file.tensors().contains_key(&n("nextn.eh_proj.weight")) {
        return Err(Error::Gguf("the GGUF has no NextN/MTP block".into()));
    }
    let routed = file.tensors().contains_key(&n("ffn_gate_exps.weight"));
    if routed && c.moe.is_none() {
        return Err(Error::Gguf(
            "the MTP block has routed experts but the trunk has none".into(),
        ));
    }
    let ffn_width = match routed {
        true => 0,
        false => file.tensor(&n("ffn_gate.weight"))?.dimensions[1],
    };
    let mut l = Loader {
        device,
        file,
        q3k_as_q6k: true,
    };
    let q = c.heads * c.head_dim;
    let kv = c.kv_heads * c.head_dim;
    // qwen4exp: the block runs on the residual streams (`MtpHc`).
    let hc = match &c.qwen4exp {
        Some(_) => Some(MtpHc {
            attn: l.hc(&n("hc_attn"), c, true)?,
            ffn: l.hc(&n("hc_ffn"), c, true)?,
            head: l.hc(&n("nextn.hc_head"), c, false)?,
        }),
        None => None,
    };
    let plain = hc.is_none();
    let norm = |l: &mut Loader, name: &str| -> Result<Option<Tensor>> {
        plain.then(|| l.vector(&n(name), c.hidden)).transpose()
    };
    Ok(MtpWeights {
        eh_proj: l.matrix(&n("nextn.eh_proj.weight"), c.hidden, 2 * c.hidden)?,
        enorm: l.vector(&n("nextn.enorm.weight"), c.hidden)?,
        hnorm: l.vector(&n("nextn.hnorm.weight"), super::engine::mtp_width(c))?,
        head_norm: norm(&mut l, "nextn.shared_head_norm.weight")?,
        attn_norm: norm(&mut l, "attn_norm.weight")?,
        post_norm: norm(&mut l, "post_attention_norm.weight")?,
        hc,
        attention: AttentionWeights {
            q: l.matrix(&n("attn_q.weight"), 2 * q, c.hidden)?,
            k: l.matrix(&n("attn_k.weight"), kv, c.hidden)?,
            v: l.matrix(&n("attn_v.weight"), kv, c.hidden)?,
            o: l.matrix(&n("attn_output.weight"), c.hidden, q)?,
            q_norm: Some(l.vector(&n("attn_q_norm.weight"), c.head_dim)?),
            k_norm: Some(l.vector(&n("attn_k_norm.weight"), c.head_dim)?),
            sinks: None,
            head_gate: None,
            indexer: None,
        },
        ffn: match routed {
            true => Ffn::Moe(l.moe(&n, c, None)?),
            false => Ffn::Dense(DenseFfn {
                gate: l.matrix(&n("ffn_gate.weight"), ffn_width, c.hidden)?,
                up: l.matrix(&n("ffn_up.weight"), ffn_width, c.hidden)?,
                down: l.matrix(&n("ffn_down.weight"), c.hidden, ffn_width)?,
            }),
        },
    })
}

impl Matrix {
    /// A BF16 `[rows, cols]` matrix kept in its stored encoding, filled by
    /// `fill` straight into device memory (`Format::Bf16`).
    pub(crate) fn bf16_with(
        device: &MetalDevice,
        rows: usize,
        cols: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<Self> {
        if !cols.is_multiple_of(16) {
            return Err(Error::Shape(format!(
                "BF16 matrix [{rows}, {cols}]: width is not a multiple of 16"
            )));
        }
        let row_bytes = cols * 2;
        let storage = PackedStorage::from_reader(device, rows * row_bytes, fill)?;
        Ok(Matrix {
            rows,
            cols,
            experts: 1,
            format: Format::Bf16,
            row_bytes,
            storage,
        })
    }

    /// Device bytes of a `[rows, cols]` matrix loaded from BF16 as `format`
    /// (as stored, or quantized), page-rounded like its allocation.
    pub(crate) fn bf16_stored_bytes(rows: usize, cols: usize, format: Option<Format>) -> usize {
        let row = match format {
            None | Some(Format::Bf16) => cols * 2,
            Some(Format::Q8_0) => cols / 32 * 34,
            Some(Format::Q4_0) => cols / 32 * 18,
            Some(_) => cols * 4,
        };
        super::engine::page(rows * row)
    }

    /// Quantize a row-major BF16 `[rows, cols]` matrix (little-endian bytes)
    /// into `format` (Q8_0, Q4_0 or F32), rows in parallel.
    pub(crate) fn from_bf16(
        device: &MetalDevice,
        rows: usize,
        cols: usize,
        bf16: &[u8],
        format: Format,
    ) -> Result<Self> {
        if bf16.len() != rows * cols * 2 {
            return Err(Error::Shape(format!(
                "BF16 matrix [{rows}, {cols}] from {} bytes",
                bf16.len()
            )));
        }
        Self::from_rows(device, rows, cols, format, |r, row| {
            let src = &bf16[r * cols * 2..(r + 1) * cols * 2];
            for (v, b) in row.iter_mut().zip(src.chunks_exact(2)) {
                *v = f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
            }
        })
    }

    /// Quantize `rows` rows of `cols` values into `format` (Q8_0, Q4_0 or
    /// F32), in parallel; `fill(r, row)` writes row `r` as F32.
    pub(crate) fn from_rows(
        device: &MetalDevice,
        rows: usize,
        cols: usize,
        format: Format,
        fill: impl Fn(usize, &mut [f32]) + Sync,
    ) -> Result<Self> {
        if !cols.is_multiple_of(32) {
            return Err(Error::Shape(format!(
                "matrix [{rows}, {cols}]: width is not a multiple of 32"
            )));
        }
        let row_bytes = match format {
            Format::Q8_0 => cols / 32 * 34,
            Format::Q4_0 => cols / 32 * 18,
            Format::F32 => cols * 4,
            f => {
                return Err(Error::Parameter(format!("cannot quantize to {}", f.name())));
            }
        };
        let fill = &fill;
        let storage = PackedStorage::from_reader(device, rows * row_bytes, |dst| {
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
            let per = rows.div_ceil(threads).max(1);
            std::thread::scope(|scope| {
                for (index, out) in dst.chunks_mut(per * row_bytes).enumerate() {
                    let first = index * per;
                    scope.spawn(move || {
                        let mut row = vec![0f32; cols];
                        for (r, out_row) in out.chunks_mut(row_bytes).enumerate() {
                            fill(first + r, &mut row);
                            quantize_row(&row, out_row, format);
                        }
                    });
                }
            });
            Ok(())
        })?;
        Ok(Matrix {
            rows,
            cols,
            experts: 1,
            format,
            row_bytes,
            storage,
        })
    }

    /// A `[rows, cols]` matrix from the raw payload of a GGML tensor of
    /// `type_id`, in its stored encoding. `name` is for error messages.
    pub(crate) fn from_ggml(
        device: &MetalDevice,
        name: &str,
        rows: usize,
        cols: usize,
        type_id: u32,
        bytes: &[u8],
    ) -> Result<Self> {
        let fail = |message: String| Error::Weight {
            name: name.into(),
            message,
        };
        let format = match type_id {
            30 => Format::Bf16,
            t => Format::from_type(t)
                .ok_or_else(|| fail(format!("GGML type {t} has no matrix kernel")))?,
        };
        let layout = block_layout(type_id)?;
        let unit = if matches!(format, Format::F32 | Format::Bf16) {
            layout.elements.max(16)
        } else {
            256
        };
        if !cols.is_multiple_of(unit) {
            return Err(fail(format!(
                "row width {cols} is not a whole number of blocks"
            )));
        }
        let row_bytes = cols / layout.elements * layout.bytes;
        if row_bytes * rows != bytes.len() {
            return Err(fail(format!(
                "{} bytes for {rows} rows of {row_bytes}",
                bytes.len()
            )));
        }
        let storage = PackedStorage::from_reader(device, bytes.len(), |dst| {
            dst.copy_from_slice(bytes);
            Ok(())
        })?;
        Ok(Matrix {
            rows,
            cols,
            experts: 1,
            format,
            row_bytes,
            storage,
        })
    }

    /// `experts` stacked slices of `rows` rows each, from raw packed bytes in
    /// `format`, for kernel tests.
    #[cfg(test)]
    pub(crate) fn from_packed(
        device: &MetalDevice,
        rows: usize,
        cols: usize,
        experts: usize,
        format: Format,
        bytes: &[u8],
    ) -> Result<Self> {
        let type_id = format
            .type_id()
            .ok_or_else(|| Error::Parameter(format!("no raw test path for {}", format.name())))?;
        let layout = block_layout(type_id)?;
        let row_bytes = cols / layout.elements * layout.bytes;
        if row_bytes * rows * experts != bytes.len() {
            return Err(Error::Shape(format!(
                "{rows} x {experts} rows of {row_bytes} bytes against {} bytes",
                bytes.len()
            )));
        }
        let storage = PackedStorage::from_reader(device, bytes.len(), |dst| {
            dst.copy_from_slice(bytes);
            Ok(())
        })?;
        Ok(Matrix {
            rows: rows * experts,
            cols,
            experts,
            format,
            row_bytes,
            storage,
        })
    }

    /// An MLX affine 4-bit, group-64 matrix from its three arrays (`codes`
    /// `[rows, cols / 8]` little-endian u32 words, `scales` and `biases`
    /// `[rows, cols / 64]` bf16), repacked so each row holds its codes, then
    /// its scales, then its biases (`Format::Mlx4`).
    pub(crate) fn from_mlx(
        device: &MetalDevice,
        rows: usize,
        cols: usize,
        codes: &[u8],
        scales: &[u8],
        biases: &[u8],
    ) -> Result<Self> {
        if !cols.is_multiple_of(64)
            || codes.len() != rows * cols / 2
            || scales.len() != rows * cols / 32
            || biases.len() != rows * cols / 32
        {
            return Err(Error::Shape(format!(
                "MLX 4-bit [{rows}, {cols}]: {} code, {} scale and {} bias bytes",
                codes.len(),
                scales.len(),
                biases.len()
            )));
        }
        let (code_bytes, group_bytes) = (cols / 2, cols / 32);
        let row_bytes = code_bytes + 2 * group_bytes;
        let storage = PackedStorage::from_reader(device, rows * row_bytes, |dst| {
            for (r, out) in dst.chunks_exact_mut(row_bytes).enumerate() {
                out[..code_bytes].copy_from_slice(&codes[r * code_bytes..][..code_bytes]);
                out[code_bytes..][..group_bytes]
                    .copy_from_slice(&scales[r * group_bytes..][..group_bytes]);
                out[code_bytes + group_bytes..]
                    .copy_from_slice(&biases[r * group_bytes..][..group_bytes]);
            }
            Ok(())
        })?;
        Ok(Matrix {
            rows,
            cols,
            experts: 1,
            format: Format::Mlx4,
            row_bytes,
            storage,
        })
    }

    /// The packed bytes, for tests that compare two loads.
    #[cfg(test)]
    pub(crate) fn packed_bytes(&self) -> Vec<u8> {
        self.storage.with_bytes(<[u8]>::to_vec)
    }
}

/// Whether the tensor `name` of type `type_id` is a BF16 hyper-connection
/// down or up projection that loads as Q8_0 (`Loader::hc_matrix`).
pub(crate) fn quantizes_hc(name: &str, type_id: u32) -> bool {
    type_id == 30
        && (name.contains("hc_attn_") || name.contains("hc_ffn_") || name.starts_with("output_hc_"))
        && (name.ends_with("_down.weight") || name.ends_with("_up.weight"))
        && !std::env::var("FERRUM_HC_BF16").is_ok_and(|v| v == "1")
}

/// ggml's reference Q8_0 / Q4_0 row quantization.
fn quantize_row(x: &[f32], out: &mut [u8], format: Format) {
    match format {
        Format::F32 => {
            for (o, v) in out.chunks_exact_mut(4).zip(x) {
                o.copy_from_slice(&v.to_le_bytes());
            }
        }
        Format::Q8_0 => {
            for (block, o) in x.chunks_exact(32).zip(out.chunks_exact_mut(34)) {
                let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.;
                let id = if d != 0. { 1. / d } else { 0. };
                o[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                for (q, v) in o[2..].iter_mut().zip(block) {
                    *q = ((v * id).round() as i8) as u8;
                }
            }
        }
        Format::Q4_0 => {
            for (block, o) in x.chunks_exact(32).zip(out.chunks_exact_mut(18)) {
                let max = block
                    .iter()
                    .fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
                let d = max / -8.;
                let id = if d != 0. { 1. / d } else { 0. };
                o[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                for j in 0..16 {
                    let lo = ((block[j] * id + 8.5) as i32).clamp(0, 15) as u8;
                    let hi = ((block[j + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
                    o[2 + j] = lo | (hi << 4);
                }
            }
        }
        _ => unreachable!("checked by the caller"),
    }
}
