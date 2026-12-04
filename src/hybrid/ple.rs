//! qwen4exp's n-gram hash embedding ("PLE"): every token gathers one row per
//! head of a table of 160M-320M rows that no Mac holds in memory, so the rows
//! are read from the file on the host as each token arrives. The table is
//! IQ4_NL, Q4_1, Q5_1, Q8_0 or BF16, and `FERRUM_PLE_TABLE=PATH` reads it from
//! another GGUF than the model's own second shard (Unsloth's `engram/`
//! files, llama.cpp's `--ple`).
//!
//! Head `h` of the n-gram of length `n` (2..=ngram) hashes the token and its
//! `n - 1` predecessors: `mixed = (t₀·m₀) ^ (t₁·m₁) ^ ...` in wrapping u64,
//! row `mixed % vocab[h] + offset[h]`. An EOS among the predecessors, or a
//! position before the start, cuts the context there: it and everything
//! before it read as EOS. The rows of a token's heads, side by side, are its
//! `heads × row_dim` embedding.
#![forbid(unsafe_code)]
use super::config::{HybridConfig, PleConfig};
use crate::{Error, Result, loader::gguf::GgufFile};
use std::{
    fs::File,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

pub(crate) const TABLE: &str = "per_layer_token_embd.weight";
/// An optional F32 scalar every row is multiplied by (llama.cpp reads it from
/// any split).
const TABLE_SCALE: &str = "per_layer_token_embd.scale";
/// Threads that read a prompt's n-gram rows (SSDs want many reads in flight).
const GATHER_THREADS: usize = 16;
const KVALUES: [f32; 16] = [
    -127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.,
];

/// The table's rows for `tokens`, which follow `before` (oldest first; at
/// most `ngram - 1` are read): `heads` row ids per token, head-major.
pub fn rows(p: &PleConfig, before: &[u32], tokens: &[u32]) -> Vec<u64> {
    let context = p.ngram - 1;
    let mut seq: Vec<u32> = before[before.len().saturating_sub(context)..].to_vec();
    let lead = seq.len();
    seq.extend_from_slice(tokens);
    let eos = p.eos as u64;
    let mut out = Vec::with_capacity(tokens.len() * p.heads());
    for i in 0..tokens.len() {
        let at = lead + i;
        let mut ctx = vec![seq[at] as u64];
        let mut cut = false;
        for s in 1..p.ngram {
            let t = if cut || at < s {
                None
            } else {
                Some(seq[at - s])
            };
            cut = cut || t.is_none_or(|t| t == p.eos);
            ctx.push(if cut { eos } else { t.unwrap() as u64 });
        }
        for n in 2..=p.ngram {
            let mixed = ctx[..n]
                .iter()
                .zip(&p.multipliers)
                .fold(0u64, |acc, (&t, &m)| acc ^ t.wrapping_mul(m));
            for g in 0..p.heads_per_ngram {
                let h = (n - 2) * p.heads_per_ngram + g;
                out.push(mixed % p.vocab_sizes[h] + p.offsets[h]);
            }
        }
    }
    out
}

/// Encodings of the table, with ggml's block layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TableFormat {
    /// 32 values: f16 scale, 16 bytes of codes into `KVALUES`; byte `j`
    /// holds values `j` (low nibble) and `j + 16` (high).
    Iq4Nl,
    /// 32 values: f16 scale, f16 minimum, 16 bytes of nibbles in IQ4_NL's
    /// order (AtomicChat's single-file Qwen4 GGUFs).
    Q4_1,
    /// 32 values: f16 scale, f16 minimum, 32 high bits, 16 bytes of low
    /// nibbles in IQ4_NL's order.
    Q5_1,
    /// 32 values: f16 scale, 32 signed bytes.
    Q8_0,
    Bf16,
}

impl TableFormat {
    fn from_type(t: u32) -> Option<Self> {
        match t {
            20 => Some(Self::Iq4Nl),
            3 => Some(Self::Q4_1),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            30 => Some(Self::Bf16),
            _ => None,
        }
    }
    /// (values, bytes) per block.
    fn block(self) -> (usize, usize) {
        match self {
            Self::Iq4Nl => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Bf16 => (1, 2),
        }
    }
    fn decode(self, raw: &[u8], out: &mut [f32]) {
        let f16 = |b: &[u8]| half::f16::from_le_bytes([b[0], b[1]]).to_f32();
        let (n, bytes) = self.block();
        for (b, v) in raw.chunks_exact(bytes).zip(out.chunks_exact_mut(n)) {
            match self {
                Self::Iq4Nl => {
                    let d = f16(b);
                    for (j, &q) in b[2..].iter().enumerate() {
                        v[j] = d * KVALUES[(q & 15) as usize];
                        v[j + 16] = d * KVALUES[(q >> 4) as usize];
                    }
                }
                Self::Q4_1 => {
                    let (d, m) = (f16(b), f16(&b[2..]));
                    for (j, &q) in b[4..].iter().enumerate() {
                        v[j] = d * (q & 15) as f32 + m;
                        v[j + 16] = d * (q >> 4) as f32 + m;
                    }
                }
                Self::Q5_1 => {
                    let (d, m) = (f16(b), f16(&b[2..]));
                    let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                    for (j, &q) in b[8..].iter().enumerate() {
                        let lo = (q & 15) as u32 | ((qh >> j) & 1) << 4;
                        let hi = (q >> 4) as u32 | ((qh >> (j + 16)) & 1) << 4;
                        v[j] = d * lo as f32 + m;
                        v[j + 16] = d * hi as f32 + m;
                    }
                }
                Self::Q8_0 => {
                    let d = f16(b);
                    for (x, &q) in v.iter_mut().zip(&b[2..]) {
                        *x = d * (q as i8) as f32;
                    }
                }
                Self::Bf16 => v[0] = half::bf16::from_le_bytes([b[0], b[1]]).to_f32(),
            }
        }
    }
}

/// The n-gram table, read a row at a time.
pub struct PleTable {
    file: File,
    base: u64,
    format: TableFormat,
    row_bytes: usize,
    row_dim: usize,
    rows: u64,
    scale: f32,
}

impl PleTable {
    /// Find the table in `path` or the other shards of its split.
    pub fn open(path: &Path, c: &HybridConfig) -> Result<Self> {
        let p = &c
            .qwen4exp
            .as_ref()
            .ok_or_else(|| Error::Config("no n-gram embedding".into()))?
            .ple;
        let candidates = match std::env::var_os("FERRUM_PLE_TABLE") {
            Some(table) => vec![PathBuf::from(table)],
            None => shards(path),
        };
        let scale = table_scale(candidates.iter().chain(&shards(path)))?;
        for candidate in candidates {
            let file = GgufFile::open_untagged(&candidate)?;
            let Ok(info) = file.tensor(TABLE) else {
                continue;
            };
            let bad = |message: String| Error::Weight {
                name: TABLE.into(),
                message,
            };
            let format = TableFormat::from_type(info.type_id).ok_or_else(|| {
                bad(format!(
                    "type {} is not one of IQ4_NL, Q4_1, Q5_1, Q8_0 or BF16",
                    info.type_id
                ))
            })?;
            let (block_values, block_bytes) = format.block();
            if info.dimensions.len() != 2
                || info.dimensions[0] != p.row_dim
                || !p.row_dim.is_multiple_of(block_values)
            {
                return Err(bad(format!(
                    "expected rows of {}, found dims {:?}",
                    p.row_dim, info.dimensions
                )));
            }
            let rows = info.dimensions[1] as u64;
            if rows < p.table_rows() {
                return Err(bad(format!(
                    "{rows} rows, the heads need {}",
                    p.table_rows()
                )));
            }
            let row_bytes = p.row_dim / block_values * block_bytes;
            let base = file.tensor_data_offset() + info.offset;
            let file = File::open(&candidate)?;
            return Ok(Self {
                file,
                base,
                format,
                row_bytes,
                row_dim: p.row_dim,
                rows,
                scale,
            });
        }
        Err(Error::Weight {
            name: TABLE.into(),
            message: format!("not in {} or its other shards", path.display()),
        })
    }

    /// Decode `rows` into `out` (`rows.len() × row_dim` values). A prompt's
    /// rows are thousands of small random reads: they run on several threads.
    pub fn gather(&self, rows: &[u64], out: &mut [f32]) -> Result<()> {
        assert_eq!(out.len(), rows.len() * self.row_dim);
        // A decode token's 16 rows are 16 SSD reads that mostly miss the page
        // cache: 1.4 ms in turn, 0.3 ms on a thread each (0.4 with two).
        let per_thread = if rows.len() <= 64 { 1 } else { 256 };
        if rows.len() <= per_thread {
            return self.gather_serial(rows, out);
        }
        let threads = rows.len().div_ceil(per_thread).min(GATHER_THREADS);
        let per = rows.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let jobs: Vec<_> = rows
                .chunks(per)
                .zip(out.chunks_mut(per * self.row_dim))
                .map(|(r, o)| scope.spawn(move || self.gather_serial(r, o)))
                .collect();
            jobs.into_iter()
                .try_for_each(|j| j.join().expect("n-gram gather thread"))
        })
    }

    fn gather_serial(&self, rows: &[u64], out: &mut [f32]) -> Result<()> {
        let mut raw = vec![0u8; self.row_bytes];
        for (&r, dst) in rows.iter().zip(out.chunks_exact_mut(self.row_dim)) {
            if r >= self.rows {
                return Err(Error::Range(format!("n-gram row {r} past {}", self.rows)));
            }
            self.file
                .read_exact_at(&mut raw, self.base + r * self.row_bytes as u64)?;
            self.format.decode(&raw, dst);
            if self.scale != 1. {
                dst.iter_mut().for_each(|v| *v *= self.scale);
            }
        }
        Ok(())
    }
}

/// `TABLE_SCALE` from the first of `paths` that holds it, else 1.
fn table_scale<'a>(paths: impl Iterator<Item = &'a PathBuf>) -> Result<f32> {
    for path in paths {
        let Ok(file) = GgufFile::open_untagged(path) else {
            continue;
        };
        let Ok(info) = file.tensor(TABLE_SCALE) else {
            continue;
        };
        if info.type_id != 0 || info.byte_len != 4 {
            return Err(Error::Weight {
                name: TABLE_SCALE.into(),
                message: "expected one F32 value".into(),
            });
        }
        let mut b = [0u8; 4];
        File::open(path)?.read_exact_at(&mut b, file.tensor_data_offset() + info.offset)?;
        return Ok(f32::from_le_bytes(b));
    }
    Ok(1.)
}

/// `path` first, then the other shards of a `-NNNNN-of-MMMMM.gguf` split.
fn shards(path: &Path) -> Vec<PathBuf> {
    let mut out = vec![path.to_path_buf()];
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if let Some(at) = name.rfind("-of-")
        && at >= 6
        && let Ok(count) = name[at + 4..].trim_end_matches(".gguf").parse::<usize>()
    {
        let (stem, total) = (&name[..at - 6], &name[at + 4..]);
        for i in 1..=count {
            let sibling = path.with_file_name(format!("{stem}-{i:05}-of-{total}"));
            if sibling != path {
                out.push(sibling);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> PleConfig {
        PleConfig {
            layers: vec![1],
            ngram: 3,
            heads_per_ngram: 2,
            row_dim: 32,
            conv_kernel: 4,
            eos: 9,
            multipliers: vec![23703573157769, 20109073645365, 8052911324071],
            vocab_sizes: vec![101, 103, 107, 109],
            offsets: vec![0, 101, 204, 311],
        }
    }

    #[test]
    fn hashes_follow_the_reference_and_eos_cuts() {
        let p = config();
        let r = rows(&p, &[5, 6], &[7]);
        let m = &p.multipliers;
        let bi = 7u64.wrapping_mul(m[0]) ^ 6u64.wrapping_mul(m[1]);
        let tri = bi ^ 5u64.wrapping_mul(m[2]);
        assert_eq!(
            r,
            vec![bi % 101, bi % 103 + 101, tri % 107 + 204, tri % 109 + 311]
        );
        // An EOS predecessor reads as EOS, and so does everything before it.
        let cut = rows(&p, &[5, 9], &[7]);
        let bi = 7u64.wrapping_mul(m[0]) ^ 9u64.wrapping_mul(m[1]);
        let tri = bi ^ 9u64.wrapping_mul(m[2]);
        assert_eq!(cut[2], tri % 107 + 204);
        // The first token of a sequence has only EOS before it.
        assert_eq!(rows(&p, &[], &[7]), cut);
        // One call over a sequence equals token-by-token calls.
        let whole = rows(&p, &[], &[3, 4, 5, 6]);
        let mut pieces = rows(&p, &[], &[3, 4]);
        pieces.extend(rows(&p, &[3, 4], &[5, 6]));
        assert_eq!(whole, pieces);
    }

    /// Decoders against ggml's `dequantize_row_*`, written out by hand.
    #[test]
    fn table_formats_decode_like_ggml() {
        let h = |v: f32| half::f16::from_f32(v).to_le_bytes();
        // Q8_0: d = 0.5, q = -3, 0, 7, ...
        let mut q8 = h(0.5).to_vec();
        q8.extend((0..32).map(|i| ((i as i8) - 3) as u8));
        let mut out = [0f32; 32];
        TableFormat::Q8_0.decode(&q8, &mut out);
        assert_eq!(out[0], -1.5);
        assert_eq!(out[31], 14.0);
        // Q5_1: d = 2, m = -1; element j = low nibble j | qh bit j,
        // element j + 16 = high nibble j | qh bit j + 16.
        let mut q5 = h(2.).to_vec();
        q5.extend(h(-1.));
        q5.extend((1u32 | 1 << 17).to_le_bytes());
        q5.extend((0..16).map(|j| (j as u8) | (((15 - j) as u8) << 4)));
        TableFormat::Q5_1.decode(&q5, &mut out);
        assert_eq!(out[0], 2. * 16. - 1.); // 0 | 16
        assert_eq!(out[1], 2. * 1. - 1.);
        assert_eq!(out[16], 2. * 15. - 1.);
        assert_eq!(out[17], 2. * (14. + 16.) - 1.);
        // Q4_1: d = 2, m = -1; byte j holds j (low) and j + 16 (high).
        let mut q4 = h(2.).to_vec();
        q4.extend(h(-1.));
        q4.extend((0..16).map(|j| (j as u8) | (((15 - j) as u8) << 4)));
        TableFormat::Q4_1.decode(&q4, &mut out);
        assert_eq!(out[0], -1.);
        assert_eq!(out[15], 2. * 15. - 1.);
        assert_eq!(out[16], 2. * 15. - 1.);
        assert_eq!(out[31], -1.);
        // IQ4_NL: byte j holds j (low) and j + 16 (high).
        let mut iq = h(1.).to_vec();
        iq.extend((0..16).map(|j| (j as u8) | (((15 - j) as u8) << 4)));
        TableFormat::Iq4Nl.decode(&iq, &mut out);
        assert_eq!(out[0], KVALUES[0]);
        assert_eq!(out[16], KVALUES[15]);
        // BF16.
        let bf: Vec<u8> = [1.5f32, -2.]
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect();
        TableFormat::Bf16.decode(&bf, &mut out[..2]);
        assert_eq!(&out[..2], &[1.5, -2.]);
    }

    #[test]
    fn shard_names_are_found() {
        let s = shards(Path::new("/m/Q-00001-of-00002.gguf"));
        assert_eq!(
            s,
            vec![
                PathBuf::from("/m/Q-00001-of-00002.gguf"),
                PathBuf::from("/m/Q-00002-of-00002.gguf")
            ]
        );
    }
}
