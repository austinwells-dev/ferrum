//! qwen4exp sparse attention kernels (`shaders/qsa.metal`) against CPU
//! references: block keys and indexer queries, block scores, the top-block
//! selection (ties to the lower block, in block order), and attention over
//! the selected blocks plus each row's own incomplete block, over F16 and Q8
//! caches, with and without split partials.
use super::config::KvCache;
use super::engine::Params;
use super::tree_tests::{f16, quantize_q8, random};
use crate::{DType, MetalDevice, Tensor};

const KEY_DIM: usize = 128;
const BLOCK: usize = 4;
const ROPE_DIMS: usize = 64;
const THETA: f32 = 1.0e7;
const EPS: f32 = 1e-6;

/// `QsaArgs`.
#[allow(clippy::too_many_arguments)]
fn args(
    m: usize,
    pos: usize,
    heads: usize,
    top: usize,
    kv_rows: usize,
    first: usize,
    stride: usize,
    row0: usize,
) -> Vec<u8> {
    let p = Params::default();
    let p = [m, pos, heads, KEY_DIM, BLOCK, top, ROPE_DIMS]
        .into_iter()
        .fold(p, |p, v| p.u(v).unwrap());
    let p = p.f(THETA).i(0).f(EPS);
    [kv_rows, first, stride, row0]
        .into_iter()
        .fold(p, |p, v| p.u(v).unwrap())
        .0
}

/// RMS norm times `w`, then NEOX RoPE of the first ROPE_DIMS values at `pos`.
fn norm_rope(x: &[f32], w: &[f32], pos: usize) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1. / (ss + EPS).sqrt();
    let n: Vec<f32> = x.iter().zip(w).map(|(v, w)| v * s * w).collect();
    let half = ROPE_DIMS / 2;
    let mut out = n.clone();
    for i in 0..half {
        let freq = THETA.powf(-2. * i as f32 / ROPE_DIMS as f32);
        let (sn, cs) = (pos as f32 * freq).sin_cos();
        out[i] = n[i] * cs - n[i + half] * sn;
        out[i + half] = n[i] * sn + n[i + half] * cs;
    }
    out
}

fn close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol * (1. + y.abs()),
            "{what}[{i}]: {x} vs {y}"
        );
    }
}

/// A cache of `x` (rows of `width`) in `kv` format, and the values the
/// kernels read back.
fn cache(d: &MetalDevice, kv: KvCache, x: &[f32], width: usize) -> (Tensor, Vec<f32>) {
    let rows = x.len() / width;
    match kv {
        KvCache::F16 => {
            let seen: Vec<f32> = x.iter().map(|&v| f16(v)).collect();
            (
                Tensor::from_f32(d, [rows, width], DType::F16, x).unwrap(),
                seen,
            )
        }
        KvCache::Q8 => {
            let (mut bytes, seen) = quantize_q8(x);
            bytes.resize(bytes.len().next_multiple_of(4), 0);
            (
                Tensor::from_le_bytes(d, [bytes.len() / 4], DType::F32, &bytes).unwrap(),
                seen,
            )
        }
    }
}

fn u32s(d: &MetalDevice, v: &[u32]) -> Tensor {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    Tensor::from_le_bytes(d, [v.len().max(1)], DType::F32, &bytes).unwrap()
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32().iter().map(|v| v.to_bits()).collect()
}

/// CPU selection: every visible block when at most `top`, else the `top`
/// highest scores, ties to the lower block, in block order.
fn select(scores: &[f32], visible: usize, top: usize) -> Vec<u32> {
    if visible <= top {
        return (0..visible as u32).collect();
    }
    let mut order: Vec<usize> = (0..visible).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut kept: Vec<u32> = order[..top].iter().map(|&b| b as u32).collect();
    kept.sort();
    kept
}

#[test]
fn indexer_pools_scores_and_selects_like_the_cpu() {
    let d = MetalDevice::new().unwrap();
    let (heads, top) = (4usize, 16usize);
    // 40 query rows at 120..160: rows see 30..40 blocks, more than `top`.
    let (m, pos) = (40usize, 120usize);
    let cells = pos + m;
    let kv_rows = cells.next_multiple_of(32);
    let blocks = cells / BLOCK;
    let k_norm: Vec<f32> = random(KEY_DIM, 3).iter().map(|v| 1. + 0.5 * v).collect();
    let q_norm: Vec<f32> = random(KEY_DIM, 4).iter().map(|v| 1. + 0.5 * v).collect();
    let mut raw = random(kv_rows * KEY_DIM, 5);
    raw.iter_mut().skip(cells * KEY_DIM).for_each(|v| *v = 0.);
    let q_in = random(m * heads * KEY_DIM, 6);
    for kv in [KvCache::F16, KvCache::Q8] {
        let (raw_t, seen) = cache(&d, kv, &raw, KEY_DIM);
        let kn = Tensor::from_f32(&d, [KEY_DIM], DType::F32, &k_norm).unwrap();
        let qn = Tensor::from_f32(&d, [KEY_DIM], DType::F32, &q_norm).unwrap();
        let pooled = Tensor::zeros(&d, [kv_rows / BLOCK, KEY_DIM], DType::F32).unwrap();
        let q = Tensor::from_f32(&d, [m, heads * KEY_DIM], DType::F32, &q_in).unwrap();
        let stride = kv_rows / BLOCK;
        let scores = Tensor::zeros(&d, [m, stride], DType::F32).unwrap();
        let sel = Tensor::zeros(&d, [m, top], DType::F32).unwrap();
        let count = Tensor::zeros(&d, [m], DType::F32).unwrap();
        let q8 = kv == KvCache::Q8;
        let e = d.execution_with_shared_encoder(true).unwrap();
        // Pool in two calls, as two forwards would.
        for (first, last) in [(0, 20), (20, blocks)] {
            d.dispatch_hybrid(
                if q8 { "h_qsa_pool_q8" } else { "h_qsa_pool" },
                &[raw_t.binding(), kn.binding()],
                &[pooled.binding()],
                &args(m, pos, heads, top, kv_rows, first, 0, 0),
                [last - first, 1, 1],
                [KEY_DIM, 1, 1],
                0,
            )
            .unwrap();
        }
        d.dispatch_hybrid(
            "h_qsa_query",
            &[qn.binding()],
            &[q.binding()],
            &args(m, pos, heads, top, kv_rows, 0, 0, 0),
            [heads, m, 1],
            [KEY_DIM, 1, 1],
            0,
        )
        .unwrap();
        d.dispatch_hybrid(
            "h_qsa_score",
            &[q.binding(), pooled.binding()],
            &[scores.binding()],
            &args(m, pos, heads, top, kv_rows, 0, stride, 0),
            [blocks.div_ceil(64), m, 1],
            [256, 1, 1],
            0,
        )
        .unwrap();
        d.dispatch_hybrid(
            "h_qsa_select",
            &[scores.binding()],
            &[sel.binding(), count.binding()],
            &args(m, pos, heads, top, kv_rows, 0, stride, 0),
            [m, 1, 1],
            [1024, 1, 1],
            0,
        )
        .unwrap();
        e.finish().unwrap();

        let want_pooled: Vec<f32> = (0..blocks)
            .flat_map(|b| {
                let mean: Vec<f32> = (0..KEY_DIM)
                    .map(|i| {
                        (0..BLOCK)
                            .map(|c| seen[(b * BLOCK + c) * KEY_DIM + i])
                            .sum::<f32>()
                            / BLOCK as f32
                    })
                    .collect();
                norm_rope(&mean, &k_norm, b * BLOCK)
            })
            .collect();
        let got_pooled = pooled.to_f32();
        // The pool reads Q8 values unrounded; the reference rounds them to F16.
        let tol = if q8 { 2e-3 } else { 1e-4 };
        close(
            &got_pooled[..blocks * KEY_DIM],
            &want_pooled,
            tol,
            &format!("{kv:?} block keys"),
        );
        let want_q: Vec<f32> = (0..m * heads)
            .flat_map(|r| norm_rope(&q_in[r * KEY_DIM..][..KEY_DIM], &q_norm, pos + r / heads))
            .collect();
        let got_q = q.to_f32();
        close(&got_q, &want_q, 1e-4, "indexer queries");
        let got_scores = scores.to_f32();
        let got_sel = bits(&sel);
        let got_count = bits(&count);
        for t in 0..m {
            let visible = (pos + t + 1) / BLOCK;
            let want: Vec<f32> = (0..visible)
                .map(|b| {
                    (0..heads)
                        .map(|h| {
                            let qh = &want_q[(t * heads + h) * KEY_DIM..][..KEY_DIM];
                            let k = &want_pooled[b * KEY_DIM..][..KEY_DIM];
                            qh.iter().zip(k).map(|(a, b)| a * b).sum::<f32>().max(0.)
                        })
                        .sum::<f32>()
                        / (KEY_DIM as f32).sqrt()
                })
                .collect();
            close(
                &got_scores[t * stride..][..visible],
                &want,
                1e-3,
                &format!("scores row {t}"),
            );
            // Select on the GPU's own scores: the rule, not the rounding.
            let row = &got_scores[t * stride..][..visible];
            assert_eq!(got_count[t] as usize, top.min(visible), "count row {t}");
            assert_eq!(
                &got_sel[t * top..][..top],
                &select(row, visible, top)[..],
                "{kv:?} row {t}"
            );
        }
    }
}

#[test]
fn selection_breaks_ties_to_the_lower_block() {
    let d = MetalDevice::new().unwrap();
    let top = 64usize;
    // Rows of 3000 blocks: many exact zeros, a plateau that straddles the
    // threshold, and rows that see `top` or fewer blocks.
    let stride = 3072usize;
    let rows = 5usize;
    let mut scores = vec![0f32; rows * stride];
    let r = random(rows * stride, 9);
    for (i, s) in scores.iter_mut().enumerate() {
        *s = match (i / stride, i % 7) {
            (0, _) => 0.,
            (1, 0) => 0.5,
            (1, _) => 0.,
            (2, _) => (r[i] * 4.).round().max(0.),
            _ => r[i].max(0.),
        };
    }
    // Row t sees (pos + t + 1) / 4 blocks: pos puts row 0 at 3000 blocks.
    let pos = 3000 * BLOCK - 1;
    let visibles: Vec<usize> = (0..rows).map(|t| (pos + t + 1) / BLOCK).collect();
    let t_scores = Tensor::from_f32(&d, [rows, stride], DType::F32, &scores).unwrap();
    let sel = Tensor::zeros(&d, [rows, top], DType::F32).unwrap();
    let count = Tensor::zeros(&d, [rows], DType::F32).unwrap();
    let e = d.execution_with_shared_encoder(true).unwrap();
    d.dispatch_hybrid(
        "h_qsa_select",
        &[t_scores.binding()],
        &[sel.binding(), count.binding()],
        &args(rows, pos, 4, top, 0, 0, stride, 0),
        [rows, 1, 1],
        [1024, 1, 1],
        0,
    )
    .unwrap();
    e.finish().unwrap();
    let got = bits(&sel);
    for (t, &visible) in visibles.iter().enumerate() {
        let want = select(&scores[t * stride..][..visible], visible, top);
        assert_eq!(&got[t * top..][..top], &want[..], "row {t}");
    }
    // A row that sees fewer than `top` blocks keeps all of them.
    let few = 10 * BLOCK;
    let e = d.execution_with_shared_encoder(true).unwrap();
    d.dispatch_hybrid(
        "h_qsa_select",
        &[t_scores.binding()],
        &[sel.binding(), count.binding()],
        &args(1, few, 4, top, 0, 0, stride, 0),
        [1, 1, 1],
        [1024, 1, 1],
        0,
    )
    .unwrap();
    e.finish().unwrap();
    assert_eq!(bits(&count)[0], 10);
    assert_eq!(&bits(&sel)[..10], &(0..10).collect::<Vec<u32>>()[..]);
}

#[test]
fn sparse_attention_matches_the_cpu() {
    let d = MetalDevice::new().unwrap();
    const D: usize = 256;
    let top = 8usize;
    let (m, pos) = (6usize, 93usize);
    let cells = pos + m;
    let kv_rows = cells.next_multiple_of(32);
    // Qwen4's 8 query heads per KV head, 4, and Qwen3.8's 12 (two
    // threadgroups per KV head).
    for (heads, kv_heads) in [(16usize, 2usize), (8, 2), (24, 2)] {
        let group = heads / kv_heads;
        let width = kv_heads * D;
        let k_all = random(kv_rows * width, 11);
        let v_all = random(kv_rows * width, 12);
        // Queries pre-scaled by 1/sqrt(D), as h_attn_prep leaves them.
        let q_raw: Vec<f32> = random(m * heads * D, 13)
            .iter()
            .map(|v| f16(v * 0.5))
            .collect();
        let qg = random(m * heads * 2 * D, 14);
        // Distinct blocks per row among those it sees; row 2 keeps fewer.
        let mut sel = vec![0u32; m * top];
        let mut counts = vec![0u32; m];
        for t in 0..m {
            let visible = (pos + t + 1) / BLOCK;
            let n = if t == 2 { 3 } else { top };
            let r = random(visible, 20 + t as u64);
            let mut order: Vec<u32> = (0..visible as u32).collect();
            order.sort_by(|&a, &b| r[a as usize].total_cmp(&r[b as usize]));
            let mut pick = order[..n].to_vec();
            pick.sort();
            sel[t * top..][..n].copy_from_slice(&pick);
            counts[t] = n as u32;
        }
        for kv in [KvCache::F16, KvCache::Q8] {
            let (kc, k_seen) = cache(&d, kv, &k_all, width);
            let (vc, v_seen) = cache(&d, kv, &v_all, width);
            let q = Tensor::from_f32(&d, [m, heads * D], DType::F16, &q_raw).unwrap();
            let qg_t = Tensor::from_f32(&d, [m, heads * 2 * D], DType::F32, &qg).unwrap();
            let sel_t = u32s(&d, &sel);
            let count_t = u32s(&d, &counts);
            let mut want = vec![0f32; m * heads * D];
            for t in 0..m {
                let n_sel = counts[t] as usize;
                let own = (pos + t + 1) / BLOCK * BLOCK;
                let keys: Vec<usize> = (0..n_sel * BLOCK)
                    .map(|j| sel[t * top + j / BLOCK] as usize * BLOCK + j % BLOCK)
                    .chain(own..=pos + t)
                    .collect();
                for h in 0..heads {
                    let kvh = h / group;
                    let qh = &q_raw[(t * heads + h) * D..][..D];
                    let s: Vec<f32> = keys
                        .iter()
                        .map(|&k| {
                            (0..D)
                                .map(|i| qh[i] * k_seen[k * width + kvh * D + i])
                                .sum()
                        })
                        .collect();
                    let mx = s.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let e: Vec<f32> = s.iter().map(|v| (v - mx).exp()).collect();
                    let l: f32 = e.iter().sum();
                    for i in 0..D {
                        let o: f32 = keys
                            .iter()
                            .zip(&e)
                            .map(|(&k, w)| w * v_seen[k * width + kvh * D + i])
                            .sum::<f32>()
                            / l;
                        let gate = qg[(t * heads + h) * 2 * D + D + i];
                        want[(t * heads + h) * D + i] = o / (1. + (-gate).exp());
                    }
                }
            }
            for (per_split, splits) in [(BLOCK * top + 32, 1usize), (32, 2)] {
                let out = Tensor::zeros(&d, [m, heads * D], DType::F32).unwrap();
                let po = Tensor::zeros(&d, [splits * m * heads * D], DType::F32).unwrap();
                let pml = Tensor::zeros(&d, [splits * m * heads * 2], DType::F32).unwrap();
                let a = [
                    m, heads, kv_heads, group, pos, width, kv_rows, BLOCK, top, per_split, splits,
                    1,
                ]
                .into_iter()
                .fold(Params::default(), |p, v| p.u(v).unwrap());
                let name = match kv {
                    KvCache::F16 => "h_qsa_attn",
                    KvCache::Q8 => "h_qsa_attn_q8",
                };
                let e = d.execution_with_shared_encoder(true).unwrap();
                d.dispatch_hybrid(
                    name,
                    &[
                        q.binding(),
                        kc.binding(),
                        vc.binding(),
                        qg_t.binding(),
                        sel_t.binding(),
                        count_t.binding(),
                    ],
                    &[out.binding(), po.binding(), pml.binding()],
                    &a.0,
                    [m, kv_heads * group.div_ceil(8), splits],
                    [32, 1, 1],
                    (8 * 256 + 32 * 256) * 2 + 8 * 32 * 4 + 8 * 32 * 2 + 64 * 4,
                )
                .unwrap();
                if splits > 1 {
                    let fa = [
                        m, heads, kv_heads, group, pos, width, per_split, splits, kv_rows, D, 0, 0,
                        1, 0, 0,
                    ]
                    .into_iter()
                    .fold(Params::default(), |p, v| p.u(v).unwrap());
                    d.dispatch_hybrid(
                        "h_flash_reduce",
                        &[po.binding(), pml.binding(), qg_t.binding(), qg_t.binding()],
                        &[out.binding()],
                        &fa.0,
                        [m * heads, 1, 1],
                        [D, 1, 1],
                        0,
                    )
                    .unwrap();
                }
                e.finish().unwrap();
                close(
                    &out.to_f32(),
                    &want,
                    2e-3,
                    &format!("{kv:?} heads {heads} splits {splits}"),
                );
            }
        }
    }
}
