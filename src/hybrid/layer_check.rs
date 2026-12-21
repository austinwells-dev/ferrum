//! Per-layer comparison of two activation dumps in `tools/llama_dump`'s
//! format (`index.tsv` of file, name, ne0..ne3, and raw little-endian F32
//! files): llama.cpp's on one side, Ferrum's `FERRUM_HYBRID_DUMP_DIR` on the
//! other. `examples/hybrid_layer_check.rs` runs it on a model.
#![forbid(unsafe_code)]
use crate::{Error, Result};
use std::path::Path;

/// One dumped tensor of an index.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub file: String,
    pub name: String,
    pub dims: [usize; 4],
}

/// Read `dir/index.tsv`.
pub fn read_index(dir: &Path) -> Result<Vec<Entry>> {
    let text = std::fs::read_to_string(dir.join("index.tsv"))
        .map_err(|e| Error::Config(format!("{}: {e}", dir.join("index.tsv").display())))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let f: Vec<&str> = line.split('\t').collect();
            let bad = || Error::Config(format!("malformed index line {line:?}"));
            if f.len() != 6 {
                return Err(bad());
            }
            let mut dims = [0usize; 4];
            for (d, v) in dims.iter_mut().zip(&f[2..]) {
                *d = v.parse().map_err(|_| bad())?;
            }
            Ok(Entry {
                file: f[0].into(),
                name: f[1].into(),
                dims,
            })
        })
        .collect()
}

/// Read one dumped tensor.
pub fn read_values(dir: &Path, e: &Entry) -> Result<Vec<f32>> {
    let path = dir.join(&e.file);
    let bytes =
        std::fs::read(&path).map_err(|err| Error::Config(format!("{}: {err}", path.display())))?;
    let expected = e.dims.iter().try_fold(4usize, |n, &d| n.checked_mul(d));
    if bytes.is_empty() || expected != Some(bytes.len()) {
        return Err(Error::Config(format!("invalid tensor size for {}", e.name)));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// Agreement of a tensor with its reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Agreement {
    pub cosine: f64,
    /// ||ours - reference|| / ||reference||.
    pub rel_l2: f64,
    pub max_abs: f64,
    /// Nonfinite pairs.
    pub non_finite: usize,
}

pub fn agreement(ours: &[f32], reference: &[f32]) -> Agreement {
    let (mut dot, mut na, mut nb, mut diff, mut max_abs) = (0f64, 0f64, 0f64, 0f64, 0f64);
    let mut non_finite = 0;
    for (&a, &b) in ours.iter().zip(reference) {
        if !a.is_finite() || !b.is_finite() {
            non_finite += 1;
            continue;
        }
        let (a, b) = (a as f64, b as f64);
        dot += a * b;
        na += a * a;
        nb += b * b;
        diff += (a - b) * (a - b);
        max_abs = max_abs.max((a - b).abs());
    }
    let cosine = match (na > 0., nb > 0.) {
        (true, true) => dot / (na.sqrt() * nb.sqrt()),
        (false, false) => 1.,
        _ => 0.,
    };
    let rel_l2 = match nb > 0. {
        true => (diff / nb).sqrt(),
        false => diff.sqrt(),
    };
    Agreement {
        cosine,
        rel_l2,
        max_abs,
        non_finite,
    }
}

/// One row of a comparison report.
#[derive(Debug, Clone)]
pub struct Row {
    pub name: String,
    /// `None` when ours has no tensor of that name.
    pub agreement: Option<Agreement>,
    /// Element counts when the shapes differ.
    pub size_mismatch: Option<(usize, usize)>,
}

impl Row {
    /// Within `min_cosine`, finite, same shape and present.
    pub fn passes(&self, min_cosine: f64) -> bool {
        self.size_mismatch.is_none()
            && self
                .agreement
                .is_some_and(|a| a.non_finite == 0 && a.cosine >= min_cosine)
    }
}

/// Compare in reference order, preserving missing entries unless explicitly skipped.
pub fn compare_dirs(
    ours: &Path,
    reference: &Path,
    skip: &dyn Fn(&str) -> bool,
) -> Result<Vec<Row>> {
    let ours_index = read_index(ours)?;
    let mut rows = Vec::new();
    for r in read_index(reference)? {
        if skip(&r.name) {
            continue;
        }
        let Some(o) = ours_index.iter().find(|o| o.name == r.name) else {
            rows.push(Row {
                name: r.name,
                agreement: None,
                size_mismatch: None,
            });
            continue;
        };
        let (a, b) = (read_values(ours, o)?, read_values(reference, &r)?);
        rows.push(Row {
            name: r.name,
            size_mismatch: (o.dims != r.dims).then_some((a.len(), b.len())),
            agreement: Some(agreement(&a, &b)),
        });
    }
    if rows.is_empty() {
        return Err(Error::Config("no tensors selected".into()));
    }
    Ok(rows)
}

/// Check each position independently so a long prompt cannot mask one bad row.
pub fn logits_pass(ours: &[f32], reference: &[f32], vocab: usize, min_cosine: f64) -> bool {
    vocab > 0
        && !ours.is_empty()
        && ours.len() == reference.len()
        && ours.len().is_multiple_of(vocab)
        && ours
            .chunks_exact(vocab)
            .zip(reference.chunks_exact(vocab))
            .all(|(a, b)| {
                let stats = agreement(a, b);
                stats.non_finite == 0
                    && stats.cosine >= min_cosine
                    && top1_agreement(a, b, vocab) == (1, 1)
            })
}

/// Positions (rows of `vocab` logits) whose arg-max agrees.
pub fn top1_agreement(ours: &[f32], reference: &[f32], vocab: usize) -> (usize, usize) {
    let argmax = |r: &[f32]| {
        r.iter()
            .enumerate()
            .fold(
                (0, f32::NEG_INFINITY),
                |b, (i, &v)| if v > b.1 { (i, v) } else { b },
            )
            .0
    };
    let rows = (ours.len() / vocab).min(reference.len() / vocab);
    let same = (0..rows)
        .filter(|&i| {
            argmax(&ours[i * vocab..(i + 1) * vocab])
                == argmax(&reference[i * vocab..(i + 1) * vocab])
        })
        .count();
    (same, rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, entries: &[(&str, Vec<f32>)]) {
        std::fs::create_dir_all(dir).unwrap();
        let mut index = String::new();
        for (name, values) in entries {
            let file = format!("{}.f32", name.replace('#', "_"));
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(dir.join(&file), bytes).unwrap();
            index += &format!("{file}\t{name}\t{}\t1\t1\t1\n", values.len());
        }
        std::fs::write(dir.join("index.tsv"), index).unwrap();
    }

    #[test]
    fn agreement_measures() {
        let a = agreement(&[1., 2., 3.], &[1., 2., 3.]);
        assert!((a.cosine - 1.).abs() < 1e-12 && a.rel_l2 == 0. && a.max_abs == 0.);
        let a = agreement(&[1., 0.], &[0., 1.]);
        assert!(a.cosine.abs() < 1e-12);
        assert!((a.rel_l2 - 2f64.sqrt()).abs() < 1e-12);
        let a = agreement(&[f32::NAN, 1.], &[1., 1.]);
        assert_eq!(a.non_finite, 1);
        assert_eq!(agreement(&[0.], &[f32::NAN]).non_finite, 1);
    }

    #[test]
    fn compares_in_reference_order_and_flags_the_first_failure() {
        let root = std::env::temp_dir().join(format!("ferrum-layer-check-{}", std::process::id()));
        let (ours, reference) = (root.join("ours"), root.join("ref"));
        write(
            &reference,
            &[
                ("l_last-0", vec![1., 2., 3.]),
                ("hc_mixed-0", vec![1., 1.]),
                ("hc_mixed-0#1", vec![1., -1.]),
                ("only_ref-0", vec![0.]),
            ],
        );
        write(
            &ours,
            &[
                ("hc_mixed-0#1", vec![-1., 1.]),
                ("hc_mixed-0", vec![1., 1.]),
                ("l_last-0", vec![1., 2.]),
            ],
        );
        let rows = compare_dirs(&ours, &reference, &|_| false).unwrap();
        let names: Vec<&str> = rows.iter().map(|r| r.name.as_str()).collect();
        assert_eq!(
            names,
            ["l_last-0", "hc_mixed-0", "hc_mixed-0#1", "only_ref-0"]
        );
        assert_eq!(rows[0].size_mismatch, Some((2, 3)));
        assert!(!rows[0].passes(0.99));
        assert!(rows[1].passes(0.99));
        assert!(!rows[2].passes(0.99));
        assert!(rows[3].agreement.is_none() && !rows[3].passes(0.99));
        let skipped = compare_dirs(&ours, &reference, &|n| n.starts_with("l_last")).unwrap();
        assert_eq!(skipped.len(), 3);
        assert!(compare_dirs(&ours, &reference, &|_| true).is_err());
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn logits_require_complete_finite_rows_and_identical_winners() {
        let r = [1., 0., 1., 0.9999];
        assert!(logits_pass(&r, &r, 2, 0.999));
        for bad in [
            &[][..],
            &r[..2],
            &[1., 0., 0.9999, 1.],
            &[1., 0., 1., -1.],
            &[f32::NAN, 0., 1., 0.9999],
        ] {
            assert!(!logits_pass(bad, &r, 2, 0.999));
        }
        assert!(!logits_pass(&[], &[], 2, 0.999));
    }

    #[test]
    fn top1_counts_rows() {
        let ours = [0., 1., 0., 5., 0., 0.];
        let reference = [0., 2., 0., 0., 7., 0.];
        assert_eq!(top1_agreement(&ours, &reference, 3), (1, 2));
    }
}
