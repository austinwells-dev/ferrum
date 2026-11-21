# Inkling 2 Mini

Working tree on `feat/inkling2-mini` (parent `0c20d64`, `experimental`), 20–21 November 2026. Machine: MacBook Pro, Apple M5, 10 CPU cores, 32 GB, macOS 27.2. Files, from [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF):

- `Inkling-2-Mini-UD-Q4_K_XL.gguf` (17,629,759,456 bytes; `general.architecture = inkling2`; Q8_0 attention, NVFP4 experts)
- `mmproj-F16.gguf` (639,348,160 bytes; `inkling2v`)

Reference: Unsloth's llama.cpp build `b12568-mix-8eebad4`, built from source with Metal. llama.cpp master garbles these files. One model in memory at a time.

## Greedy continuation

Prompt `The capital of France is`, raw, temperature 0. llama.cpp: [greedy-llama.txt](greedy-llama.txt). Ferrum: `ferrum hybrid --model <gguf> --raw --prompt "The capital of France is" --max-new-tokens 24`, [greedy-ferrum-capital.txt](greedy-ferrum-capital.txt). The same text: " Paris." then the multiple-choice list `A. Noun clause` … `D.`.

## Memory plan

From the same run:

```
measured: weights+scratch 17142 MiB (predicted 17144), state 5798 MiB (predicted 5799)
```

Within 2 MiB and 1 MiB. Context 177,408 without a projector; `ferrum-cli` with `mmproj-F16.gguf` fits 137,728.

## KL divergence

Base: `llama-perplexity -m <gguf> -f corpus.txt -c 512 --chunks 8 --kl-divergence-base inkling-metal.kld` ([log](llama-perplexity-metal.txt)), on 114 KB of English prose. Ferrum: `cargo run --release --example hybrid_kld -- <gguf> inkling-metal.kld`.

| Comparison | Mean KLD | Median | p99 | Same top-1 | PPL Ferrum / llama.cpp |
|---|---|---|---|---|---|
| vs llama.cpp Metal, 8 chunks ([log](kld-vs-llama-metal.txt)) | 0.002019 | 0.000468 | 0.017313 | 98.28% | 5.1209 / 5.1001 |
| vs llama.cpp CPU, 8 chunks ([log](kld-vs-llama-cpu.txt)) | 0.226889 | 0.032130 | 2.697537 | 86.67% | 5.1209 / 5.7649 |

The reference's CPU backend disagrees with its own Metal backend: its perplexity is 5.77 against 5.12 ([CPU log](llama-perplexity-cpu.txt)), so the Metal base is the one used.

Attention paths, first 2 chunks against the Metal base, `FERRUM_KLD_ROWS=N` rows per forward:

| Rows | Kernels | Mean KLD | Same top-1 | Log |
|---|---|---|---|---|
| 64 (default) | staged prompt | 0.002018 | 98.63% | [kld-rows-64.txt](kld-rows-64.txt) |
| 8 | verify | 0.002166 | 98.24% | [kld-rows-8.txt](kld-rows-8.txt) |
| 1 | decode | 0.002194 | 98.82% | [kld-rows-1.txt](kld-rows-1.txt) |

## Sessions

`cargo run --release --example hybrid_session_check -- <gguf>`: every case identical to a fresh session, PASS ([log](session-check.txt)).

## Vision

`MTMD_DEBUG_EMBEDDINGS=ref.bin llama-mtmd-cli -m <gguf> --mmproj mmproj-F16.gguf --jinja --image IMG -p hi -n 1` dumps the projector output; `cargo run --release --example hybrid_vision_parity -- mmproj-F16.gguf IMG ref.bin [MAX_TOKENS]` compares Ferrum's ([log](vision-parity.txt)). The images are llama.cpp's `tools/mtmd/test-1.jpeg` (640×488) and PNGs made from it with `sips`.

| Image | Tokens | Cosine | Relative RMS | Worst token cosine |
|---|---|---|---|---|
| `test-1.png`, 640×488 (padded to 640×520) | 208 | 0.999987 | 0.0052 | 0.99925 |
| `sq640.png`, 640×640 | 256 | 0.999971 | 0.0077 | 0.99857 |
| `pre.png`, 1680×960 (position table upsampled) | 1008 | 0.999960 | 0.0090 | 0.98327 |
| `big.png`, 2600×1500, both scale to 1680×960 (cap 1024) | 1008 | 0.999049 | 0.0437 | 0.78685 |
| `test-1.jpeg` | 208 | 0.999473 | 0.0325 | 0.97698 |

On identical pixels the tower agrees closely. The last two rows differ before the tower: llama.cpp's Pillow-style bicubic resize rounds to 8 bits between passes, and stb_image decodes JPEG slightly differently from the `image` crate. An image at or under the cap is never resized, as upstream Inkling does.

End to end, `ferrum-cli` described `test-1.jpeg` (the 1969 New York Times front page) correctly; its image took 0.38 s to encode.

## Speed

`caffeinate -dims` with the screen unlocked (checked around every run), after `scripts/phase7a_cpu_preflight.py` (`PHASE7A_PREFLIGHT_IGNORE=dasd`). Ferrum: `hybrid_bench <gguf> --pp 512,2048 --tg 128`. llama.cpp: `llama-bench -m <gguf> -p 512,2048 -n 128 -r 3`. Two interleaved rounds ([log](bench-abba.txt), end of file):

| tok/s | Ferrum round 1 / 2 | llama.cpp round 1 / 2 |
|---|---|---|
| pp512 | 535.70 / 531.92 | 259.60 / 259.60 |
| pp2048 | 501.45 / 497.75 | 221.56 / 221.87 |
| tg128 | 24.24 / 23.97 | 23.08 / 23.10 |

## Regression on other models

The change touches the shared 128- and 256-wide attention templates (the `_rel` variants are compile-time branches of them), the flash-attention routing and the forward pass. Base: a build of `0c20d64`; branch: this tree. Files: `Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-IQ4_XS.gguf` (MoE) and `Spark-X2.6-4B-Q4_K_M.gguf` (dense). Logs in [regression/](regression/).

- **KLD**, 8 chunks against `llama-perplexity` bases made by the same reference build on the same corpus: identical to every printed digit on both. Qwen3.6: mean 0.002011, top-1 98.43%, PPL 9.0468. Spark: mean 0.000145, top-1 99.36%, PPL 9.2611.
- **Greedy**, 128 tokens from `The history of the printing press begins`: identical output and identical memory lines on both.
- **`hybrid_spec_check`** on Qwen3.6: same output as base (speculative output equals greedy; replay after commit differs by 0.0000).
- **Speed**, A-B-B-A, two rounds ([bench-abba.txt](bench-abba.txt)), best of four per side:

| tok/s | Qwen3.6 base | Qwen3.6 branch | Spark base | Spark branch |
|---|---|---|---|---|
| pp512 | 938.88 | 928.91 | 1176.10 | 1181.08 |
| pp2048 | 907.32 | 903.39 | 1104.18 | 1106.70 |
| tg128 | 53.70 | 52.89 | 39.65 | 39.63 |

Qwen3.6 drifted during that run (base pp512 ranged 788–939, tg128 51.1–53.7). Two more A-B-B-A rounds of pp512 and tg128 alone ([regression/bench-qwen36-decode-abba.txt](regression/bench-qwen36-decode-abba.txt)) gave base 940.74 / 54.96 and branch 951.51 / 55.14 (best of four), so the first run's gap is within its spread.

## Speculation

Prompt lookup, after verify tapes for the short convolutions and the exact F32/BF16 verify GEMV (logs in [speculation/](speculation/)).

- `cargo run --release --example hybrid_spec_check -- <gguf>` ([log](speculation/spec-inkling.txt)): speculative output equals greedy for 96 tokens. Verify rows against single-row decode: max KL 5.29e-6. Replay after `commit(5)` equals a plain forward (max |dlogit| 0.0000). With `FERRUM_HYBRID_EXACT=1` (every projection exact), max KL 5.09e-9 ([log](speculation/spec-inkling-exact.txt)).
- Before the exact GEMV, with F32 and BF16 weights rounded to F16 in the verify tiles: max KL 3.92e-3 and output diverging from greedy at token 19, a near-tie (margin 0.0033) ([log](speculation/spec-inkling-tiled-f32.txt); the tiling was restored for this run only).
- `hybrid_session_check <gguf> --draft lookup` ([log](speculation/session-inkling-lookup.txt)): PASS.
- `hybrid_spec <gguf> --drafter lookup --baseline --tokens 256` ([log](speculation/spec-lookup-inkling.txt)), 8 prompts: baseline 23.19 tok/s, lookup 23.32 tok/s, acceptance length 1.931, verify 81.8 ms per step against about 43 ms per decode step. Two greedy mismatches, both at near-ties (top-2 margins 0.0400 and 0.0093).
- On Qwen3.6, `hybrid_spec_check` after the GEMV change ([regression/spec-check-qwen36-verify-gemv.txt](regression/spec-check-qwen36-verify-gemv.txt)) still passes: verify KL 1.22e-6, against 8.3e-7 before.

## Long context

`caffeinate -dims`, preflight as above, screen unlocked at every check. `hybrid_bench <gguf> --pp 512 --tg 128 --reps 2 --pp-depth 16384,65536 --depth 16384,65536` interleaved with `llama-bench -m <gguf> -p 512 -n 32 -d 0,16384,65536 -r 1`, two rounds ([log](long-context/bench-depth-abab.txt)). Ferrum's `pp512 @ dN` is one 512-token chunk after N cached tokens, and `tg@N` 16 decode steps after them, like llama-bench's `-d`.

| tok/s | Ferrum round 1 / 2 | llama.cpp round 1 / 2 |
|---|---|---|
| pp512 | 540.49 / 539.30 | 259.29 / 259.69 |
| pp512 @ d16384 | 400.45 / 402.08 | 126.48 / 125.83 |
| pp512 @ d65536 | 277.77 / 277.17 | out of memory |
| tg128 (llama.cpp tg32) | 24.71 / 24.30 | 23.35 / 23.35 |
| tg @ d16384 | 20.20 / 20.02 | 18.36 / 19.60 |
| tg @ d65536 | 14.74 / 14.59 | out of memory |

At depth 65,536 llama.cpp's Metal backend fails with `kIOGPUCommandBufferCallbackErrorOutOfMemory` on this 32 GB Mac ([log](long-context/llama-bench-d65536-oom.txt)); Ferrum's plan fits 177,408 tokens.

`hybrid_needle <gguf> FILLER 65536 0.1,0.5,0.9`, then `... 131072 0.5`, hides a passphrase in a filler document (the repository's `docs/history/*.md` concatenated) and asks for it through the chat template ([log](long-context/needle.txt)). The prompts came to 53,384 and 105,426 tokens. All four answers are right. Prefill ran at 341 and 283 tok/s over the whole prompt, the answers decoded at 15.4–15.7 and 11.9 tok/s, and device memory stayed flat (within 0.2 MiB) and under the plan's prediction.

## Verify cost after the exact F32/BF16 GEMV

`hybrid_verify_cost <gguf> --widths 1,2,4,8,16 --reps 5`, base (`c2a3230`, the tiled path) and branch A-B-B-A ([log](regression/verify-cost-abba.txt)), best per side in ms:

| rows | Qwen3.6 base / branch | Spark base / branch | Inkling base / branch |
|---|---|---|---|
| 1 | 18.7 / 18.7 | 27.0 / 27.1 | 43.8 / 43.8 |
| 2 | 22.4 / 22.5 | 27.0 / 26.9 | 51.5 / 54.7 |
| 4 | 31.8 / 31.8 | 32.5 / 32.0 | 76.5 / 79.6 |
| 8 | 54.4 / 54.3 | 38.8 / 37.9 | 97.4 / 91.2 |
| 16 | 75.6 / 75.3 | 46.9 / 47.6 | 131.3 / 125.1 |

Qwen3.6 and Spark are unchanged within their spread. Inkling, whose F32 controller and router matrices take the GEMV, pays about 3 ms at 2 and 4 rows and gains 5–6 ms at 8 and 16.

## Speed work, 21 November (later)

Kernels added after `89c9de7`: a grouped expert GEMV for verify widths (`h_mvb_id_*`: each expert multiplies every row routed to it in one pass over its weights), `_g4` decode attention (a KV head's 3 query heads in one threadgroup, reading its K/V once), a tiled controller output (`h_ink_ctrl_out_tiled`), and 32-key blocks in the `_rel` staged prefill kernel. The DSpark drafter loads too. Base: a build of `89c9de7`; branch: this tree. Same machine, `caffeinate -dims`, preflight, screen unlocked at every check (each log line says so). Logs in [speed-2026-11-21/](speed-2026-11-21/).

**Correctness.**

- Greedy, 128 tokens of `The history of the printing press begins`: identical text and memory lines on Inkling, Qwen3.6 and Spark (`greedy-*.txt`).
- KLD, 8 chunks against the Metal base: Qwen3.6 and Spark identical to every printed digit (their code is unchanged: the 32-key blocks are compiled only into the `_rel` kernels). Inkling:

| | Mean KLD | Median | p99 | Max | Same top-1 | PPL |
|---|---|---|---|---|---|---|
| base ([log](speed-2026-11-21/kld-ink-base.txt)) | 0.002019 | 0.000468 | 0.017313 | 0.192215 | 98.28% | 5.1209 |
| branch ([log](speed-2026-11-21/kld-ink-branch.txt)) | 0.002167 | 0.000503 | 0.019787 | 0.095512 | 98.19% | 5.1281 |

  The change is the prefill kernel's 32-key blocks, which round the online softmax at different points. Against an F64 reference the kernel's error is the same for both block sizes (1.21e-6, [prefill-kernel-blocks.txt](speed-2026-11-21/prefill-kernel-blocks.txt)), and Inkling's KLD has moved within 0.0020–0.0022 with every change of attention path (the rows table above). With 8-row forwards (verify kernels), which the change doesn't touch, KLD is identical to base ([rows 8 base](speed-2026-11-21/kld-ink-rows8-base.txt), [branch](speed-2026-11-21/kld-ink-rows8-branch.txt)). With single rows, 0.002083 against 0.002194 ([rows 1 base](speed-2026-11-21/kld-ink-rows1-base.txt), [branch](speed-2026-11-21/kld-ink-rows1-branch.txt)): the `_g4` decode kernel.
- `hybrid_spec_check`: Inkling passes, verify KL 3.23e-6 ([log](speed-2026-11-21/spec-check-ink.txt), and with `--reject` [log](speed-2026-11-21/spec-check-ink-reject.txt)); Qwen3.6 passes ([log](speed-2026-11-21/spec-check-qwen36.txt)).
- `hybrid_session_check`: PASS on Inkling with no drafter, with lookup and with DSpark, and on Qwen3.6 (`session-*.txt`).

**Speed**, `hybrid_bench <gguf> --pp 512,2048 --tg 128`, A-B-B-A, two rounds, best of four per side ([bench-abba.txt](speed-2026-11-21/bench-abba.txt)):

| tok/s | base | branch |
|---|---|---|
| Inkling pp512 | 543.59 | 580.11 |
| Inkling pp2048 | 511.37 | 540.85 |
| Inkling tg128 | 24.18 | 24.34 |

The Qwen3.6 and Spark rows in that log were taken while the 32-key blocks applied to every model, and cost them 1–2% of prefill (also a KLD change); that is why the blocks are now Inkling's only. They now take the base's kernels (Spark is dense, and Qwen3.6's IQ4_XS experts have no grouped GEMV), and their KLD and greedy output match it.

At depth, `hybrid_bench <gguf> --pp 512 --tg 16 --reps 1 --pp-depth 16384,65536 --depth 16384,65536`, A-B-B-A ([depth-abba.txt](speed-2026-11-21/depth-abba.txt)):

| tok/s | base round 1 / 2 | branch round 1 / 2 |
|---|---|---|
| pp512 @ d16384 | 418.24 / 419.04 | 456.89 / 455.08 |
| pp512 @ d65536 | 277.98 / 278.51 | 330.28 / 325.67 |
| tg @ d16384 | 19.98 / 20.03 | 21.69 / 21.67 |
| tg @ d65536 | 14.55 / 14.57 | 17.01 / 16.99 |

**Prefill attention at 64K.** `FERRUM_REL_DEPTH=65536 cargo test --release rel_prefill_speed -- --ignored` times one global layer's attention (512 rows, 24 heads, 65,536 keys) and checks it against an F64 reference. The staged kernel took 109.6 ms. Ablations of experimental copies ([prefill-kernel-ablation.txt](speed-2026-11-21/prefill-kernel-ablation.txt): `abl2` without the softmax, `abl12` without K/V loads, `abl14` without both) took 66.8, 66.6 and 43.3 ms: neither part dominates, and the kernel is limited by how many threadgroups its 24.8 KiB of threadgroup memory lets a core hold. 32-key blocks halve that and took 86.9–91.9 ms; 16-key blocks 102–105 ms ([prefill-kernel-blocks.txt](speed-2026-11-21/prefill-kernel-blocks.txt)). Two other attempts were slower and were dropped: a kernel sharing each K/V tile among a KV head's 3 query heads (`group3`, 121.9 ms) and rotating the softmax columns per thread ([prefill-kernel-rotated.txt](speed-2026-11-21/prefill-kernel-rotated.txt)).

**DSpark**, `hybrid_spec <gguf> --drafter dspark-Inkling-2-Mini-Q8_0.gguf --baseline --tokens 256`, two runs ([dspark.txt](speed-2026-11-21/dspark.txt); the base build refuses the drafter): baseline 24.30 / 24.22 tok/s, chain 27.22 / 27.15 (1.12×). Acceptance length 2.108 at 2 drafts per step; drafting 10.5 ms and a 3-row verify 66.5 ms per step. Four of the eight prompts diverge from greedy, three at top-2 margins of 0.0034–0.0251 and one at 0.2934. That prompt is identical with `FERRUM_HYBRID_EXACT=1` ([log](speed-2026-11-21/dspark-prompt2-exact.txt)), so it is the verify tiles' F16 rounding compounding over 48 visits, not a verification error. Two drafts per step is the drafter's default because more do not pay ([dspark-drafts.txt](speed-2026-11-21/dspark-drafts.txt), `--drafts N`, one run each, before the final kernels): 1, 2, 3, 4 and 7 drafts gave 27.29, 27.33, 25.96, 22.46 and 19.59 tok/s, the verify growing from 54.9 to 122.8 ms per step.

Against llama.cpp after these changes, `hybrid_bench <gguf> --pp 512,2048 --tg 128 --reps 2 --pp-depth 16384,65536 --depth 16384,65536` interleaved with `llama-bench -p 512,2048 -n 128 -r 3` and `-p 512 -n 32 -d 16384 -r 1`, two rounds ([vs-llama-abab.txt](speed-2026-11-21/vs-llama-abab.txt)):

| tok/s | Ferrum round 1 / 2 | llama.cpp round 1 / 2 |
|---|---|---|
| pp512 | 579.61 / 579.46 | 258.79 / 258.92 |
| pp2048 | 550.79 / 550.73 | 221.97 / 221.94 |
| tg128 | 24.54 / 24.35 | 23.09 / 23.11 |
| pp512 @ d16384 | 426.29 / 457.25 | 126.87 / 126.82 |
| tg @ d16384 (llama.cpp tg32) | 21.61 / 21.49 | 19.65 / 19.61 |
| pp512 @ d65536 | 328.95 / 325.70 | not run (out of memory, [Long context](#long-context)) |
| tg @ d65536 | 16.97 / 16.90 | not run |
