# Qwen4-35B-A3B (`qwen4exp`) on Ferrum: plan (2026-12-04)

A plan, not a guide. Facts marked **header** were read from the GGUF headers of [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (range requests on UD-Q4_K_XL, UD-IQ4_XS, UD-Q3_K_XL, UD-IQ3_XXS, the second shard and `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`). Facts marked **llama** were read from llama.cpp `master` at `72a780e6a` (it includes `74e7f4465`, "model: qwen4 (#33626)"). Numbers marked **est.** are arithmetic, not measurements. No vision in this plan.

## The short version

Qwen4-35B-A3B uses the same architecture as Qwen3.8-Flash-Next (`general.architecture = qwen4exp`), which Ferrum already runs ([qwen4exp-plan.md](qwen4exp-plan.md), [models.md](../models.md#qwen38-flash-next)). Most of the work is not new math. It is:

1. **Five fused or re-typed tensors** that the loader doesn't accept.
2. **A pre-tokenizer named `qwen4`** that the loader refuses.
3. **Routed experts of mixed sizes.** Ferrum's expert arena requires one size for every part in every layer, and every Qwen4 quant breaks that rule.
4. **The QSA indexer**, which was never loaded for Qwen3.8 either. It matters more here because the model's native context is 1,048,576.
5. **New n-gram table formats** (Q5_1, Q8_0, BF16) and a way to swap the table.
6. **An MTP block that is a full QSA + MoE layer with hyper-connections**, unlike any MTP head Ferrum runs today.

## The model, against Qwen3.8-Flash-Next

| | Qwen3.8-Flash-Next (Q2_0 pack) | Qwen4-35B-A3B | Source |
|---|---|---|---|
| Blocks | 48 | 41 = 40 trunk + 1 MTP (`nextn_predict_layers = 1`) | header |
| Hidden | 2,560 | 2,048 | header |
| Layout | 36 GDN + 12 QSA (`L % 4 == 3`) | 30 GDN + 10 QSA, and the MTP block is QSA (`compress_ratios[40] = 4`) | header |
| GDN heads | 16 K / 48 V, head 128 | 16 K / 32 V, head 128 (inner 4,096) | header |
| QSA | 24 Q / 2 KV, head 256, RoPE 64, MRoPE 11/11/10, base 1e7 | 16 Q / 2 KV, rest the same; `attn_q` still packs Q and gate (8,192 = 2 × 16 × 256) | header |
| Indexer | 4 heads × 128, block 4, top-k 2,048 | same | header |
| Hyper-connections | 4 streams, rank 320 | 4 streams, rank 256 | header |
| MoE | 512 experts, top-10, FFN 640, shared 640 | 256 experts, top-8, FFN 512, shared 512 | header |
| n-gram table | layer 1, 16 heads × 160, ~320M rows | layer 1, 16 heads × 128 = 2,048, 160,003,584 rows, new hash primes and offsets, new key `ple.image_token_id = 248056` | header |
| Tokenizer | `pre = qwen35` | `pre = qwen4`: llama.cpp maps it to the Qwen3.5 regex with `ignore_merges = true` | header, llama `llama-vocab.cpp` |
| Context | 262,144 | 1,048,576 | header |

Tensor names that changed (header, every quant checked):

| Qwen3.8 | Qwen4 | Split (llama `qwen4exp.cpp`) |
|---|---|---|
| `attn_qkv` + `attn_gate` (GDN) | `attn_qkv_gate` [2048 → 12,288] | rows 0..8,192 are qkv, the last 4,096 (`d_state × dt_rank`) are z |
| `ssm_beta` + `ssm_alpha` | `ssm_beta_alpha` [2048 → 64] | first 32 rows beta, last 32 alpha |
| `hc_{attn,ffn}_down` + `hc_{attn,ffn}_inject` | `hc_{attn,ffn}_down_inject` [8192 → 260] | first 256 rows down, last 4 inject |
| (none) | `blk.40.nextn.{eh_proj, enorm, hnorm, hc_head_norm, hc_head_down, hc_head_up}` | see [Phases](#phases) |

The hyper-connection weights are Q8_0 in the file (Q5_K in the MTP block), not BF16. Ferrum's `hc_matrix` expects BF16 and quantizes it to Q8_0 itself.

### Which quant on this Mac (est.)

This Mac has a 23 GiB plan budget (24 GiB wired limit less the 1 GiB reserve). The routed experts are 40 × 256 × 3 × 2048 × 512 = 32.2B weights.

| Quant | Shard 1 (everything but the table) | Fits resident? | Expert types (layer 0) |
|---|---:|---|---|
| UD-IQ3_XXS | 17.21 GB (16.0 GiB) | yes | IQ3_XXS, IQ3_S |
| UD-Q3_K_XL | 19.36 GB (18.0 GiB) | yes | IQ3_S, Q4_K |
| **UD-IQ4_XS** | 20.52 GB (19.1 GiB) | yes, with ~3.9 GiB left for K/V, state and scratch | IQ4_XS, Q4_K |
| UD-Q4_K_XL | 24.72 GB (23.0 GiB) | no, needs streaming | Q4_K, Q5_K |

Every type in these four quants already has a Ferrum kernel. **Proposal: bring up UD-IQ4_XS with resident experts**, and use streaming only for Q4_K_XL and larger. That avoids the mixed-size arena work on the critical path. The n-gram table (IQ4_NL, 11.52 GB) stays on the SSD either way.

## Audit: what Ferrum reuses and what is missing

| Piece | Ferrum today | For Qwen4 |
|---|---|---|
| `Variant::Qwen4Exp` config parse | `config.rs`, geometry checks | **Adapt.** Take the trunk from `block_count − nextn`, check `compress_ratios` and `recurrent_layers` against all 41 blocks, read `ple.image_token_id` (stored and unused until vision) |
| Loader, split files, companion n-gram shard | `loader/gguf.rs`, `ple.rs` | **Reuse.** Same layout: shard 2 holds only `per_layer_token_embd.weight` |
| Tokenizer | `hybrid/mod.rs` maps `qwen35` to its regex with NFC on | **New entry** `qwen4`: same regex, `ignore_merges = true`. Whether NFC applies is to be settled against `llama-tokenize`, not assumed. The TUI catalog check (`catalog.rs`) needs the same entry |
| GDN, `h % k_heads` grouping, sigmoid output gate | `qwen4exp` engine on the `qwen35` kernels | **Reuse**, with 32 V heads. Load the fused `attn_qkv_gate` and `ssm_beta_alpha` |
| Hyper-connections | `h_hc_mix/mean/write/expand`, `hc_tests.rs` | **Reuse.** The kernels are parametric (no 2,560/320 constants). Load the fused `down_inject` and the Q8_0/Q5_K types |
| QSA at ≤ 2,051 cells (dense) | gated attention kernels | **Reuse** |
| QSA indexer | not loaded | **New** |
| MoE: softmax top-k, renormalize, sigmoid shared expert | `Variant::Moe` kernels | **Reuse** at 256/8/512 |
| Resident experts for `qwen4exp` | refused: "runs only with its experts streamed" (`weights.rs:993`) | **Lift the refusal** and route resident MoE through the existing `qwen35moe` path |
| Streamed experts | `stream.rs`: every part of every layer must have one byte size | **Extend** for mixed sizes (a later step; Q4_K_XL and up) |
| n-gram table on the SSD | `ple.rs`: IQ4_NL rows only, row width a multiple of 32 | **Extend**: Q5_1 (a new block type, 7), Q8_0, BF16 row decoders. Add a `--ple PATH` override and accept `.gguf_file` tables |
| PLE gate/conv/push kernels | `h_ple_gate/conv/push` | **Reuse** at 2,048 wide |
| MTP | `mtp.rs`: Qwen3.5 head (`shared_head_norm`, `attn_norm`, one residual) | **New**: a hyper-connection MTP block (below) |
| Activation dumps | `FERRUM_HYBRID_DUMP=1` prints a sum and four values to stderr; `qwen4exp.rs` dumps only `l_out` | **Extend** to full tensors in a directory, under llama.cpp's names |

### Missing ops, by area

**Loader**
1. `qwen4` pre-tokenizer (regex + `ignore_merges`; NFC to be checked).
2. Fused-tensor splits: `attn_qkv_gate` → qkv | z, `ssm_beta_alpha` → beta | alpha, `hc_*_down_inject` → down | inject. First version: split rows at load with the existing `split()`. Rows are whole quant blocks, so this is exact and needs no new kernel. Later: one fused projection, if a measurement shows the extra dispatch matters.
3. Hyper-connection weights already quantized (Q8_0, Q5_K) used as they are.
4. Trunk/MTP block accounting and per-block `compress_ratios` and `recurrent_layers` checks.
5. Resident experts for `qwen4exp`.

**GDN / MoE**
6. No new kernels expected. Parity at the new shapes: 32 V heads (V head `h` reads K head `h % 16`), expert FFN 512, top-8 over 256.

**QSA and residuals**
7. Hyper-connections at rank 256 with the fused down/inject (parity in `hc_tests.rs`).
8. Indexer, all new: `indexer.q_proj`/`k_proj` (BF16), q/k RMS norm, RoPE, pooled-key append per block of 4 (tail block always selected), `indexer_score` (Σ over heads of relu(q·k)), block top-k (2,048 cells = 512 blocks, ties to the lowest index, output in ascending order), and attention over the selected blocks (a gather variant of flash-decode; a per-row block mask for prefill). The reference is llama `master`, which dropped the fused lightning-indexer gating in #32650.

**Engram (n-gram table) from SSD**
9. Row decoders for Q5_1 (96 B per 128-wide row), Q8_0 (136 B) and BF16 (256 B), beside IQ4_NL (72 B).
10. Table swap: `--ple PATH` (llama.cpp's flag name), checking that the header holds exactly `per_layer_token_embd.weight` of shape [128, 160,003,584].
11. New hash constants come from the header. The hash code is unchanged; golden row ids come from llama.

**MTP**
12. MTP block forward (llama `graph_mtp`): `e = rmsnorm(embed(t), enorm)`; for each stream `c`, `h_c = rmsnorm(res_c, hnorm_c)` and `res'_c = eh_proj([e; h_c])` → a 4-stream residual; then `hc_attn` mix → QSA → write, `hc_ffn` mix → MoE (its own 256 experts) → write; then `hc_head` mix → the shared output head. It reads the trunk's 4-stream residual (`h_nextn`, 8,192 wide), not a 2,048 hidden state.
13. MTP state: its own QSA K/V and indexer keys, which grow with the trunk's and roll back on rejection.

## Per-layer comparison harness (first, before any implementation)

The goal is a red test suite on day one that turns green layer by layer.

**Reference build.** A new llama.cpp worktree at `master` ≥ `74e7f4465`, built for Metal and CPU. The local checkouts (`~/src/llama.cpp-unsloth` and others, all from 2026-11-20) lack #33626 (the `qwen4` tokenizer), #33380 (PLE conv), #32650 (indexer gating) and #31669 (GDN replay). The commit goes into every record.

**Reference dumps.** `llama-eval-callback` prints only a few values and a sum. Add a small dumper, `tools/qwen4_ref_dump/` (C++ against `llama.h`, using the `cb_eval` callback), that writes chosen named tensors as F32 for every position of a prompt. Names, taken from llama's `cb()` calls:

| Area | Tensors |
|---|---|
| Embedding and n-gram | `ple_embd`, `ple_gate`, `ple_gated_value`, `ple_conv_out` |
| Hyper-connections | `hc_norm`, `hc_gate`, `hc_mixed`, `hc_inject`, `hc_combine` |
| GDN | `linear_attn_qkvz`, `z`, `beta_alpha`, `conv_output_silu`, `q_conv`, `k_conv`, `v_conv`, `linear_attn_out` |
| QSA | `attn_pregate`, `attn_gated`, `kqv_out`, `attn_output`, `indexer_q`, `indexer_k`, `indexer_score`, `indexer_top_k` |
| MoE | `ffn_moe_out`, `ffn_shexp_gated`, `ffn_out` |
| Layer and head | `l_out`, `h_nextn`, `result_norm`, `result_output` |
| MTP | `mtp_tok_embd`, `mtp_enorm`, `mtp_hnorm`, `mtp_eh_proj`, then the block's own names |

Dumps live outside the repository (`~/Models/qwen4-ref/<commit>/<prompt>/`). They run to gigabytes (est. 40 layers × ~25 tensors × 8,192 floats × positions). Only the summary statistics are committed, under `docs/measurements/qwen4/`.

**Ferrum dumps.** `FERRUM_HYBRID_DUMP_DIR=…` writes the same tensors, with the same names and layout, at the same points of the `qwen4exp` forward. `FERRUM_HYBRID_DUMP=1` stays as it is.

**Comparisons**, in `src/hybrid/qwen4_tests.rs`:

- `#[ignore]` GPU tests (`cargo test --release -- --ignored qwen4_`) that need `FERRUM_QWEN4_MODEL` and `FERRUM_QWEN4_REF`. For each prompt, tensor and layer they report cosine, relative L2 and max abs error, and fail at the **first** tensor outside its tolerance, so a failure points at an op rather than at the logits. Tolerances are set from the noise between llama.cpp's own Metal and CPU dumps, the method used for Flint and Inkling, and written next to the test.
- **Layer-isolated mode:** a sublayer can take its input from the reference dump instead of Ferrum's previous layer (`FERRUM_HYBRID_FEED=hc_mixed`). That lets GDN and MoE be checked before QSA and the residuals are right, in the order you asked for, without errors compounding across layers.
- CPU-reference unit tests (no model) for each new op: the fused splits, the Q5_1/Q8_0/BF16 row decoders, the hash with Qwen4's constants (golden ids from llama), indexer score and top-k, and the MTP `eh_proj` concatenation.

**Prompts.** (a) a short chat turn; (b) code; (c) text with an EOS (248044) inside, which cuts the n-gram context; (d) 3,000+ tokens, past the dense limit of 2,051 cells, for the indexer. The token ids come from `llama-tokenize` and also serve as the tokenizer test.

## Phases

Each phase is one PR into `experimental`, and each is a "large" change under AGENTS.md. During the Qwen3.8 port you agreed to light regression checks per PR (test suites plus greedy identity on existing models), with full A-B-B-A/KLD once the path is optimized; this plan assumes the same applies here. Because this work touches the shared `qwen4exp` path, every PR must also show **Qwen3.8-Flash-Next greedy output identical** to `experimental`.

| Phase | Scope | Done when |
|---|---|---|
| **0. Harness** | Reference build, `tools/qwen4_ref_dump`, Ferrum dump directory, `qwen4_tests.rs` with the comparisons and the CPU unit tests, reference dumps for the four prompts | The tests build and run; the model tests fail at "loader refuses" and the unit tests for new ops fail or are marked pending. No engine behaviour changes |
| **1. Loader** | `qwen4` tokenizer, config (41 blocks, MTP block QSA, image token key), fused splits, quantized hyper-connection weights, resident experts for `qwen4exp`, n-gram table at 128 wide | Token ids equal `llama-tokenize` on all four prompts; `hybrid_plan` prints the geometry and the memory of UD-IQ4_XS from the header; the weights load; `ple_embd` and layer 0's `hc_mixed` match |
| **2. GDN / MoE** | The 30 GDN mixers and all 40 MoE FFNs at the new shapes, checked in layer-isolated mode | Every GDN and MoE tensor in the table within tolerance at every layer, with reference inputs fed in |
| **3. QSA and residuals** | Hyper-connections end to end, dense QSA (≤ 2,051 cells), then the indexer for longer contexts | Free-running per-layer comparison within tolerance on prompts a–c; `indexer_top_k` equal to llama's on prompt d; greedy output equal to llama.cpp for 64 tokens on prompts a–c; KLD against `llama-perplexity --kl-divergence-base` recorded; needle checks at 8K/32K |
| **4. Engram from SSD** | Q5_1, Q8_0 and BF16 table decoders, `--ple`, timing of the 16 page reads per token, an optional row cache only if measured | Same output with the quant's own table and with the engram-folder copy of that table (byte-identical rows); KLD with the Q8_0 table against the IQ4_NL one recorded; SSD reads and their latency per token in the record |
| **5. MTP** | The MTP block from `blk.40` (and from the separate `mtp-*.gguf`), its K/V and indexer state, chains in `speculative`, then trees if acceptance warrants | `mtp_*` tensors within tolerance; `hybrid_spec_check` and `hybrid_session_check` pass; greedy output with MTP identical to without (or every difference explained); A-B-B-A tokens per second with and without MTP |
| **Later** | Mixed-size expert streaming for Q4_K_XL and up; vision (`mmproj`, and `ple.image_token_id` for image positions) | Not in this plan |

## What I need from you before phase 0

1. **Downloads** (196 GiB free on disk). For phase 0, UD-IQ4_XS shard 1 (20.52 GB) and shard 2 (11.52 GB) from `unsloth/Qwen4-35B-A3B-GGUF`. For phase 4, `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` (21.76 GB). For phase 5, `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.01 GB) is optional, because every quant already holds the MTP block.
2. **Target quant**: UD-IQ4_XS resident (proposed), or a streamed quant from the start.
3. **Regression cadence**: whether the light-checks-per-PR agreement from the Qwen3.8 port also covers this port.

## Open questions

- Does `qwen4` need NFC? Ferrum applies NFC for `qwen35`, but llama.cpp gives `qwen4` the same pre-type plus `ignore_merges`. Prompts with combining marks will settle it.
- Should the fused projections stay fused? Splitting at load is exact and simple; one fused GEMV saves two dispatches per GDN layer. Measure before changing it.
- MTP draft rows route to their own experts. With experts resident that is cheap, unlike Qwen3.8's streamed case, where MTP lost. Acceptance on this model is unknown until phase 5.
