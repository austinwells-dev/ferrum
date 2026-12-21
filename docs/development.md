# Development guide

## Layout

| Path | Contents |
|---|---|
| `src/metal/` | Metal backend: device, pipeline cache, command batching, residency, and the expert arena that streams experts from the SSD (`stream.rs`). The only module allowed to use `unsafe`. `metal/legacy.rs` holds the general engine's dispatcher and kernel switches |
| `src/metal/shaders/` | All GPU kernels (`hybrid.metal`, `hybrid_mlx.metal`, `inkling.metal` and `qsa.metal` (the `qwen4exp` sparse-attention indexer) for the hybrid engine; `ops.metal` and `project_mpp.metal` for the general engine, plus the keep-alive kernel) |
| `src/tensor/`, `src/loader/` | Tensors; safetensors and GGUF parsing |
| `src/hybrid/` | The engine the apps run: Qwen3.5-family hybrids, Flint, Spark, Inkling 2, LFM3, Qwen3.8-Flash-Next and Qwen4-35B-A3B ([models.md](models.md)): memory planner, forward pass, sessions, drafters, and the output grammars (`grammar.rs` for JSON Schema and the matcher, `gbnf.rs` for llama.cpp's grammar text). `qwen4exp` (Qwen3.8-Flash-Next and Qwen4-35B-A3B): hyper-connection layer stack and MTP block in `engine/qwen4exp.rs`, sparse-attention indexer in `engine/qsa.rs`, n-gram embedding table in `ple.rs`, expert streaming in `stream.rs`; kernel parity in `hc_tests.rs`, `qsa_tests.rs` and `iq_tests.rs`. Inkling 2: looped layer stack in `engine/inkling.rs`, kernel parity in `inkling_tests.rs` |
| `src/diffusion/` | Qwen-Image-2.1 drawing and editing: transformer, VAE decoder and encoder (`vae_encoder.rs`), text-encoder and vision-tower glue, staged pipeline (kernels in `diffusion.metal`, `diffusion_vae.metal`; compiled only for image runs) |
| `src/vision/`, `src/tokenizer/` | Qwen3-VL, LFM3-VL and Inkling 2 (`inkling.rs`) image encoders (from a GGUF projector; Qwen DeepStack from safetensors), the LFM3-Audio speech encoder (`lfm3a.rs`) and its WAV and mel front end (`audio.rs`). LFM3-Omni is not loaded ([models.md](models.md#lfm3-omni)). Tokenizers |
| `src/model/`, `src/ops/`, `src/nn/`, `src/generation.rs`, `src/sampling.rs`, `src/quantization.rs`, `src/reference/` | The general transformer engine (Qwen2.5/3, Granite, OLMo 2, LFM2) and its CPU test oracles. Built only with `--features legacy-engine` |
| `src/bin/` | `ferrum-cli` (also `ferrum-cli image`), `ferrum-server` (the Responses API in `responses.rs`, image routes in `images.rs`, form uploads in `multipart.rs`), `ferrum-tui` (Image tab in `imagetab.rs`, the chat tool in `imagetool.rs`, Audio tab in `audiotab.rs`) |
| `tests/`, `benches/`, `examples/` | Integration tests and Criterion benchmarks (all general-engine, so they need the feature), `examples/hybrid_*` probes for the hybrid engine |
| `tools/` | Optional Python scripts that compare against Transformers, MLX and llama.cpp, `tools/llama_dump` (a llama.cpp program that writes every named activation of one forward, for `hybrid_layer_check`; `--shard PATH` loads an extra GGUF shard such as Qwen4's engram table), `tools/imgref` (diffusers reference dumps for image generation), and `check_links.py` (run by CI) |

## Building

```sh
cargo build --release
cargo build --release --features legacy-engine   # also the general engine
```

The general engine (`ferrum run`, `smoke`, `transformer-smoke`, `profile`, the integration tests in `tests/`, `benches/` and the non-hybrid examples) is behind the `legacy-engine` feature, off by default. The TUI, server and CLI don't use it.

`.cargo/config.toml` sets `MACOSX_DEPLOYMENT_TARGET=15.0` because the Metal compile options Ferrum uses need macOS 15. The release profile keeps build-time proc-macro dylibs unstripped, because macOS 27's dyld rejects some stripped ones ([Phase 1 results](history/phase1-results.md) has the details).

Pushing a tag `vX.Y.Z` that matches the version in `Cargo.toml` runs [`release.yml`](../.github/workflows/release.yml): it builds the release binaries on a hosted Apple Silicon runner, packs them with the licenses and attaches the archive and its SHA-256 to a GitHub release. Cut tags from `main`. The workflow has not run yet.

## Developer subcommands

```sh
cargo run --release -- info                # Metal device and compiler capabilities

# General engine only (--features legacy-engine)
cargo run --release --features legacy-engine -- smoke   # Quick GPU sanity check against CPU references
cargo run --release --features legacy-engine -- transformer-smoke

# Generate text from a local checkpoint with the general engine
cargo run --release --features legacy-engine -- run --model /path/to/Qwen2.5-0.5B-Instruct \
  --prompt 'Hello!' --max-new-tokens 32 --temperature 0 --warmup

# Same, with per-operation timing
cargo run --release --features legacy-engine -- profile --model /path/to/Qwen2.5-0.5B-Instruct \
  --prompt 'Hello!' --max-new-tokens 8 --temperature 0 --warmup

# Generation on the hybrid engine: one user turn through the GGUF's chat template,
# or plain completion with --raw
cargo run --release -- hybrid --model /path/to/model.gguf --raw --prompt 'The capital of France is'
```

- Point `--model` at a checkpoint directory with its config, tokenizer and weights, or at a GGUF file.
- Use `--raw` for plain completion prompts (OLMo 2 has no official chat template).
- `profile` also prints machine-readable `SUMMARY` and per-operation records.
- `FERRUM_BATCH_LIMIT=1` gives cleaner per-kernel timings but changes how work is executed, so leave it unset when you measure throughput.
- `FERRUM_NATIVE_MATMUL=0` switches to a slower diagnostic matrix-multiply fallback.
- `FERRUM_GPU_SHARE=N` makes the front ends pace generation to N% of the GPU's time ([server.md](server.md#sharing-the-gpu)). The `ferrum` developer binary, the examples and the TUI's benchmarks never pace.
- `FERRUM_HYBRID_PROFILE=1` prints per-kernel timings from `ferrum hybrid`; `FERRUM_HYBRID_DUMP=1` prints the sum of each intermediate tensor and `FERRUM_HYBRID_DUMP_DIR=DIR` writes each one whole under llama.cpp's name (for `hybrid_layer_check`), and `FERRUM_HYBRID_REFERENCE_ATTENTION=1` / `FERRUM_HYBRID_SIMD_ATTENTION=1` force the reference and simdgroup attention kernels for A/B checks.
- `FERRUM_KV_CACHE=q8` makes every tool and front end default to the 8-bit K/V cache (an explicit `--kv-cache` or TUI setting wins).
- `FERRUM_EARLY_COMMIT=N` commits each execution's first command buffer after N kernels (default 32) without waiting, so the GPU starts while the CPU encodes the rest of the step. `0` restores one command buffer per step. Worth about 2–3% decode on the 35B MoE; neutral on the dense 27B.
- Streamed experts (Qwen3.8-Flash-Next always; [architecture.md](architecture.md#the-hybrid-engine)): `FERRUM_STREAM_EXPERTS=1` streams any MoE model's experts, to compare against it loaded whole; `FERRUM_EXPERT_ARENA_GIB=N` sets the arena size (default: all the memory the plan leaves); `FERRUM_STREAM_THREADS=N` sets the I/O threads (default 6); `FERRUM_STREAM_AHEAD=0` turns read-ahead off; `FERRUM_HC_BF16=1` keeps the hyper-connection projections BF16 instead of Q8_0; `FERRUM_PLE_TABLE=FILE` reads the n-gram table from another GGUF (Qwen4's `engram/` Q8_0 copy) instead of the model's shards.
- `FERRUM_HYBRID_LEGACY_ATTENTION=1` restores the Phase 9 attention routing (simdgroup kernels for 2–15 query rows, unstaged TensorOps prompt attention) for A/B runs. It reads only an F16 cache.
- Native BF16 kernels need a capable Metal compiler and GPU, and `info` reports whether yours qualifies. Devices older than the M5 have not been validated.

## Testing

```sh
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test                              # hybrid engine, apps, Metal backend
cargo test --features legacy-engine     # adds the general engine and tests/
python3 tools/check_links.py            # relative links and #anchors in all markdown
```

The branch flow, the pre-PR checklist and the regression checks for large changes are in [AGENTS.md](../AGENTS.md).

GPU tests need a Mac with Metal. Tests that need real model weights are `#[ignore]`d by default:

```sh
# With Metal's API and shader validation layers
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --features legacy-engine --lib \
  --test correctness --test transformer --test runtime_optimization -- --test-threads=1

# Against a real local checkpoint
FERRUM_QWEN_MODEL=/path/to/checkpoint MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
  cargo test --release --features legacy-engine --test real_model -- --ignored --test-threads=1
```

### Probes and benchmarks

`hybrid_layer_check` requires nonempty coverage and matching shapes, finite values and the requested minimum cosine. Use a reference filter for the tensors emitted by both engines or explicitly exclude prefixes with `--skip`. Reference logits also require exact top-1 agreement, including in decode mode. `hybrid_spec_check` fails on greedy divergence, nonfinite verify or replay logits and top-1 disagreements.

```sh
cargo run --release --features legacy-engine --example qwen_probe -- /path/to/checkpoint --diagnostic-f32
python3 tools/check_phase4_probe.py
cargo bench --features legacy-engine --bench runtime -- --noplot
```

The `examples/hybrid_*` programs measure the hybrid engine: `hybrid_bench` (prefill and decode), `hybrid_kld` (KL divergence against llama.cpp logits; `FERRUM_KLD_ROWS=N` forwards N rows at a time, 1 for the decode attention path and 8 for verify), `hybrid_spec` (speculative decoding, `--depth N --filler FILE` for long context, `--sweep 0,4,8,15` for draft-tree budgets), `hybrid_verify_cost` (verify cost against block width), `hybrid_tree_check` (draft-tree verify and path commit against plain decoding and a chain, with oracle trees), `hybrid_tree_cost` (tree verify and commit cost against a chain's), `hybrid_mtp_tree_check` (best-first MTP trees against MTP's own chain, logit for logit), `hybrid_attention` and `hybrid_prefill_attention` (attention kernels alone, per query width and K/V format), `hybrid_plan` (memory plan per K/V format), `hybrid_needle` (long-context retrieval), `hybrid_session_check` (greedy output after cache reuse, snapshot rewinds and a pinned checkpoint against a fresh session), `hybrid_chat_reuse` (how much of each turn of a scripted chat with a tool round, `--image` for a picture, comes from the cache; `--strict N` fails when a turn reuses more than N tokens less than it could), `hybrid_image_turns` (an image chat with one new picture per turn: reused tokens, encode time and time to first token per turn, and a reply hash to compare builds), `hybrid_vision_parity` (an image's projector rows against a llama.cpp `MTMD_DEBUG_EMBEDDINGS` dump), `hybrid_audio_check` (an LFM3-Audio clip's encoder rows against a llama.cpp dump; `--memory` for the planner's projector budget against Metal's allocations), `hybrid_session_disk` (a session saved to disk and loaded into a reloaded runtime: identical output, reuse, save and load time against prefill, bytes written), `hybrid_layer_check` (each activation of one forward against a `tools/llama_dump` reference, in evaluation order, to find the first operation that disagrees; `--decode N` compares the last N rows decoded one at a time) and `hybrid_qsa_check` (a `qwen4exp` prompt past 2,051 tokens fed in chunks, token by token and across the dense limit must give the same logits, and a session resumed from a checkpoint the same greedy tokens).

The chat runtime has one end-to-end test on a real model (`src/hybrid/e2e_tests.rs`): a greedy reply repeats itself from the cache, a `logit_bias` ban changes it, a schema-constrained reply parses, and a forced tool call is made. It takes a few seconds:

```sh
FERRUM_TEST_MODEL=/path/to/model.gguf cargo test --release --lib e2e -- --ignored
```

To check that a drafter (or a kernel change) keeps plain decoding's answers, run the benchmark's `≈` answer check headless. It asks the 30 bundled math questions with and without the drafter and fails if the drafter loses any correct baseline answer or the result lengths differ:

```sh
FERRUM_CHECK_MODEL=/path/to/model.gguf FERRUM_CHECK_DRAFTER=/path/to/drafter \
  FERRUM_CHECK_DEPTH=4 cargo test --release --bin ferrum-tui -- --ignored --nocapture keeps_its_answers
```

`FERRUM_CHECK_DRAFTER=mtp` uses the model's MTP head, `FERRUM_CHECK_DRAFTER=lookup` prompt lookup, and `FERRUM_CHECK_QUANT=q8_0` loads the drafter in 8 bits. On a dense 27B each pass takes about 15 minutes.

The agent benchmark's tasks can be checked without a model as well. This clones all ten (it needs the network) into a temporary folder and checks, in the sandbox, that each fails as checked out and passes with its real fix:

```sh
cargo test --release --bin ferrum-tui -- --ignored --nocapture tasks_fail_before
```

Python is only used by the optional comparison tools. To set up the reference environment:

```sh
python3 -m venv .venv-reference
.venv-reference/bin/pip install -r tools/reference-requirements.txt
```

## Using Ferrum as a library

The `ferrum` crate exposes GPU tensors (F32/F16/BF16), tensor operations, safetensors and GGUF loading, quantized matrices, both engines and text generation.

```rust
use ferrum::{DType, MetalDevice, Result, Tensor};

fn example() -> Result<()> {
    let device = MetalDevice::new()?;
    let x = Tensor::from_f32(&device, [2, 2], DType::F32, &[1., 2., 3., 4.])?;
    let y = device.add(&x, &x)?;
    assert_eq!(y.tensor.to_f32(), vec![2., 4., 6., 8.]);
    Ok(())
}
```

From the caller's side, tensor operations are synchronous. Model forward passes batch GPU work internally and only publish results after the GPU has finished.

**Safety.** The crate is `#![deny(unsafe_code)]` except for `src/metal`, which contains six small `unsafe` blocks for Objective-C FFI and shared-memory mapping, each with a written justification. Bounds checks, completion tracking and resource retention keep safe Rust callers safe. The remaining trust boundary is shader indexing and driver behaviour. Tensor handles use `Rc` and are deliberately not `Send`/`Sync`. See [architecture.md](architecture.md).

## Measurement hygiene

Background macOS work (Spotlight indexing, `dasd`) skews GPU benchmarks. `scripts/phase7a_cpu_preflight.py` checks for that before a run. When a known-noisy process won't settle, set `PHASE7A_PREFLIGHT_IGNORE=dasd`.
