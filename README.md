# Ferrum

[![CI](https://github.com/austinwells-dev/ferrum/actions/workflows/ci.yml/badge.svg)](https://github.com/austinwells-dev/ferrum/actions/workflows/ci.yml)
![Platform: Apple Silicon](https://img.shields.io/badge/platform-Apple%20Silicon-black)
![Rust 1.96+](https://img.shields.io/badge/rust-1.96%2B-orange)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)

![ferrum-tui demo](docs/media/ferrum-tui.gif)

**A from-scratch LLM inference engine for Apple Silicon, written in Rust with hand-written Metal kernels.**

Ferrum runs 27B–35B language models on a 32 GB Mac, at llama.cpp's speed on the same GGUF files and well ahead of it with speculative decoding. It has no runtime dependency on MLX, llama.cpp, PyTorch, Python or Apple's MPS. Every kernel, from the quantized matrix multiplies to Gated DeltaNet linear attention and speculative-decoding verification, is its own Metal Shading Language code, driven from safe Rust.

You give it a model file and then either chat in the terminal, use the full-screen TUI (chat, a sandboxed coding agent, and a benchmarking tool), or run a local server that speaks the **OpenAI** and **Anthropic** APIs, so existing clients and coding agents work with it unchanged.

> **Narrow checks, not a stability promise.** These run in the apps. Each was validated on the files named in [docs/models.md](docs/models.md), and the gaps there are still open. Which branch the commit is on does not close them.
> - **MLX checkpoints.** MLX 4-bit Qwen3.5-family checkpoint directories load, but only the 27B is validated.
> - **KFlash (`--draft-tree auto`).** Speculative decoding ported from [Kapitsa](https://github.com/nace-ai/kapitsa) (Nace AI): learned draft-tree budgets and 16-row DFlash2 blocks. It keeps the same tokens as plain sampling for a given seed (near-tie flips remain under default kernels; [models.md](docs/models.md#kflash)).
> - **Parallel requests (`--parallel N`).** The server serves up to 8 conversations at once, each keeping its own cache, so concurrent users or agents don't evict each other and re-run long prompts. A request can also lower an image's token budget below `--image-tokens` ([per-request image sizes](docs/server.md#image-size-per-request)). Slots take turns on the GPU.
> - **Image generation.** Qwen-Image-2.1-Turbo drawing and editing in the CLI, server and TUI, and the TUI tools `generate_image` and `view_image`.
> - **LFM3.** LiquidAI LFM3-1.7B text, LFM3-VL-2B still images and LFM3-Audio-2B speech input (WAV). LFM3-Omni is not supported.
> - **Inkling 2 Mini.** Thinking Machines' looped MoE, text and still images, from Unsloth's UD-Q4_K_XL GGUF. Unsloth's DSpark drafter speeds decoding up 1.12×; prompt lookup does not pay on it.

## Highlights

- **Competitive with llama.cpp on the same files.** Against llama.cpp build 11669 on an M5: 10–12% faster prefill and 2–6% faster decode on a dense 27B model; on a 35B mixture-of-experts, 3–5% faster decode and 2–7% slower prefill. [Numbers below](#performance).
- **Lossless speculative decoding, up to 3.3× faster.** Supports MTP heads, DFlash/DFlash2 and DSpark drafters, and model-free prompt lookup. Every drafter model can draft trees of guesses (`--draft-tree N`) that the model checks in one pass. With KFlash (`--draft-tree auto`, from Kapitsa; [gaps](docs/models.md#kflash)), each step checks as many guesses as are expected to pay off, learned on your Mac. The acceptance rule keeps the same tokens as plain decoding, sampled output included, for the same seed. Default kernels can still flip a near-tie; that showed up on KFlash at T 0.6 and on wide verifies of Flint and Qwen3.8 ([models.md](docs/models.md#kflash)). On the dense 27B, Ferrum checks 8 drafted tokens for 1.4× the cost of one token, where llama.cpp pays 1.8×, so DFlash2 and DSpark blocks run 1.6–2.7× faster than in llama.cpp.
- **Plans memory before loading weights.** Every buffer is predicted from GGUF metadata, and Ferrum picks the largest context that fits: 101K tokens for the 27B model (190K with the optional 8-bit KV cache, `--kv-cache q8`), the full 262K for the 35B MoE. Predictions match Metal's own accounting to within a few MiB.
- **Matches llama.cpp's output.** Mean KL divergence against llama.cpp's own logits is 1.2×10⁻⁴ on the 27B model, with the same top token at 99.5% of positions.
- **Drop-in server.** OpenAI `/v1/chat/completions` and `/v1/responses`, Anthropic `/v1/messages`, tool calls, JSON-schema and GBNF-constrained replies, reasoning controls, image input, and conversation caching that only processes the new suffix of each request.
- **Plays nicely with the rest of the Mac.** `--gpu-share 50` (or the TUI's *GPU share* setting) paces generation so video and the desktop stay smooth while a model runs ([server guide](docs/server.md#sharing-the-gpu)).
- **Coding agent in a sandbox.** The TUI's agent can edit a project, run commands and fetch pages inside a macOS Seatbelt profile that can only write to that project.

## Install

**You need** an Apple Silicon Mac, the [Rust toolchain](https://rustup.rs) (1.96 or newer) and Apple's Command Line Tools (`xcode-select --install`). Xcode is not required, because shaders are compiled at runtime.

```sh
git clone https://github.com/austinwells-dev/ferrum.git
cd ferrum
cargo install --path .
```

This builds an optimized release and puts four binaries on your `PATH` (in `~/.cargo/bin`):

| Binary | What it is |
|---|---|
| `ferrum-tui` | Full-screen launcher: chat, coding agent, server and benchmarks |
| `ferrum-cli` | Plain terminal chat |
| `ferrum-server` | OpenAI- and Anthropic-compatible HTTP server |
| `ferrum` | Developer tool: device info and a one-shot hybrid-engine runner (smoke tests and the small-model runner need `--features legacy-engine`) |

If you'd rather not install, `cargo build --release` puts the same binaries in `target/release/`.

**Prebuilt binaries.** Tagged versions have a `ferrum-vX.Y.Z-aarch64-apple-darwin.tar.gz` on the [releases page](https://github.com/austinwells-dev/ferrum/releases) with the same four binaries (none has been published yet). They are not signed or notarized, so fetch the archive with `curl -LO` rather than a browser, or clear the quarantine afterwards with `xattr -dr com.apple.quarantine ferrum-*`.

## Get a model

Ferrum never downloads anything, so you provide the model files. The main engine (used by `ferrum-cli`, `ferrum-server` and the TUI) runs **Qwen3.5-family GGUF** models. These two are validated end to end on a 32 GB Mac:

| Model | Hugging Face repo | File | Size |
|---|---|---|---|
| Swift 1.5 (Qwen3.8-27B, dense) | [`ukisai/Swift-1.5-Qwen3.8-27B-GGUF`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF) | `Swift-1.5-Qwen3.8-27B-Q4_K_M.gguf` | 17.4 GB |
| Tiel-Coder 35B-A3B (MoE, 3B active) | [`peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP`](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP) | `Tiel-Coder-35B-A3B-MTP-UD-IQ4_XS.gguf` | 18.1 GB |

```sh
# Needs the Hugging Face CLI (pip install -U huggingface_hub)
hf download peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP \
  Tiel-Coder-35B-A3B-MTP-UD-IQ4_XS.gguf --local-dir ~/models
```

**Qwen3.8-Flash-Next is supported.** The Q2_0 pack loads in the CLI, server and TUI, with its experts streamed from the SSD: 16.8–18.4 tok/s decode and 232–315 tok/s prefill on a 32 GB M5, and 26.5 tok/s (1.42×) with a DFlash2 drafter in the TUI chat benchmark. Its sparse-attention indexer selects past 2,051 tokens as llama.cpp's does; on this pack that is checked for consistency, not against llama.cpp ([details](docs/models.md#qwen38-flash-next)).

**Qwen4-35B-A3B is supported** (Unsloth's UD-IQ4_XS, text and still images, the same `qwen4exp` architecture, whole in memory with its n-gram table read from the SSD): 771.6 tok/s prefill and 38.5 tok/s decode on a 32 GB M5 against `llama-bench`'s 730.5 and 36.5, KLD 0.012 against llama.cpp's Metal output, and 48.0 tok/s (about 1.3×) with its own MTP block ([details](docs/models.md#qwen4-35b-a3b)).

**Also supported, with the gaps in [models.md](docs/models.md):** Flint (unsloth, 49 layers, 256 experts, sliding windows and sinks), Spark-X2.6-4B (XHToken, dense, sliding windows and per-head gates), Inkling 2 Mini (Thinking Machines: a looped MoE with attention over depth; text and still images) and LFM3 (LiquidAI: LFM3-1.7B text, LFM3-VL-2B still images and LFM3-Audio-2B speech input). One quant each of Flint, Spark and Inkling is validated. LFM3's checks are in [models.md](docs/models.md#lfm3-17b), [models.md](docs/models.md#lfm3-vl-2b) and [models.md](docs/models.md#lfm3-audio-2b). LFM3-Omni is not supported.

| Model | Hugging Face repo | File | Size |
|---|---|---|---|
| Flint Preview (MoE) | [`unsloth/flint-GGUF`](https://huggingface.co/unsloth/flint-GGUF) | `flint-UD-Q3_K_XL.gguf` | 18.5 GB |
| Qwen3.8-Flash-Next (MoE, experts streamed) | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf` and `-00002-of-00002.gguf` | 37.6 + 28.8 GB |
| Qwen4-35B-A3B (MoE, n-gram table on SSD) | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, `-00002-of-00002.gguf` and `mmproj-F16.gguf` | 20.5 + 11.5 GB + 899 MB |
| Spark-X2.6-4B (dense) | [`XHToken/Spark-X2.6-4B-GGUF`](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF) | `Spark-X2.6-4B-Q4_K_M.gguf` | 3.5 GB |
| Inkling 2 Mini (looped MoE, still images) | [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | `Inkling-2-Mini-UD-Q4_K_XL.gguf` and `mmproj-F16.gguf` | 17.6 GB + 639 MB |
| LFM3-1.7B (text) | [`LiquidAI/LFM3-1.7B-GGUF`](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) | `LFM3-1.7B-Q4_K_M.gguf` | 1.1 GB |
| LFM3-VL-2B (still images) | [`LiquidAI/LFM3-VL-2B-GGUF`](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF) | `LFM3-VL-2B-Q4_K_M.gguf` and `mmproj-LFM3-VL-2B-Q8_0.gguf` | 1.1 GB + 194 MB |
| LFM3-Audio-2B (speech input) | [`LiquidAI/LFM3-Audio-2B-GGUF`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF) | `LFM3-Audio-2B-Q4_K_M.gguf` and `mmproj-LFM3-Audio-2B-Q8_0.gguf` | 1.1 GB + 304 MB |

```sh
hf download unsloth/flint-GGUF flint-UD-Q3_K_XL.gguf --local-dir ~/models
```

**MLX checkpoints** (one dense 27B file checked; [gaps](docs/models.md#mlx-4-bit-checkpoints)). A directory holding an MLX affine 4-bit (group 64) conversion of a dense Qwen3.5-family model loads directly: `config.json`, `model*.safetensors`, `tokenizer.json` and `chat_template.jinja`. The validated one is the Qwen3.8-27B 4-bit conversion that Kapitsa downloads (`kapitsa serve --model 27b`, LM Studio's community quant), together with the DFlash2 drafter stored beside it:

```sh
ferrum-server --model ~/.cache/kapitsa/models/qwen3.8-27b-4bit \
  --draft ~/.cache/kapitsa/models/qwen3.8-27b-4bit/dflash2 --draft-tree auto
```

The MoE model is the better place to start because it decodes at about 40 tok/s. The TUI finds models on its own in `~/models`, `~/Downloads`, the Hugging Face cache and LM Studio's folder, and greys out any file Ferrum can't run, with the reason.

## Quick start

```sh
# Full-screen launcher (try: alias ferrum=ferrum-tui)
ferrum-tui

# Chat in the terminal
ferrum-cli --model ~/models/Tiel-Coder-35B-A3B-MTP-UD-IQ4_XS.gguf

# Serve at http://127.0.0.1:8080/v1
ferrum-server --model ~/models/Tiel-Coder-35B-A3B-MTP-UD-IQ4_XS.gguf
```

Once the server is running, any OpenAI or Anthropic client can talk to it:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Write a haiku about Rust."}]}'
```

To make generation faster, add a drafter. `--draft mtp` uses the prediction head inside the GGUF and needs no extra download. On the dense 27B GGUF a DFlash2 drafter with a fixed draft tree is faster still: `--draft <dir> --draft-tree 15`. On the Q4_K_XL file, `--draft-tree auto` is 3–5% behind that tree ([KFlash](docs/models.md#kflash)). On the MoE, keep chains: MTP reaches 1.47× plain decoding on Tiel-Coder, and a DFlash2 drafter is slightly faster (1.52× with `incoai/Qwen3.6-35B-A3B-DFlash2`; `jzinno/Ornith-1.5-35B-A3B-DFlash2` also works). See [speculative decoding](docs/server.md#speculative-decoding).

## The TUI

`ferrum-tui` opens on a home screen with eight sections:

- **Chat.** Streaming markdown, a separate reasoning view, file and image attachments, optional agent tools (including `view_image`, so the model can open an image file itself, and `generate_image`, which can show the model the picture it just drew), and `/new` and `/resume` for saved sessions.
- **Agents.** A local coding agent that works in a project folder. It can read, grep, edit, run commands and checks, search the web (DuckDuckGo, SearXNG, Brave or your own endpoint), load `SKILL.md` skills from the project and keep a plan, all inside a Seatbelt sandbox and with an approval mode you choose.
- **Serve.** Starts `ferrum-server` and shows its endpoint, health and live log.
- **Benchmark.** Finds the fastest drafter, draft depth and draft tree (including KFlash) for a model on *your* Mac. It checks that every candidate's output matches plain decoding, and that a drafter whose output drifts late still answers the same questions right, then saves the winner as a favorite. Switched to *intelligence*, it scores the model instead: math, knowledge, instruction-following and code-reading questions, plus tool calling, long-context recall and writing code that must pass tests. Switched to *agent*, the coding agent fixes ten real bugs from open-source repos, and the tab counts the fixes that pass the projects' tests and the tokens they cost, and compares saved results across models and settings.
- **Models.** Every GGUF found on this Mac in one table: quant, size, architecture, context, vision or audio support, matching drafters and its best measured results. Files Ferrum can't run stay listed with the reason.
- **Image.** Draws and edits pictures with Qwen-Image-2.1 ([gaps](docs/models.md#image-generation)).
- **Audio.** Transcribes a WAV clip or a recording with LFM3-Audio, or answers a question about it ([limits](docs/models.md#lfm3-audio-2b)). LFM3-Omni is not this model.
- **Settings.** Model folders, favorites, the web search provider and startup options.

Setups (model, sampling, drafter) are saved as favorites. The [TUI guide](docs/tui.md) covers the agent tools, the sandbox, context management and the speed and intelligence benchmarks in detail.

## Performance

These are measured on a 32 GB Apple M5 in October 2026, with Ferrum and llama.cpp (build 11669, Homebrew 0.7.0) running the same GGUF file: Ferrum's `hybrid_bench` against `llama-bench`, two interleaved rounds each, best round shown. A laptop's heat moves these by about ±5% from run to run. Units are tokens per second (higher is better): **pp** is prompt processing (prefill) and **tg** is text generation (decode).

| Benchmark (tok/s) | Ferrum | llama.cpp |
|---|---|---|
| Swift 27B pp512 / pp8192 | **175.9 / 166.7** | 159.7 / 148.3 |
| Swift 27B tg at empty / 32K context | **7.53 / 6.16** | 7.09 / 6.02 |
| Tiel 35B-A3B pp512 / pp16384 | 920 / 683 | **941 / 730** |
| Tiel 35B-A3B tg at empty / 32K context | **42.8 / 31.0** | 40.6 / 29.7 |

**Inkling 2 Mini** (November 2026, same Mac, `Inkling-2-Mini-UD-Q4_K_XL.gguf`, against `llama-bench` from Unsloth's llama.cpp build `b12568-mix-8eebad4`, which this file needs; two interleaved rounds, best shown; llama.cpp's 64K run is from the [earlier record](docs/measurements/inkling2/README.md#long-context); [record](docs/measurements/inkling2/speed-2026-11-21/vs-llama-abab.txt)):

| Benchmark (tok/s) | Ferrum | llama.cpp |
|---|---|---|
| Inkling 2 Mini pp512 / pp2048 | **579.6 / 550.8** | 258.9 / 222.0 |
| Inkling 2 Mini tg128 | **24.5** | 23.1 |
| Inkling 2 Mini pp512 / tg at 16K context | **457.3 / 21.6** | 126.9 / 19.7 |
| Inkling 2 Mini pp512 / tg at 64K context | **329.0 / 17.0** | out of memory |

**With speculative decoding** (8 chat prompts × 128 tokens through each server, greedy; llama.cpp's drafters converted to Q8_0 GGUF, Ferrum's quantized to Q4_0 at load):

| Setup (tok/s) | Ferrum | llama.cpp |
|---|---|---|
| Swift, no speculation | 7.04 | 6.95 |
| Swift + MTP (3 drafts) | 11.91 | **13.12** |
| Swift + `z-lab/Qwen3.8-27B-DFlash2` | **18.04** | 11.43 |
| Swift + `RedHatAI/Qwen3.8-27B-speculator.dspark` | **16.62** | 6.07 |
| Tiel, no speculation | 41.75 | 40.25 |
| Tiel + `jzinno/Ornith-1.5-35B-A3B-DFlash2` (2 drafts) | **60.85** | 54.67 |

Both engines accept the same share of drafts (within two points), so the differences are the cost of verifying them. One forward of 9 rows (8 drafts) costs Ferrum 1.36× a decode step and llama.cpp 1.82×; 17 rows cost 2.42× and 3.69×. At MTP's 4 rows llama.cpp is cheaper, 1.17× against Ferrum's 1.31×.

**Against Kapitsa** (KFlash port, October 2026). Same 4 chat prompts through each server, Qwen3.8-27B with its DFlash2 drafter, one slot. Kapitsa 0.2.16 runs its defaults; Ferrum runs `--draft-tree auto`.

| Setup (tok/s) | Greedy | T 0.6 |
|---|---|---|
| Kapitsa (MLX 4-bit) | **22.3–31.3** | **22.3–25.8** |
| Ferrum, the same MLX 4-bit checkpoint | 18.1–26.9 | 17.8–21.5 |
| Ferrum, Q4_K_XL GGUF | 14.6–19.0 | 12.7–17.5 |
| Plain decoding, Kapitsa / Ferrum (MLX) | 7.66–7.72 / 7.42–7.84 | |

On MLX, Ferrum reaches 82–91% of Kapitsa greedy and 75–93% at T 0.6. Kapitsa drafts and builds its trees on the GPU, while Ferrum builds them on the CPU. The [Phase 11 journal](docs/history/phase11-journal.md) breaks the gap down.

Accuracy is measured as KL divergence over llama-perplexity's text chunks: on Swift, Ferrum matches llama.cpp to a mean KLD of 1.2×10⁻⁴ (99.5% same top token); on Tiel, both are about as close to a high-precision Ferrum reference (0.0074 for Ferrum, 0.0068 for llama.cpp). Small models (under 1B) ran at 0.6–1.0× llama.cpp's speed when last measured (Phase 7), because fixed per-kernel overhead dominates at that size. Full methodology and raw logs are in the [engineering journals](docs/README.md) and [docs/measurements/verification-2026-10](docs/measurements/verification-2026-10/README.md).

## How it works

```mermaid
flowchart TD
    subgraph Front ends
        TUI[ferrum-tui] --> SRV[ferrum-server]
        TUI --> RT
        CLI[ferrum-cli] --> RT
        SRV --> RT[hybrid::runtime<br/>chat template, tool calls, prefix cache]
    end
    RT --> SES[hybrid::session<br/>sampling, speculative loop, state snapshots]
    SES --> ENG[hybrid::engine<br/>DeltaNet + attention forward pass]
    SES --> DRF[hybrid::draft / mtp<br/>DFlash, DSpark, MTP drafters]
    PLAN[hybrid::plan<br/>memory planner] -.sizes.-> ENG
    ENG --> MTL
    DRF --> MTL
    VIS[vision<br/>Qwen3-VL, LFM3-VL, Inkling 2, LFM3-Audio] --> MTL
    MTL[metal backend<br/>command batching, residency, the library's only unsafe code] --> SH[(7.5K lines of MSL kernels)]
```

Some of the engineering choices:

- **Quantized weights stay in their GGML block format** and are read straight into Metal buffers. Decode uses GEMV kernels tuned per quant type; prefill dequantizes tiles to F16 and runs on the M5's TensorOps matrix units with F32 accumulation.
- **Nothing allocates after load.** KV cache, recurrent DeltaNet state and all scratch are sized by the planner once. Prefill is chunked with flash-style attention, so no activation grows with the square of the sequence length.
- **Conversation caching for hybrid models.** Linear-attention state can't be rewound like a KV cache, and a sliding-window cache overwrites its oldest rows, so the session keeps snapshots of both, including one where the latest reply starts (chat templates rewrite past replies there). A request that extends the previous conversation only processes what is new or rewritten. The TUI also keeps each chat's cache on disk when the model is unloaded or the chat is closed: a 52k-token chat on the 27B loads in 0.9 s instead of 410 s of prefill ([measurements](docs/measurements/session-cache/README.md)).
- **Speculative verification is cheap.** Batched GEMV handles 2–3 rows and a narrow 16×64 TensorOps tile handles 4–32 rows. A 16-row verify on the 27B used to cost 3.5× a single-token step and now costs 1.5×.
- **Safety boundary.** The library is `#![deny(unsafe_code)]` everywhere except the Metal backend, where six small, documented `unsafe` blocks do FFI and shared-memory mapping. Tensors are immutable once published, and command completion is checked before any result is readable.

The design is covered in [docs/architecture.md](docs/architecture.md). How it was built, including the experiments that failed, is in the [phase journals](docs/README.md#engineering-journals).

## Other supported models

The developer binary `ferrum run` has a second, general transformer engine that runs smaller checkpoints. None of the apps use it, so it is behind a cargo feature that is off by default; install with `cargo install --path . --features legacy-engine` to get it. Each checkpoint was validated against reference logits:

| Family | Validated checkpoints |
|---|---|
| Qwen2.5 | 0.5B-Instruct (BF16, Q4_K_M GGUF) |
| Qwen3 | 0.6B and 1.7B (BF16), 0.6B Q8_0 GGUF |
| IBM Granite 4 / Granite MoE | 4.0 350M, 3.1 1B-A400M (BF16) |
| AllenAI OLMo 2 | 0425 1B (F32) |
| LiquidAI LFM2.5 | 230M (BF16), 8B-A1B hybrid MoE (BF16, Q4_K_M GGUF) |

```sh
ferrum run --model ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/<rev> \
  --prompt 'Hello!' --max-new-tokens 32 --temperature 0
```

Weight formats: safetensors (F32/F16/BF16), GGUF Q4/Q5/Q6/Q8 including K-quants and IQ4_XS/IQ3_XXS/IQ3_S/IQ2_S, and MLX affine Q4.

## Documentation

| Guide | Contents |
|---|---|
| [Server](docs/server.md) | Endpoints, thinking controls, caching, streaming, vision, audio, speculative decoding, image generation, flags |
| [TUI](docs/tui.md) | Chat, the coding agent and its sandbox, context optimisers, the speed and intelligence benchmarks |
| [Development](docs/development.md) | Building, testing (including Metal validation layers), profiling, using Ferrum as a library |
| [Architecture](docs/architecture.md) | Tensor and storage model, Metal backend, safety argument, the hybrid engine |
| [Vision](docs/vision.md) | How image and speech input is encoded and positioned |
| [Models](docs/models.md) | Flint, Qwen3.8-Flash-Next, Spark, Inkling 2 Mini, LFM3 (not Omni), MLX checkpoints, KFlash, parallel requests and image generation: what is checked and what is still open |
| [Journals](docs/README.md) | Phase-by-phase engineering log with measurements |
| [Contributing](AGENTS.md) | Branch and PR flow (topic → `experimental` → `main`), checks, docs and regression rules |

## Limitations

- Apple Silicon only. Everything was developed and measured on an M5; older chips should work but haven't been validated, and `ferrum info` reports what your GPU supports.
- Batch size 1. `ferrum-server --parallel N` serves up to 8 requests at once in separate sessions that take turns on the GPU, so their streams interleave but total throughput is that of one request.
- The server and TUI run Qwen3.5-family hybrids (GGUF, and dense MLX 4-bit checkpoints, one of which is checked), Qwen3.8-Flash-Next (the Q2_0 pack) and Qwen4-35B-A3B (UD-IQ4_XS, text and still images; MTP or DFlash2 chains, no draft trees), and Flint, Spark, Inkling 2 Mini (text and still images; DSpark and prompt-lookup speculation, chains only) and LFM3 text, still images and speech input. LFM3-Omni is not supported. Other architectures go through the developer runner, built with `--features legacy-engine`. Open gaps: [models.md](docs/models.md).
- Vision supports the Qwen3-VL projector, LFM3-VL and Inkling 2 still images. No video. LFM3-Audio hears WAV clips of up to 120 s each (also the TUI's Audio tab); it does not speak.
- Image generation and editing (`ferrum-cli image`, `ferrum-server --image-model` with `/v1/images/generations` and `/v1/images/edits`, the TUI Image tab, and the chat and agent tool `generate_image`) supports Qwen-Image-2.1-Turbo from safetensors, and the base model's transformer from GGUF; a new 1024² picture takes about 69 s ([server.md](docs/server.md#image-generation)). The base schedule has no guidance and is not checked against diffusers.
- No training and no language bindings.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option, except for the files adapted from [Kapitsa](https://github.com/nace-ai/kapitsa) (Nace AI), which stay Apache-2.0 only; [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) lists them. Model weights are not included and keep their own licenses.
