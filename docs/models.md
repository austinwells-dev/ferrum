# Models and features with open gaps

What the hybrid apps run besides the two Qwen3.5-family GGUFs in the [README](../README.md#get-a-model), and what is still unchecked. These are part of this tree. They are not a separate product, and they are not made stable by which branch the commit sits on. A later merge of `experimental` into `main` would not retire the gaps below.

Checked files, commands and numbers are in [experimental branch notes](history/experimental-branch-notes.md) (the old `docs/experimental.md`, kept as a record) and under [measurements](measurements/). This page does not add a Ferrum run. The LFM3-Omni keys are from the Hugging Face file viewer for the published `mmproj`, not from a load here.

How to call the server, the TUI and the encoders is in [server.md](server.md), [tui.md](tui.md) and [vision.md](vision.md). The layer geometry is in [architecture.md](architecture.md#the-hybrid-engine).

## Flint

`unsloth/flint-GGUF`, file `flint-UD-Q3_K_XL.gguf` (18.5 GB). `general.architecture = flint`. Tool calls use `<tool_call>NAME<arg_key>…</arg_key><arg_value>…</arg_value></tool_call>`, typed by the tool schema. The GGUF template has no thinking switch: the prompt ends in `<think>` or `<think></think>`.

```sh
hf download unsloth/flint-GGUF flint-UD-Q3_K_XL.gguf --local-dir ~/models
```

One quant is validated (tokenizer, a short greedy continuation, KLD against llama.cpp after Flint merged, and `hybrid_bench`). Other Flint files may use quant types the kernels do not cover; the TUI names the set when it refuses a file. There is no MTP or DFlash drafter. Prompt lookup works and is less exact once a verify is wide enough to use F16 TensorOps tiles: 4 of 8 greedy `hybrid_spec` prompts drifted, and `FERRUM_HYBRID_EXACT=1` left one near-tie. Expert routing refuses a selection bias or an `expert_weights_scale` other than 1.0. The legacy attention env vars reject this geometry. Sliding-window layers keep a ring of 1,088 rows, so only the 14 full-attention layers grow with context. Snapshots copy those rings; a rewind is not limited to whatever the live ring still holds.

Record: [experimental branch notes](history/experimental-branch-notes.md#what-works), and the October re-check in [verification-2026-10](measurements/verification-2026-10/README.md) (llama.cpp build 11669 cannot load `flint`).

## Qwen3.8-Flash-Next

Supported. `ferrum-cli`, `ferrum-server` and `ferrum-tui` load and run `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`, both shards `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf` and `-00002-of-00002.gguf` (37.6 + 28.8 GB). Load the first; the second must sit beside it. `general.architecture = qwen4exp`. The routed experts stay in the file and stream from the SSD. On a 32 GB M5 the measured decode was 16.8–18.4 tok/s and prefill 232–315 tok/s, ahead of Strata on that machine; a DFlash2 drafter reached 23.2 tok/s on a short raw prompt and 26.5 tok/s (1.42×) in the TUI chat benchmark.

The sparse-attention indexer runs as in llama.cpp (selection checked on Qwen4-35B-A3B, which shares it). On this pack, prompts past 2,051 tokens give the same logits fed in chunks or token by token, and a resumed session generates what a fresh one does ([record](measurements/qwen4/qsa-check-qwen38.txt)); there is no llama.cpp comparison past 2,051 tokens for it. Draft trees are refused. Chains can drift from plain decoding at near ties unless `FERRUM_HYBRID_EXACT=1`; drafters default to 2 drafts because each extra row reads more experts from the SSD. The separate MTP head does not load. Vision answers one test image and has no parity check against llama.cpp's `mtmd`. One quant (`Q2_0`) is validated.

Record: [experimental branch notes](history/experimental-branch-notes.md#qwen38-flash-next) and [measurements/qwen4exp](measurements/qwen4exp/).

## Qwen4-35B-A3B

Supported. [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), files `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` and `-00002-of-00002.gguf` (20.5 + 11.5 GB). Load the first; the second, beside it, holds the n-gram (engram) table, which is read from the SSD 16 rows per token and never loaded whole. `general.architecture = qwen4exp`, the Qwen3.8-Flash-Next architecture at hidden 2,048 with 40 layers. Its weights fit on a 32 GB Mac, so nothing else streams. `FERRUM_PLE_TABLE` points at the repo's `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` instead of the shard's IQ4_NL table.

Checked on this one quant, on a 32 GB M5, against llama.cpp `72a780e6a`:

- Tokenizer as llama.cpp's (no NFC). A 19-token prompt's 122 activations against `tools/llama_dump`: lowest cosine 0.9975 (MoE outputs of layers 32–36), the n-gram rows bit-identical, logits cosine 0.9996 and top-1 19/19 with the Q8_0 table ([record](measurements/qwen4/layer-check-19.txt)).
- With the original IQ4_NL table the same prompt matches 18 of 19 top tokens. The first large discrepancy is at layer 27, row 4. A close MoE routing decision selects expert 16 in Ferrum and 187 in llama.cpp Metal. Input drift and half-precision rounding both contribute. Substituting only that expert in a diagnostic run removes the layer 32 and 34 failures. Production routing remains unchanged ([router comparison](measurements/qwen4/router-parity.txt)).
- KLD against llama.cpp's Metal backend over 8 chunks of 512: mean 0.0124, same top token 96.3%, perplexity 5.896 against 5.889. llama.cpp's own CPU backend scores 0.0340 and 93.1% against the same base ([record](measurements/qwen4/kld-2026-12-04.txt)).
- Sparse attention past 2,051 tokens: the indexer's block choice matches llama.cpp's on 511.8 of 512 blocks on average at the first attention layer of a 3,000-token prompt, falling to 506.6 at the last as the layers' inputs drift ([record](measurements/qwen4/indexer-selection.txt)). Chunked, token-by-token and cross-the-limit feeding agree, and a session resumed at token 1,000 generates what a fresh one does ([record](measurements/qwen4/qsa-check-qwen4.txt)).
- MTP (`--draft mtp`): the GGUF's `blk.40` block, with its own hyper-connections and experts. Greedy output identical to plain decoding on `hybrid_spec`'s prompts. It drafts among the first 32,768 token ids by default (`--draft-vocab` overrides). With 2 drafts per step it accepts 2.15 tokens per pass and decodes at 48.0 tok/s on three chat prompts, about 1.3× plain decoding; llama.cpp's MTP on the same file accepts about 2.1 and runs at 32–34 tok/s ([record](measurements/qwen4/mtp-2026-12-04.txt)).
- DFlash2 (`--draft dflash2-Qwen4-35B-A3B-Q8_0.gguf`, from `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF`): loads, with causal attention inside the draft block as its `attention.causal` asks. Greedy output identical to plain decoding. It is slower than MTP: best 38.8 tok/s at 3 drafts, accepting 2.33 tokens per pass, against MTP's 46.0 in the same session; at 4 drafts and more the verify costs about twice as much. llama.cpp runs the same drafter at 2.34 tokens per pass and 39.6 tok/s ([record](measurements/qwen4/dflash2-2026-12-04.txt)). No DSpark or EAGLE drafter for Qwen4 was found.
- Images through `mmproj-F16.gguf` (a Qwen3-VL tower; put it beside the model or pass `--mmproj`): projector output against `llama-mtmd-cli`'s at cosine 0.99996 on a 512×512 picture and 0.99993 on a 2580×860 chart both scale to 990 tokens. A one-sentence description of the picture matches llama.cpp's reasoning word for word. Transparent pixels are shown on white, where llama.cpp drops alpha, so a translucent PNG embeds differently ([record](measurements/qwen4/vision-2026-12-04.txt)).
- AtomicChat's single-file `Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf` (refusals edited out of the weights) loads too: its n-gram table is Q4_1 inside the model file and its experts mix Q5_K and IQ4_XS layers, so they cannot stream: where they don't fit with the requested context (the server's `--parallel 2` at 32K), the model stays resident with a shorter context. 20.2 GiB resident, MTP greedy output identical to plain decoding, 45.5 tok/s with MTP against 31.3 without (on battery). Only load, memory and speculation were checked, not quality ([record](measurements/qwen4/uncensored-2026-12-04.txt)).
- Speed: prefill 771.6 tok/s at 512 tokens and decode 38.5 tok/s (best of an A-B-B-A run), against `llama-bench`'s 730.5 and 36.5 ([record](measurements/qwen4/speed-abba-2026-12-04.txt)).

Gaps: the MTP block attends densely, so drafts past 2,051 tokens are weaker than llama.cpp's (output is unaffected). Draft trees are refused (the n-gram rows of a tree node depend on its own path). Other quants are not validated. Single-token decode runs other kernels than a prompt forward, and near an expert-router tie it can pick another expert, so the feeding orders above agree to cosine 0.99 rather than 0.999.

## Spark-X2.6-4B

`XHToken/Spark-X2.6-4B-GGUF`, file `Spark-X2.6-4B-Q4_K_M.gguf` (3.5 GB). `general.architecture = spark2_5`. One quant is validated against llama.cpp build 11669 (tokenizer, greedy continuation, chat template, KLD). `Q8_0` should load and has not been run. The all-BF16 file is refused. Tool calls use Flint's `<arg_key>` / `<arg_value>` form; one weather-tool request through the server returned schema-typed arguments, and broader tool use is untested. No MTP, DFlash or DSpark drafter exists. Prompt lookup is lossless on the `hybrid_spec` prompts (1.13×).

Record: [experimental branch notes](history/experimental-branch-notes.md#spark-x26-4b).

## Inkling 2 Mini

[`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), file `Inkling-2-Mini-UD-Q4_K_XL.gguf` (17.6 GB) with `mmproj-F16.gguf` (639 MB) for images. `general.architecture = inkling2`. Q8_0 attention, NVFP4 experts. On a 32 GB M5 the automatic context is 177,408 tokens, or 137,728 with the projector loaded (trained: 1,048,576). Measured there: 579.6 tok/s prefill at 512 tokens (550.8 at 2,048) and 24.5 tok/s decode, against 258.9, 222.0 and 23.1 for the reference build's `llama-bench`; after 65,536 tokens, 329.0 and 17.0, where the reference runs out of memory ([record](measurements/inkling2/README.md#speed-work-21-november-later)).

```sh
hf download unsloth/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-Q4_K_XL.gguf mmproj-F16.gguf --local-dir ~/models/Inkling-2-Mini-GGUF
ferrum-cli --model ~/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf
```

The reference is Unsloth's llama.cpp build (`b12568-mix-8eebad4`, built from source); stock llama.cpp produces garbage on these files. Checked on this one quant:

- Greedy raw continuation identical to the reference.
- KLD against the reference's Metal backend over 8 chunks of 512: mean 0.0020, same top token 98.3%, perplexity 5.121 against 5.100. On the first two chunks, single-row decode and 8-row verify attention give 0.0022 against 0.0020 for the default 64-row forwards (`FERRUM_KLD_ROWS`). The reference's own CPU backend disagrees with its Metal backend (perplexity 5.76, KLD 0.23 from Ferrum), so it is not used.
- Memory prediction within 2 MiB; `hybrid_session_check` passes (prefix reuse and snapshot rewinds with the convolution state).
- Chat: reasoning splits from the answer, and one weather-tool request returned its call and then used the result. Effort is the template's level (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`; default 0.9). Level 0 alone does not stop the model reasoning: llama.cpp's greedy reply to the same prompt starts with the same thinking message. So with thinking off and no tools declared, Ferrum opens the reply as text and the model answers directly. With tools it adds nothing, as llama.cpp does: opened as text, the model never calls a tool. It may then reason briefly before the call.
- Speculation: two drafters verify chains, prompt lookup (`--draft lookup`) and Unsloth's DSpark GGUF (`--draft dspark-Inkling-2-Mini-Q8_0.gguf`, 2 drafts per step). `hybrid_spec_check` passes: speculative output equals greedy for 96 tokens, and a verify's logits sit within KL 3.2e-6 of decode's. `hybrid_session_check` passes with either drafter. DSpark pays: over `hybrid_spec`'s 8 prompts of 256 tokens, 27.2 tok/s against 24.3 without (1.12×), accepting 2.11 tokens per step. Four prompts leave greedy output; three at near-ties (top-2 margins up to 0.025) and one at 0.29, which is identical with `FERRUM_HYBRID_EXACT=1`: the verify tiles' F16 rounding, compounded over 48 visits. Lookup does not pay: 23.32 tok/s against 23.19, because a 4-row verify costs about 1.9 decode steps and lookup accepts 1.93 tokens per step.
- Images: the tower's output matches llama.cpp's `mtmd` to cosine 0.99999 on PNG input ([vision.md](vision.md#inkling-2)).

Gaps: the file has no MTP block, other drafters are refused, and draft trees are refused, as for LFM3. Experts do not stream, so the whole file must fit. Long contexts are checked by needle tests at 53,384 and 105,426 tokens, not by KLD. Other quants are not validated. JPEGs decode slightly differently from llama.cpp's stb_image, and an image over the token cap is scaled down with a resampler that rounds differently from the reference's (upstream Inkling never resizes). One image is capped at 1773 tokens (llama.cpp: 4096). Audio input is not supported by the model.

Record: [measurements/inkling2](measurements/inkling2/README.md).

## LFM3

LiquidAI's `lfm3` language model. The three checked language files are below. Speech output is not implemented. Draft trees are refused on every one of them (`draft trees are not supported for this model`), because a tree row would need its parent's short-conv window. `--draft lookup` can verify a chain. `general.sampling.penalty_repeat` is read only for `lfm3`.

### LFM3-1.7B

Text only. [`LiquidAI/LFM3-1.7B-GGUF`](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF), `LFM3-1.7B-Q4_K_M.gguf` (1.1 GB). Trained context 262,144. The chat template emits `<|startoftext|>` itself and opens a generation with `<think>` unless `enable_thinking` is false. Tool calls are `<tool_call><function=NAME><parameter=K>…</parameter></function></tool_call>`. Sampling metadata in the file is temperature 0.1, top-k 50 and repetition penalty 1.1; there is no top-p key, so the usual 0.95 fallback applies.

Checked against llama.cpp build 11962: tokenizer, 16 greedy tokens, KLD on one 512-token chunk of this repo's README (not a standard corpus), the memory plan, and lookup drafting. Homebrew llama.cpp build 11669 cannot load the file. Other quants were not loaded. Liquid's card says the model is for local agents, tool calling and structured output, and is not recommended for agentic coding or complex multi-step reasoning because of its size.

Record: [measurements/lfm3](measurements/lfm3/README.md).

### LFM3-VL-2B

Still images. [`LiquidAI/LFM3-VL-2B-GGUF`](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF). The repo publishes no Q4_K_M projector, so the checked pair is `LFM3-VL-2B-Q4_K_M.gguf` (1.1 GB) and `mmproj-LFM3-VL-2B-Q8_0.gguf` (194 MB). Trained context 128,000. The marker is `<|image|>`, repeated once per language token, each with its own position. A prompt that contains `<|video|>` is refused whether or not a projector is loaded. The attention-score buffer caps one image at 1773 language tokens; `--image-tokens` is clamped to that.

```sh
hf download LiquidAI/LFM3-VL-2B-GGUF \
  LFM3-VL-2B-Q4_K_M.gguf mmproj-LFM3-VL-2B-Q8_0.gguf --local-dir ~/models
ferrum-cli --model ~/models/LFM3-VL-2B-Q4_K_M.gguf \
  --mmproj ~/models/mmproj-LFM3-VL-2B-Q8_0.gguf
```

`/image PATH` attaches a still image. The same flags work on the server and in the TUI. Greedy descriptions of two synthetic pictures matched `llama-mtmd-cli` (build 11962). No vision-tower KLD was measured. Other quant pairs were not loaded. The image-generation text encoder stays Qwen3-VL.

Record: [measurements/lfm3](measurements/lfm3/README.md). Encoder: [vision.md](vision.md#lfm3-vl).

### LFM3-Audio-2B

Speech input. [`LiquidAI/LFM3-Audio-2B-GGUF`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF). Checked pair: `LFM3-Audio-2B-Q4_K_M.gguf` (1.1 GB) and `mmproj-LFM3-Audio-2B-Q8_0.gguf` (304 MB). The BF16 projector (571 MB) was checked for encoder rows too. Trained context 128,000. The template turns `input_audio`, `audio` and `audio_url` parts into `<|audio|>` (id 125031), repeated once per encoded row, with no begin or end wrapper. The projector also holds the speech generator (`a.gen.*`, `clip.gen.audio.projector_type = lfm3a_gen`); those tensors are not loaded.

WAV only (PCM 8/16/24/32-bit or float), any sample rate and channel count, mixed to mono and resampled to 16 kHz. Other formats are refused, with a hint to convert them (`afconvert -f WAVE -d LEI16@16000 in.m4a out.wav`). Rates above 384 kHz are refused. One clip may last 120 s (1500 tokens); a longer clip is refused from its header before it is decoded. At most 8 clips per request. The encoder is one pass, so attention scores grow with the square of the clip. For transcription, put Liquid's instruction in the system prompt (`Perform ASR in English.`) and only the audio in the user turn. Nothing fills that prompt in for you. The server accepts OpenAI `input_audio` parts ([server.md](server.md#audio)). The TUI chat attaches `.wav` files up to 8 MB (about 4 minutes of 16 kHz mono 16-bit, or about 43 s of 48 kHz stereo), and the Audio tab records through `ffmpeg` ([tui.md](tui.md#audio)). The recording path was checked with a loopback device, not a live microphone.

`--mmproj auto` tells a VL projector and an audio projector apart by filename (`mmproj-LFM3-VL-2B-Q8_0.gguf` belongs with `LFM3-VL-2B-*.gguf`). Renamed files in one folder need `--mmproj FILE`.

Encoder rows matched llama.cpp `mtmd` at commit `792fcf4` (cosine at least 0.999996). Greedy transcripts and one question matched `llama-mtmd-cli --jinja`. The clips were macOS `say` voices, not a word-error-rate corpus. Homebrew's llama.cpp build does not have `lfm3a`.

Record: [measurements/lfm3-audio](measurements/lfm3-audio/README.md). Encoder: [vision.md](vision.md#lfm3-audio).

### LFM3-Omni

[`LiquidAI/LFM3-Omni-2B-GGUF`](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF) is not a supported model here. No Ferrum run has loaded it.

The published `mmproj` metadata (Hugging Face file viewer for `mmproj-LFM3-Omni-2B`) sets `clip.has_vision_encoder`, `clip.vision.projector_type = lfm3vl`, `clip.has_audio_encoder`, `clip.audio.projector_type = lfm3a` and `clip.gen.audio.projector_type = lfm3a_gen`. It does not set `clip.projector_type`. `is_audio_projector` requires `lfm3a` and rejects a file with `clip.has_vision_encoder`, so this projector is not the speech-input path. The still-image loader reads `clip.projector_type` when that key is present and otherwise `clip.vision.projector_type`, so this file would be handed to the LFM3-VL tower, and the audio and speech-output tensors would not be loaded. A combined file whose `clip.projector_type` is `lfm3a` is refused by that loader instead (`audio is not implemented` is the text of that refusal; it is the vision loader's message, not a statement that LFM3-Audio is missing). None of those paths has been executed on an Omni file. Video is refused on every LFM3 prompt. Speech output is not implemented for any LFM3 projector.

## MLX 4-bit checkpoints

A directory of an MLX affine 4-bit (group 64) dense Qwen3.5-family model loads in the CLI, server and TUI: `config.json`, `model*.safetensors`, `tokenizer.json` and `chat_template.jinja`. The checked directory is the Qwen3.8-27B conversion Kapitsa downloads (`~/.cache/kapitsa/models/qwen3.8-27b-4bit`). Greedy text matched Kapitsa's plain decoding except one newline at a boundary. MoE checkpoints, other bit widths and other group sizes are refused. The MTP head is read from a GGUF NextN block, so it is unavailable; DFlash, DFlash2 and DSpark drafters work. The Kapitsa-derived GEMV files are Apache-2.0 only ([THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES)).

Record: [experimental branch notes](history/experimental-branch-notes.md#mlx-4-bit-checkpoints).

## KFlash

`--draft-tree auto` (the TUI's *Draft tree* `auto`) is KFlash, ported from Kapitsa. It learns which draft-tree rows are worth checking and caches that per model, drafter and chip in `~/.cache/ferrum/kflash`. For a DFlash2 drafter it also defaults to a 16-row block and a 98,304-id draft vocabulary. Sampled speculation, for every speculative request, keeps a draft only when it equals the token drawn for that position and seed, so the text matches plain sampling for the same seed. On the Q4_K_XL GGUF, `auto` is 3–5% behind a fixed 15-wide tree with those DFlash2 defaults (`--draft-block 16 --draft-vocab 98304 --draft-tree 15`). Use the fixed tree there. MoE targets stay on chains. Prompt-lookup trees are not offered by the TUI.

On MLX 4-bit 27B with its DFlash2 drafter, greedy `hybrid_spec` output matched plain decoding (25.4 tok/s, 3.28×). Three of eight sampled prompts (T 0.6) parted by one token under default kernels and matched with `FERRUM_HYBRID_EXACT=1`. Server speed against Kapitsa on the same checkpoint was 82–91% greedy and 75–93% at T 0.6 ([README](../README.md#performance)).

Record: [experimental branch notes](history/experimental-branch-notes.md#kflash-speculative-decoding).

## Parallel requests

`ferrum-server --parallel N` (1 to 8) is the server's concurrent mode, documented in [server.md](server.md#parallel-requests). Slots take turns on the GPU, so total throughput stays about that of one request, and the drafter runs on slot 0 only. Each slot keeps its own cache, including the sliding-window rings copied into its snapshots. The October check (1, 4 and 8 slots, greedy output identical to the base, one user's third turn reusing its prefix) is [parallel-slots-2026-10](measurements/parallel-slots-2026-10/README.md). That run predates the ring snapshots; the reuse rules now are the ones in [architecture.md](architecture.md#the-hybrid-engine) and [session reuse](measurements/session-reuse/README.md).

## Image generation

Qwen-Image-2.1 drawing and editing is documented in [server.md](server.md#image-generation), including flags, the 69 s 1024² timing, and the GGUF transformer limits. It is checked against diffusers at 512² for Turbo drawing, and for one 512² edit. The base model's 40-step schedule runs and has no guidance, and it is not checked against diffusers. Seeds do not reproduce diffusers' images. Two to four condition images follow the same code and have no reference run. MLX-quantized diffusion checkpoints do not load. Cancelling waits for the current denoising step; decoding cannot be cancelled. The decoder has no tiling.

Record: [experimental branch notes](history/experimental-branch-notes.md#image-generation) and [measurements/image-gen](measurements/image-gen/).

## Structured output

`response_format` on `/v1/chat/completions` ([server.md](server.md#structured-output)), new in November 2026.

**Checked** ([record](measurements/qol-2026-11/structured-output-2026-11-15.txt)), all on Spark-X2.6-4B Q4_K_M through `ferrum-server`: a schema with a string, a number, a bounded array and an enum; `json_object`; thinking on with the reasoning closed by the model and by `reasoning_budget`; sampling (temperature 0.6–0.7) and greedy; a streamed reply; a prompt-lookup drafter loaded (it drafts the reasoning and stops at the grammar). Every reply that finished parsed as JSON; the greedy bounded-array request ran to `max_tokens` inside a string. The grammar itself and the constrained choice have unit tests (`hybrid::grammar`, `hybrid::session`).

**Not checked:** any other model or tokenizer (Qwen3.5-family, Flint, LFM3, Qwen3.8-Flash-Next); MTP, DFlash and DSpark drafters beside a constraint; `--parallel` above 1; schema-conformance suites; long outputs. The first constrained request builds a table of every token's text, which was not timed separately.

**Gaps:** GBNF token references and left-recursive rules are refused, tool arguments are not held to their schema (a forced `tool_choice` only opens the call: [server.md](server.md#structured-output)), no constraint on `/v1/messages` or `/v1/completions`, no string patterns or numeric ranges. Property order is fixed by the schema.

## Sessions

A chat's cache (tokens, full-attention K/V, recurrent state, sliding-window rings and snapshots) can be saved and loaded. The TUI writes it when the chat would otherwise lose it ([tui.md](tui.md#sessions)). Snapshots copy the sliding-window rings, so LFM3 keeps a long turn after the live ring has moved on. The [session reuse](measurements/session-reuse/README.md) write-up describes LFM3 losing its cache once a turn adds more than about 570 tokens after a snapshot. That description is `experimental` at `ab8f57e`, the base of the change, not the tree after `aa2b402`. As of `15fb296`, that record's branch column matches this tree: a few tokens redone at a rewritten reply header, and `hybrid_session_check` passing on LFM3-VL, Spark, Flint and the Qwen3.5 models that were run. Disk round-trip times are in [session cache](measurements/session-cache/README.md).
