# Kyojin V2 release notes

One native engine for large local models on a single machine: Apple Silicon (MLX), NVIDIA (CUDA) and AMD Strix Halo (ROCm).
What is new, installation and usage: [README](../README.md).

## What this project is for

The goal is not to be the best, nor to have everyone use Kyojin. It is to move open-source local inference forward.
Anyone is welcome to take the code, reuse it, improve it, and send it back.

## What V2 does

- **One engine on three backends:** MLX (Apple Silicon), CUDA (NVIDIA) and ROCm (AMD Strix Halo).
- **Weight formats read directly:** EXL3, NVFP4, MXFP4, GGUF and safetensors, plus compressed KV cache (`--k-bits` / `--v-bits`). Not every
  model and format pair works on every machine: see [Known limits](#known-limits).
- **Serving:** continuous batching (`--slots N`), speculative decoding, prefix caching, image input for models that can see, tool calls and
  reasoning, with OpenAI and Anthropic APIs.
- **Models added:** Mistral 5 Nano, DeepSeek-V4.1-Flash, Hy4.1-flash, Qwen4-35B-A3B, ERNIE-5.5-Flash and Inkling 2 Mini, among others.

## New since 1.x

- **One engine.** Mac, NVIDIA and AMD share the server, the scheduler, the cache and the drafting code. A model is described as blocks;
  only the innermost kernels are written for each chip. See [ARCHITECTURE](../ARCHITECTURE.md).
- **One command to install.** `install.sh` works on a Mac, on NVIDIA and on AMD Strix Halo (Linux). On an RTX 3090 or a Strix Halo it downloads a
  ready-made engine (Linux with glibc 2.39 or newer, for example Ubuntu 24.04); when none fits, it compiles one, once.
- **`kyojin launch`** reads the machine, picks a model that fits, downloads it at a fixed version and serves it. An interrupted download goes on
  from where it stopped, and a model larger than the free disk space is refused before the download.
- **Drafts where they fit.** When a catalog model has a drafter and the memory holds both, `launch` fetches it and uses it.
- **More GGUF files load.** Muse Glimmer files from Unsloth are read, with the model's own way of cutting text and the sampling values written in the file.
- **A quieter first start.** One line for each kernel prepared; the compiler's messages are printed only when it fails.
- **Server options through `launch`.** `kyojin launch` passes any server option through (`--k-bits`, `--kv-disk`, ...).
- **Long prompts on a Mac.** A long prompt lets waiting requests in while it is being read.
- **Photos do not stop the others.** On NVIDIA and AMD a photo is read in small steps, so conversations that are already answering go on, more slowly.
  A photo can still pause them for about 3 seconds.
  A photo sent while a long prompt is being read can still wait for that prompt.

### Coming from 1.x

Your packs and the old command-line flags still work. A flag that V2 does not support says so at startup instead of being ignored.

Two older models on Strix Halo, Qwen3.8 Flash-Next and GLM-5.3 Flash, are faster with several users, but slower than 1.9.1 in some cases with one user:

| Strix Halo, tok/s | Flash-Next 1.9.1 | Flash-Next 2.0.0 | GLM-5.3 Flash 1.9.1 | GLM-5.3 Flash 2.0.0 |
|---|---:|---:|---:|---:|
| 4 users, total | 56 | 72 | 39 | 49 |
| One user, code | 52 | 51 | 35 | 33 |
| One user, after 8K tokens | 49 | 40 | 28 | 28 |
| One user, after 32K tokens | 49 | 45 | 30 | 26 |
| One user, plain prose after 32K tokens | 62 | 43 | 36 | 27 |
| Reading an 8K prompt | 1,618 | 1,568 | 740 | 687 |

Served over HTTP, one to three short runs per cell; 1.9.1 was measured in earlier sessions on the same kind of machine.
If you mostly use one of these two alone with long prompts, you can stay on 1.9.1 for now.

MiMo-V2.6-Flash, Flint-40B and DeepSeek 4.1 on Strix Halo from the SSD remain supported on V1.x: stay on 1.x for them.

The layer split of 1.x, one model on two GPUs (`--part0-layers`), is not in 2.0.0 either: stay on 1.9.3 if you use it.

## Several users: two different numbers

"8 users" can mean two things, so we give both. **Continuous** is 8 answers that keep going: only decoding is timed.
**Short chats** is what a person feels: 8 users, 2 turns each, prompts of about 211 tokens and answers of about 35, prompts included in the time.
Published batch benchmarks are usually the continuous kind: compare them with that column only.

| Qwen4-35B-A3B, 8 users, total tok/s | Continuous | Short chats |
|---|---:|---:|
| RTX 3090 (EXL3 4.17 bpw) | 426 | 107-108 |
| Strix Halo (EXL3 4.17 bpw) | 154 | 92-102 |
| Mac Studio M5 Ultra (Q4_K_M) | 530 | 113-201 |

Served over HTTP, measured with `tools/serve_timeline.py` on Kyojin V2 builds, one run per cell (two waves for short chats).
The Mac was running other work at the time, so do not compare its line with the other two.

## Coding agents

- Claude Code, opencode and Codex talk to the server directly, without a proxy: `/v1/messages`, `/v1/chat/completions` and `/v1/responses`.
- `kyojin connect claude`, `opencode`, `codex` or `hermes` prints the client's configuration, with the model name and the context window read from the server; `--write` saves it. It finds the server `kyojin launch` started, whatever its port.
- When a conversation no longer fits, the server answers with the error each client knows, so the client shortens the conversation and goes on.
  Checked with Claude Code 2.1.353, opencode 2.2.0 and Codex 0.180 on a 64K window, with scripted replies in place of a model.
- Tool-call arguments are streamed while the model writes them (Muse and Qwen formats).
- Structured JSON output works together with speculative decoding.
- With `response_format`, the model can think first and can call a tool: the JSON rule starts at the answer.
- A `response_format` JSON Schema may use `allOf`. Emoji and rare CJK characters split over several tokens can be written inside its strings. A schema the server cannot use is an HTTP 400 for that request alone.
- Prompts follow the model's own chat template. We add no instruction to it; for Qwen and GLM, the model's own effort line moves to the end, so that changing the effort keeps the cached prefix.

## NVFP4 prompts on NVIDIA: int8 on the MLP layers (on by default)

With NVFP4 weights on NVIDIA, the prompt read now computes the MLP layers in int8. It is an approximation and it is on by default.
Attention and the output head stay exact. `KYOJIN_PF_INT8=0`, set on the server, restores the exact 16-bit read of the MLP layers.

| Muse Glimmer NVFP4, RTX 3090, prompt read tok/s | Exact (`KYOJIN_PF_INT8=0`) | Default |
|---|---:|---:|
| 8K prompt | 1 847 | 2 401 (+30 %) |
| 32K prompt | 1 786 | 2 322 (+30 %) |

Against the exact read, on 6 texts of 4K to 32K tokens: mean KL from 4.1e-4 to 2.6e-3, top token changed at 0.66 % to 1.55 % of positions.
That is 10 to 29 times closer than our emulation of the quantized MLP inputs the pack was trained with. Measured on an earlier V2 build, to compare the two modes:
the [README](../README.md#speed) has the current reading speed.
It applies to prompt pieces of 2,048 tokens or more; shorter ones, Mac and AMD are exact.

## Large layers read in 8 bits during decoding

On AMD Strix Halo and on Mac, the large dense layers that a pack stores in 16 bits are now read from an 8-bit copy during decoding. This is an
approximation. To go back, start the server with `KYOJIN_DENSE_BITS=12` (near lossless) or `KYOJIN_DENSE_BITS=16`
(exact). Prompts are read as before. NVIDIA cards do not use these copies. With `KYOJIN_TRAINED_FP8=1`, the default is 12 bits, so the two
approximations are not added up unless you ask for both.

The price, against the exact 16-bit reading on 24 texts (3072 tokens):

| Model and machine | Top token changed, 8 bits | Top token changed, 12 bits | Text loss, 8 bits |
|---|---:|---:|---:|
| Mistral 5 Nano 95B, Strix Halo | 1.53 % | 0.94 % | +0.01 % |
| Mistral 5 Nano 95B, Mac | 1.04 % | 1.11 % | +0.03 % |
| Inkling 2 Mini, Mac | 1.53 % | 1.27 % | -0.01 % |

The changes in text loss are within noise. Measured on Kyojin V2 builds; other models were not measured with the 8-bit default.

Speed on Strix Halo (measured on an earlier V2 build, to compare the two modes):

| Mistral 5 Nano 95B (MXFP4), Strix Halo, decode tok/s | 12 bits | 8 bits (default) |
|---|---:|---:|
| 1 user, greedy | 27.6 | 35.9 (+30 %) |
| 1 user, greedy, drafts | 38.7 | 47.5 (+23 %) |
| 1 user, model's sampling | 24.6 | 30.3 (+23 %) |
| 1 user, model's sampling, drafts | 33.7 | 38.3 (+14 %) |
| 8 users, greedy, total | 122.8 | 140.8 (+15 %) |

On that build, over HTTP, a pass key in an 8K prompt and the tool calls were still right.

On Apple silicon the same pack runs a bf16 residual stream and reads these layers in 8 bits by default: against exact 16-bit
the top token changes at 1.0 % of 3072 positions (1.1 % in 12 bits) and the text loss moves by 0.03 %. `KYOJIN_DENSE_BITS=12`
or `16` goes back.

## Many long conversations

- Without `-c`, one conversation can grow to the model's own maximum, 524,288 tokens at most, when the memory holds it. Drafting stays on all the way. The start-up line `context:` and `/health` say how far it can go on your machine.
- **Muse at 500K on an RTX 3090 (option).** `--k-bits 8 --v-bits 8` keeps the conversation memory in 8 bits, so one conversation can go past 500K tokens
  instead of about 179K. Tested up to 502K tokens with one user; quality was compared with 16 bits up to 32K. Short answers are 12 to 17 % slower, so it is off by default.
- Several very long conversations at once may have to wait for each other: the memory is planned for one long conversation beside others of 64K.
- A conversation that leaves the GPU can wait in main memory, so its next turn does not have to read everything again.
- The server option `--kv-disk DIR` (or `KYOJIN_KV_DISK=DIR kyojin launch`) keeps conversations on disk too, and they survive a restart. On a Mac this is on by default.
- On NVIDIA and AMD, when the GPU runs out of memory, the server frees kept state or reads prompts in smaller slices and tries again, instead of ending every request.

## Idle CPU and memory

- **AMD:** an idle server no longer keeps one CPU core at 100 % (a thread of the ROCm runtime in the PyTorch wheels). The server sets
  `ROCPROFILER_REGISTER_ENABLED=0` unless a profiler tool is attached. To trace the GPU with `torch.profiler` inside a server, set it to `1`;
  the busy core comes back.
- **Mac:** when reclaimable unified memory falls under 8 GiB or 4 % of RAM, whichever is larger, the server steps its buffer cache down
  (8 -> 4 -> 2 GiB), flushes its buffer cache before evicting, and if that is not enough drops the least recently used prefix snapshots.

## Known limits

- Native Windows is not supported.
- On AMD, the installer supports Strix Halo (gfx1151) only.
- We test on an M5 Ultra (256 GB), an RTX 3090 (24 GB) and a Strix Halo (128 GB). Other chips should work when the model fits, but we have not measured them.
- On a small card, the server may lower the context at start-up to fit the memory. Claude Code needs 64K: `kyojin connect claude` says so when the window is too small.
- Codex does not offer its `apply_patch` tool for a model missing from its catalog: it edits files through the shell.
- With some chat formats (ERNIE, Inkling, gpt-oss and templates Kyojin does not know), `response_format` applies from the first token.
- With `response_format`, Hy4.1 Flash, GLM-5.3 and Qwen3.8 are not told the schema: their own chat formats have no place for it. The JSON is valid, but a value picked from a fixed list can be wrong
  (Hy4.1 answered `refused` for a delivery accepted with reservations). Put the schema in your message as well: 6 of 6 answers were then right.
- On AMD, the safetensors pack of Inkling 2 Mini (NVFP4 experts) does not work: the server stops during warm-up with an illegal memory access on the GPU. This says nothing about its GGUF packs.
- GGUF files of Mistral 5 Nano are not supported: use Mistral's official MXFP4 pack.
- On Strix Halo, 1 of our 11 ERNIE-5.5-Flash-Preview test starts aborted during start-up (`stream is capturing`); we have not found the cause. If it happens, start the server again.
- **Slots on a 24 GB card.** Kyojin picks automatic slots so each conversation can reach 64K tokens (4 for Muse 30B, 1 for Qwen 27B; other requests queue). For up to 10 users on Muse in fp16: `--slots 10 -c 116736`.
  On Qwen 27B, multiple concurrent slots need a shorter context (`-c`) or compressed KV (chosen automatically when fp16 does not fit).
- On Mac, models with fixed `swa_pool` position tables keep the 64K planning context: no automatic growth past it (set `-c` for more).
- Muse Glimmer: a tool argument that contains the text `</atem:parameter>` is cut there, because the model's own format ends an argument with it.
- Very large photos take time on Strix Halo: with GLM-5.3 Flash, one of ours took 85 seconds before the first word. A smaller copy is read much faster.
- One server serves one model. To load models on demand and unload idle ones, put [llama-swap](INTEGRATIONS.md#several-models-llama-swap) in front.

## Credits

Kyojin builds on the code, ideas and published numbers of many people. The full list, with links and what we learnt from each,
is in [CREDITS.md](../CREDITS.md); code taken from other projects is listed in [NOTICE](../NOTICE).
