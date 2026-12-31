<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/titan-still.webp">
    <img src="assets/titan.webp" alt="A stone titan walks through a sleeping city, stops, and waves at you. Kyojin: big open models, on the machine you already own" width="100%">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-1F5FA8"></a>
  <img alt="Apple Silicon" src="https://img.shields.io/badge/Apple-Metal-444444?logo=apple">
  <img alt="NVIDIA" src="https://img.shields.io/badge/NVIDIA-CUDA-444444?logo=nvidia">
  <img alt="AMD" src="https://img.shields.io/badge/AMD-ROCm-444444?logo=amd">
  <a href="https://huggingface.co/yamz-labs"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/weights-Hugging%20Face-444444?logo=huggingface"></a>
  <a href="https://x.com/YamzLabs"><img alt="News on X" src="https://img.shields.io/badge/news-%40YamzLabs-444444?logo=x"></a>
</p>

<p align="center">
  <a href="#see-it-work">See it work</a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#what-you-get">What you get</a> ·
  <a href="#what-runs-where">Models</a> ·
  <a href="#speed">Speed</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#thank-you">Thank you</a> ·
  <a href="#join-in">Join in</a>
</p>

<h3 align="center">Big open models, running at home.</h3>
<p align="center">One free, open-source engine for Mac, NVIDIA and AMD.<br>No cloud, no account. What you write stays with you.</p>

```bash
curl -fsSL https://raw.githubusercontent.com/Yamz-Labs/kyojin/main/install.sh | sh
kyojin launch            # looks at your machine, picks a model that fits, downloads it, serves it
```

## See it work

<p align="center"><img src="assets/worlds.webp" alt="Four animated worlds, each written by local models running on Kyojin: Shiganshina walled city, the Infinity Castle, Kyoto and Mt. Fuji at twilight, and a twilight viaduct train" width="100%"></p>

**Four worlds, three machines.** The same four animated scenes everywhere, and on each machine four agents write them at the same time, on one model. They choose their own tools, web libraries included. Each agent runs its page, reads the errors, and corrects it.

### How fast it writes

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
    <img src="assets/speed-light.svg" alt="Speed of each model on each machine, for one and eight users" width="100%">
  </picture>
</p>

All the numbers, and what others have measured, are [further down](#speed).

## Why Kyojin

*Kyojin* (巨人) means *giant* in Japanese. Open models have become giants, and we think they belong on the machine on your desk, not only behind an API.

So we are building one engine for all of them, on Mac, NVIDIA and AMD. **To Kyojin, a model is a set of blocks.** Improve a block once, and the models built with it benefit, today's and tomorrow's ([how it works](#how-it-works)).

It is open source because that is how local AI moves forward. We learnt a lot from other projects, and we hope this one will be just as useful to you: take a kernel, an idea or the whole engine, build on it, and share what you find.

## What you get

- **One engine for three kinds of machines.** Mac, NVIDIA and AMD share the same server, scheduler, cache and drafting code.
- **Several people, or several agents, at once.** `--slots 8` serves up to eight conversations together, if the memory allows it, and the others keep writing, more slowly, while a new prompt is being read.
- **Your tools just work.** OpenAI and Anthropic APIs, streaming, tool calls, reasoning, and images for models that can see (sent in the request, not as web links).
- **It remembers.** Prompts already read are kept in memory, so a long conversation does not start from zero. On a Mac they are also saved on the SSD (up to 100 GB) and are still there after a restart. On NVIDIA and AMD, `KYOJIN_KV_DISK=~/.cache/kyojin/kv kyojin launch` turns the SSD part on; it writes only while 60 GB stay free.
- **Long conversations.** One conversation can grow to 512K tokens when the model and the memory allow it, and it keeps its speed: DeepSeek V4.1 Flash on our Mac writes at 69 tok/s at 8K and 69 at 522K.
- **Drafting built in.** When the model has a small helper, or when the text repeats, Kyojin guesses the next words, and the big model checks every guess before keeping it.
- **You can see what happens.** A live page shows speed, memory, cache and drafts, without any extra service.

## Quick start

The two commands at the top of this page install Kyojin and start a model.

V2.0 is tested and supported on the **NVIDIA RTX 3090**, **AMD Strix Halo** (`gfx1151`) and **Apple Silicon** (Mac M5 Ultra). The installer downloads a ready-made engine for the RTX 3090 and Strix Halo (Linux, Ubuntu 24.04 / glibc 2.39 or newer); a Mac uses MLX directly and needs none.

On another NVIDIA card (RTX 30 series or newer), or when the ready-made engine does not fit your system, the installer tries to compile it from source and says so if that fails. It takes 10 to 30 minutes on 8 cores or more, longer on fewer, once. To compile on NVIDIA, install the [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) (version 12 or 13, the installer takes the PyTorch that matches) and a C++ compiler first (`sudo apt install build-essential`).

Then open **http://localhost:8080/ui**, or plug in the tool you already use:

```bash
kyojin connect claude    # or: opencode, codex, hermes. Shows the config; add --write to save it
```

With `--write`, the tool uses Kyojin every time. Your settings as they were are kept next to the file, with `.before-kyojin` at the end of the name: copy them back to undo it.

Setting up a client by hand? The server answers on `/v1/chat/completions`, `/v1/completions`, `/v1/responses` (Codex), `/v1/messages` (Claude Code), `/v1/models` and `/v1/tokenize`. To keep an eye on it: `/health`, `/v1/stats` and `/metrics` (Prometheus). `/admin/flags` shows every setting, from the same machine only, when the server is started with `KYOJIN_ADMIN_FLAGS=1`.

<details>
<summary><b>Docker, or from source</b></summary>

`./pack` is a model folder. For example, 16 GB:

```bash
pip install huggingface_hub
hf download turboderp/Qwen3.8-27B-exl3 --revision 516bf129059031c6da9416768ea6b7a1be00a8fc --local-dir ./pack
```

```bash
# NVIDIA, from a clone of this repository
docker build -f docker/Dockerfile.cuda -t kyojin:cuda .
docker run --gpus all -v ./pack:/models -p 127.0.0.1:8080:8080 kyojin:cuda

# AMD Strix Halo
docker build -f docker/Dockerfile -t kyojin:rocm .
docker run --device /dev/kfd --device /dev/dri --group-add video -v ./pack:/models -p 127.0.0.1:8080:8080 kyojin:rocm
```

```bash
# From source, Mac or NVIDIA (AMD: use Docker or the installer, they bring AMD's own PyTorch)
git clone https://github.com/Yamz-Labs/kyojin && cd kyojin
pip install -e ".[cuda,chat]"           # on a Mac: ".[mlx,chat]"
python -m kyojin_core.ext.build         # once, on NVIDIA
python -m kyojin_core.server --model ./pack --device cuda --port 8080    # on a Mac: --device mlx
```

</details>

## What runs where

| | Mac, 256 GB | AMD Strix Halo, 128 GB | NVIDIA, 24 GB |
|---|:---:|:---:|:---:|
| **Muse Glimmer 1.5 30B** | ● | ● | ● |
| **Mistral 5 Nano 95B** | ● | ● | |
| **DeepSeek V4.1 Flash** | ● | | |
| **Hy4.1 Flash** | | ● | |
| **Qwen4 35B** | ● | ● | ● |
| **Qwen3.8 27B** | ● | ● | ● |
| **GLM-5.3 Flash, Qwen3.8 Flash-Next** | ○ | ● | |

● we run it ourselves · ○ supported, not tested by us yet · empty: too big for that much memory, or not run there

Qwen4 35B on a Mac: download the pack yourself, then `kyojin launch --model YOUR_PACK`.

MiMo-V2.6-Flash, Flint-40B and DeepSeek 4.1 on Strix Halo from the SSD remain supported on V1.x: stay on 1.x for them.

**Supported hardware:** V2.0 is tested and supported on an NVIDIA RTX 3090 (24 GB), an AMD Strix Halo (`gfx1151`, 128 GB) and Apple Silicon (a Mac Studio M5 Ultra, 256 GB). Ready-made engines are shipped for the RTX 3090 and Strix Halo; a Mac uses MLX directly. On other NVIDIA cards the installer tries to compile from source and prints a clear message if it cannot; on AMD it installs on Strix Halo only ([docker/Dockerfile](docker/Dockerfile) shows how to build for another card). If you try another chip, [tell us how it went](https://github.com/Yamz-Labs/kyojin/issues).

**Not in the list?** Kyojin reads a model from its config, so other models made of the same blocks should run too, from EXL3, GGUF, NVFP4, MXFP4 or FP8 weights. Try yours and tell us how it goes, or see [Serve any model](docs/SERVE_ANY_MODEL.md).

## Speed

| Model | Machine | One user, code | One user, prose | Eight users | Reading 8K | Others have published |
|---|---|---:|---:|---:|---:|---|
| **Muse Glimmer 1.5** | Mac M5 Ultra | 131 | 104 | 369 | 1,908 | [Splash](https://github.com/incoai/splash), [measured by libre-software.net](https://libre-software.net/ai/muse-glimmer-1-5-mac-studio-m5-ultra/): 206 on code, 113 on prose, one user; 618 for eight; reads 2,400 at 4K |
| **Muse Glimmer 1.5** | RTX 3090 | 138 | 119 | 394 | 2,814 | [danbunnell](https://github.com/danbunnell/muse-glimmer-1.5-rtx3090): 305-307 on code (HumanEval), 146-162 on code with long reasoning, 102-126 on prose, one user, at 420 W; [ninfer-3090](https://github.com/ashalliants/ninfer-3090): 253 on code, 486 for eight on one coding request, reads 2,610, at 315 W |
| **Muse Glimmer 1.5** | Strix Halo | 43 | 39 | 110 | 683 | [franzmoca](https://github.com/franzmoca/muse-glimmer-gufo-extension): 79 on code, 26 on prose, one user; 165 for eight copies of one prompt; reads 794 at 2K |
| **Mistral 5 Nano** | Mac M5 Ultra | 189 | 160 | 479 | 6,564 | [DankAttn](https://github.com/Dankpaws/DankAttn), [measured by libre-software.net](https://libre-software.net/ai/mistral-5-nano-mac-studio-m5-ultra/): 208 on code, 156 on prose, 465 for eight, reads 7,000 |
| **Mistral 5 Nano** | Strix Halo | 74 | 62 | 170 | 2,267 | [Gufo 0.45](https://github.com/gufo-org/gufo/releases/tag/v0.45.0): 76 for one user, 302 for eight copies of one prompt, reads 2,510 |
| **DeepSeek V4.1 Flash** | Mac M5 Ultra | 91 | 61 | 121 | 2,321 | [bot.dev](https://bot.dev/local/deepseek-flash.md): 101 for one user, 139 for eight; 121 on greedy code; reads 4,498 at 9.5K |
| **Hy4.1 Flash** | Strix Halo | 28 | 27 | 55 | 819 | — |

Tokens per second, served over HTTP. Kyojin 2.0.0, measured on 31 December 2026. Each number is the median of three runs, at temperature 0, with each model's default thinking, so part of the text is the model thinking. One user: answers of 512 tokens. Eight users: eight different prompts, long answers, all added up while the eight are writing. Eight users on the RTX 3090: started with `--slots 10 -c 116736`. Reading: a new prompt of about 8,000 tokens. On a Mac, the published numbers come from a larger chip (80 GPU cores, ours has 64). Our RTX 3090 runs at 300 W.
The last column is there to be fair to everyone. Texts, formats, power limits and sometimes chips differ, so read it as a landmark, not as a race.

Try it on your machine, for one user, from a clone of this repository: `bash benchmarks/repro.sh --base http://localhost:8080/v1 --reps 3 --max-tokens 512`

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/how-dark.svg">
    <img src="assets/how-light.svg" alt="Models are described as blocks, one shared engine runs them, and only the innermost kernels are written for each chip" width="100%">
  </picture>
</p>

In 1.x every new model came with its own runner, its own cache and its own bugs. It did not scale, so we started again.

In V2, a model is only a description: which blocks it uses, and in what order. A new model made of blocks we already have starts with all the speed work done on them; a new kind of block is written once, for everyone. Only the innermost kernels are written for each chip, because that is where the chips really differ. No kernel is written for a model's name.

[ARCHITECTURE.md](ARCHITECTURE.md) tells the rest in one page.

## Good to know

- **From another machine:** `kyojin launch --host 0.0.0.0`, then over there `kyojin connect claude --url http://ADDRESS:8080`. Kyojin asks for no password, so do this only on a network you trust.
- **Port 8080 already used?** `kyojin launch --port 8081`. `kyojin connect claude` and `kyojin top` find it by themselves.
- **Stop, update, remove.** Ctrl-C stops it: replies in progress get 10 seconds to finish, then the saved prompts are written. Run the install line again to update. To remove it, delete `~/.kyojin` (engine and models), `~/.local/bin/kyojin`, `~/.cache/kyojin` and `~/.cache/kyojin_core` (compiled kernels), and on a Mac `~/Library/Caches/kyojin` (saved prompts, up to 100 GB).
- **Your conversations on disk.** Kyojin sends nothing out. On a Mac, saved prompts are in `~/Library/Caches/kyojin/kvdisk`: they are not plain text, but treat them as private. To erase them, stop Kyojin and delete that folder. To save nothing, start with `KYOJIN_KV_DISK_OFF=1 kyojin launch`.
- **Each model has its own licence**, shown on its Hugging Face page. Most here are Apache-2.0 or MIT. Mistral 5 Nano, Qwen3.8 Flash-Next and Hy4.1 Flash have their own terms: read them first if you sell access to a model, or if your company is very large. The MIT licence covers the engine only.
- **Memory decides what fits.** DeepSeek and Mistral 5 Nano need much more than a 24 GB card. DeepSeek is also a 416 GB download, and it reads part of its tables from the SSD while it runs. It fills most of a 256 GB Mac: close other heavy apps first. Hy4.1 Flash is a 227 GB download.
- **Strix Halo: give the GPU its memory.** Linux lends it half of the RAM by default. For the big models on a 128 GB machine, add `ttm.pages_limit=31457280 ttm.page_pool_size=31457280` to the kernel command line (120 GB) and restart.
- **Slots on a 24 GB card.** Kyojin picks automatic slots so each conversation can reach 64K tokens (4 for Muse 30B, 1 for Qwen 27B; other requests queue). For up to 10 users on Muse in fp16: `--slots 10 -c 116736`.
  On Qwen 27B, multiple concurrent slots need a shorter context (`-c`) or compressed KV (chosen automatically when fp16 does not fit).
- On Mac, models with fixed `swa_pool` position tables keep the 64K planning context: no automatic growth past it (set `-c` for more).
- **Tiny differences exist.** When two words have almost the same score, the same request can pick a different one from one run to the next, even at temperature 0, alone or in a group.
- **A little precision for speed.** By default, some large layers run in 8 bits instead of 16: while writing on Mac and Strix Halo, while reading long prompts with Muse on NVIDIA. In our tests, 0.7 to 1.6 % of the word choices changed against exact 16 bits, and the text quality we measured on Mac and Strix Halo stayed the same. To go back: `KYOJIN_DENSE_BITS=16 KYOJIN_PF_INT8=0 kyojin launch`.
- **Hardware we maintain.** We develop and test on an Apple Silicon Mac (M5 Ultra), the RTX 3090 and Strix Halo. Other hardware may work, but it is not supported: we do not test or tune for it. Fixes from people who own it are welcome.
- **Windows is not supported.** We only maintain what we can test, and none of our machines runs it. A port kept up by someone who uses Windows is welcome. WSL2 should behave like Linux, but we have not tested it.
- **Coming from 1.x?** The 1.x packs we tried still work (Qwen3.8 27B, Flash-Next, GLM-5.3 Flash, Hy4 Flash, Inkling 2 Mini), and the old command-line flags are still understood. The old start scripts are gone: use `kyojin launch --model YOUR_PACK`.
- **Long documents take time.** DeepSeek V4.1 Flash on our Mac needs 164 seconds to read a prompt of 522K tokens, and several long prompts sent together wait for each other. The longest conversation depends on the memory: 524K tokens for DeepSeek V4.1 Flash on our Mac and for Mistral 5 Nano on Strix Halo, 171K to 223K for Hy4.1 Flash on Strix Halo (depending on free memory), 179K for Muse Glimmer 1.5 on the RTX 3090. On that card, `--k-bits 8 --v-bits 8` goes past 500K for one user, with short answers 12 to 17 % slower.

## Thank you

Kyojin grows on the work of many open-source projects. Some have code in this repository, others gave us ideas by publishing how they did it. Thank you to all of them.

| Project | What it brought us |
|---|---|
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) | the base of our NVIDIA and AMD kernels |
| [MLX](https://github.com/ml-explore/mlx) | our Mac backend stands on it |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | the GGUF format |
| [Gufo](https://github.com/gufo-org/gufo) | caching for coding agents |
| [Crucible](https://github.com/jaedync/crucible-strix-halo) | what exact drafting for a group can reach |
| [Strata](https://github.com/Niko1221/Strata) | a compact cache on one RTX 3090 |
| [qwengine](https://github.com/satellitedown/qwengine) | reusing old answers as drafts |
| [oMLX](https://github.com/jundot/omlx) | Metal kernels for mixtures of experts |
| [mlx-serve](https://github.com/ddalcu/mlx-serve) | a fused attention kernel |
| [Splash](https://github.com/incoai/splash) | drafting and batching together |
| [DankAttn](https://github.com/Dankpaws/DankAttn) | speed must not change the answer |

The list is longer than this: papers, kernels, benchmarks and people are all in **[CREDITS.md](CREDITS.md)**, and the licences in [NOTICE](NOTICE). If we forgot you, open an issue and we will fix it.

## Join in

Kyojin is yours to use, take apart and improve:

- **Run it and tell us** how fast it is on your machine, or what broke.
- **Make a block faster.** Every model that uses it benefits, and [ARCHITECTURE.md](ARCHITECTURE.md) shows where to look.
- **Take what you need** for your own project. It is MIT, you do not have to ask.

Thank you to everyone who tested 1.x and sent changes:
[@resynth](https://github.com/resynth), [@MangetsuC](https://github.com/MangetsuC), [@twstagg](https://github.com/twstagg), [@felladrin](https://github.com/felladrin), [@razethion](https://github.com/razethion), [@thebigen01](https://github.com/thebigen01), [@zaxbysauce](https://github.com/zaxbysauce), [@nobert](https://github.com/nobert), [@mostlygeek](https://github.com/mostlygeek), [@Idriss091](https://github.com/Idriss091), [@JoaoFay](https://github.com/JoaoFay), [@Shoresh613](https://github.com/Shoresh613), [@kh0pper](https://github.com/kh0pper), [@plprofetes](https://github.com/plprofetes), [@BillyOutlast](https://github.com/BillyOutlast), [@allarac](https://github.com/allarac), and community benchmarkers @ilikenwf, @kamjin3086, @OleksKon, @spawnax, @alanoo81, @dturini12, @ChrisC381, @morrisfamily, @xXm-mXx.

<p align="center"><sub>MIT licence · <a href="ARCHITECTURE.md">Architecture</a> · <a href="docs/SERVE_ANY_MODEL.md">Serve any model</a> · <a href="docs/INTEGRATIONS.md">Integrations</a> · <a href="docs/RELEASE_NOTES_V2.md">Release notes</a> · <a href="CREDITS.md">Credits</a></sub></p>
