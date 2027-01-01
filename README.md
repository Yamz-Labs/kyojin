<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/titan-still.webp">
    <img src="assets/titan.webp" alt="A stone giant walks through a sleeping city, stops, and waves at you. Kyojin: big open models, on the machine you already own" width="100%">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-1F5FA8"></a>
  <a href="https://huggingface.co/yamz-labs"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/weights-Hugging%20Face-444444?logo=huggingface"></a>
  <a href="https://x.com/YamzLabs"><img alt="News on X" src="https://img.shields.io/badge/news-%40YamzLabs-444444?logo=x"></a>
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#speed">Speed</a> ·
  <a href="#what-runs-where">Models</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#whats-next">What's next</a> ·
  <a href="docs/RELEASE_NOTES_V2.md">Release notes</a>
</p>

**Open models have become giants. We think they belong on your desk, not only behind an API.**

Kyojin runs them on Apple Silicon, NVIDIA and AMD Strix Halo, and serves them to your chat, your tools and your coding agents through OpenAI and Anthropic APIs.

V2 is built on a new core. A model is now a set of blocks, and the three platforms share one server, one scheduler, one cache and one drafting system. When a block gets faster, the models built on it get faster too.

## Quick start

```bash
curl -fsSL https://raw.githubusercontent.com/Yamz-Labs/kyojin/main/install.sh | sh
kyojin launch            # finds a model that fits your machine, downloads it, serves it
```

Chat with it at **http://localhost:8080/ui**, or plug in your coding agent from another terminal:

```bash
kyojin connect claude    # or opencode, codex, hermes. Add --write to save the setup
```

Tested on a Mac Studio M5 Ultra, an RTX 3090 and a Strix Halo (Linux, Ubuntu 24.04 or newer). Other Apple chips should work when the model fits. On other NVIDIA cards (RTX 30 series or newer), the installer tries to compile the engine once. Docker, memory on Strix Halo, another port, updating or removing it: it is all in the [setup notes](docs/SETUP_NOTES.md).

<details>
<summary><b>From source, and the API by hand</b></summary>

```bash
# Mac or NVIDIA. On AMD, use the installer or Docker: they bring AMD's own PyTorch
git clone https://github.com/Yamz-Labs/kyojin && cd kyojin
pip install -e ".[cuda,chat]"           # on a Mac: ".[mlx,chat]"
python -m kyojin_core.ext.build         # once, on NVIDIA
python -m kyojin_core.server --model ./pack --device cuda --port 8080    # ./pack: a model folder. On a Mac: --device mlx
```

OpenAI style: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`. Anthropic style: `/v1/messages`. Also `/v1/models` and `/v1/tokenize`.

To keep an eye on it: `/health`, `/v1/stats` and `/metrics` (Prometheus). `/admin/flags` shows every setting, from the same machine only, when the server is started with `KYOJIN_ADMIN_FLAGS=1`.

</details>

## See it work

<p align="center"><img src="assets/worlds.webp" alt="Five animated 3D worlds built from the same prompts by four local models running on Kyojin: Muse Glimmer 1.5 (RTX 3090), Mistral 5 Nano and Hy4.1 Flash (Strix Halo), and DeepSeek V4.1 Flash (Mac Studio M5 Ultra)" width="100%"></p>

The same five prompts across our four flagship local models (Muse Glimmer 1.5, Mistral 5 Nano, Hy4.1 Flash, DeepSeek V4.1 Flash). Each model wrote its 3D world in three.js, opened it, looked at it with vision, and went back to fix it. **[Explore all 20 interactive 3D worlds live in your browser →](https://yamzlabs.com/worlds/)**

## Speed

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
    <img src="assets/speed-light.svg" alt="Tokens per second. Mac Studio M5 Ultra: Mistral 5 Nano writes 189 on code and 479 for eight users, reads 6,564, Muse Glimmer 1.5 writes 131 on code and 369 for eight users, reads 1,908, DeepSeek V4.1 Flash writes 91 on code and 121 for eight users, reads 2,321, Hy4.1 Flash writes 65 on code and 135 for eight users, reads 2,503; NVIDIA RTX 3090: Muse Glimmer 1.5 writes 138 on code and 394 for eight users, reads 2,814; AMD Strix Halo: Mistral 5 Nano writes 74 on code and 170 for eight users, reads 2,267, Muse Glimmer 1.5 writes 43 on code and 110 for eight users, reads 683, Hy4.1 Flash writes 32 on code and 61 for eight users, reads 932" width="100%">
  </picture>
</p>

This is the real server, over HTTP, with each model's own drafting. **DeepSeek V4.1 Flash on our Mac still writes at 69 tok/s after 522K tokens, just like after 8K.** Dashed bars on Hy4.1 Flash mark early support — it runs today, and speed tuning is high on our next list.

<details>
<summary><b>The numbers and how we measured</b></summary>

| | Code | Prose | Eight users | Reading 8K |
|---|---:|---:|---:|---:|
| **Mac Studio M5 Ultra** | | | | |
| Mistral 5 Nano 95B (MXFP4) | 189 | 160 | 479 | 6,564 |
| Muse Glimmer 1.5 30B (NVFP4) | 131 | 104 | 369 | 1,908 |
| DeepSeek V4.1 Flash (EXL3 2.9 bpw) | 91 | 61 | 121 | 2,321 |
| Hy4.1 Flash (EXL3 4.0 bpw, early) | 65 | 65 | 135 | 2,503 |
| **NVIDIA RTX 3090** | | | | |
| Muse Glimmer 1.5 30B (NVFP4) | 138 | 119 | 394 | 2,814 |
| **AMD Strix Halo** | | | | |
| Mistral 5 Nano 95B (MXFP4) | 74 | 62 | 170 | 2,267 |
| Muse Glimmer 1.5 30B (NVFP4) | 43 | 39 | 110 | 683 |
| Hy4.1 Flash (EXL3 4.0 bpw, early) | 32 | 31 | 61 | 932 |

Tokens per second, Kyojin 2.0.0, 31 December 2026. Median of three runs, temperature 0, each model's default thinking. One user: 512-token answers. Eight users: eight different prompts, added up while all eight write. Reading: a new prompt of about 8,000 tokens; the first read of the 522K conversation takes 164 seconds.

Our Mac has 64 GPU cores. Our RTX 3090 is held at 300 W, and runs eight users with `--slots 10 -c 116736`. Full measurement and default-precision details are in the [setup notes](docs/SETUP_NOTES.md#known-limits).

Try yours, from a clone of this repository: `bash benchmarks/repro.sh --base http://localhost:8080/v1 --reps 3 --max-tokens 512`

</details>

## What you get

- **One engine on Mac, NVIDIA and AMD.** One server, one scheduler, one cache, one drafting system. What we improve there helps all three.
- **Made for coding agents.** Claude Code, OpenCode, Codex and Hermes connect with one command, and several can work at the same time.
- **It remembers what it read.** A long conversation does not start from zero at every message. On a Mac it is kept on the SSD after a restart ([how to turn it off](docs/SETUP_NOTES.md)); elsewhere, [one setting](docs/SETUP_NOTES.md) turns that on.
- **Drafting built in.** Kyojin guesses the next words and the big model checks them, for one user or for eight.

## What runs where

| | Mac, 256 GB | Strix Halo, 128 GB | NVIDIA, 24 GB |
|---|:---:|:---:|:---:|
| **Mistral 5 Nano 95B** | ● | ● | |
| **Muse Glimmer 1.5 30B** | ● | ● | ● |
| **DeepSeek V4.1 Flash** | ● | | |
| **Qwen4 35B** | ● | ● | ● |
| **Qwen3.8 27B** | ● | ● | ● |
| **Hy4.1 Flash** | ● | ● | |
| **GLM-5.3 Flash, Qwen3.8 Flash-Next** | ○ | ● | |

<sub>● we run it ourselves · ○ supported, not tested by us yet · empty: too big for that memory or not supported there in V2. Qwen4 35B on a Mac: download the pack yourself, then <code>kyojin launch --model YOUR_PACK</code>. Each model has its own licence, shown on its Hugging Face page.</sub>

Another model made of the same blocks should run too, from EXL3, GGUF, NVFP4, MXFP4 or FP8 weights: see [Serve any model](docs/SERVE_ANY_MODEL.md). Using MiMo, Flint, or DeepSeek on Strix Halo? Stay on 1.x for those.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/how-dark.svg">
    <img src="assets/how-light.svg" alt="Models are described as blocks, one shared engine runs them, and only the innermost kernels are written for each chip" width="100%">
  </picture>
</p>

To Kyojin (巨人, *giant* in Japanese), a model is a set of blocks. A new model made of blocks we already have starts with all the speed work done on them. Only the innermost kernels are written for each chip. [ARCHITECTURE.md](ARCHITECTURE.md) tells the rest in one page.

## What's next

The foundation took us a bit more than a month. Now that it is there, updates should come much faster:

- **More speed**, block by block, on all three machines. Hy4.1 Flash is high on that list.
- **Smoother agents**, especially when several work at once.
- **New models.** Kimi K3.2 Flash, once its weights are out.
- **Our own calibrated packs**, whenever we can make a good one.

## Thank you

Kyojin stands on [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [MLX](https://github.com/ml-explore/mlx) and [llama.cpp](https://github.com/ggml-org/llama.cpp). We also learnt a lot from [Gufo](https://github.com/gufo-org/gufo), [Crucible](https://github.com/jaedync/crucible-strix-halo), [Strata](https://github.com/Niko1221/Strata), [qwengine](https://github.com/satellitedown/qwengine), [oMLX](https://github.com/jundot/omlx), [mlx-serve](https://github.com/ddalcu/mlx-serve), [Splash](https://github.com/incoai/splash) and [DankAttn](https://github.com/Dankpaws/DankAttn), who share how they do it. What each one brought us is in [CREDITS.md](CREDITS.md). And thank you to everyone who tested 1.x and sent changes: [@resynth](https://github.com/resynth), [@MangetsuC](https://github.com/MangetsuC), [@twstagg](https://github.com/twstagg), [@felladrin](https://github.com/felladrin), [@razethion](https://github.com/razethion), [@thebigen01](https://github.com/thebigen01), [@zaxbysauce](https://github.com/zaxbysauce), [@nobert](https://github.com/nobert), [@mostlygeek](https://github.com/mostlygeek), [@Idriss091](https://github.com/Idriss091), [@JoaoFay](https://github.com/JoaoFay), [@Shoresh613](https://github.com/Shoresh613), [@kh0pper](https://github.com/kh0pper), [@plprofetes](https://github.com/plprofetes), [@BillyOutlast](https://github.com/BillyOutlast), [@allarac](https://github.com/allarac), [@alexdelprete](https://github.com/alexdelprete), and community benchmarkers @ilikenwf, @kamjin3086, @OleksKon, @spawnax, @alanoo81, @dturini12, @ChrisC381, @morrisfamily, @xXm-mXx. `GET /metrics` was started by [@nobert](https://github.com/nobert) and grew with [@alexdelprete](https://github.com/alexdelprete).

Kyojin is MIT: run it, take a kernel, build your own thing with it. If you make a block faster or something breaks, [come and tell us](https://github.com/Yamz-Labs/kyojin/issues).
