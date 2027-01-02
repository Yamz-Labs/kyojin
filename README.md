<p align="center">
  <a href="https://yamzlabs.com">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="assets/titan-still.webp">
      <img src="assets/titan.webp" alt="Kyojin — big open models on your own machine" width="100%">
    </picture>
  </a>
</p>

<h1 align="center">Kyojin</h1>

<p align="center">
  <strong>Big models. Your machine.</strong><br>
  Native local inference for Apple Silicon, NVIDIA and AMD Strix Halo — OpenAI and Anthropic APIs for chat, tools and coding agents.
</p>

<p align="center">
  <a href="https://github.com/Yamz-Labs/kyojin/releases/latest"><img alt="Release" src="https://img.shields.io/badge/release-v2.0.0-002fa7?style=flat-square"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-111111?style=flat-square"></a>
  <a href="https://yamzlabs.com/worlds/"><img alt="Interactive 3D worlds" src="https://img.shields.io/badge/demo-20%203D%20worlds-002fa7?style=flat-square"></a>
  <a href="https://huggingface.co/yamz-labs"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/weights-Hugging%20Face-444444?style=flat-square&logo=huggingface&logoColor=white"></a>
  <a href="https://x.com/YamzLabs"><img alt="@YamzLabs on X" src="https://img.shields.io/badge/%40YamzLabs-111111?style=flat-square&logo=x&logoColor=white"></a>
</p>

<p align="center">
  <a href="https://yamzlabs.com"><b>Website</b></a> ·
  <a href="https://yamzlabs.com/worlds/"><b>3D worlds</b></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#speed">Speed</a> ·
  <a href="#what-runs-where">Models</a> ·
  <a href="#how-it-works">Architecture</a> ·
  <a href="docs/RELEASE_NOTES_V2.md">Release notes</a>
</p>

## Quick start

```bash
curl -fsSL https://raw.githubusercontent.com/Yamz-Labs/kyojin/main/install.sh | sh
kyojin launch            # detects hardware, downloads a fitting model, starts the server
```

Open **http://localhost:8080/ui** to chat, or connect a coding agent from another terminal:

```bash
kyojin connect claude    # or codex, opencode, hermes — add --write to save the config
```

Tested on a Mac Studio M5 Ultra (256 GB), an NVIDIA RTX 3090 (24 GB) and an AMD Strix Halo (128 GB, Ubuntu 24.04+). Other Apple Silicon Macs and NVIDIA RTX 30-series+ GPUs work when the model fits (the installer compiles from source once when no prebuilt binary matches). Docker, Strix Halo memory setup, custom ports, updates and removal: [setup notes](docs/SETUP_NOTES.md).

<details>
<summary><b>Build from source &amp; API endpoints</b></summary>

```bash
# Mac or NVIDIA. On AMD Strix Halo, use install.sh or Docker (bundles AMD's PyTorch).
git clone https://github.com/Yamz-Labs/kyojin && cd kyojin
pip install -e ".[cuda,chat]"           # Apple Silicon: ".[mlx,chat]"
python -m kyojin_core.ext.build         # once, on NVIDIA
python -m kyojin_core.server --model ./pack --device cuda --port 8080    # Mac: --device mlx
```

- **OpenAI API:** `/v1/chat/completions`, `/v1/completions`, `/v1/responses`
- **Anthropic API:** `/v1/messages`
- **Utility &amp; telemetry:** `/v1/models`, `/v1/tokenize`, `/health`, `/v1/stats`, `/metrics` (Prometheus), `/admin/flags` (localhost only, with `KYOJIN_ADMIN_FLAGS=1`)

</details>

## 20 worlds, coded by local models

Five prompts, four local models running on Kyojin V2. Each model coded its three.js world, rendered it, inspected the result with vision, and went back to fix it. Click any scene to open it live in your browser.

<sub>Columns (left → right): <b>DeepSeek V4.1</b> (Mac M5 Ultra) · <b>Mistral 5 Nano</b> (Strix Halo) · <b>Hy4.1 Flash</b> (Strix Halo) · <b>Muse Glimmer 1.5</b> (RTX 3090)</sub>

<p align="center">
  <a href="https://yamzlabs.com/worlds/#kyoto-fuji/deepseek-v4-1"><img src="assets/worlds/kyoto-fuji_deepseek-v4-1.webp" width="24%" alt="Kyoto &amp; Mt. Fuji — DeepSeek V4.1"></a>
  <a href="https://yamzlabs.com/worlds/#kyoto-fuji/mistral-5-nano"><img src="assets/worlds/kyoto-fuji_mistral-5-nano.webp" width="24%" alt="Kyoto &amp; Mt. Fuji — Mistral 5 Nano"></a>
  <a href="https://yamzlabs.com/worlds/#kyoto-fuji/hy4-1-flash"><img src="assets/worlds/kyoto-fuji_hy4-1-flash.webp" width="24%" alt="Kyoto &amp; Mt. Fuji — Hy4.1 Flash"></a>
  <a href="https://yamzlabs.com/worlds/#kyoto-fuji/muse-1-5"><img src="assets/worlds/kyoto-fuji_muse-1-5.webp" width="24%" alt="Kyoto &amp; Mt. Fuji — Muse Glimmer 1.5"></a>
  <br>
  <a href="https://yamzlabs.com/worlds/#viaduct-train/deepseek-v4-1"><img src="assets/worlds/viaduct-train_deepseek-v4-1.webp" width="24%" alt="Viaduct Train — DeepSeek V4.1"></a>
  <a href="https://yamzlabs.com/worlds/#viaduct-train/mistral-5-nano"><img src="assets/worlds/viaduct-train_mistral-5-nano.webp" width="24%" alt="Viaduct Train — Mistral 5 Nano"></a>
  <a href="https://yamzlabs.com/worlds/#viaduct-train/hy4-1-flash"><img src="assets/worlds/viaduct-train_hy4-1-flash.webp" width="24%" alt="Viaduct Train — Hy4.1 Flash"></a>
  <a href="https://yamzlabs.com/worlds/#viaduct-train/muse-1-5"><img src="assets/worlds/viaduct-train_muse-1-5.webp" width="24%" alt="Viaduct Train — Muse Glimmer 1.5"></a>
  <br>
  <a href="https://yamzlabs.com/worlds/#orrery/deepseek-v4-1"><img src="assets/worlds/orrery_deepseek-v4-1.webp" width="24%" alt="Celestial Orrery — DeepSeek V4.1"></a>
  <a href="https://yamzlabs.com/worlds/#orrery/mistral-5-nano"><img src="assets/worlds/orrery_mistral-5-nano.webp" width="24%" alt="Celestial Orrery — Mistral 5 Nano"></a>
  <a href="https://yamzlabs.com/worlds/#orrery/hy4-1-flash"><img src="assets/worlds/orrery_hy4-1-flash.webp" width="24%" alt="Celestial Orrery — Hy4.1 Flash"></a>
  <a href="https://yamzlabs.com/worlds/#orrery/muse-1-5"><img src="assets/worlds/orrery_muse-1-5.webp" width="24%" alt="Celestial Orrery — Muse Glimmer 1.5"></a>
  <br>
  <a href="https://yamzlabs.com/worlds/#glass-reef/deepseek-v4-1"><img src="assets/worlds/glass-reef_deepseek-v4-1.webp" width="24%" alt="Glass Reef — DeepSeek V4.1"></a>
  <a href="https://yamzlabs.com/worlds/#glass-reef/mistral-5-nano"><img src="assets/worlds/glass-reef_mistral-5-nano.webp" width="24%" alt="Glass Reef — Mistral 5 Nano"></a>
  <a href="https://yamzlabs.com/worlds/#glass-reef/hy4-1-flash"><img src="assets/worlds/glass-reef_hy4-1-flash.webp" width="24%" alt="Glass Reef — Hy4.1 Flash"></a>
  <a href="https://yamzlabs.com/worlds/#glass-reef/muse-1-5"><img src="assets/worlds/glass-reef_muse-1-5.webp" width="24%" alt="Glass Reef — Muse Glimmer 1.5"></a>
  <br>
  <a href="https://yamzlabs.com/worlds/#popup-book/deepseek-v4-1"><img src="assets/worlds/popup-book_deepseek-v4-1.webp" width="24%" alt="Pop-Up Book — DeepSeek V4.1"></a>
  <a href="https://yamzlabs.com/worlds/#popup-book/mistral-5-nano"><img src="assets/worlds/popup-book_mistral-5-nano.webp" width="24%" alt="Pop-Up Book — Mistral 5 Nano"></a>
  <a href="https://yamzlabs.com/worlds/#popup-book/hy4-1-flash"><img src="assets/worlds/popup-book_hy4-1-flash.webp" width="24%" alt="Pop-Up Book — Hy4.1 Flash"></a>
  <a href="https://yamzlabs.com/worlds/#popup-book/muse-1-5"><img src="assets/worlds/popup-book_muse-1-5.webp" width="24%" alt="Pop-Up Book — Muse Glimmer 1.5"></a>
</p>

<p align="center">
  <a href="https://yamzlabs.com/worlds/"><b>Explore all 20 interactive 3D worlds in your browser →</b></a>
</p>

## Speed

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
    <img src="assets/speed-light.svg" alt="Kyojin 2.0.0 measured HTTP throughput by machine and model (1 user code, 8 users total, reading 8K prompt)" width="100%">
  </picture>
</p>

<sub>Measured over HTTP on Kyojin 2.0.0 (31 December 2026), median of three runs, drafting on, temperature 0. RTX 3090 with eight users uses <code>--slots 10 -c 116736</code> (default: 4 slots). Dashed bars mark early Hy4.1 Flash support.</sub>

<details>
<summary><b>Full table &amp; benchmark script</b></summary>

| | 1 user (code) | 1 user (prose) | 8 users (total) | Reading 8K |
|---|---:|---:|---:|---:|
| **Mac Studio M5 Ultra** (64 GPU cores, 256 GB) | | | | |
| Mistral 5 Nano 95B (MXFP4) | 189 | 160 | 479 | 6,564 |
| Muse Glimmer 1.5 30B (NVFP4) | 131 | 104 | 369 | 1,908 |
| DeepSeek V4.1 Flash (EXL3 2.9 bpw) | 91 | 61 | 121 | 2,321 |
| Hy4.1 Flash (EXL3 4.0 bpw, early) | 65 | 65 | 135 | 2,503 |
| **NVIDIA RTX 3090** (24 GB, 300 W) | | | | |
| Muse Glimmer 1.5 30B (NVFP4) | 138 | 119 | 394 | 2,814 |
| **AMD Strix Halo** (gfx1151, 128 GB) | | | | |
| Mistral 5 Nano 95B (MXFP4) | 74 | 62 | 170 | 2,267 |
| Muse Glimmer 1.5 30B (NVFP4) | 43 | 39 | 110 | 683 |
| Hy4.1 Flash (EXL3 4.0 bpw, early) | 32 | 31 | 61 | 932 |

Tokens per second with each model's default thinking. One user: 512-token answers. Eight users: eight distinct prompts measured concurrently. Full precision and measurement details live in [setup notes](docs/SETUP_NOTES.md#known-limits).

Reproduce locally:

```bash
bash benchmarks/repro.sh --base http://localhost:8080/v1 --reps 3 --max-tokens 512
```

</details>

## What runs where

| | Mac Studio, 256 GB | Strix Halo, 128 GB | NVIDIA, 24 GB |
|---|:---:|:---:|:---:|
| **Mistral 5 Nano 95B** | ● | ● | |
| **Muse Glimmer 1.5 30B** | ● | ● | ● |
| **DeepSeek V4.1 Flash** | ● | | |
| **Qwen4 35B** | ● | ● | ● |
| **Qwen3.8 27B** | ● | ● | ● |
| **Hy4.1 Flash** | ● | ● | |
| **GLM-5.3 Flash, Qwen3.8 Flash-Next** | ○ | ● | |

<sub>● tested · ○ supported, not tested yet · blank: exceeds memory or unsupported in V2. Qwen4 35B on Mac: download the pack first, then run <code>kyojin launch --model YOUR_PACK</code>. Each model carries its own licence on Hugging Face.</sub>

Any other model built from the same blocks can load directly from EXL3, GGUF, NVFP4, MXFP4 or FP8 weights — see [Serve any model](docs/SERVE_ANY_MODEL.md). For MiMo, Flint or DeepSeek on Strix Halo, stay on 1.x.

## Built for agents

- **One-command agent setup.** Claude Code, Codex, OpenCode and Hermes connect directly through `/v1/messages`, `/v1/chat/completions` and `/v1/responses`.
- **Full tool stack.** Vision input, streaming tool-call arguments, reasoning channels and schema-constrained structured JSON.
- **Multi-user with drafting.** Continuous batching runs several conversations in parallel while speculative decoding stays active.
- **Persistent prefix cache.** Long sessions reuse prior turns in RAM and on SSD across restarts (enabled by default on Mac; opt-in via `--kv-disk` on Linux).

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/how-dark.svg">
    <img src="assets/how-light.svg" alt="Kyojin architecture: models compiled into shared blocks, served by one engine over Metal, CUDA and ROCm kernels" width="100%">
  </picture>
</p>

Kyojin (巨人, *giant*) represents every model as a graph of blocks over one shared server, scheduler, cache and drafter. Only the innermost kernels are written per chip — see [ARCHITECTURE.md](ARCHITECTURE.md).

## Good to know

- **No native Windows support.** Tested on macOS (Apple Silicon) and Linux (CUDA / ROCm).
- **One model per server.** Put [llama-swap](docs/INTEGRATIONS.md#several-models-llama-swap) in front for on-demand loading and idle unloading.
- **Single GPU per model in V2.0.** Multi-GPU layer split (`--part0-layers`) stays in 1.9.3 for now.

More hardware notes and trade-offs: [setup notes](docs/SETUP_NOTES.md) · [release notes](docs/RELEASE_NOTES_V2.md).

## Open source

Kyojin is MIT. It builds on code and ideas from across the open-source local AI community: [NOTICE](NOTICE) lists third-party code file by file, and [CREDITS.md](CREDITS.md) names the projects, papers, testers and contributors behind it.

Take a kernel, open a PR, or [report an issue](https://github.com/Yamz-Labs/kyojin/issues).

## Build it with us

Kyojin gets better when people try it on their own machines. Found something slow, broken or missing? Tell us, even if you don't have a fix. Got a faster kernel? Send it: every model that uses the same block gets faster too.

New here? Pick a [help wanted](https://github.com/Yamz-Labs/kyojin/labels/help%20wanted) issue or say hi in [Discussions](https://github.com/Yamz-Labs/kyojin/discussions). Everyone who helps is credited.
