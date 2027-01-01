# Setup notes

The small things that help once Kyojin is running. New here? Start with the [README](../README.md).

## Before you start

- **Memory decides what fits.** DeepSeek and Mistral 5 Nano need much more than a 24 GB card. DeepSeek is also a 416 GB download, and it reads part of its tables from the SSD while it runs. It fills most of a 256 GB Mac: close other heavy apps first. Hy4.1 Flash is a 116 GB download.
- **Strix Halo: give the GPU its memory.** Linux lends it half of the RAM by default. For the big models on a 128 GB machine, add `ttm.pages_limit=31457280 ttm.page_pool_size=31457280` to the kernel command line (120 GB) and restart.
- **Slots on a 24 GB card.** Kyojin picks automatic slots so each conversation can reach 64K tokens (4 for Muse 30B, 1 for Qwen 27B; other requests queue). For up to 10 users on Muse in fp16: `--slots 10 -c 116736`.
  On Qwen 27B, multiple concurrent slots need a shorter context (`-c`) or compressed KV (chosen automatically when fp16 does not fit).
- **Each model has its own licence**, shown on its Hugging Face page. Most here are Apache-2.0 or MIT. Mistral 5 Nano, Qwen3.8 Flash-Next and Hy4.1 Flash have their own terms: read them first if you sell access to a model, or if your company is very large. The MIT licence covers the engine only.
- **Windows is not supported.** Tested on macOS (Apple Silicon) and Linux only; community Windows ports are welcome. WSL2 should behave like Linux, though untested.
- **Coming from 1.x?** Most 1.x packs (Qwen3.8 27B, Flash-Next, GLM-5.3 Flash, Hy4 Flash, Inkling 2 Mini) and command-line flags still work. The old start scripts are replaced by `kyojin launch --model YOUR_PACK`.

## Installing

**Tested hardware:** V2.0 is tested and supported on an Apple Silicon Mac (M5 Ultra, 256 GB), an NVIDIA RTX 3090 (24 GB) and an AMD Strix Halo (`gfx1151`, 128 GB). Prebuilt binaries ship for RTX 3090 and Strix Halo (Linux glibc 2.39+); macOS uses MLX directly. Other Apple Silicon Macs and NVIDIA RTX 30-series+ GPUs work when the model fits (the installer compiles from source once if no prebuilt matches). On AMD, the installer targets Strix Halo only ([docker/Dockerfile](../docker/Dockerfile) shows how to build for another card). Community reports and fixes for other hardware are welcome in [issues](https://github.com/Yamz-Labs/kyojin/issues).

On another NVIDIA card (RTX 30 series or newer), or when the ready-made engine does not fit your system, the installer tries to compile it from source and says so if that fails. It takes 10 to 30 minutes on 8 cores or more, longer on fewer, once. To compile on NVIDIA, install the [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) (version 12 or 13, the installer takes the PyTorch that matches) and a C++ compiler first (`sudo apt install build-essential`).

## Docker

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

## Using it

- **From another machine:** `kyojin launch --host 0.0.0.0`, then over there `kyojin connect claude --url http://ADDRESS:8080`. Kyojin asks for no password, so do this only on a network you trust.
- **Port 8080 already used?** `kyojin launch --port 8081`. `kyojin connect claude` and `kyojin top` find it by themselves.
- **Another revision of a model.** `KYOJIN_MODEL_REVISION=BRANCH kyojin launch --model-id ID` downloads that branch, tag or commit of the model's repository instead of the one the catalog pins, into its own folder. A branch is downloaded once; delete the folder to fetch it again. The catalog's size and memory figures are those of the pinned revision.
- **Stop, update, remove.** Ctrl-C stops it: replies in progress get 10 seconds to finish, then the saved prompts are written. Run the install line again to update. To remove it, delete `~/.kyojin` (engine and models), `~/.local/bin/kyojin`, `~/.cache/kyojin` and `~/.cache/kyojin_core` (compiled kernels), and on a Mac `~/Library/Caches/kyojin` (saved prompts, up to 100 GB).
- **Your conversations on disk.** Kyojin sends nothing out. On a Mac, saved prompts are in `~/Library/Caches/kyojin/kvdisk`: they are not plain text, but treat them as private. To erase them, stop Kyojin and delete that folder. To save nothing, start with `KYOJIN_KV_DISK_OFF=1 kyojin launch`.

## Known limits

- **Tiny differences exist.** When two words have almost the same score, the same request can pick a different one from one run to the next, even at temperature 0, alone or in a group.
- **A little precision for speed.** By default, some large layers run in 8 bits instead of 16: while writing on Mac and Strix Halo, while reading long prompts with Muse on NVIDIA. In our tests, 0.7 to 1.6 % of the word choices changed against exact 16 bits, and the text quality we measured on Mac and Strix Halo stayed the same. To go back: `KYOJIN_DENSE_BITS=16 KYOJIN_PF_INT8=0 kyojin launch`.
- **Long documents take time.** Reading a 522K-token prompt on DeepSeek V4.1 Flash (Mac M5 Ultra) takes 164 seconds, and concurrent very long prompts queue behind each other. Maximum context depends on memory: 524K tokens for DeepSeek V4.1 Flash on 256 GB Mac and Mistral 5 Nano on 128 GB Strix Halo, up to 524K planned for Hy4.1 Flash on Mac and Strix Halo (tested to 35K), and 179K for Muse Glimmer 1.5 on a 24 GB RTX 3090 (or >500K for one user with `--k-bits 8 --v-bits 8`, at 12–17 % slower short decode).
- On Mac, models with fixed `swa_pool` position tables keep the 64K planning context: no automatic growth past it (set `-c` for more).
