# Third-Party Notices (`kyojin_core/ext`)

This file covers the vendored directories only; the full list for the whole tree is in the root `NOTICE`.

This directory vendors permissive-licensed GPU kernel sources and wrappers so `kyojin_core`
runs natively on AMD ROCm HIP and NVIDIA CUDA without external engine trees.

1. **ExLlamaV3** (`turboderp-org/exllamav3`)
   - Paths: `kyojin_core/ext/csrc/`, `kyojin_core/ext/exl3_linear.py`, `kyojin_core/ext/gdn_fn/`, `kyojin_core/ext/attn_fn/`
   - Copyright (c) 2025 Turboderp
   - License: MIT (full text in `kyojin_core/ext/LICENSE`)

2. **Flash Linear Attention (`fla`)** (`fla-org/flash-linear-attention`, v0.5.2)
   - Paths: `kyojin_core/ext/fla/`
   - License: MIT (full text in `kyojin_core/ext/fla/LICENSE`)
