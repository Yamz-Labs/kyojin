# Credits

Kyojin owes a lot to other people's work: their code, their ideas, and the numbers they published.

## Code that is in Kyojin

These projects have code, kernel text or tables in this tree. [NOTICE](NOTICE) says which files, under which licence.

- [ExLlamaV3](https://github.com/turboderp-org/exllamav3) by turboderp: the base of our CUDA and ROCm kernels and of the EXL3 format.
- [MLX](https://github.com/ml-explore/mlx) by Apple: the Mac backend, and how to write fast attention and matrix-vector kernels in Metal.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): the GGUF format and its quantization tables.
- [vLLM](https://github.com/vllm-project/vllm): how compressed NVFP4 scales are decoded.
- [oMLX](https://github.com/jundot/omlx): Metal kernel schedules for MoE, linear attention and sparse attention.
- [mlx-serve](https://github.com/ddalcu/mlx-serve) by David Dalcu: a fused sparse latent-attention kernel.
- [Sushi](https://github.com/beamivalice/sushi): fused stage and MoE layouts on Apple Silicon.
- [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention): chunked linear-attention recurrences for long prompts.
- [mlx-vlm](https://github.com/Blaizzy/mlx-vlm): reference implementations that parts of our Mac model and vision code follow.
- [Composable Kernel](https://github.com/ROCm/composable_kernel) by AMD (MIT): the attention kernels inside `libckmla.so`, the prefill library for Strix Halo.
- [ERNIE-5.5-Flash](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) by Baidu: the encoder and reply parser for its chat protocol (`ernie_encoding.py`, `ernie_decoding.py`).
- [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai): chat encoding ported in `ds41_render.py`.
- [GLM-5.3-Flash](https://huggingface.co/zai-org) and [Qwen3.8](https://huggingface.co/Qwen): modified chat templates.

Kyojin also runs on [PyTorch](https://github.com/pytorch/pytorch), [Triton](https://github.com/triton-lang/triton), [mlx-lm](https://github.com/ml-explore/mlx-lm) and Hugging Face [tokenizers](https://github.com/huggingface/tokenizers).
`kyojin launch` downloads packs made by meta-models, mistralai, deepseek-ai, turboderp, unsloth, bartowski, Mia-AiLab, Mattres and RadixArk. Thank you.
[Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) is by Tencent, under the [Tencent Hy License 1.0](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE): it is derived from Apache-2.0, and large businesses that sell API access to a model need a separate licence for it (Section 10).

## Ideas and published numbers

No code from the projects below is in Kyojin. Where one of our files follows their design, it was written here and its header says so.
(One ExLlamaV3 kernel that we ship describes its own structure as QTIP-style.)

Formats and quantization:

- [QTIP](https://arxiv.org/abs/2406.11235): trellis codes with incoherence processing.
- [YAQA](https://arxiv.org/abs/2505.22988): a better rounding rule; our converter has a clean-room prototype.
- [FITQ](https://github.com/Morrowmake/fitq): a trellis format decoded with plain integer operations, without lookup tables.
- [CurveTQ](https://arxiv.org/abs/2610.09212): putting curvature into the trellis search itself, without rotation.
- [TurboQuant](https://arxiv.org/abs/2504.19874): the method behind our TurboQuant KV cache (the kernels come with ExLlamaV3 and our port of them).
- [PolarQuant](https://arxiv.org/abs/2502.02617): quantizing the KV cache in polar coordinates.
- [SealKV](https://arxiv.org/abs/2612.02036): compress only complete blocks, and subtract each block's mean first.

Engines, kernels and measurements:

- [Gufo](https://github.com/gufo-org/gufo) (MIT): caching built for coding agents; the structure of one of our Strix attention kernels follows its design.
- [GSQ-RCO-fork](https://github.com/8-momo-8/GSQ-RCO-fork) (a Gufo fork): the rule for drafts copied from the conversation, and a drafter pack format.
- [Crucible](https://github.com/jaedync/crucible-strix-halo) (Apache-2.0): what several users with exact speculative decoding can reach on Strix Halo.
- [Strata](https://github.com/Niko1221/Strata) and [alesha-pro's fork](https://github.com/alesha-pro/Strata) (MIT): int8 KV cache and copy drafting on one RTX 3090.
- [seppia](https://github.com/sfumato-ai/seppia) (BUSL-1.1, ideas only): how far a small C++/CUDA engine can push Qwen4 35B on one RTX 3090.
- [qwengine](https://github.com/satellitedown/qwengine) (Apache-2.0): reusing suffixes across requests as drafts.
- [danbunnell](https://github.com/danbunnell/muse-glimmer-1.5-rtx3090) (Apache-2.0): a 16-node draft tree fits in one verify step; 32 nodes was slower.
- [cantkow](https://github.com/cantkow/muse-glimmer-15-30b-exl3-m5-ultra): pack the drafter to 4 bits at load on Apple Silicon.
- [lucasmcoleman](https://github.com/lucasmcoleman/nemochonk-gufo-extension): a 4-bit copy of dense layers for decoding, with its accuracy cost stated.
- [snailbrainx](https://github.com/snailbrainx/qwen4-35b-strix-halo): repacked experts and drafting on Strix Halo, with raw results.
- [DankAttn](https://github.com/Dankpaws/DankAttn) (MIT): speculation and batching should return the same tokens as running alone.
- [PonyExl3](https://github.com/beamivalice/PonyExl3) and [omlx-exl3](https://github.com/daig/omlx-exl3): how to decode EXL3 in Metal.
- [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) (MIT): draft trees and a more compact INT4 layout.
- [LazyLocalLLM](https://github.com/LazyLocalLLM/glm53-m5-ultra): launch the next verify step before reading the previous one.
- [Splash](https://github.com/incoai/splash) (Apache-2.0): DFlash2 drafts with specialized Metal kernels and continuous batching on Apple Silicon.
- [ninfer-metal](https://github.com/scoltzero/ninfer-metal) (GPL-3.0, ideas only): a Metal engine tailored to each model, with its own 4-bit format.
- [RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-DFlash2) (Apache-2.0): drafting tokens in parallel for the target model to verify.
- [tqLLM](https://www.tqllm.com/inkling.html): published exact speculative results on Inkling-2-Mini.

Published results that told us what our cards can do:
[TheInfamousJrod](https://github.com/TheInfamousJrod/muse-glimmer-1.5-30b-sm86-sm120-tuning),
sayomiyori ([Glimmer](https://github.com/sayomiyori/glimmer15-lab), [Qwen4](https://github.com/sayomiyori/qwen4-35b-a3b-lab)),
[r0b0tlab](https://github.com/r0b0tlab/qwen38-exl3-dflash2),
[lilidl-nft](https://github.com/lilidl-nft/qwen38-27b-rtx3090),
[rafaelkupper](https://github.com/rafaelkupper/qwen4-35b-3090),
[unsignedchad](https://github.com/unsignedchad/qwen4-freetoken-mtp),
[franzmoca](https://github.com/franzmoca/muse-glimmer-gufo-extension),
[LILDOUBLE](https://github.com/LILDOUBLE/qwen4-35b-strix-halo-laptop).

## People

Thank you to everyone who tested, reported issues, benchmarked and sent changes:
[@resynth](https://github.com/resynth), [@MangetsuC](https://github.com/MangetsuC), [@twstagg](https://github.com/twstagg), [@felladrin](https://github.com/felladrin), [@razethion](https://github.com/razethion), [@thebigen01](https://github.com/thebigen01), [@zaxbysauce](https://github.com/zaxbysauce), [@nobert](https://github.com/nobert), [@mostlygeek](https://github.com/mostlygeek), [@Idriss091](https://github.com/Idriss091), [@JoaoFay](https://github.com/JoaoFay), [@Shoresh613](https://github.com/Shoresh613), [@kh0pper](https://github.com/kh0pper), [@plprofetes](https://github.com/plprofetes), [@BillyOutlast](https://github.com/BillyOutlast), [@allarac](https://github.com/allarac), [@alexdelprete](https://github.com/alexdelprete), and community benchmarkers @ilikenwf, @kamjin3086, @OleksKon, @spawnax, @alanoo81, @dturini12, @ChrisC381, @morrisfamily and @xXm-mXx. `GET /metrics` was started by [@nobert](https://github.com/nobert) and expanded with [@alexdelprete](https://github.com/alexdelprete).

If your work was used and missed, or described inaccurately, open an issue to have it fixed.
