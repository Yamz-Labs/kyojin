# Install on Windows 11 (Strix Halo, gfx1151): experimental

Native Windows, not WSL2. One target: Windows 11 x64, AMD Ryzen AI Max (gfx1151), current Adrenalin driver, Python 3.12. Everything lives in `.venv-win` inside the clone; nothing is installed into the system Python. Linux remains the primary platform: [install.md](../install.md).

## Status

Verified on one machine (ASUS ProArt PX13, Ryzen AI Max+ 395, 128 GB, Adrenalin 32.0.32015.7029), including a run of the steps below from a fresh clone on release 1.8.9. On release 1.9.3 (commit `116a883`), `build`, `check` and serving Qwen3.8-27B 4.00 bpw were repeated with an existing `.venv-win` (`setup` was not rerun): replies at temperature 0 were identical with and without MTP, and warm decode of 256 tokens was 10.8 to 10.9 tok/s plain and 14.4 to 15.9 tok/s with MTP (2 runs, dynamic GPU memory mode) **[V]**. Unless a release is named, the other models and figures below are from 1.8.9. Larger models were also run, on local development branches: see [Larger models](#larger-models-run-on-local-development-branches). Reports from other machines are welcome (attach the `logs\windows\...` folder, see the end).

| Works **[V]** | Not verified |
|---|---|
| Build of `exllamav3_ext` (MSVC host, clang-cl, hipcc), about 12 to 21 min | MoE packs other than those listed as working: GLM, MiMo, DeepSeek |
| Qwen3.5-9B and Qwen3.8-27B (EXL3 4.00 bpw) through `tools/qwen/serve.py`, 27B with MTP, identical text at temperature 0 | `tools/glm/serve.py`, `tools/mimo/serve.py` |
| Qwen3.5-35B-A3B (MoE, `mcg` codebook, 4.00 bpw): about 2700 tok/s prefill, 47 to 55 tok/s decode | Flash-Next 3.05 bpw (estimated to fit the GPU); image input on Flash-Next |
| Qwen3.8-Flash-Next 2.05 bpw (`turboderp/Qwen3.8-Flash-Next-exl3`, branch `2.05bpw_h4_ng4`, 58 GiB on disk, `mul1`; the 24 GiB n-gram table is streamed from disk): loads in 41 s (173 s to ready on a cold cache), about 1100 tok/s prefill and 25 to 26 tok/s plain decode at 2K tokens, 42 GB of GPU memory, no TDR | n-gram table in RAM (`--ngram-ram`) and lowering the GPU-dedicated memory |
| JIT HIP kernels `gdn_hf` and `ple` (bitwise equal to the fallback on one prompt) | JIT kernels `gr_mix`, `qsa_pf` |
| A 13-request soak and a distinct-prompt soak with no TDR | Packs whose weights, not counting an n-gram table, exceed about 85 GiB (see GPU memory below) |
|  | Old public packs without a codebook entry (for example `turboderp/Qwen3-30B-A3B-exl3`): they decode at about 10 tok/s here, probably because the fast MoE decode kernels need a `mul1` or `mcg` pack **[?]** |

Linux-only server features (swap read-back, page-cache control) degrade quietly. Single runs on 1.8.9, not benchmarks: Qwen3.5-9B decodes 33 tok/s, Qwen3.8-27B 12.6 tok/s plain and 14.4 tok/s with MTP on prose.

### Larger models, run on local development branches

Same machine. These runs used development branches that carry the Windows changes together with other local work, not a clean checkout of this release, so treat the figures as indications. The 1.8.26 runs used a fixed 96 GB GPU carve-out.

| Model | Release and GPU memory | Result **[V]** |
|---|---|---|
| Qwen3.8-Flash-Next 4.05 bpw (`turboderp/Qwen3.8-Flash-Next-exl3`, branch `4.05bpw_h6_ng6`; about 64 GiB of weights, the 36 GiB n-gram table streamed from disk) | 1.8.26, 96 GB carve-out | Decode 19.7 to 19.9 tok/s plain, 29 to 41 with `--draft-policy mix`; prefill about 1120 to 1280 tok/s; prompts up to 33K tokens; loads with a 131072-token context |
| Qwen3.5-122B-A10B, the community pack `UnstableLlama/Qwen3.5-122B-A10B-heretic-v2-exl3-4.06bpw` (61 GiB, no MTP weights) | 1.8.26, 96 GB carve-out | Decode 17.3 to 17.5 tok/s, prefill about 1030 tok/s at context 8192; image input answered seven test images correctly with thinking fully on and with thinking off |
| Qwen3.5-35B-A3B 4.00 bpw | 1.9.3 plus local commits, dynamic mode | Decode 46 to 48 tok/s, prefill about 2500 tok/s at context 16384 |

The driver's `serve` always passes `--no-vision`; the image test started `tools/qwen/serve.py` directly.

## Prerequisites

| Need | How |
|---|---|
| Windows 11 x64, gfx1151 GPU, current Adrenalin driver | AMD driver page |
| Git | `winget install Git.Git` |
| uv | `winget install astral-sh.uv`, then open a new terminal |
| Visual Studio 2022 Build Tools with "Desktop development with C++" and a Windows 10/11 SDK | Visual Studio Installer; `doctor` prints the exact missing piece |
| Developer Mode (the repo has git symlinks) | Settings > System > For developers |
| Disk | at least 40 GB free (estimate; `.venv-win` holds the ROCm SDK, about 12 GB, plus torch and the build tree) |
| Free GPU | stop other GPU workloads (an LLM server holding VRAM makes every probe misleading) |

## Install

Clone to a short path without spaces, with symlinks enabled. Use the explicit `uv run --no-project python ...` form: `uv run --no-project scripts\windows\kyojin_win.py` failed with "os error 3" on the test machine, and plain `uv run` inside the repo would install the project (CPU/CUDA torch).

```powershell
git clone -c core.symlinks=true https://github.com/Yamz-Labs/kyojin C:\k
cd C:\k
uv run --no-project python scripts/windows/kyojin_win.py doctor
uv run --no-project python scripts/windows/kyojin_win.py setup
uv run --no-project python scripts/windows/kyojin_win.py build
uv run --no-project python scripts/windows/kyojin_win.py check
```

- `doctor` checks the machine and prints the fix for anything missing. No FAIL is the bar.
- `setup` creates `.venv-win` (an exact uv-managed CPython 3.12.16), installs ROCm torch and the SDK from AMD's nightly index, `triton-windows` and the requirements, all pinned (`scripts/windows/constraints-win.txt`).
- `build` compiles the extension with MSVC (host) and hipcc (device). About 12 minutes for a full compile (4 parallel jobs, 31.6 GB of RAM visible to Windows on the test machine) on 1.8.9, and 20.8 minutes on 1.9.3 with 6 jobs **[V]**; reruns reuse the objects. Add `--clean` after changing headers: Windows+HIP builds do not track header dependencies.
- `check` must print `PASS=4` (rocm_sdk, torch_gpu, triton, extension) **[V]**.

To build by hand instead of through the driver: open a VS x64 developer shell, export the variables that `sdk_env()` in `scripts/windows/kyojin_win.py` sets (ROCm paths, `PYTORCH_ROCM_ARCH=gfx1151`, `DISTUTILS_USE_SDK=1`, `CC` and `CXX` pointing at the SDK's `clang-cl.exe`, `EXL3_ROCM_SDK`), then run `python setup.py build_ext --inplace` in the repository root.

## Get a model and serve it

Use a pack that includes the MTP head if you want speculative decoding (`turboderp/Qwen3.5-9B-exl3` has none). Branch names use two zeros (`4.00bpw`).

```powershell
.venv-win\Scripts\hf.exe download turboderp/Qwen3.8-27B-exl3 --revision 4.00bpw --local-dir C:\models\qwen38-27b-4bpw
uv run --no-project python scripts/windows/kyojin_win.py serve --model C:\models\qwen38-27b-4bpw -- --draft-policy mtp
```

`serve` runs `tools/qwen/serve.py` with `-c 8192 --no-vision --draft-policy off`; anything after `--` is passed through and overrides those defaults. The first start takes minutes (Triton, HIP kernels and the dense-GEMM tuning are built and cached; the second start took 9 s on the 9B pack **[V]**). Wait for `qserve: READY`; until then the port already answers, but chat requests get `503 {"error": {"message": "Loading model"}}` and `/health` reports loading **[V]**.

Ask it something. PowerShell strips quotes inside `-d '...'`, so put the JSON in a file, quote `@file`, and use the served model id (`/v1/models`):

```powershell
curl.exe -s 127.0.0.1:8000/v1/models
'{"model":"Qwen3.8-Flash-Yamz","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}' | Set-Content -Encoding ascii req.json
curl.exe -s 127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "@req.json"
```

Add `"stream":true` and `curl.exe -N` for streaming. `"speculative":false` turns the MTP drafter off for one request.

## Limits to know

- GPU memory mode matters. The memory figures below were measured with a fixed 96 GB GPU carve-out. In dynamic (shared) GPU memory mode the same machine failed (HIP error 719, or a hang) once about 61 GiB of device plus pinned host memory was resident, and the free memory torch reports is not reliable there (observed 2026-11-20, Adrenalin 26.10.1 and 26.11.2). For models larger than about 55 GiB, use a fixed carve-out.
- GPU memory: torch reports 107.87 GiB; on an idle GPU, allocations in 256 MiB, 1 GiB and 4 GiB chunks ran out at about 100 to 101.75 GiB, and a single 88 GiB block worked while 96 GiB failed **[V]**. Plan for about 100 GiB in total, less if another program holds GPU memory. Count the weights, not the file size: Flash-Next's n-gram embedding table (24 to 48 GiB, depending on the pack) is read from disk and stays off the GPU, so the 58 GiB 2.05 bpw pack used 42 GB of GPU memory **[V]**. The 3.05 bpw pack is estimated to need about 57 GB **[I, not run]**. The 4.05 bpw pack keeps about 64 GiB of weights in a 96 GB carve-out; its total GPU memory use was not recorded.
- Task Manager on the test machine shows 95.8 GB of dedicated GPU memory and a 15.8 GB shared limit (half of the RAM Windows sees). With the 2.05 bpw Flash-Next pack serving and other programs running, the server used about 9 GB of host memory (12 GB committed) and 6 to 10 GB of the 31.6 GB were free **[V]**; streaming a larger n-gram table may need more.
- Windows sees only part of the RAM on the test machine (31.6 GB of 128 GB) **[V]**.
- Use `127.0.0.1`, not `localhost`, in clients. On Windows `localhost` resolves to the IPv6 address `::1` first, the server listens on IPv4 only, and Windows takes about 2 s to refuse a connection to a closed local port, so a client such as Python `urllib` or `requests` waits that long before every new connection. On the test machine this made `tools/bench.py` read 860 tok/s prefill instead of 2862 for the same prompt **[V]**; `curl.exe` is not affected. `tools/bench.py` uses `127.0.0.1` by default on Windows.
- Decode speed depends on what else you do with the machine. On the test machine, Qwen3.5-35B-A3B (MoE, `mcg` codebook) decoded at about 55 tok/s when left alone and between 30 and 47 tok/s while the desktop or a browser was in use; prefill was unaffected. Measure hands-off, and quote the undisturbed figure. The mechanism (the desktop sharing the GPU and memory with compute) is a guess **[?]**.

## Environment and caches

The driver sets what each step needs and nothing system-wide; every step logs its environment (secrets redacted) in the run folder.

| Step | Sets |
|---|---|
| `build` | `ROCM_HOME`, `ROCM_PATH`, `HIP_PATH`, `HIPCXX`, `HIP_DEVICE_LIB_PATH`, `PYTORCH_ROCM_ARCH=gfx1151`, `DISTUTILS_USE_SDK=1`, `CC`/`CXX` (the SDK's `clang-cl.exe`), `EXL3_ROCM_SDK`, `EXL3_HIP_DEFINES` (default `EXL3_HIP_STG_PAD`, as on Linux), `MAX_JOBS` (from free RAM, at most 6), `VSLANG=1033`, the VS developer environment |
| `serve` | `PYTHONPATH` (the clone), `PYTHONUTF8=1`, `EXL3_ROCM_SDK` (the runtime JIT finds `hipcc.exe` from it; `ROCM_PATH` and `HIP_PATH` are deliberately not set) |

Override the pins with `KYOJIN_ROCM_INDEX`, `KYOJIN_ROCM_VER`, `KYOJIN_TORCH_VER`, `KYOJIN_TRITON_SPEC` and `KYOJIN_PY`. Everything else is a normal `EXL3_*` switch from [env_vars.md](../env_vars.md).

Per-user caches all live under your profile folder (`%USERPROFILE%`); the cache root is `HOME` if you set it, else `USERPROFILE`:

| What | Where |
|---|---|
| Dense-GEMM tune file | `%USERPROFILE%\.cache\exllamav3\dense_gemm_tune.txt` (or `EXL3_DENSE_GEMM_TUNE_FILE`) |
| JIT HIP kernels (`*.hsaco`) | `%USERPROFILE%\.cache\exllamav3` |
| Triton | `%USERPROFILE%\.triton` (or `TRITON_CACHE_DIR`) |
| Build objects | `build\` in the clone |
| Run logs | `logs\windows\` in the clone (gitignored) |

If you built with an earlier version of this guide, your tune file may be in `<drive>:\tmp\.cache\exllamav3`; move it to the folder above to keep the tuning.

## Moving the pins

The working set is pinned in two places: the constants at the top of `scripts/windows/kyojin_win.py` (torch, ROCm, triton-windows, the AMD index) and `scripts/windows/constraints-win.txt` (every other package, exact `==`, no pre-releases). To move them:

1. Change the constants (or set the `KYOJIN_*` environment overrides to try first) and edit the constraints file.
2. Prove the constraints resolve for BOTH install steps (Windows, Python 3.12): the two `uv pip compile ...` commands in the header of `constraints-win.txt`. A pin that no longer resolves fails here, before a 9 GB download.
3. `setup --recreate`, then `build --clean`, `check`, and one served completion.
4. Compare the installed set with the file: every constraints line must appear in `uv pip freeze --python .venv-win\Scripts\python.exe`.
5. Update the pinned versions in `kyojin_win.py` and `constraints-win.txt` together, and state them in the PR.

If a pinned nightly wheel disappears from AMD's index, `doctor` (amd_index) says so; move the pin to a wheel that exists on the index and rerun the verification above.

## When something fails

Every `kyojin_win.py` command writes `logs\windows\<timestamp>-<command>\`. Send that whole folder (`FAILURE.md` first, then `run.log` and the numbered step logs). Secrets in the environment snapshot are redacted. Do not paste screenshots of the console only: the folder has the full output.

Run the driver's own tests anywhere (no GPU, no Windows): `python -m unittest scripts/windows/test_kyojin_win.py`.
