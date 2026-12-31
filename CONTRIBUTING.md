# Contributing to Kyojin

Thank you for helping. Kyojin is one inference engine for Apple Silicon (MLX), NVIDIA (CUDA) and AMD Strix Halo (ROCm). Issues and pull
requests are welcome. By taking part you agree to the [code of conduct](CODE_OF_CONDUCT.md).

## Most wanted

- **Reports from other machines.** We test on an M5 Ultra, an RTX 3090 and a Strix Halo. What loads, what runs and what fails elsewhere is
  useful, even when the answer is "it does not work". Use the benchmark report or bug report form.
- **Faster blocks.** Every model that uses a block benefits.
- **Bug reports with logs**, and fixes to the documentation where the install left you stuck.

## Build from source

You need Python 3.11 or newer and a virtual environment:

```bash
git clone https://github.com/Yamz-Labs/kyojin && cd kyojin
python3 -m venv .venv && source .venv/bin/activate
```

**Mac (Apple Silicon)**

```bash
pip install -e ".[mlx,chat,add,test]"
```

**NVIDIA** (install the CUDA toolkit, same major version as PyTorch's, and a C++ compiler first)

```bash
pip install -e ".[cuda,chat,add,test]"
python -m kyojin_core.ext.build
```

**AMD Strix Halo** needs AMD's own PyTorch, installed before the package, with Python 3.12. `ROCM_TORCH` and `ROCM_SDK` in
[install.sh](install.sh) give the versions we test:

```bash
pip install --pre "torch==<ROCM_TORCH>" "rocm-sdk-devel==<ROCM_SDK>" --index-url https://rocm.nightlies.amd.com/v2/gfx1151/
rocm-sdk init
pip install -e ".[rocm,chat,add,test]"
python -m kyojin_core.ext.build
```

The container images in [docker/](docker/README.md) do the same for NVIDIA and AMD.

Serve a model folder with `python -m kyojin_core.server --model ./pack --device cuda` (NVIDIA and AMD) or `--device mlx` (Mac).

## Test

A quick check on CPU, on any machine. The first statement keeps MLX, and so the GPU of a Mac, out of the run:

```bash
pip install -e ".[test]"
python -c "import sys, pytest; sys.modules['mlx'] = None; raise SystemExit(pytest.main(['-q', 'tests/server/test_slots.py', 'tests/core/test_spec_v2.py']))"
```

Then run the test files of what you changed, and their folder once at the end (`pytest -q tests/server`). Many tests need PyTorch; on a
machine without a GPU:

```bash
pip install -e ".[test]" torch safetensors --extra-index-url https://download.pytorch.org/whl/cpu
```

Say in the pull request which machine you used and what you did not run.

## Speed changes

Measure over HTTP against a running server, before and after, on the same machine with nothing else on the GPU:

```bash
bash benchmarks/repro.sh --base http://localhost:8080/v1 --reps 3 --max-tokens 512
```

The server prints `engine=kyojin_core <commit> backend=<backend> native=true` when it starts. Quote that line with the numbers. A faster
kernel also has to show that the output is still right: bit-equal, or checked with `tools/quality_gate.py`.

## Design rules

Read [ARCHITECTURE.md](ARCHITECTURE.md) first: it shows how to add a model, a block or a kernel.

- An operation is written once and serves every model, machine and weight format.
- No model name and no machine name in an engine code path. A model's name belongs in its graph builder, its tensor-name table or its chat
  format.
- Only what depends on a chip's matrix instructions or vendor BLAS is written per backend.
- A feature (API, flag, cache, sampling, tool calls, metrics) goes into the common engine, not into one backend's runner.

## Pull requests

- One change per pull request. Explain what it fixes and how you checked it.
- No new dependency without a reason in the description.
- No model weights, secrets, local paths or personal data.
- Write code, comments and commits in English. Commit subjects are short and say what changed.
- New environment switches start with `KYOJIN_`; document each one next to the code that reads it.

Kyojin is MIT licensed. Code taken from another project keeps its licence and is listed in [NOTICE](NOTICE).
