# Vendored from flash-linear-attention (https://github.com/fla-org/flash-linear-attention),
# v0.5.2, MIT license (see LICENSE in this directory). Replaces fla/utils with just the device
# probes and decorators the kernels in this package need: no autograd helpers, no backend
# dispatch, no autotune result cache beyond Triton's own.

import functools
import inspect
import os

import torch
import triton


# Triton >= 3.4 can persist autotune results in its own cache dir; fla enables this by default
SUPPORTS_AUTOTUNE_CACHE = "cache_results" in inspect.signature(triton.autotune).parameters
autotune_cache_kwargs = {"cache_results": True} if SUPPORTS_AUTOTUNE_CACHE else {}


def _backend() -> str:
    try:
        return triton.runtime.driver.active.get_current_target().backend
    except Exception:
        return "cuda"


IS_NVIDIA = (_backend() == "cuda")

# fla probes device 0 / the current device only. Kernel code paths and config lists are chosen
# once at import for the whole process, so here the flags describe every visible device: a
# workaround flag is set if any device needs it, a capability flag only if all devices have it
_caps = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())] if IS_NVIDIA else []
IS_NVIDIA_BLACKWELL = IS_NVIDIA and any(c[0] in (10, 12) for c in _caps)
IS_TF32_SUPPORTED = IS_NVIDIA and all(c[0] >= 8 for c in _caps)

if IS_NVIDIA and not IS_TF32_SUPPORTED:
    # Triton defaults to tf32 for fp32 dots, which pre-Ampere cards don't have
    os.environ["TRITON_F32_DEFAULT"] = "ieee"


def _default_alloc_fn(size: int, alignment: int, stream: int | None):
    return torch.empty(size, device = "cuda", dtype = torch.int8)


if IS_NVIDIA_BLACKWELL:
    # Blackwell (SM100 / SM120): the Triton compiler may emit global_scratch for autotuned
    # kernels even without TMA, which needs an allocator. See triton-lang/triton#10002
    triton.set_allocator(_default_alloc_fn)


@functools.cache
def get_all_max_shared_mem() -> list[int]:
    try:
        return [
            triton.runtime.driver.active.utils.get_device_properties(i)["max_shared_mem"]
            for i in range(torch.cuda.device_count())
        ]
    except Exception:
        return [-1]


# Shared memory per SM that fla associates with each architecture name
_SHARED_MEM = {
    "ada": 101376,      # RTX 4090
    "ampere": 166912,   # A100
}


@functools.cache
def check_shared_mem(arch: str = "none") -> bool:
    """True if every visible device has at least the shared memory of `arch` (the tile lists
    derived from this are process-wide, so the smallest device has to fit)"""
    try:
        return min(get_all_max_shared_mem()) >= _SHARED_MEM.get(arch, 102400)
    except Exception:
        return False
