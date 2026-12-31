# SPDX-License-Identifier: MIT
"""The one build / cache / load / launch path for the kernels `ext/` compiles at first use (hipcc on ROCm, NVRTC on CUDA).
What differs between the two vendors is data in `DEVICES`; a binary is cached under the hash of its source and build flags."""
from __future__ import annotations

import ctypes
import fcntl
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import threading

CACHE = "~/.cache/kyojin"


def _hip_load(image):
    lib, mod = load_hip_runtime(), ctypes.c_void_p()
    if lib.hipModuleLoad(ctypes.byref(mod), image.encode()) != 0:
        raise RuntimeError(f"hipModuleLoad failed: {image}")
    return mod


def _hip_function(mod, name):
    fn = ctypes.c_void_p()
    if load_hip_runtime().hipModuleGetFunction(ctypes.byref(fn), mod, name.encode()) != 0:
        raise RuntimeError(f"hipModuleGetFunction failed: {name}")
    return fn


def _hip_launch(fn, grid, block, shared, stream, args):
    params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    return load_hip_runtime().hipModuleLaunchKernel(fn, grid[0], grid[1], 1, block, 1, 1, shared, stream, params, None)


def _cuda_driver():
    from cuda.bindings import driver
    return driver


def _cuda_checked(result):
    status, value = result
    if status != _cuda_driver().CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuda driver: {status}")
    return value


def _cuda_launch(fn, grid, block, shared, stream, args):
    d = _cuda_driver()
    params = (tuple(a.value or 0 for a in args), tuple(type(a) for a in args))
    status, = d.cuLaunchKernel(fn, grid[0], grid[1], 1, block, 1, 1, shared, stream, params, 0)
    return 0 if status == d.CUresult.CUDA_SUCCESS else status


# wave: warp / wavefront width of the hand-written kernels; wmma_archs: cards whose WMMA fragment layout the HIP sources are written for;
# arch: target when no card answers; libs: (cards the standalone libraries run on, what to say otherwise); compiler; cflags / cuda_cflags: the
# torch extension's host / device flags (ext/build.py)
DEVICES = {
    "hip": dict(wave=32, wmma_archs=frozenset({"gfx1150", "gfx1151", "gfx1152", "gfx1153"}), flags=("--genco", "-O3"),
                load=_hip_load, function=_hip_function, launch=_hip_launch,
                arch="gfx1151", compiler="hipcc", libs=(r"gfx11", "RDNA3/wave32 (gfx11xx)"), cflags=("-O3", "-DUSE_ROCM", "-Wno-register"),
                cuda_cflags=("-O3", "-DUSE_ROCM", "-DHIPBLAS_USE_HIP_HALF", "-Wno-register", "-DEXL3_HIP_STG_PAD")),
    "cuda": dict(wave=32, flags=("-std=c++17", "-default-device", "--fmad=true"),
                 load=lambda image: _cuda_checked(_cuda_driver().cuModuleLoadData(image)),
                 function=lambda mod, name: _cuda_checked(_cuda_driver().cuModuleGetFunction(mod, name.encode())),
                 launch=_cuda_launch,
                 arch="sm_86", compiler="nvcc", libs=(r"sm_([89]\d|\d{3})", "sm_80+"), cflags=("-O3", "-DKYOJIN_MOE_COOP"),
                 cuda_cflags=("-O3", "-DKYOJIN_MOE_COOP", "--use_fast_math", "-lineinfo", "-Xcudafe", "--diag_suppress=177", "-Xcudafe", "--diag_suppress=20012")),
}


# ---- ROCm host: card, SDK, compiler, runtime ----

def device_index(device=None) -> int:
    import torch
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    d = torch.device(device)
    return torch.cuda.current_device() if d.index is None else int(d.index)


def device_arch(device=None) -> str:
    import torch
    if not torch.version.hip or not torch.cuda.is_available():
        return ""
    name = getattr(torch.cuda.get_device_properties(device_index(device)), "gcnArchName", "") or ""
    return name.split(":", 1)[0].strip()


def device_supported(device=None, archs=DEVICES["hip"]["wmma_archs"]) -> bool:
    return device_arch(device) in archs


def rocm_sdk(env_vars=("EXL3_ROCM_SDK", "ROCM_HOME", "ROCM_PATH"), *, compiler: bool = False) -> str | None:
    """the ROCm SDK root: the first of `env_vars` that is a directory, else the venv's `_rocm_sdk_devel`, else /opt/rocm.
    compiler: only a root that holds bin/hipcc counts, and the `rocm-sdk` tool and the hipcc on PATH are asked too."""
    ok = (lambda c: os.path.isfile(os.path.join(c, "bin", "hipcc"))) if compiler else os.path.isdir

    def cands():
        yield from (os.environ.get(v) for v in env_vars)
        if not compiler:
            yield from (os.path.join(sp, "_rocm_sdk_devel") for sp in sys.path)
        else:
            for tool in (os.path.join(os.path.dirname(sys.executable), "rocm-sdk"), shutil.which("rocm-sdk")):
                if tool and os.path.isfile(tool):
                    try:
                        yield subprocess.check_output([tool, "path", "--root"], text=True, stderr=subprocess.DEVNULL).strip()
                    except Exception:  # noqa: BLE001
                        pass
        yield "/opt/rocm"
        if compiler and (hipcc := shutil.which("hipcc")):
            yield os.path.dirname(os.path.dirname(os.path.realpath(hipcc)))

    return next((c for c in cands() if c and ok(c)), None)


def bitcode_dir(sdk: str) -> str | None:
    return next((d for d in (os.path.join(sdk, sub) for sub in ("lib/llvm/amdgcn/bitcode", "amdgcn/bitcode")) if os.path.isdir(d)), None)


def gcc_install_dir() -> str | None:
    gcc = shutil.which("gcc")
    if not gcc:
        return None
    try:
        p = subprocess.check_output([gcc, "-print-libgcc-file-name"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None
    d = os.path.dirname(p) if p else ""
    return d if (d and os.path.isdir(d)) else None


def hip_sdk_flags(sdk: str | None) -> list[str]:
    """the flags that point hipcc at the host gcc and the ROCm SDK `sdk`: every HIP compile of the engine takes them"""
    flags = [f"--gcc-install-dir={d}"] if (d := gcc_install_dir()) else []
    if sdk:
        flags.append(f"--rocm-path={sdk}")
        if bc := bitcode_dir(sdk):
            flags.append(f"--rocm-device-lib-path={bc}")
    return flags


class _HipCompiler:
    def hipcc(self) -> str:
        if env := os.environ.get("HIPCXX"):
            if os.path.isfile(env):
                return env
        sdk = rocm_sdk()
        if sdk:
            cand = os.path.join(sdk, "bin", "hipcc")
            if os.path.isfile(cand):
                return cand
        return shutil.which("hipcc") or "hipcc"

    def gcc_flags(self) -> list[str]:
        return hip_sdk_flags(rocm_sdk())

    def key(self) -> str:
        return f"{self.hipcc()}|{' '.join(self.gcc_flags())}"


hip_compiler = _HipCompiler()

_HIP_LIB = None


def load_hip_runtime():
    """torch's own libamdhip64 (no second HIP runtime in the process)"""
    global _HIP_LIB
    if _HIP_LIB is not None:
        return _HIP_LIB
    cands: list[str] = []
    for sp in sys.path:
        cands.extend(sorted(glob.glob(os.path.join(sp, "_rocm_sdk_core", "lib", "libamdhip64.so*"))))
        cands.extend(sorted(glob.glob(os.path.join(sp, "torch", "lib", "libamdhip64.so*"))))
    cands.extend(["libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.7"])
    last_err = None
    for cand in cands:
        try:
            lib = ctypes.CDLL(cand)
        except OSError as e:
            last_err = e
            continue
        lib.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
        _HIP_LIB = lib
        return lib
    raise OSError(f"Could not load libamdhip64: {last_err}")


# ---- build + cache ----

def cached(path, make, force: bool = False):
    """`path`, written atomically by make(tmp) when missing (or `force`); one compile under a file lock when processes or threads race"""
    def have():
        return not force and os.path.isfile(path) and os.path.getsize(path) > 0

    if not have():
        d, name = os.path.split(path)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f".{name}.lock"), "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            if not have():
                tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
                try:
                    make(tmp)
                    os.replace(tmp, path)
                finally:
                    if os.path.exists(tmp):
                        os.remove(tmp)
    return path


def hipcc(src, flags, stem, arch, cache=CACHE, deps=()) -> str:
    """the code object of `src` (+ `deps` it includes) for `arch` with `flags`; needs no GPU"""
    text = b"\0".join(open(p, "rb").read() for p in (src, *deps))
    head, opt = DEVICES["hip"]["flags"]
    flags = [head, f"--offload-arch={arch}", opt, *flags, *hip_compiler.gcc_flags()]
    tag = hashlib.sha1(text + " ".join(flags).encode() + b"\0" + hip_compiler.key().encode()).hexdigest()[:16]

    def make(tmp):
        r = subprocess.run([hip_compiler.hipcc(), *flags, "-o", tmp, src], capture_output=True)
        if r.returncode:
            err = (r.stderr or r.stdout or b"").decode(errors="replace")
            raise RuntimeError(f"{stem}: hipcc failed for {arch}:\n{err[-4000:]}")

    return cached(os.path.join(os.path.expanduser(cache), f"{stem}_{arch}_{tag}.hsaco"), make)


def nvrtc(src: str, name: str, opts, deps_text: str, cache: str) -> bytes:
    """the cubin of the source text `src`; `deps_text`: the text of the headers it includes (part of the cache key)"""
    from cuda.bindings import nvrtc as rtc
    opts = [opts[0], *DEVICES["cuda"]["flags"], *opts[1:]]
    key = hashlib.sha1((src + "\n" + deps_text + " ".join(opts)).encode()).hexdigest()[:20]

    def chk(r):
        if r[0] != rtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtc: {r[0]}")
        return r[1:] if len(r) > 1 else None

    def make(tmp):
        prog, = chk(rtc.nvrtcCreateProgram(src.encode(), name.encode(), 0, [], []))
        rc = rtc.nvrtcCompileProgram(prog, len(opts), [o.encode() for o in opts])
        if rc[0] != rtc.nvrtcResult.NVRTC_SUCCESS:
            n, = chk(rtc.nvrtcGetProgramLogSize(prog))
            buf = b" " * n
            rtc.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError(f"{name}: nvrtc compile failed:\n" + buf.decode(errors="replace"))
        n, = chk(rtc.nvrtcGetCUBINSize(prog))
        cubin = b" " * n
        chk(rtc.nvrtcGetCUBIN(prog, cubin))
        with open(tmp, "wb") as f:
            f.write(cubin)

    with open(cached(os.path.join(cache, key + ".cubin"), make), "rb") as f:
        return f.read()


# ---- load + launch ----

_functions: dict = {}


def load(vendor: str, image, *names):
    """the kernel functions `names` of a built binary (hip: its path, cuda: its bytes)"""
    import torch
    d = DEVICES[vendor]
    torch.cuda.init()
    mod = d["load"](image)
    return [d["function"](mod, n) for n in names]


def hip_kernel(src, flags, stem, name, device=None, cache=CACHE):
    """build (once) and load (once per device) one HIP kernel on the card of `device`, which becomes current"""
    import torch
    dev = device_index(device)
    torch.cuda.set_device(dev)
    key = (dev, src, name, tuple(flags))
    if key not in _functions:
        _functions[key], = load("hip", hipcc(src, flags, stem, device_arch(dev), cache), name)
    return _functions[key]


def launch(vendor: str, fn, grid, block: int, args, *, shared: int = 0, device=None):
    """launch on torch's current stream of `device`; grid (x, y), block threads, args: ctypes values"""
    import torch
    r = DEVICES[vendor]["launch"](fn, grid, block, shared, torch.cuda.current_stream(device).cuda_stream, args)
    if r != 0:
        raise RuntimeError(f"{vendor} kernel launch failed ({r})")
