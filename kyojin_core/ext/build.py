#!/usr/bin/env python3
"""Build the native in-tree `kyojin_ext` C++/CUDA/HIP extension into `kyojin_core/ext/_build/{rocm|cuda}/`.

Works on both AMD ROCm (e.g. Strix Halo gfx1151) and NVIDIA CUDA (e.g. RTX 3090 sm_86)
in the same checkout without colliding.
Usage:
    python -m kyojin_core.ext.build [--clean] [--jobs 6]
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import glob
import hashlib
import inspect
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from kyojin_core.ext import jit, objcache, runtime_tag

EXT_DIR = Path(__file__).resolve().parent
CSRC_DIR = EXT_DIR / "csrc"
BUILD_ROOT = EXT_DIR / "_build"
SHARED_PORT_HEADERS = ("port.cuh", "q4_rows.cuh")


def csrc_path(rel: str) -> str:
    """Resolve a path relative to kyojin_core/ext/csrc/ (accepts optional 'ext/csrc/' prefix)."""
    prefix = "ext/csrc/"
    sub = rel[len(prefix):] if rel.startswith(prefix) else rel
    return str(CSRC_DIR / sub)


def _collect_sources(is_rocm: bool) -> list[str]:
    shared = [
        "kyojin_bindings.cpp",
        "portable_glue.cu",
        "graph.cu",
        "kv/tq_attn.cu",
        "quant/exl3_gemv.cu",
        "quant/exl3_gemv_int8.cu",
        "quant/reconstruct.cu",
        "quant/hadamard.cu",
        "quant/exl3_devctx.cu",
        "hgemm.cu",
        "hgemm_f16acc.cu",
        "gdn.cu",
        "foreign_quant/fq_dequant.cu",
        "foreign_quant/fq_dequant_kq.cu",
        "foreign_quant/fq_dequant_iq.cu",
        "foreign_quant/fq_gemv.cu",
        "foreign_quant/fq_gemv_kq.cu",
        "foreign_quant/fq_gemv_iq.cu",
        "foreign_quant/fq_gemv_q8.cu",
        "foreign_quant/fq_moe_kq.cu",
        "foreign_quant/fq_moe_prefill_kq.cu",
        "quant/exl3_moe_prefill.cu",
    ]
    def units(pattern):
        return sorted(os.path.relpath(p, CSRC_DIR) for p in glob.glob(str(CSRC_DIR / "quant/comp_units" / pattern)))

    dec = ["quant/exl3_dec.cu"] + units("exl3_dec_*.cu")
    if is_rocm:
        extra = dec + ["fused_elt_rocm.cu", "rocm/quant/exl3_gemv_rdna.cu", "foreign_quant/fq_moe_dec.cu"]
    else:
        extra = ["cuda_drv.cpp", "quant/exl3_gemm.cu", "quant/exl3_kernel_map.cu", "quant/coop_autotune.cu", "norm.cu", "hc_mix_cuda.cu"]
        extra += units("exl3_comp_unit_*.cu")
        if os.environ.get("EXL3_PORT_DEC", "1") == "1":
            extra += dec
        extra += ["quant/exl3_moe_coop.cu"] + units("exl3_moe_coop_inst_k*.cu")
    return [str(CSRC_DIR / rel) for rel in shared + units("exl3_gemv_int8_inst_*.cu") + extra]


def _clean_hipify_artifacts() -> None:
    for pat in ("*.hip", "*_hip.cuh", "*_hip.cpp", "*_hip.h"):
        for p in CSRC_DIR.rglob(pat):
            p.unlink(missing_ok=True)
    for d in list(CSRC_DIR.rglob("hip")):
        if d.is_dir() and d.resolve() != (CSRC_DIR / "hip").resolve():
            shutil.rmtree(d, ignore_errors=True)


def find_ninja() -> str:
    """the ninja the build runs: the ninja next to this Python (a venv's `pip install ninja`), else PATH"""
    here = Path(sys.executable).parent / "ninja"
    if here.is_file() and os.access(here, os.X_OK):
        return str(here)
    found = shutil.which("ninja")
    if found:
        return found
    raise SystemExit("ninja not found: `pip install ninja` in this Python's environment")


def _device(vendor: str) -> dict:
    return jit.DEVICES["hip" if vendor == "rocm" else vendor]


def rocm_arch(arch: str | None = None) -> str:
    """the ROCm offload target: --arch, else PYTORCH_ROCM_ARCH, else the card's own arch (KYOJIN_ROCM_ARCH / gcnArchName: gfx1201 on an RDNA4
    card), gfx1151 only when no card answers. A fixed gfx1151 default built an extension an RDNA4 card cannot load."""
    return arch or os.environ.get("PYTORCH_ROCM_ARCH") or detect_arch("rocm")


def torch_load(is_rocm: bool, arch: str | None = None):
    """torch's cpp_extension `load`, after setting the environment it builds in: ninja, and on ROCm the SDK, its device libraries and the
    card's offload arch (`rocm_arch`), on CUDA the arch list. The one set-up of every torch extension the engine builds."""
    nj = find_ninja()
    os.environ["PATH"] = os.path.dirname(nj) + os.pathsep + os.environ.get("PATH", "")   # torch's cpp_extension runs `ninja` from PATH
    if is_rocm:
        sdk = jit.rocm_sdk(("EXL3_ROCM_SDK", "ROCM_HOME"))
        if sdk:
            os.environ["ROCM_HOME"] = os.environ["ROCM_PATH"] = os.environ["HIP_PATH"] = sdk
            hipcc = os.path.join(sdk, "bin", "hipcc")
            if os.path.isfile(hipcc):
                os.environ["HIPCXX"] = hipcc
            os.environ["PATH"] = f"{sdk}/bin:{sdk}/llvm/bin:{sdk}/lib/llvm/bin:" + os.environ["PATH"]
            if bc := jit.bitcode_dir(sdk):
                os.environ["HIP_DEVICE_LIB_PATH"] = bc
                os.environ["HIPCC_COMPILE_FLAGS_APPEND"] = " ".join(jit.hip_sdk_flags(sdk))
        os.environ["PYTORCH_ROCM_ARCH"] = rocm_arch(arch)
    elif arch:
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch
    elif "TORCH_CUDA_ARCH_LIST" not in os.environ:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("[kyojin_ext] torch sees no NVIDIA GPU, so there is no card to compile for. If nvidia-smi lists one: update the driver, or put the "
                             "directory of libcuda.so.1 in LD_LIBRARY_PATH. To compile without the card, set TORCH_CUDA_ARCH_LIST (8.6 = RTX 30, 8.9 = RTX 40).")
        maj, mn = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{mn}"

    from torch.utils import cpp_extension   # imported after ROCM_HOME / CUDA_HOME are set
    if "PYTORCH_NVCC" not in os.environ:
        import torch
        cc = cpp_extension._join_rocm_home("bin", "hipcc") if is_rocm else cpp_extension._join_cuda_home("bin", "nvcc")
        salt = f"{torch.__version__}-{sys.version_info[0]}.{sys.version_info[1]}-{os.environ.get('HIPCC_COMPILE_FLAGS_APPEND', '')}"
        os.environ["PYTORCH_NVCC"] = objcache.launcher(cc, str(EXT_DIR), salt)
    return cpp_extension.load


@contextlib.contextmanager
def _progress(work_dir: Path, total: int, every: float = 30.0):
    """one line every `every` seconds while the compile runs (torch and ninja print nothing for its many minutes): objects written since it started"""
    t0, stop = time.time(), threading.Event()

    def say():
        while not stop.wait(every):
            n = sum(p.stat().st_mtime >= t0 - 1 for p in work_dir.glob("**/*.o"))
            print(f"[kyojin_ext] {n} files compiled, {total} at most, {(time.time() - t0) / 60:.1f} min", flush=True)
    th = threading.Thread(target=say, daemon=True)
    th.start()
    try:
        yield
    finally:
        stop.set()
        th.join()


def build(clean: bool = False, jobs: int = 6, arch: str | None = None) -> Path:
    tag = runtime_tag()
    is_rocm = tag == "rocm"
    out_dir = BUILD_ROOT / tag
    work_dir = BUILD_ROOT / f"tmp_{tag}"

    if clean:
        shutil.rmtree(work_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        if is_rocm:
            _clean_hipify_artifacts()

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MAX_JOBS"] = str(jobs)
    load = torch_load(is_rocm, arch)
    extra_cflags, extra_cuda_cflags = list(_device(tag)["cflags"]), list(_device(tag)["cuda_cflags"])
    if is_rocm:
        extra_cuda_cflags += ["-D" + d for d in os.environ.get("EXL3_HIP_DEFINES", "").split()]
    elif os.environ.get("EXL3_PORT_DEC", "1") == "1":
        extra_cflags[1:1] = ["-DEXL3_PORT_DEC"]
        extra_cuda_cflags[1:1] = ["-DEXL3_PORT_DEC", "-DEXL3_PORT_DEC_KB2_MASK=336", "-DEXL3_PORT_DEC_CB_MASK=15"]

    sources = _collect_sources(is_rocm)
    print(f"[kyojin_ext] building {tag} ({len(sources)} TUs, jobs={jobs}) -> {out_dir}", flush=True)
    lock_path = BUILD_ROOT / f".build_{tag}.lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        (work_dir / "lock").unlink(missing_ok=True)      # torch's own baton: a killed build leaves it and the next one waits for ever; the flock above is the guard
        with _progress(work_dir, len(sources)):
            mod = load(
                name="kyojin_ext",
                sources=sources,
                extra_cflags=extra_cflags,
                extra_cuda_cflags=extra_cuda_cflags,
                extra_include_paths=[str(CSRC_DIR)],
                build_directory=str(work_dir),
                verbose=False,
                with_cuda=True,
            )
        so_src = Path(mod.__file__)
        so_dst = out_dir / so_src.name
        tmp_dst = out_dir / f"{so_src.name}.{os.getpid()}.new"
        shutil.copy2(so_src, tmp_dst)
        os.replace(tmp_dst, so_dst)
    print(f"[kyojin_ext] built {so_dst} ({so_dst.stat().st_size / 2**20:.1f} MiB)", flush=True)
    return so_dst


# ---- standalone ctypes libraries (one table, one builder for both vendors) ----------------------------------------------------------------
# lib name -> (vendor, source, extra flags). A source starting with `ext/csrc/` is shared (one .cu compiled by nvcc AND hipcc); any other source
# is relative to backends/<vendor>/kernels/.
LIB_TARGETS: dict[str, tuple[str, str, list[str]]] = {
    "librouter_topk_cuda.so": ("cuda", "ext/csrc/router_topk.cu", []),
    "libmoe_gguf_experts_cuda.so": ("cuda", "ext/csrc/moe_gguf_experts.cu", []),
    "libmoe_gguf_experts.so": ("rocm", "ext/csrc/moe_gguf_experts.cu", []),
    "libw4_gemm_cuda.so": ("cuda", "ext/csrc/w4_gemm.cu", []),
    "libw4_gemm.so": ("rocm", "ext/csrc/w4_gemm.cu", []),
    "librot8_gemm_cuda.so": ("cuda", "ext/csrc/rot8_gemm.cu", []),
    "libkey_attn_cuda.so": ("cuda", "ext/csrc/key_attn.cu", []),
    "libkey_attn.so": ("rocm", "ext/csrc/key_attn.cu", []),
    "libkey_pick_cuda.so": ("cuda", "ext/csrc/key_pick.cu", []),
    "libkey_pick.so": ("rocm", "ext/csrc/key_pick.cu", []),
    "liblive_cols_cuda.so": ("cuda", "ext/csrc/live_cols.cu", []),
    "liblive_cols_rocm.so": ("rocm", "ext/csrc/live_cols.cu", []),
    "libmoe_gguf_experts_pf.so": ("rocm", "moe_gguf_experts_pf.hip", []),
    "libattn_relbias_sink_pf_lr.so": ("rocm", "attn_relbias_sink_pf_lr.hip", []),
    "libdsa_lat_gather_pf.so": ("rocm", "dsa_lat_gather_pf.hip", ["-mcumode"]),
    "libfq_q8_wmma.so": ("rocm", "fq_q8_wmma.hip", []),
    "libfq_kq_wmma.so": ("rocm", "fq_kq_wmma.hip", []),
    "librouter_topk.so": ("rocm", "ext/csrc/router_topk.cu", []),
    "liblm_head_rows.so": ("rocm", "lm_head_rows.hip", []),
    "libfused_proj_w8_s1.so": ("rocm", "fused_proj.hip", ["-DWPB=8", "-DSTAGE_FIRST=1"]),
    "libqsa_pf_wmma.so": ("rocm", "qsa_pf_wmma.hip", ["-ffp-contract=off"]),
    "libwd_mm.so": ("rocm", "wd_mm.hip", []),
    "libbmm_nt_wmma.so": ("rocm", "bmm_nt_wmma.hip", []),
    "libmla_dec_wmma.so": ("rocm", "mla_dec_wmma.hip", []),
}
# the few-row products: one source, one library per weight format (reader of csrc/weight_readers.cuh), compiled when the format is first used
ROWS_READERS = {"nvfp4": "NV4", "mxfp4": "MX4", "q2_k": "Q2K", "q3_k": "Q3K", "q4_k": "Q4K", "q4_one": "Q4U", "q5_k": "Q5K", "q6_k": "Q6K", "iq4_xs": "IQ4XS", "iq4_nl": "IQ4NL", "iq2_xxs": "IQ2XXS",
                "iq2_xs": "IQ2XS", "iq2_s": "IQ2S", "iq3_xxs": "IQ3XXS", "iq3_s": "IQ3S", "iq1_m": "IQ1M", "iq1_s": "IQ1S", "q8_0": "Q80", "q4_0": "Q40", "q4_1": "Q41", "q5_0": "Q50", "q5_1": "Q51",
                "fp8": "E8R", "fp8b": "E8B"}
# formats whose few-row kernel reads K interleaved, by vendor; the others keep csrc/fp4_rows_quarters.cu until each of their row counts wins too
ROWS_INTERLEAVED = {"cuda": ("nvfp4", "mxfp4", "q3_k", "q4_k", "q4_one", "q5_k", "q6_k", "q8_0", "iq4_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_m"),
                    "rocm": ("nvfp4", "mxfp4", "q2_k", "q3_k", "q4_k", "q4_one", "q5_k", "q6_k", "q8_0", "iq4_xs", "iq2_xxs", "iq3_xxs", "iq3_s", "iq1_m")}
LIB_TARGETS.update({f"lib{kind}_{fmt}_{vendor}.so": (vendor, f"ext/csrc/{src}.cu", [f"-DROWS_FMT={reader}"]) for kind, src in (("rows", "fp4_rows"), ("prompt", "prompt_rows"))
                    for fmt, reader in ROWS_READERS.items() for vendor in ("cuda", "rocm")})
# read by the prompt kernel alone: NVFP4 in ggml blocks (type 40)
LIB_TARGETS.update({f"libprompt_nvfp4_gguf_{vendor}.so": (vendor, "ext/csrc/prompt_rows.cu", ["-DROWS_FMT=NVG"]) for vendor in ("cuda", "rocm")})
LIB_TARGETS.update({f"lib{n}_cuda.so": ("cuda", f"ext/csrc/quant/{n}.cu", []) for n in ("exl3_rows", "exl3_expert_rows", "exl3_expert_groups", "exl3_dense_rows")})
LIB_TARGETS.update({f"librows_{fmt}_{vendor}.so": (vendor, "ext/csrc/fp4_rows_quarters.cu", [f"-DROWS_FMT={reader}"]) for fmt, reader in ROWS_READERS.items()
                    for vendor in ("cuda", "rocm") if fmt not in ROWS_INTERLEAVED[vendor]})
LIB_TARGETS.update({f"libdense_rows_{v}.so": (v, "ext/csrc/dense_rows.cu", []) for v in ("cuda", "rocm")})
# the same product on EXL3 trellises: a library per bitrate (k2 = 2 x bits) and codebook (EX_CB: the numbers of quant/codebook.cuh)
TRELLIS_ROWS = {f"exl3_{k2}_{book}": [f"-DEX_K2={k2}", f"-DEX_CB={cb}"] for k2 in (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16) for cb, book in enumerate(("3inst", "mcg", "mul1"))
                if cb == 2 or k2 % 2 == 0}
LIB_TARGETS.update({f"librows_{fmt}_{vendor}.so": (vendor, "ext/csrc/fp4_rows_quarters.cu", ["-DROWS_FMT=EX3", *flags]) for fmt, flags in TRELLIS_ROWS.items() for vendor in ("cuda", "rocm")})


# Libraries whose kernels are compiled for the sizes of the weights they serve: the SZ_* macros of each source. A new geometry is a new build of the same
# source (cached), never a new gate.
_EXPERT_SIZES, _ROUTER_SIZES = ("D", "FF", "K"), ("D", "E", "K")
SIZED_LIBS = {
    "libmoe_gguf_experts_cuda.so": _EXPERT_SIZES, "libmoe_gguf_experts.so": _EXPERT_SIZES, "libmoe_gguf_experts_pf.so": _EXPERT_SIZES,
    "librouter_topk_cuda.so": _ROUTER_SIZES, "librouter_topk.so": _ROUTER_SIZES, "libfused_proj_w8_s1.so": ("K",), "liblm_head_rows.so": ("D",),
    "libdsa_lat_gather_pf.so": ("DC", "P"),
}


def kernels_dir(vendor: str) -> str:
    return str(EXT_DIR.parent / "backends" / vendor / "kernels")


def detect_arch(vendor: str) -> str:
    """the card's own target (sm_XY / gfxNNNN; KYOJIN_ROCM_ARCH wins), the DEVICES default when no card answers"""
    if vendor == "rocm" and os.environ.get("KYOJIN_ROCM_ARCH"):
        return os.environ["KYOJIN_ROCM_ARCH"]
    try:
        import torch
        if torch.cuda.is_available():
            if vendor == "cuda" and not getattr(torch.version, "hip", None):
                return "sm_%d%d" % torch.cuda.get_device_capability(0)
            if vendor == "rocm" and (arch := getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")):
                return arch.split(":")[0]
    except Exception:  # noqa: BLE001
        pass
    return _device(vendor)["arch"]


def build_dir(vendor: str, arch: str | None = None) -> str:
    return os.path.join(kernels_dir(vendor), "_build", arch or detect_arch(vendor))


def cache_build_dir(vendor: str, arch: str | None = None) -> str:
    cache_root = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return os.path.join(cache_root, "kyojin_core", f"{vendor}_kernels", arch or detect_arch(vendor))


def _find_cuda_root() -> str | None:
    """the first CUDA root with nvcc and libcudadevrt, else the first with nvcc"""
    cands = [r for var in ("CUDA_HOME", "CUDA_PATH") if (r := os.environ.get(var))]
    if nvcc := shutil.which("nvcc"):
        cands.append(os.path.dirname(os.path.dirname(os.path.realpath(nvcc))))
    roots = [c for c in [*cands, "/usr/local/cuda"] if os.path.isfile(os.path.join(c, "bin", "nvcc"))]
    full = (c for c in roots if any(os.path.isfile(os.path.join(c, ld, "libcudadevrt.a")) for ld in ("lib", "lib64")))
    return next(full, roots[0] if roots else None)


def _lib_cmd(vendor: str, lib_name: str, arch: str, src: str, inc_flags: list[str], extra_flags: list[str], tmp: str) -> tuple[list[str], dict[str, str]]:
    if vendor == "rocm":
        sdk = jit.rocm_sdk(("ROCM_PATH", "HIP_PATH"), compiler=True)
        if not sdk:
            raise OSError(f"cannot build {lib_name}: hipcc / ROCm SDK not found")
        cmd = [os.path.join(sdk, "bin", "hipcc"), "-x", "hip", f"--offload-arch={arch}",
               "-O3", "-std=c++17", "-shared", "-fPIC", *jit.hip_sdk_flags(sdk), *inc_flags, *extra_flags, src, "-o", tmp]
        return cmd, dict(os.environ, ROCM_PATH=sdk, HIP_PATH=sdk)
    root = _find_cuda_root()
    if not root:
        raise OSError(f"cannot build {lib_name}: nvcc / CUDA toolkit not found")
    lib_flags, ld_dirs = [], []
    for ld in ("lib64", "lib"):
        d = os.path.join(root, ld)
        if os.path.isdir(d):
            lib_flags.extend([f"-L{d}", "-Xlinker", f"-rpath,{d}"])
            ld_dirs.append(d)
    cmd = [os.path.join(root, "bin", "nvcc"), f"-arch={arch}", "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "--cudart", "shared",
           *lib_flags, *inc_flags, *extra_flags, src, "-o", tmp]
    env = dict(os.environ, CUDA_HOME=root, CUDA_PATH=root)
    env["PATH"] = f"{os.path.join(root, 'bin')}:{env.get('PATH', '')}"
    if ld_dirs:
        env["LD_LIBRARY_PATH"] = f"{':'.join(ld_dirs)}:{env.get('LD_LIBRARY_PATH', '')}"
    return cmd, env


def local_headers(src: str) -> list[str]:
    """the in-tree headers `src` includes, directly or not (an #include resolves next to the file or from csrc/)"""
    found, todo = [], [src]
    while todo:
        f = todo.pop()
        for rel in re.findall(r'^\s*#\s*include\s+"([^"]+)"', Path(f).read_text(errors="ignore"), re.M):
            h = next((p for d in (os.path.dirname(f), str(CSRC_DIR)) if os.path.isfile(p := os.path.normpath(os.path.join(d, rel)))), None)
            if h and h not in found:
                found.append(h)
                todo.append(h)
    return sorted(found)


def resolve_src(src_file: str, vendor: str) -> tuple[str, list[str], list[str]]:
    """(source path, include flags, header dependencies) of one LIB_TARGETS source"""
    if not src_file.startswith("ext/csrc/"):
        return os.path.join(kernels_dir(vendor), src_file), [f"-I{CSRC_DIR}"], [csrc_path(h) for h in SHARED_PORT_HEADERS]
    flags = [f"-I{CSRC_DIR}", *(["-DUSE_ROCM"] if vendor == "rocm" else [])]
    return csrc_path(src_file), flags, local_headers(csrc_path(src_file))


def library_dir(vendor: str, arch: str) -> str:
    """where compiled libraries go: the per-host cache every worktree shares, else (KYOJIN_KERNEL_CACHE=0 or unwritable) the in-tree _build/"""
    env = (os.environ.get("KYOJIN_KERNEL_CACHE") or "").strip()
    if env.lower() not in ("0", "off", "false", "no"):
        d = os.path.join(env, f"{vendor}_kernels", arch) if env else cache_build_dir(vendor, arch)
        if _writable(d):
            return d
    d = build_dir(vendor, arch)
    return d if _writable(d) else cache_build_dir(vendor, arch)


def _writable(d: str) -> bool:
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        return False
    return os.access(d, os.W_OK)


def build_cached(out_dir: str, lib_name: str, src: str, deps: list[str], arch: str, extra_flags, make_cmd, *, compiler: str, force: bool = False) -> str:
    """out_dir/<stem>_<hash of source, headers, flags, arch, the code of the compile command>.so, compiled by make_cmd(tmp) -> (cmd, env) when missing.
    Not this whole file: one more target or an edited helper would recompile every library of every worktree, one by one on first use."""
    h = hashlib.sha256(f"arch={arch}\nflags={' '.join(extra_flags)}\n".encode())
    h.update("".join(inspect.getsource(f) for f in (_lib_cmd, resolve_src)).encode())
    for p in sorted({src, *deps}):
        if os.path.isfile(p):
            h.update(os.path.basename(p).encode() + b"\0" + Path(p).read_bytes() + b"\0")
    stem, ext = os.path.splitext(lib_name)

    def make(tmp):
        cmd, env = make_cmd(tmp)
        print(f"[kyojin] preparing {stem} for this card (once, up to a minute or two)", flush=True)
        r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        if r.returncode:                                            # the compiler's pages of warnings are for this case only
            raise OSError(f"{compiler} failed building {lib_name} for {arch} (exit {r.returncode}):\n{r.stdout[-4000:]}")

    return jit.cached(os.path.join(out_dir, f"{stem}_{h.hexdigest()[:16]}{ext}"), make, force)


def size_flags(lib_name: str, sizes: dict | None) -> list[str]:
    """the -D flags of the sizes a library is compiled for (SIZED_LIBS); None = the geometry its source builds when nobody asks for one (compile checks)"""
    if not sizes:
        return []
    if set(sizes) != set(SIZED_LIBS.get(lib_name, ())):
        raise ValueError(f"{lib_name}: sizes {sorted(sizes)}, expected {sorted(SIZED_LIBS.get(lib_name, ()))}")
    return [f"-DSZ_{k}={int(sizes[k])}" for k in sorted(sizes)]


def ensure_built(lib_name: str, *, force: bool = False, sizes: dict | None = None) -> str:
    """Compile one in-tree standalone library (nvcc or hipcc by its LIB_TARGETS vendor) if its sources or flags changed.
    sizes: the weight sizes a SIZED_LIBS kernel is compiled for, one cached library per geometry."""
    if lib_name not in LIB_TARGETS:
        raise ValueError(f"unknown native kernel target: {lib_name}")
    vendor, src_file, extra_flags = LIB_TARGETS[lib_name]
    extra_flags = [*extra_flags, *size_flags(lib_name, sizes)]
    arch = detect_arch(vendor)
    cards, need = _device(vendor)["libs"]
    if not re.match(cards, arch):
        raise OSError(f"in-tree native {'ROCm' if vendor == 'rocm' else 'CUDA'} kernels require {need}, got {arch!r}")
    src, inc_flags, deps = resolve_src(src_file, vendor)
    return build_cached(library_dir(vendor, arch), lib_name, src, deps, arch, extra_flags,
                        lambda tmp: _lib_cmd(vendor, lib_name, arch, src, inc_flags, extra_flags, tmp),
                        compiler=_device(vendor)["compiler"], force=force)


def build_libs(targets: list[str] | None = None, *, force: bool = False) -> dict[str, str]:
    """`targets` default: every library of the vendor this host builds for (hip torch -> rocm, else cuda)."""
    if targets is None:
        vendor = runtime_tag()
        targets = [n for n, (v, _, _) in LIB_TARGETS.items() if v == vendor]
    return {name: ensure_built(name, force=force) for name in targets}


def lib_so_path(vendor: str, lib_name: str, env_override: str = "", *, auto_build: bool = True, sizes: dict | None = None) -> str:
    """Resolve a compiled native .so: env override -> arch-qualified in-tree / cache _build -> on-demand build."""
    bdirs = (os.path.realpath(build_dir(vendor)), os.path.realpath(cache_build_dir(vendor)))
    if env_override:
        ov = os.environ.get(env_override)
        if ov and os.path.isfile(ov):
            if not any(os.path.realpath(ov).startswith(bd + os.sep) for bd in bdirs):
                from kyojin_core import identity
                identity.record_external(f"{vendor}/{env_override}", ov)
            return ov
    if auto_build:
        return ensure_built(lib_name, sizes=sizes)
    for bd in bdirs:
        p = os.path.join(bd, lib_name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"native {vendor} kernel library not built: {os.path.join(bdirs[0], lib_name)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("MAX_JOBS", "6")))
    ap.add_argument("--arch", default=None)
    ap.add_argument("--libs", nargs="*", default=None, metavar="LIB", help="build the standalone ctypes libraries (all of this host's vendor, or the named ones) instead of the extension")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.libs is not None:
        for k, v in build_libs(args.libs or None, force=args.force).items():
            print(f"built {k}: {v} ({os.path.getsize(v)} bytes)", flush=True)
        return
    build(clean=args.clean, jobs=args.jobs, arch=args.arch)


if __name__ == "__main__":
    main()
