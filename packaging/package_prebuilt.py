#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build the ready-made engine archive of this platform and add it to the manifest install.sh reads. Publishes nothing.

Run from a clean checkout of the release tag, in an environment with the Python and torch install.sh pins, on the OLDEST distribution
to support (the manifest records its glibc):

    NVIDIA  python packaging/package_prebuilt.py --out dist/prebuilt --jobs 8        # sm_86 (RTX 3090), a toolkit of torch's major
    AMD     python packaging/package_prebuilt.py --out dist/prebuilt --jobs 8        # gfx1151
    macOS   nothing to package: MLX compiles its Metal kernels at run time.

Then upload `kyojin-prebuilt.json` and the archives to the GitHub release of the tag. Ready-made engines are shipped for the RTX 3090 and Strix Halo only; --gpus builds for other cards. Both platforms share one manifest: run the
second one with a copy of the first one's `kyojin-prebuilt.json` in --out.

The archive holds the extension, every kernel library of this vendor that has no size in its name, and whatever else is already in the
kernel cache (default: OUT/kernel-cache). Sized kernels exist only once a model has been served: to ship them, run this, serve each
catalog model with the same KYOJIN_KERNEL_CACHE, then run this again with --no-build.

For gfx1151 it also holds libckmla.so (kyojin_core/ext/ck_fmha, composable_kernel downloaded at the pinned commit unless CK_SRC is set).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kyojin_core.ext import build, prebuilt, runtime_tag  # noqa: E402

DEFAULT_GPUS = {"cuda": "8.6", "rocm": "gfx1151"}      # RTX 3090, Strix Halo: the cards we test


def gpu_names(vendor: str, gpus: str) -> list[str]:
    """"8.6;12.0" -> ["sm_86", "sm_120"]; gfx names as they are"""
    items = [g.strip() for g in gpus.split(";") if g.strip()]
    return ["sm_" + g.replace(".", "") for g in items] if vendor == "cuda" else items


def pinned_abi(vendor: str, install_sh: Path = ROOT / "install.sh") -> str:
    """the ABI key install.sh looks for on this CPU: anything else would be packaged and never used"""
    text = install_sh.read_text(encoding="utf-8")
    pin = lambda name: re.search(rf'^{name}="([^"]+)"', text, re.M).group(1)
    torch_version = f"{pin('TORCH_VERSION')}+{pin('PREBUILT_CUDA')}" if vendor == "cuda" else pin("ROCM_TORCH")
    major, minor = pin("PREBUILT_PYTHON").split(".")
    return prebuilt.abi_key(torch_version, (int(major), int(minor)))


def build_engine(vendor: str, gpus: str, jobs: int) -> None:
    build.build(clean=True, jobs=jobs, arch=gpus)
    targets = [n for n, (v, _, _) in build.LIB_TARGETS.items() if v == vendor and n not in build.SIZED_LIBS]
    detect = build.detect_arch
    failed = []
    try:
        for gpu in gpu_names(vendor, gpus):
            build.detect_arch = lambda _vendor, gpu=gpu: gpu          # the libraries of a card this machine need not have

            def one(name, gpu=gpu):
                try:
                    build.ensure_built(name)
                except OSError as exc:
                    failed.append(f"{gpu} {name}: {exc}")
            with ThreadPoolExecutor(max(1, jobs)) as pool:
                list(pool.map(one, targets))
    finally:
        build.detect_arch = detect
    if failed:
        raise SystemExit(f"{len(failed)} kernel libraries did not compile, nothing packaged:\n" + "\n".join(failed))


def _private_path_hits(files: list[Path]) -> list[str]:
    """refuse to ship binaries that baked in a builder home directory (e.g. RUNPATH or /home/... strings)"""
    needles = [b"/home/", b"/Users/"]
    home = os.path.expanduser("~").encode("utf-8", errors="ignore")
    if home and home not in needles and len(home) > 1:
        needles.append(home)
    hits = []
    for f in files:
        data = f.read_bytes()
        for n in needles:
            if n in data:
                hits.append(f"{f.name} ({n.decode('utf-8', errors='replace')})")
                break
    return hits


def build_ck(out: Path, no_build: bool) -> Path:
    """libckmla.so of the release: built into OUT/ck-fmha (--no-build: the one there, else the one this machine serves with), then loaded"""
    lib = out.resolve() / prebuilt.CK_MEMBER
    if not no_build:
        env = {**os.environ, "EXL3_CKMLA_OUT": str(lib), "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
        if not env.get("EXL3_ROCM_SDK") and (sdk := shutil.which("rocm-sdk", path=env["PATH"])):
            env["EXL3_ROCM_SDK"] = subprocess.run([sdk, "path", "--root"], capture_output=True, text=True, check=True).stdout.strip()
        subprocess.run(["bash", str(prebuilt.PKG / "ext" / "ck_fmha" / "build_mla.sh")], env=env, check=True)
    elif not lib.is_file():
        lib = Path(os.environ.get("EXL3_CKMLA_SO") or prebuilt.ck_cache_dir() / "libckmla.so")
    if not lib.is_file() or lib.name != "libckmla.so":
        raise SystemExit(f"no libckmla.so at {lib}: a {prebuilt.CK_GPU} archive ships it, nothing packaged")
    ctypes.CDLL(str(lib))
    return lib


def pack(out: Path, key: str, ext: Path, libs: dict[str, list[Path]], source: str, glibc: str, ck: Path | None = None) -> dict:
    """write the archive of `ext` + `libs` (by GPU) and put its entry in OUT's manifest, one entry per line (install.sh reads it with grep)"""
    empty = [g for g, files in libs.items() if not files]
    if empty or not libs:
        raise SystemExit(f"no kernel library for {', '.join(empty) or 'any card'}: nothing packaged")
    leaks = _private_path_hits([ext, *(f for files in libs.values() for f in files), *([ck] if ck else [])])
    if leaks:
        raise SystemExit("refusing to package binaries containing private home paths (build under /opt or /tmp with empty HOME): " + ", ".join(leaks[:5]))
    out.mkdir(parents=True, exist_ok=True)
    archive = out / f"kyojin-engine-{key}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(ext, arcname=f"ext/{ext.name}")
        if ck:
            tar.add(ck, arcname=prebuilt.CK_MEMBER)
        for gpu, files in libs.items():
            for f in sorted(files):
                tar.add(f, arcname=f"libs/{gpu}/{f.name}")
    h = hashlib.sha256()
    with open(archive, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    entry = {"key": key, "file": archive.name, "sha256": h.hexdigest(), "source": source, "gpus": sorted(libs), "glibc": glibc}
    manifest = out / prebuilt.MANIFEST
    old = json.loads(manifest.read_text(encoding="utf-8"))["artifacts"] if manifest.is_file() else []
    lines = ",\n".join(json.dumps(a) for a in [*(a for a in old if a["key"] != key), entry])
    manifest.write_text(f'{{"format": 1, "artifacts": [\n{lines}\n]}}\n', encoding="utf-8")
    return entry


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpus", help='default: 8.6 (NVIDIA, RTX 3090), gfx1151 (AMD); several NVIDIA targets as "8.6;8.9"')
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--no-build", action="store_true", help="package what is already built")
    ap.add_argument("--any-abi", action="store_true", help="package another Python / torch than install.sh pins (tests)")
    args = ap.parse_args(argv)
    if platform.system() != "Linux":
        raise SystemExit("prebuilt engines are for Linux (NVIDIA, AMD): a Mac compiles nothing at install")
    import torch
    vendor = runtime_tag()
    gpus = args.gpus or DEFAULT_GPUS[vendor]
    key = prebuilt.abi_key()
    if not args.any_abi and key != (want := pinned_abi(vendor)):
        raise SystemExit(f"this environment is {key}, install.sh looks for {want}")
    if vendor == "cuda" and not args.no_build:
        root = build._find_cuda_root()
        if not root:
            raise SystemExit("nvcc not found")
        text = subprocess.run([os.path.join(root, "bin", "nvcc"), "--version"], capture_output=True, text=True, check=True).stdout
        major = re.search(r"release (\d+)\.", text).group(1)
        if major != torch.version.cuda.split(".")[0]:
            raise SystemExit(f"nvcc {major}.x cannot build for torch's CUDA {torch.version.cuda}")
    os.environ.setdefault("KYOJIN_KERNEL_CACHE", str(args.out.resolve() / "kernel-cache"))
    source = prebuilt.source_hash()
    if not args.no_build:
        build_engine(vendor, gpus, args.jobs)
    exts = sorted((build.BUILD_ROOT / vendor).glob("kyojin_ext*.so"))
    if len(exts) != 1:
        raise SystemExit(f"expected one extension in {build.BUILD_ROOT / vendor}, found {len(exts)}")
    libs = {g: sorted(Path(build.library_dir(vendor, g)).glob("*.so")) for g in gpu_names(vendor, gpus)}
    ck = build_ck(args.out, args.no_build) if prebuilt.CK_GPU in libs else None
    entry = pack(args.out, key, exts[0], libs, source, platform.libc_ver()[1], ck)
    size = (args.out / entry["file"]).stat().st_size / 1e6
    print(f"{entry['file']}: {size:.1f} MB, {sum(map(len, libs.values()))} libraries, sha256 {entry['sha256']}")
    print(f"manifest: {args.out / prebuilt.MANIFEST} (not published)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
