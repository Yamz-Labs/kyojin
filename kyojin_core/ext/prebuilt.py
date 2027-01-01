# SPDX-License-Identifier: MIT
"""Ready-made GPU engine: download the extension and the kernel libraries of one release instead of compiling them.

`python -m kyojin_core.ext.prebuilt BASE_URL` (install.sh) exits 0 once they are installed, 1 when this machine has to compile.
BASE_URL holds `kyojin-prebuilt.json` and the archives it names (packaging/package_prebuilt.py writes both).

An archive is used only when all of this holds: its ABI key is this Python + torch + CPU, it was compiled from the same sources as
the installed package, it covers this card, the glibc here is not older than the builder's, its sha256 matches, and what it holds loads.
Nothing is written before the last check passed.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from kyojin_core.ext import build, runtime_tag

MANIFEST = "kyojin-prebuilt.json"
CK_GPU = "gfx1151"                                      # the one card the CK attention library is built for
CK_MEMBER = "ck-fmha/libckmla.so"
PKG = Path(__file__).resolve().parents[1]
_SOURCE_SUFFIXES = (".cu", ".cuh", ".cpp", ".h")


class PrebuiltError(RuntimeError):
    """why the ready-made engine cannot be used here"""


def abi_key(torch_version: str | None = None, python: tuple[int, int] | None = None, machine: str | None = None) -> str:
    """py{XY}-torch{version}-{cuNNN|rocmX}-{CPU}, e.g. py312-torch2.11.0-cu128-x86_64. install.sh writes the same string."""
    if torch_version is None:
        import torch
        torch_version = torch.__version__
    major, minor = python or sys.version_info[:2]
    return f"py{major}{minor}-torch{torch_version.replace('+', '-')}-{machine or platform.machine()}"


def source_hash(pkg: Path = PKG) -> str:
    """sha256 of what the binaries are compiled from. The files a ROCm build generates next to the sources (hipify) are left out."""
    csrc = pkg / "ext" / "csrc"
    files = [pkg / "ext" / "build.py", pkg / "ext" / "jit.py", *(pkg / "backends" / "rocm" / "kernels").glob("*.hip")]
    files += [p for p in (pkg / "ext" / "ck_fmha").glob("*") if p.suffix in (".sh", ".cpp")]        # libckmla.so
    for p in csrc.rglob("*"):
        rel = p.relative_to(csrc)
        renamed = "hip" in p.name and p.with_name(p.name.replace("hip", "cuda")).is_file()   # hip_drv.h next to cuda_drv.h
        generated = p.stem.endswith("_hip") or ("hip" in rel.parts[1:-1]) or renamed
        if p.suffix in _SOURCE_SUFFIXES and not generated:
            files.append(p)
    h = hashlib.sha256()
    for p in sorted(files, key=lambda f: f.relative_to(pkg).as_posix()):
        h.update(p.relative_to(pkg).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", text))


def select(manifest: dict, key: str, gpu: str, source: str, glibc: str) -> dict:
    """the manifest entry this machine can use, or PrebuiltError saying why there is none"""
    entry = next((a for a in manifest.get("artifacts", []) if a.get("key") == key), None)
    if entry is None:
        raise PrebuiltError(f"none is published for {key}")
    if gpu not in entry.get("gpus", []):
        raise PrebuiltError(f"it does not cover {gpu}")
    if entry.get("source") != source:
        raise PrebuiltError("it was compiled from other sources than the installed code")
    if entry.get("glibc") and _version(glibc) < _version(entry["glibc"]):
        raise PrebuiltError(f"it needs glibc {entry['glibc']}, this system has {glibc or 'none'}")
    return entry


def fetch(url: str, dest: Path, sha256: str, timeout: float = 60.0) -> None:
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=timeout) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            h.update(chunk)
            f.write(chunk)
    if h.hexdigest() != sha256:
        raise PrebuiltError(f"the download does not match its sha256 ({url})")


def ck_cache_dir() -> Path:
    """where backends/ck_mla.py (and install.sh) look for libckmla.so"""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "kyojin" / "ck-fmha"


def unpack(archive: Path, staging: Path, gpu: str) -> tuple[Path, list[Path]]:
    """(extension, kernel libraries of `gpu`, plus the CK library on its card) under `staging`; members with any other name are not written"""
    ck_name = f"|{re.escape(CK_MEMBER)}" if gpu == CK_GPU else ""
    wanted = re.compile(rf"(ext/kyojin_ext[^/]*\.so|libs/{re.escape(gpu)}/[^/]+\.so{ck_name})")
    ext, libs = [], []
    with tarfile.open(archive) as tar:
        for m in tar:
            if not (m.isfile() and wanted.fullmatch(m.name)):
                continue
            dest = staging / m.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
            (ext if m.name.startswith("ext/") else libs).append(dest)
    if len(ext) != 1 or not any(p.name != "libckmla.so" for p in libs):
        raise PrebuiltError(f"the archive holds no engine for {gpu}")
    return ext[0], libs


def load_check(ext: Path, libs: list[Path]) -> None:
    """load every binary as the server would: a missing symbol, an old libstdc++ or a wrong torch shows here and not at the first request"""
    import torch  # noqa: F401  libtorch and the CUDA / HIP runtime come with it

    from kyojin_core.ext import _load_so
    _load_so(str(ext), "kyojin_ext")
    for lib in libs:
        ctypes.CDLL(str(lib))


def _place(src: Path, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{src.name}.{os.getpid()}.new"
    shutil.copyfile(src, tmp)
    os.replace(tmp, folder / src.name)


def this_gpu() -> str:
    """the card's target (sm_XY / gfxNNNN). build.detect_arch answers a default when torch sees no card: not good enough to pick binaries."""
    import torch
    if not torch.cuda.is_available():
        raise PrebuiltError("torch sees no GPU")
    return build.detect_arch(runtime_tag())


def install(base_url: str, *, vendor: str | None = None, gpu: str | None = None, key: str | None = None, check=load_check,
            ext_dir: Path | None = None, libs_dir: Path | None = None, ck_dir: Path | None = None) -> str:
    """download, verify and place the ready-made engine of this machine; returns its ABI key"""
    vendor = vendor or runtime_tag()
    gpu = gpu or this_gpu()
    key = key or abi_key()
    base = base_url.rstrip("/")
    with urllib.request.urlopen(f"{base}/{MANIFEST}", timeout=30) as r:
        manifest = json.load(r)
    entry = select(manifest, key, gpu, source_hash(), platform.libc_ver()[1])
    with tempfile.TemporaryDirectory(prefix="kyojin-prebuilt-") as tmp:
        archive = Path(tmp) / "engine.tar.gz"
        print(f"kyojin install: downloading the ready-made engine ({key})", flush=True)
        fetch(f"{base}/{entry['file']}", archive, entry["sha256"])
        ext, libs = unpack(archive, Path(tmp) / "x", gpu)
        check(ext, libs)
        ck = [p for p in libs if p.parent.name == "ck-fmha"]
        for lib in libs:
            _place(lib, Path((ck_dir or ck_cache_dir()) if lib in ck else (libs_dir or build.library_dir(vendor, gpu))))
        _place(ext, Path(ext_dir or build.BUILD_ROOT / vendor))     # last: an extension in place means a complete engine
    print(f"kyojin install: ready-made engine installed (sha256 checked, {len(libs) - len(ck)} kernel libraries"
          f"{', libckmla.so' if ck else ''})", flush=True)
    return key


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m kyojin_core.ext.prebuilt BASE_URL", file=sys.stderr)
        return 2
    try:
        install(args[0])
    except Exception as exc:  # noqa: BLE001  whatever went wrong, the installer compiles instead
        print(f"kyojin install: no ready-made engine used: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
