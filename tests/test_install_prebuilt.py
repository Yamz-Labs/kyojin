# SPDX-License-Identifier: MIT
"""CPU tests of the ready-made engine: packaging -> manifest -> download and checks, and install.sh on a fake card, toolkit, uv and release."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from kyojin_core.ext import prebuilt

ROOT = Path(__file__).resolve().parents[1]
KEY = "py312-torch2.11.0-cu128-x86_64"

_spec = importlib.util.spec_from_file_location("package_prebuilt", ROOT / "packaging" / "package_prebuilt.py")
package = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(package)


# ---- package -> install -------------------------------------------------------------------------------------------------------------------
def _release(tmp_path, *, source=None, glibc="2.35", gpus=("sm_86", "sm_89"), key=KEY):
    """a release folder of fake binaries, served as file://"""
    src = tmp_path / "src"
    src.mkdir()
    ext = src / "kyojin_ext.cpython-312.so"
    ext.write_bytes(b"ext")
    libs = {}
    for gpu in gpus:
        lib = src / f"librows_{gpu}_0123.so"
        lib.write_bytes(gpu.encode())
        libs[gpu] = [lib]
    out = tmp_path / "release"
    entry = package.pack(out, key, ext, libs, source or prebuilt.source_hash(), glibc)
    return out, entry


def _install(tmp_path, out, **kw):
    args = dict(vendor="cuda", gpu="sm_89", key=KEY, check=lambda ext, libs: None, ext_dir=tmp_path / "ext", libs_dir=tmp_path / "libs")
    return prebuilt.install(out.as_uri(), **{**args, **kw})


def _installed(tmp_path):
    return sorted(p.name for d in ("ext", "libs") if (tmp_path / d).exists() for p in (tmp_path / d).iterdir())


def test_a_packaged_engine_installs_the_libraries_of_this_card_only(tmp_path, monkeypatch):
    out, entry = _release(tmp_path)
    monkeypatch.setattr(prebuilt.platform, "libc_ver", lambda: ("glibc", "2.39"))
    seen = []
    assert _install(tmp_path, out, check=lambda ext, libs: seen.extend([ext.name, *(p.name for p in libs)])) == KEY
    assert _installed(tmp_path) == ["kyojin_ext.cpython-312.so", "librows_sm_89_0123.so"] == sorted(seen)
    assert re.fullmatch("[0-9a-f]{64}", entry["sha256"])


@pytest.mark.parametrize("release, call, says", [
    ({}, dict(key="py313-torch2.11.0-cu128-x86_64"), "none is published"),
    ({}, dict(gpu="sm_120"), "does not cover sm_120"),
    ({"source": "0" * 64}, {}, "other sources"),
    ({"glibc": "2.99"}, {}, "needs glibc 2.99"),
])
def test_an_engine_that_does_not_fit_this_machine_is_not_downloaded(tmp_path, monkeypatch, release, call, says):
    out, _ = _release(tmp_path, **release)
    monkeypatch.setattr(prebuilt.platform, "libc_ver", lambda: ("glibc", "2.39"))
    monkeypatch.setattr(prebuilt, "fetch", lambda *a, **k: pytest.fail("downloaded"))
    with pytest.raises(prebuilt.PrebuiltError, match=says):
        _install(tmp_path, out, **call)
    assert _installed(tmp_path) == []


def test_a_wrong_sha256_or_a_binary_that_does_not_load_writes_nothing(tmp_path, monkeypatch):
    out, entry = _release(tmp_path)
    monkeypatch.setattr(prebuilt.platform, "libc_ver", lambda: ("glibc", "2.39"))

    def broken(ext, libs):
        raise OSError("undefined symbol")
    with pytest.raises(OSError, match="undefined symbol"):
        _install(tmp_path, out, check=broken)
    assert _installed(tmp_path) == []
    with open(out / entry["file"], "ab") as f:
        f.write(b"x")
    with pytest.raises(prebuilt.PrebuiltError, match="sha256"):
        _install(tmp_path, out)
    assert _installed(tmp_path) == []


def test_only_the_expected_names_leave_the_archive(tmp_path):
    archive = tmp_path / "a.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in ("ext/kyojin_ext.so", "libs/sm_89/a.so", "libs/sm_89/../../evil.so", "../evil.so", "/abs.so", "libs/sm_86/b.so", "ext/other.py"):
            info = tarfile.TarInfo(name)
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
    ext, libs = prebuilt.unpack(archive, tmp_path / "x" / "y", "sm_89")
    assert ext.name == "kyojin_ext.so" and [p.name for p in libs] == ["a.so"]
    assert sorted(p.name for p in (tmp_path / "x").rglob("*") if p.is_file()) == ["a.so", "kyojin_ext.so"]
    assert not (tmp_path / "evil.so").exists()


def test_the_manifest_keeps_one_line_per_platform(tmp_path):
    out, first = _release(tmp_path)
    ext = tmp_path / "src" / "kyojin_ext.cpython-312.so"
    package.pack(out, "py312-torch2.12.0a0-rocm7.13-x86_64", ext, {"gfx1151": [ext]}, "s", "2.39")
    again = package.pack(out, KEY, ext, {"sm_86": [ext]}, "s", "2.39")
    text = (out / prebuilt.MANIFEST).read_text()
    assert [a["key"] for a in json.loads(text)["artifacts"]] == ["py312-torch2.12.0a0-rocm7.13-x86_64", KEY]
    assert sum(line.startswith('{"key": ') for line in text.splitlines()) == 2 and again["sha256"] != first["sha256"]
    with pytest.raises(SystemExit, match="sm_90"):
        package.pack(out, KEY, ext, {"sm_90": []}, "s", "2.39")


def test_the_source_hash_covers_the_kernels_and_not_what_a_rocm_build_generates(tmp_path):
    pkg = tmp_path / "pkg"
    for rel in ("ext/build.py", "ext/jit.py", "ext/csrc/a.cu", "ext/csrc/hip/real.cuh", "backends/rocm/kernels/k.hip"):
        (pkg / rel).parent.mkdir(parents=True, exist_ok=True)
        (pkg / rel).write_text(rel)
    before = prebuilt.source_hash(pkg)
    for rel in ("ext/csrc/a_hip.cuh", "ext/csrc/a.hip", "ext/csrc/quant/hip/gen.cuh", "ext/csrc/__pycache__/x.pyc"):
        (pkg / rel).parent.mkdir(parents=True, exist_ok=True)
        (pkg / rel).write_text("generated")
    assert prebuilt.source_hash(pkg) == before
    (pkg / "ext/csrc/hip/real.cuh").write_text("changed")
    assert prebuilt.source_hash(pkg) != before


def test_the_source_hash_skips_the_hipify_copy_of_a_cuda_file_and_keeps_a_hip_file_of_its_own(tmp_path):
    pkg = tmp_path / "pkg"
    for rel in ("ext/build.py", "ext/jit.py", "ext/csrc/cuda_drv.h", "ext/csrc/hip/hip_mma.cuh"):
        (pkg / rel).parent.mkdir(parents=True, exist_ok=True)
        (pkg / rel).write_text(rel)
    before = prebuilt.source_hash(pkg)
    (pkg / "ext/csrc/hip_drv.h").write_text("generated")                 # what a ROCm build leaves beside cuda_drv.h
    assert prebuilt.source_hash(pkg) == before
    (pkg / "ext/csrc/hip_only.h").write_text("written by hand")          # no cuda twin: a source
    assert prebuilt.source_hash(pkg) != before


def test_the_command_says_why_and_leaves_the_compile_to_the_installer(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(prebuilt, "runtime_tag", lambda: "cuda")
    monkeypatch.setattr(prebuilt, "this_gpu", lambda: "sm_89")
    monkeypatch.setattr(prebuilt, "abi_key", lambda: KEY)
    assert prebuilt.main([(tmp_path / "nowhere").as_uri()]) == 1
    assert "no ready-made engine used" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt", reason="the fake nvcc is a shell script")
@pytest.mark.parametrize("nvcc, more, gpus, fails", [(12, [], ["sm_86"], False), (12, ["--gpus", "8.6;12.0"], ["sm_86", "sm_120"], False),
                                                    (13, [], [], True)])
def test_the_packaging_command_builds_the_asked_cards_and_its_release_installs(tmp_path, monkeypatch, nvcc, more, gpus, fails):
    """torch, nvcc and the compiles are fakes: the flow, the per-card library builds and the manifest are real"""
    from kyojin_core.ext import build
    _script(tmp_path / "cuda" / "bin" / "nvcc", f'echo "release {nvcc}.8, V{nvcc}.8.93"\n')
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="2.11.0+cu128", version=SimpleNamespace(cuda="12.8", hip=None)))
    monkeypatch.setattr(package.platform, "system", lambda: "Linux")
    monkeypatch.setattr(package.platform, "libc_ver", lambda: ("glibc", "2.35"))
    monkeypatch.setattr(package, "runtime_tag", lambda: "cuda")
    monkeypatch.setattr(prebuilt, "abi_key", lambda *a: KEY)
    monkeypatch.setattr(build, "_find_cuda_root", lambda: str(tmp_path / "cuda"))
    monkeypatch.setattr(build, "BUILD_ROOT", tmp_path / "_build")
    monkeypatch.setenv("KYOJIN_KERNEL_CACHE", str(tmp_path / "cache"))
    arches, built = [], []

    def extension(clean, jobs, arch):
        arches.append(arch)
        (tmp_path / "_build" / "cuda").mkdir(parents=True)
        (tmp_path / "_build" / "cuda" / "kyojin_ext.so").write_bytes(b"ext")

    def library(name):
        gpu = build.detect_arch("cuda")
        built.append((gpu, name))
        Path(build.library_dir("cuda", gpu), name).write_bytes(b"lib")
    monkeypatch.setattr(build, "build", extension), monkeypatch.setattr(build, "ensure_built", library)
    detect = build.detect_arch
    if fails:
        with pytest.raises(SystemExit, match="cannot build for torch's CUDA 12.8"):
            package.main(["--out", str(tmp_path / "out"), *more])
        assert not arches and not built
        return
    assert package.main(["--out", str(tmp_path / "out"), *more]) == 0 and build.detect_arch is detect
    assert arches == [more[1] if more else "8.6"] and sorted({g for g, _ in built}) == sorted(gpus)
    names = {n for _, n in built}
    assert "librows_nvfp4_cuda.so" in names and not names & set(build.SIZED_LIBS) and len(built) == len(gpus) * len(names)
    assert all(build.LIB_TARGETS[n][0] == "cuda" for n in names)
    assert _install(tmp_path, tmp_path / "out", gpu=gpus[-1]) == KEY
    assert set(_installed(tmp_path)) == names | {"kyojin_ext.so"}


# ---- libckmla.so (Strix Halo) -------------------------------------------------------------------------------------------------------------
ROCM_KEY = "py312-torch2.12.0a0-rocm7.13-x86_64"


def _ck_release(tmp_path, ck_bytes=b"\x7fELF ck"):
    src = tmp_path / "src"
    src.mkdir()
    ext, lib, ck = src / "kyojin_ext.so", src / "librows.so", src / "libckmla.so"
    ext.write_bytes(b"ext"), lib.write_bytes(b"lib"), ck.write_bytes(ck_bytes)
    out = tmp_path / "release"
    package.pack(out, ROCM_KEY, ext, {"gfx1151": [lib], "gfx1100": [lib]}, prebuilt.source_hash(), "2.35", ck)
    return out


def _ck_install(tmp_path, out, monkeypatch, gpu="gfx1151", **kw):
    monkeypatch.setattr(prebuilt.platform, "libc_ver", lambda: ("glibc", "2.39"))
    return _install(tmp_path, out, vendor="rocm", gpu=gpu, key=ROCM_KEY, **kw)


def test_libckmla_is_packaged_load_checked_and_extracted_where_the_loader_looks(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    seen = []
    _ck_install(tmp_path, _ck_release(tmp_path), monkeypatch, check=lambda ext, libs: seen.extend(p.name for p in libs))
    assert (tmp_path / "xdg" / "kyojin" / "ck-fmha" / "libckmla.so").read_bytes() == b"\x7fELF ck"
    assert sorted(seen) == ["libckmla.so", "librows.so"] and _installed(tmp_path) == ["kyojin_ext.so", "librows.so"]


def test_another_card_does_not_get_libckmla(tmp_path, monkeypatch):
    _ck_install(tmp_path, _ck_release(tmp_path), monkeypatch, gpu="gfx1100", ck_dir=tmp_path / "ck")
    assert not (tmp_path / "ck").exists()


def test_a_libckmla_that_does_not_load_writes_nothing(tmp_path, monkeypatch):
    def broken(ext, libs):
        raise OSError("libckmla.so: undefined symbol")
    with pytest.raises(OSError, match="undefined symbol"):
        _ck_install(tmp_path, _ck_release(tmp_path), monkeypatch, check=broken, ck_dir=tmp_path / "ck")
    assert _installed(tmp_path) == [] and not (tmp_path / "ck").exists()


def test_a_libckmla_with_a_private_path_is_not_packaged(tmp_path):
    with pytest.raises(SystemExit, match="private home paths.*libckmla"):
        _ck_release(tmp_path, b"\x7fELF /ho" b"me/builder/ck/include")
    assert not (tmp_path / "release").exists()


def test_a_strix_release_is_refused_without_libckmla_and_builds_it_from_the_package(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("EXL3_CKMLA_SO", raising=False)
    with pytest.raises(SystemExit, match="no libckmla.so"):
        package.build_ck(tmp_path / "out", no_build=True)
    monkeypatch.setenv("EXL3_ROCM_SDK", "/opt/sdk")
    ran, loaded = [], []

    def build(cmd, env, check):
        ran.append(cmd)
        Path(env["EXL3_CKMLA_OUT"]).parent.mkdir(parents=True)
        Path(env["EXL3_CKMLA_OUT"]).write_bytes(b"ck")
    monkeypatch.setattr(package.subprocess, "run", build)
    monkeypatch.setattr(package.ctypes, "CDLL", loaded.append)
    lib = package.build_ck(tmp_path / "out", no_build=False)
    assert lib == (tmp_path / "out").resolve() / "ck-fmha" / "libckmla.so" and loaded == [str(lib)]
    assert Path(ran[0][1]).is_file() and ran[0][1].endswith("build_mla.sh")


def test_a_change_of_the_ck_sources_changes_the_source_hash(tmp_path):
    shutil.copytree(ROOT / "kyojin_core" / "ext", tmp_path / "ext", ignore=shutil.ignore_patterns("_build", "__pycache__"))
    seen = {prebuilt.source_hash(tmp_path)}
    for name in ("build_mla.sh", "ckmla_shim.cpp"):
        with open(tmp_path / "ext" / "ck_fmha" / name, "a") as f:
            f.write("\n")
        seen.add(prebuilt.source_hash(tmp_path))
    assert len(seen) == 3


def test_the_ck_sources_are_in_the_wheel_and_pinned_like_the_image():
    assert '"ext/ck_fmha/*"' in (ROOT / "pyproject.toml").read_text()
    pin = re.search(r"^CK_PIN=(\w{40})", (ROOT / "kyojin_core" / "ext" / "ck_fmha" / "build_mla.sh").read_text(), re.M).group(1)
    assert f"ARG CK_PIN={pin}" in (ROOT / "docker" / "Dockerfile").read_text()


# ---- the pins agree -----------------------------------------------------------------------------------------------------------------------
def _sh(name):
    return re.search(rf'^{name}="([^"]+)"', (ROOT / "install.sh").read_text(), re.M).group(1)


def test_installer_docker_images_and_package_agree_on_the_abi():
    cuda = (ROOT / "docker" / "Dockerfile.cuda").read_text()
    rocm = (ROOT / "docker" / "Dockerfile").read_text()
    assert f"ARG TORCH_VERSION={_sh('TORCH_VERSION')}" in cuda and f"/whl/{_sh('PREBUILT_CUDA')}" in cuda
    assert package.DEFAULT_GPUS == {"cuda": "8.6", "rocm": "gfx1151"}
    assert package.DEFAULT_GPUS["cuda"] in re.search(r'ARG CUDA_ARCHS="([^"]+)"', cuda).group(1).split(";")
    assert _sh("ROCM_TORCH") in rocm and _sh("ROCM_SDK") in rocm
    assert f'version = "{_sh("KYOJIN_RELEASE")[1:]}"' in (ROOT / "pyproject.toml").read_text()
    major, minor = (int(x) for x in _sh("PREBUILT_PYTHON").split("."))
    assert package.pinned_abi("cuda") == prebuilt.abi_key(f"{_sh('TORCH_VERSION')}+{_sh('PREBUILT_CUDA')}", (major, minor))


# ---- install.sh on fakes ------------------------------------------------------------------------------------------------------------------
def _script(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)


class Box:
    """a Linux x86_64 machine with an NVIDIA card, made of shell scripts; every call of a python or of uv is logged"""

    def __init__(self, tmp_path, *, cap="8.9", nvcc=None, listed=("sm_86", "sm_89"), glibc="2.39", prebuilt_ok=True, venv="3.12", uv=None):
        self.tmp, self.log = tmp_path, tmp_path / "log"
        tools = self.tools = tmp_path / "tools"
        tools.mkdir()
        for name in ("sh", "mkdir", "dirname", "id", "cat", "sed", "grep", "ln", "head", "tail", "sort", "tr", "curl", "rm", "cp", "env"):
            (tools / name).symlink_to(shutil.which(name))
        _script(tools / "uname", 'case "$1" in -m) echo x86_64 ;; *) echo Linux ;; esac\n')
        _script(tools / "getconf", f'case "$1" in GNU_LIBC_VERSION) echo "glibc {glibc}" ;; *) echo 4 ;; esac\n')
        _script(tools / "nvidia-smi", f"echo {cap}\n")
        if nvcc:
            _script(tools / "nvcc", f'echo "Cuda compilation tools, release {nvcc}.0, V{nvcc}.0.1"\n')
            _script(tools / "c++", "")
        self.python = ('echo "python $*" >> "{log}"\ncase "$*" in *version_info*) echo {version} ;; *ext.prebuilt*) exit {rc} ;; '
                       '*rocm-sdk*) ;; esac\n')
        self.rc = 0 if prebuilt_ok else 1
        self.venv_python = tmp_path / "home" / "venv" / "bin" / "python"
        if venv:
            _script(self.venv_python, self.python.format(log=self.log, version=venv, rc=self.rc))
        self.system_python = tmp_path / "python3"
        _script(self.system_python, self.python.format(log=self.log, version="3.13", rc=self.rc))
        if uv:                                               # "works": makes the venv and installs; "broken": installs nothing
            made = tmp_path / "made-python"
            _script(made, self.python.format(log=self.log, version="3.12", rc=self.rc))
            _script(tools / "uv", f'echo "uv $*" >> "{self.log}"\ncase "$1" in venv) for d; do :; done; mkdir -p "$d/bin"; cp "{made}" "$d/bin/python" ;; '
                                  f'pip) {"exit 1" if uv == "broken" else ":"} ;; esac\n')
        self.release = tmp_path / "release"
        self.release.mkdir()
        if listed:
            entry = {"key": KEY, "file": "x", "sha256": "0", "source": "s", "gpus": list(listed), "glibc": "2.35"}
            (self.release / prebuilt.MANIFEST).write_text(f'{{"format": 1, "artifacts": [\n{json.dumps(entry)}\n]}}\n')

    def run(self, **more):
        env = {"PATH": str(self.tools), "HOME": str(self.tmp), "KYOJIN_HOME": str(self.tmp / "home"), "KYOJIN_BIN_DIR": str(self.tmp / "bin"),
               "KYOJIN_PYTHON": str(self.system_python), "KYOJIN_EXTRAS": "cuda,chat", "KYOJIN_REPO_URL": "https://example.invalid/k.tar.gz",
               "CUDA_HOME": str(self.tmp / "no-cuda"), "SHELL": "/bin/sh", "KYOJIN_PREBUILT_URL": self.release.as_uri(), **more}
        r = subprocess.run(["sh", str(ROOT / "install.sh")], capture_output=True, text=True, timeout=30, env=env)
        r.log = self.log.read_text() if self.log.exists() else ""
        return r


posix = pytest.mark.skipif(os.name == "nt" or not shutil.which("curl"), reason="install.sh is for macOS and Linux")


@posix
@pytest.mark.parametrize("smi_rc,gfx,extras", [(9, 110501, "rocm"), (0, 110501, "cuda"), (9, None, "cuda")])
def test_a_leftover_nvidia_smi_does_not_hide_a_strix_halo(tmp_path, smi_rc, gfx, extras):
    box = Box(tmp_path)
    _script(box.tools / "nvidia-smi", f"exit {smi_rc}\n")
    _script(box.system_python, "echo 3.12\n")
    if gfx:
        (tmp_path / "kfd" / "1").mkdir(parents=True)
        (tmp_path / "kfd" / "1" / "properties").write_text(f"gfx_target_version {gfx}\n")
    r = box.run(KYOJIN_EXTRAS="", KYOJIN_KFD=str(tmp_path / "kfd"), KYOJIN_DRY_RUN="1")
    assert r.returncode == 0 and f"kyojin-core[{extras},chat,add]" in r.stdout, r.stdout + r.stderr


@posix
def test_a_card_older_than_sm_80_is_refused_before_any_download(tmp_path):
    r = Box(tmp_path, cap="7.5", nvcc=12).run()
    assert r.returncode == 1 and "too old" in r.stderr and "install" not in r.log


@posix
def test_with_a_ready_made_engine_no_toolkit_is_needed_and_nothing_is_compiled(tmp_path):
    box = Box(tmp_path)
    r = box.run()
    assert r.returncode == 0, r.stderr
    assert "torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128" in r.log
    assert f"kyojin_core.ext.prebuilt {box.release.as_uri()}" in r.log and "kyojin_core.ext.build" not in r.log
    assert "no CUDA toolkit found" in r.stdout and "no C compiler found" in r.stderr


@posix
@pytest.mark.parametrize("more, box", [
    ({}, dict(listed=None)),                                     # no release file
    ({}, dict(listed=("sm_86",))),                               # not this card
    ({}, dict(venv="3.13")),                                     # not this Python
    ({}, dict(glibc="2.31")),                                    # older system than the builder's
    ({"KYOJIN_BUILD_FROM_SOURCE": "1"}, {}),
])
def test_without_a_ready_made_engine_the_toolkit_is_asked_for_before_the_download(tmp_path, more, box):
    r = Box(tmp_path, **box).run(**more)
    assert r.returncode == 1 and "CUDA toolkit" in r.stderr and " install " not in r.log, r.stdout + r.stderr


@posix
def test_a_ready_made_engine_that_fails_its_checks_is_compiled_with_the_toolkit_s_torch(tmp_path):
    r = Box(tmp_path, nvcc=13, prebuilt_ok=False).run()
    assert r.returncode == 0, r.stderr
    log = r.log.splitlines()
    at = lambda text: next(i for i, line in enumerate(log) if text in line)
    assert at("torch==2.11.0+cu128") < at("ext.prebuilt") < at("torch==2.11.0+cu130") < at("kyojin_core.ext.build")


@posix
def test_a_compile_that_fails_says_which_cards_are_tested(tmp_path):
    box = Box(tmp_path, nvcc=12, listed=None)
    box.venv_python.write_text(box.venv_python.read_text().replace("*version_info*)", "*ext.build*) exit 1 ;; *version_info*)"))
    r = box.run()
    assert r.returncode == 1 and "tested on the RTX 3090 and on Strix Halo" in r.stderr and "Kyojin installed" not in r.stdout


@posix
def test_a_ready_made_engine_that_fails_its_checks_without_a_toolkit_says_so(tmp_path):
    r = Box(tmp_path, prebuilt_ok=False).run()
    assert r.returncode == 1 and "CUDA toolkit" in r.stderr and "Kyojin installed" not in r.stdout


@posix
@pytest.mark.parametrize("major, cu", [(12, "cu128"), (13, "cu130"), (11, None)])
def test_compiling_takes_the_torch_of_the_toolkit(tmp_path, major, cu):
    r = Box(tmp_path, nvcc=major, listed=None).run()
    assert r.returncode == 0 and "kyojin_core.ext.build" in r.log, r.stderr
    assert re.findall(r"torch==2\.11\.0\+(cu\d+)", r.log) == ([cu] if cu else [])


@posix
def test_a_new_environment_gets_the_python_of_the_ready_made_engine_and_installs_with_uv(tmp_path):
    r = Box(tmp_path, venv=None, uv="works").run()
    assert r.returncode == 0, r.stderr
    assert "uv venv --seed --python-preference only-managed --python 3.12" in r.log and "ext.prebuilt" in r.log
    assert re.search(r"uv pip install --python \S+ kyojin-core\[cuda,chat\]", r.log) and "-m pip install" not in r.log
    assert "--force-reinstall" not in r.log                                  # a new environment has nothing to replace


@posix
@pytest.mark.parametrize("uv, more", [("broken", {}), ("works", {"KYOJIN_NO_UV": "1"}), ("works", {"PIP_INDEX_URL": "https://mirror.invalid/simple"})])
def test_pip_installs_when_uv_cannot_or_must_not(tmp_path, uv, more):
    r = Box(tmp_path, uv=uv).run(**more)
    assert r.returncode == 0, r.stderr
    assert "-m pip install kyojin-core[cuda,chat]" in r.log and "-m pip install --force-reinstall --no-deps kyojin-core" in r.log
    assert ("uv pip" in r.log) == (uv == "broken")


def test_package_prebuilt_refuses_private_home_paths_in_binaries(tmp_path):
    ext = tmp_path / "kyojin_ext.so"
    lib = tmp_path / "librows.so"
    ext.write_bytes(b"\x7fELF clean binary")
    lib.write_bytes(b"\x7fELF RUNPATH /ho" b"me/builder/lib")
    with pytest.raises(SystemExit, match="private home paths"):
        package.pack(tmp_path / "out", "py312-torch2.11.0-cu128-x86_64", ext, {"sm_86": [lib]}, "src123", "2.39")
    lib.write_bytes(b"\x7fELF /opt/kyojin/lib")
    entry = package.pack(tmp_path / "out", "py312-torch2.11.0-cu128-x86_64", ext, {"sm_86": [lib]}, "src123", "2.39")
    assert entry["gpus"] == ["sm_86"]


def _strix_box(tmp_path, build_rc=0, **kw):
    """the fake machine as a Strix Halo: rocm-sdk in the venv, the package answers where its build script is, bash only logs"""
    box = Box(tmp_path, **kw)
    box.venv_python.write_text(box.venv_python.read_text().replace("*version_info*)", "*ck_fmha*) echo /pkg/build_mla.sh ;; *version_info*)"))
    _script(box.venv_python.parent / "rocm-sdk", "echo /opt/sdk\n")
    _script(box.tools / "bash", f'echo "bash $* sdk=$EXL3_ROCM_SDK out=$EXL3_CKMLA_OUT" >> "{box.log}"\nexit {build_rc}\n')
    return box


STRIX = {"KYOJIN_EXTRAS": "rocm,chat", "KYOJIN_ROCM_ARCH": "gfx1151"}


@posix
@pytest.mark.parametrize("build_rc", [0, 1])
def test_a_compiled_strix_engine_builds_libckmla_and_a_failure_only_warns(tmp_path, build_rc):
    r = _strix_box(tmp_path, build_rc, listed=None).run(**STRIX)
    assert r.returncode == 0 and "Kyojin installed" in r.stdout, r.stdout + r.stderr
    assert f"bash /pkg/build_mla.sh sdk=/opt/sdk out={tmp_path}/.cache/kyojin/ck-fmha/libckmla.so" in r.log
    assert ("libckmla.so was not built" in r.stderr) == bool(build_rc)


@posix
def test_a_libckmla_already_there_is_not_rebuilt(tmp_path):
    lib = tmp_path / "xdg" / "kyojin" / "ck-fmha" / "libckmla.so"
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"ck")
    r = _strix_box(tmp_path, listed=None).run(**STRIX, XDG_CACHE_HOME=str(tmp_path / "xdg"))
    assert r.returncode == 0 and "kyojin_core.ext.build" in r.log and "build_mla.sh" not in r.log, r.stderr
