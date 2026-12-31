"""F18 GPU target table on CPU: gfx1151 (Strix Halo, RDNA3.5), gfx1201 (RDNA4) and NVIDIA sm_80+ are the supported targets. For each one the
real arch guards of the HIP decode GEMV headers are run through the C preprocessor (the WMMA family macro the target gets, and no '#error'
regression guard), the extension build picks the card's own ROCm arch (not a fixed gfx1151), and the CUDA in-tree kernels take sm_80+ and refuse
below. No GPU, no compiler beyond `clang -E` / `cpp`."""
import os
import re
import shutil
import subprocess
import types

import pytest
pytest.importorskip("torch")

from kyojin_core.ext import build as EB

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "kyojin_core", "ext", "csrc")
HIP_MMA = os.path.join(ROOT, "hip", "hip_mma.cuh")
GEMV = os.path.join(ROOT, "quant", "exl3_gemv_kernel.cuh")

# target -> (backend, WMMA family macro the HIP decode GEMV must get, or None for CUDA)
TARGETS = {
    "gfx1151": ("rocm", "EXL3_HIP_WMMA_GFX115"),
    "gfx1201": ("rocm", "EXL3_HIP_WMMA_GFX12"),
    "gfx1200": ("rocm", "EXL3_HIP_WMMA_GFX12"),
    "sm_80": ("cuda", None),
    "sm_86": ("cuda", None),
    "sm_89": ("cuda", None),
    "sm_90": ("cuda", None),
}
CPP = shutil.which("clang") or shutil.which("cpp") or shutil.which("gcc")


def guard_block(path, start, end):
    s = open(path).read()
    a = s.index(start)
    return s[a:s.index(end, a)]


def preprocess(src, defines):
    args = [CPP, "-E", "-P", "-x", "c", "-"] if not CPP.endswith("cpp") else [CPP, "-P", "-"]
    p = subprocess.run(args + [f"-D{d}" for d in defines], input=src, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


@pytest.mark.skipif(CPP is None, reason="no C preprocessor")
@pytest.mark.parametrize("target", [t for t, (b, _) in TARGETS.items() if b == "rocm"])
def test_hip_arch_guards(target):
    fam = TARGETS[target][1]
    macros = guard_block(HIP_MMA, "// Arch family macros", "// WMMA operand registers")
    probe = macros + "\n#ifdef EXL3_HIP_WMMA_GFX12\nFAMILY_GFX12\n#endif\n#ifdef EXL3_HIP_WMMA_GFX115\nFAMILY_GFX115\n#endif\n"
    rc, out = preprocess(probe, [f"__{target}__", "__HIP_DEVICE_COMPILE__"])
    assert rc == 0, out
    got = set(re.findall(r"FAMILY_\w+", out))
    assert got == {fam.replace("EXL3_HIP_WMMA_", "FAMILY_")}, (target, got)
    guard = guard_block(GEMV, "#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__)", "#include")
    rc, out = preprocess(macros + guard, [f"__{target}__", "__HIP_DEVICE_COMPILE__"])
    assert rc == 0 and "#error" not in out, out                                       # the gfx12 regression guard passes for every target
    rc, out = preprocess(guard, ["__gfx1201__", "__HIP_DEVICE_COMPILE__"])
    assert rc != 0 and "EXL3_HIP_WMMA_GFX12 must be defined" in out                     # and it does fire without the family macro


def _cuda_build():
    """kyojin_core.backends.cuda's package init imports torch: only these tests need it (the ROCm / ext arch tests run without torch)"""
    pytest.importorskip("torch")
    return EB


@pytest.mark.parametrize("card,want", [("gfx1201", "gfx1201"), ("gfx1151", "gfx1151"), (None, "gfx1151")])
def test_extension_targets_the_card(monkeypatch, card, want):
    monkeypatch.delenv("PYTORCH_ROCM_ARCH", raising=False)
    monkeypatch.delenv("KYOJIN_ROCM_ARCH", raising=False)
    torch = pytest.importorskip("torch")                                              # card detection goes through torch.cuda
    monkeypatch.setattr(torch.cuda, "is_available", lambda: card is not None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(gcnArchName=f"{card}:sramecc-:xnack-"))
    assert EB.rocm_arch() == want
    assert EB.rocm_arch("gfx1200") == "gfx1200"                                        # --arch wins
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx1151;gfx1201")
    assert EB.rocm_arch() == "gfx1151;gfx1201"                                         # then the torch env
    monkeypatch.delenv("PYTORCH_ROCM_ARCH")
    monkeypatch.setenv("KYOJIN_ROCM_ARCH", "gfx1200")
    assert EB.rocm_arch() == EB.detect_arch("rocm") == "gfx1200"


@pytest.mark.parametrize("arch,ok", [("sm_80", True), ("sm_86", True), ("sm_89", True), ("sm_90", True), ("sm_120", True), ("sm_75", False), ("sm_70", False)])
def test_cuda_kernels_need_sm80(monkeypatch, arch, ok):
    CB = _cuda_build()
    monkeypatch.setattr(CB, "detect_arch", lambda vendor: arch)
    lib = next(n for n, (v, _, _) in CB.LIB_TARGETS.items() if v == "cuda")
    if not ok:
        with pytest.raises(OSError, match="require sm_80"):
            CB.ensure_built(lib)
        return

    class Past(Exception):
        pass

    def stop(*a, **k):
        raise Past
    monkeypatch.setattr(CB, "library_dir", stop)                                  # past the gate: the build itself is not run on CPU
    with pytest.raises(Past):
        CB.ensure_built(lib)


def test_the_table_covers_the_public_targets():
    CB = _cuda_build()
    assert {"gfx1151", "gfx1201"} <= {t for t, (b, _) in TARGETS.items() if b == "rocm"}
    assert {t for t, (b, _) in TARGETS.items() if b == "cuda"} >= {"sm_80", "sm_86"}
    assert "gfx1201" in open(HIP_MMA).read() and "sm_80" in CB.jit.DEVICES["cuda"]["libs"][1]
