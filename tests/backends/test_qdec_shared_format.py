# SPDX-License-Identifier: MIT
"""Static, contract, CPU-math, and opt-in GPU parity tests for the shared qdec quantized-KV format header
(kyojin_core/ext/attn_fn/cu/qdec_format.cuh) wired into both CUDA (qdec_common.cuh / qdec.cu / qdec_rows.cu)
and ROCm HIP (qdec.hip)."""
from __future__ import annotations

from fractions import Fraction
import importlib
import math
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
ATTN_DIR = ROOT / "kyojin_core" / "ext" / "attn_fn"
CU_DIR = ATTN_DIR / "cu"
FORMAT_HDR = CU_DIR / "qdec_format.cuh"
COMMON_HDR = CU_DIR / "qdec_common.cuh"
QDEC_CU = CU_DIR / "qdec.cu"
QDEC_ROWS_CU = CU_DIR / "qdec_rows.cu"
QDEC_HIP = ATTN_DIR / "qdec.hip"


def _has_gpu() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _parse_defines(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in re.finditer(r"^\s*#define\s+(QDEC_[A-Z0-9_]+)\s+([^\n/]+)", text, re.M):
        out[m.group(1)] = m.group(2).strip()
    return out


# ---- 1. Static & contract tests

def test_shared_format_header_exists_and_spdx():
    assert FORMAT_HDR.is_file(), f"missing {FORMAT_HDR}"
    text = FORMAT_HDR.read_text(encoding="utf-8")
    assert text.startswith("// SPDX-License-Identifier: MIT\n")
    assert "#ifndef KYOJIN_QDEC_FORMAT_CUH" in text
    assert "#define KYOJIN_QDEC_FORMAT_CUH" in text


def test_cuda_and_hip_both_include_qdec_format():
    common_text = COMMON_HDR.read_text(encoding="utf-8")
    hip_text = QDEC_HIP.read_text(encoding="utf-8")
    assert '#include "qdec_format.cuh"' in common_text
    assert '#include "qdec_format.cuh"' in hip_text
    for cu_file in (QDEC_CU, QDEC_ROWS_CU):
        assert '#include "qdec_common.cuh"' in cu_file.read_text(encoding="utf-8")


def test_no_duplicated_format_helpers_in_cuda_or_hip():
    common_text = COMMON_HDR.read_text(encoding="utf-8")
    hip_text = QDEC_HIP.read_text(encoding="utf-8")
    shared_defs = (
        "u32 inv2(",
        "u32 c2(",
        "u32 scale2(",
        "u32 dequant2(",
        "u32 raw_pair(",
        "u32 raw_pair_m(",
        "u32 raw_one(",
        "u32 dequant2_tq(",
        "u32 hsub2(",
        "u32 hmul2(",
        "u32 hfma2(",
        "float h2f(",
    )
    for sig in shared_defs:
        assert sig not in common_text, f"duplicated in qdec_common.cuh: {sig}"
        assert sig not in hip_text, f"duplicated in qdec.hip: {sig}"
    fmt_text = FORMAT_HDR.read_text(encoding="utf-8")
    for sig in shared_defs:
        assert sig in fmt_text, f"missing from qdec_format.cuh: {sig}"


def test_arch_specific_matrix_inner_loops_preserved():
    common_text = COMMON_HDR.read_text(encoding="utf-8")
    qdec_cu_text = QDEC_CU.read_text(encoding="utf-8")
    hip_text = QDEC_HIP.read_text(encoding="utf-8")
    # sm_86 CUDA PTX matrix-unit & async-copy primitives intact
    assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in common_text
    assert "cp.async.cg.shared.global" in common_text
    assert "movmatrix.sync.aligned.m8n8.trans.b16" in common_text
    assert "prmt.b32" in qdec_cu_text
    # gfx1151 ROCm wave32 WMMA intact
    assert "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32" in hip_text
    assert "__builtin_amdgcn_perm" in hip_text
    assert "__builtin_amdgcn_ubfe" in hip_text


def _ensure_torch_triton_stubs(monkeypatch):
    """Provide minimal CPU-only torch/triton stubs when running in a torch-less venv (e.g. MLX Mac)."""
    if "torch" not in sys.modules:
        try:
            importlib.import_module("torch")
        except ImportError:
            fake_torch = types.ModuleType("torch")
            fake_torch.version = types.SimpleNamespace(hip=None)
            fake_torch.cuda = types.SimpleNamespace(
                get_device_capability=lambda: (8, 6),
                is_available=lambda: False,
            )
            monkeypatch.setitem(sys.modules, "torch", fake_torch)
    if "triton" not in sys.modules:
        try:
            importlib.import_module("triton")
        except ImportError:
            fake_triton = types.ModuleType("triton")
            fake_triton.next_power_of_2 = lambda n: 1 << (int(n) - 1).bit_length()
            monkeypatch.setitem(sys.modules, "triton", fake_triton)


def test_qdec_hip_py_passes_cu_include_and_hashes_format(monkeypatch, tmp_path):
    _ensure_torch_triton_stubs(monkeypatch)
    seen_cmd: list[list[str]] = []

    class _FakeCompiler:
        def hipcc(self):
            return "hipcc"

        def gcc_flags(self):
            return []

        def key(self):
            return "fake-hipcc"

    def _fake_run(cmd, capture_output=True, text=True):
        seen_cmd.append(list(cmd))
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(b"HSACO")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.delitem(sys.modules, "kyojin_core.ext.attn_fn.qdec", raising=False)
    QH = importlib.import_module("kyojin_core.ext.attn_fn.qdec")
    monkeypatch.setattr(QH, "_CACHE", str(tmp_path))
    monkeypatch.setattr(QH.jit, "hip_compiler", _FakeCompiler())
    monkeypatch.setattr(QH.jit.subprocess, "run", _fake_run)

    cfg = dict(hd=128, kb=4, vb=4, nkv=4, nqh=32, qlen=1, page=256, nw=4, dw=1,
               causal=True, scale=0.08838834764831843, sinks=False, key_lo=0, tq=False, vpf=True, smm=0, sxmul=0)
    out = QH._compile(cfg, "gfx1151")
    assert Path(out).is_file()
    assert len(seen_cmd) == 1
    assert f"-I{CU_DIR}" in seen_cmd[0]


def test_qdec_cuda_py_passes_cu_include_to_nvrtc(monkeypatch, tmp_path):
    _ensure_torch_triton_stubs(monkeypatch)
    seen_opts: list[list[str]] = []

    class _FakeResult:
        NVRTC_SUCCESS = 0

    class _FakeNvrtc:
        nvrtcResult = _FakeResult

        @staticmethod
        def nvrtcCreateProgram(src, name, n_hdr, hdrs, names):
            assert b'#include "qdec_format.cuh"' in src
            return (0, "PROG")

        @staticmethod
        def nvrtcCompileProgram(prog, n_opts, opts):
            seen_opts.append([o.decode() for o in opts])
            return (0,)

        @staticmethod
        def nvrtcGetCUBINSize(prog):
            return (0, 5)

        @staticmethod
        def nvrtcGetCUBIN(prog, buf):
            return (0,)

    fake_bindings = types.ModuleType("cuda.bindings")
    fake_bindings.nvrtc = _FakeNvrtc
    fake_bindings.driver = types.SimpleNamespace()
    fake_cuda = types.ModuleType("cuda")
    fake_cuda.bindings = fake_bindings

    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings)
    monkeypatch.delitem(sys.modules, "kyojin_core.ext.attn_fn.qdec", raising=False)
    QD = importlib.import_module("kyojin_core.ext.attn_fn.qdec")
    monkeypatch.setattr(QD.torch.cuda, "get_device_capability", lambda: (8, 6))
    monkeypatch.setattr(QD, "_CACHE", str(tmp_path))

    cfg = dict(hd=128, kb=4, vb=4, nkv=4, nqh=32, qlen=1, page=256, nw=8, st=2,
               causal=True, scale=0.08838834764831843, block_rows=16, key_lo=0, tq=False)
    cubin = QD._compile(cfg)
    assert len(cubin) == 5
    assert len(seen_opts) == 1
    assert f"-I{CU_DIR}" in seen_opts[0]


# ---- 2. Pure-NumPy CPU math tests against exact constants in qdec_format.cuh

def _u16_to_f16(u: int) -> np.float16:
    return np.uint16(u & 0xFFFF).view(np.float16)


def _f16_to_u16(x: np.float16) -> int:
    return int(np.float16(x).view(np.uint16))


def _pack_u16_pair(lo: int, hi: int) -> int:
    return (lo & 0xFFFF) | ((hi & 0xFFFF) << 16)


def _unpack_u16_pair(w: int) -> tuple[int, int]:
    return (w & 0xFFFF), ((w >> 16) & 0xFFFF)


def _hmul2(a: int, b: int) -> int:
    a0, a1 = _unpack_u16_pair(a)
    b0, b1 = _unpack_u16_pair(b)
    return _pack_u16_pair(
        _f16_to_u16(np.float16(np.float32(_u16_to_f16(a0)) * np.float32(_u16_to_f16(b0)))),
        _f16_to_u16(np.float16(np.float32(_u16_to_f16(a1)) * np.float32(_u16_to_f16(b1)))),
    )


def _hsub2(a: int, b: int) -> int:
    a0, a1 = _unpack_u16_pair(a)
    b0, b1 = _unpack_u16_pair(b)
    return _pack_u16_pair(
        _f16_to_u16(np.float16(np.float32(_u16_to_f16(a0)) - np.float32(_u16_to_f16(b0)))),
        _f16_to_u16(np.float16(np.float32(_u16_to_f16(a1)) - np.float32(_u16_to_f16(b1)))),
    )


def _fma_f16(a: float, b: float, c: float) -> np.float16:
    """Exact single-rounding FMA for IEEE-754 fp16 inputs on all Python versions."""
    return np.float16(float(Fraction(a) * Fraction(b) + Fraction(c)))


def _hfma2(a: int, b: int, c: int) -> int:
    a0, a1 = _unpack_u16_pair(a)
    b0, b1 = _unpack_u16_pair(b)
    c0, c1 = _unpack_u16_pair(c)
    r0 = _fma_f16(float(_u16_to_f16(a0)), float(_u16_to_f16(b0)), float(_u16_to_f16(c0)))
    r1 = _fma_f16(float(_u16_to_f16(a1)), float(_u16_to_f16(b1)), float(_u16_to_f16(c1)))
    return _pack_u16_pair(_f16_to_u16(r0), _f16_to_u16(r1))


def _plane_offs(B: int) -> tuple[int, int, int, int]:
    o8 = 0
    o4 = 8 if (B & 8) else 0
    o2 = o4 + (4 if (B & 4) else 0)
    o1 = o2 + (2 if (B & 2) else 0)
    return o8, o4, o2, o1


def _pack_bitplanes(vals: np.ndarray, B: int) -> np.ndarray:
    """Pack 32 raw B-bit integers into the exact MSB->LSB (8, 4, 2, 1) bit-plane word layout of qdec_format.cuh."""
    assert vals.shape == (32,)
    words = np.zeros(B, dtype=np.uint32)
    o8, o4, o2, o1 = _plane_offs(B)
    rem = B
    if B & 8:
        rem -= 8
        for p in range(32):
            v = (int(vals[p]) >> rem) & 0xFF
            words[o8 + (p >> 2)] |= np.uint32(v << ((p & 3) << 3))
    if B & 4:
        rem -= 4
        for p in range(32):
            v = (int(vals[p]) >> rem) & 0xF
            words[o4 + (p >> 3)] |= np.uint32(v << ((p & 7) << 2))
    if B & 2:
        rem -= 2
        for p in range(32):
            v = (int(vals[p]) >> rem) & 0x3
            words[o2 + (p >> 4)] |= np.uint32(v << ((p & 15) << 1))
    if B & 1:
        rem -= 1
        for p in range(32):
            v = (int(vals[p]) >> rem) & 0x1
            words[o1 + (p >> 5)] |= np.uint32(v << (p & 31))
    assert rem == 0
    return words


def _raw_pair(base: np.ndarray, p: int, B: int) -> int:
    o8, o4, o2, o1 = _plane_offs(B)
    raw = 0
    first = True
    if B & 8:
        v = (int(base[o8 + (p >> 2)]) >> ((p & 3) << 3)) & 0xFFFF
        raw = (v & 0xFF) | ((v & 0xFF00) << 8)
        first = False
    if B & 4:
        v = (int(base[o4 + (p >> 3)]) >> ((p & 7) << 2)) & 0xFF
        x = (v & 0xF) | ((v & 0xF0) << 12)
        raw = x if first else ((raw << 4) | x)
        first = False
    if B & 2:
        v = (int(base[o2 + (p >> 4)]) >> ((p & 15) << 1)) & 0xF
        x = (v & 3) | ((v & 12) << 14)
        raw = x if first else ((raw << 2) | x)
        first = False
    if B & 1:
        v = (int(base[o1 + (p >> 5)]) >> (p & 31)) & 3
        x = (v & 1) | ((v & 2) << 15)
        raw = x if first else ((raw << 1) | x)
    return raw


def _raw_one(base: np.ndarray, p: int, B: int) -> int:
    o8, o4, o2, o1 = _plane_offs(B)
    raw = 0
    first = True
    if B & 8:
        raw = (int(base[o8 + (p >> 2)]) >> ((p & 3) << 3)) & 0xFF
        first = False
    if B & 4:
        x = (int(base[o4 + (p >> 3)]) >> ((p & 7) << 2)) & 0xF
        raw = x if first else ((raw << 4) | x)
        first = False
    if B & 2:
        x = (int(base[o2 + (p >> 4)]) >> ((p & 15) << 1)) & 3
        raw = x if first else ((raw << 2) | x)
        first = False
    if B & 1:
        x = (int(base[o1 + (p >> 5)]) >> (p & 31)) & 1
        raw = x if first else ((raw << 1) | x)
    return raw


def test_format_header_constants_exact():
    defs = _parse_defines(FORMAT_HDR.read_text(encoding="utf-8"))
    assert int(defs["QDEC_GROUP_DIM"]) == 32
    assert int(defs["QDEC_H32_DIM"]) == 32
    assert np.float32(float(defs["QDEC_LOG2E"].rstrip("f"))) == np.float32(1.0 / math.log(2.0))
    assert np.float32(float(defs["QDEC_LN2"].rstrip("f"))) == np.float32(math.log(2.0))

    magic = int(defs["QDEC_FP16_MAGIC"].rstrip("u"), 16)
    magic2 = int(defs["QDEC_FP16_MAGIC2"].rstrip("u"), 16)
    half2 = int(defs["QDEC_FP16_HALF2"].rstrip("u"), 16)
    one2 = int(defs["QDEC_FP16_ONE2"].rstrip("u"), 16)
    dup16 = int(defs["QDEC_DUP16"].rstrip("u"), 16)

    assert magic == _f16_to_u16(np.float16(1024.0))
    assert magic2 == magic * dup16
    assert half2 == _f16_to_u16(np.float16(0.5)) * dup16
    assert one2 == _f16_to_u16(np.float16(1.0)) * dup16


@pytest.mark.parametrize("B", range(2, 9))
def test_grid_constants_and_bitplane_dequant_exact(B: int):
    defs = _parse_defines(FORMAT_HDR.read_text(encoding="utf-8"))
    magic = int(defs["QDEC_FP16_MAGIC"].rstrip("u"), 16)
    magic2 = int(defs["QDEC_FP16_MAGIC2"].rstrip("u"), 16)
    half2 = int(defs["QDEC_FP16_HALF2"].rstrip("u"), 16)
    dup16 = int(defs["QDEC_DUP16"].rstrip("u"), 16)

    inv2 = ((15 - (B - 1)) << 10) * dup16
    c2 = (magic | (1 << (B - 1))) * dup16
    negbias2 = (0x8000 | ((15 + B - 1) << 10)) * dup16

    assert _u16_to_f16(inv2 & 0xFFFF) == np.float16(2.0 ** (-(B - 1)))
    assert _u16_to_f16(c2 & 0xFFFF) == np.float16(1024.0 + (1 << (B - 1)))
    assert _u16_to_f16(negbias2 & 0xFFFF) == np.float16(-(1 << (B - 1)))

    rng = np.random.default_rng(100 + B)
    raw_vals = rng.integers(0, 1 << B, size=32, dtype=np.int32)
    packed = _pack_bitplanes(raw_vals, B)

    # Verify raw_one and raw_pair unpack bit-exact across all 32 positions
    for p in range(32):
        assert _raw_one(packed, p, B) == int(raw_vals[p])
    for p in range(0, 32, 2):
        pair = _raw_pair(packed, p, B)
        assert _unpack_u16_pair(pair) == (int(raw_vals[p]), int(raw_vals[p + 1]))

    # Verify dequant2 (both CUDA 2-arg and HIP 3-arg forms) match exact formula
    sc_a = np.float16(rng.uniform(0.1, 3.0))
    sc_b = np.float16(rng.uniform(0.1, 3.0))
    s2 = _hmul2(_pack_u16_pair(_f16_to_u16(sc_a), _f16_to_u16(sc_b)), inv2)
    s2h = _hmul2(s2, half2)
    for p in range(0, 32, 2):
        raw2 = _raw_pair(packed, p, B)
        dq = _hfma2(_hsub2(raw2 | magic2, c2), s2, s2h)
        got0, got1 = _unpack_u16_pair(dq)
        # Reference: (raw - 2^(B-1)) * step_scale + 0.5 * step_scale with single FMA rounding
        step0 = float(_u16_to_f16(s2 & 0xFFFF))
        step1 = float(_u16_to_f16((s2 >> 16) & 0xFFFF))
        ref0 = _fma_f16(float(raw_vals[p] - (1 << (B - 1))), step0, float(_u16_to_f16(s2h & 0xFFFF)))
        ref1 = _fma_f16(float(raw_vals[p + 1] - (1 << (B - 1))), step1, float(_u16_to_f16((s2h >> 16) & 0xFFFF)))
        assert got0 == _f16_to_u16(ref0)
        assert got1 == _f16_to_u16(ref1)
        # Also verify accuracy vs ideal continuous formula (raw - (2^(B-1) - 0.5)) * scale * 2^-(B-1)
        ideal0 = (float(raw_vals[p]) - ((1 << (B - 1)) - 0.5)) * float(sc_a) * (2.0 ** (-(B - 1)))
        ideal1 = (float(raw_vals[p + 1]) - ((1 << (B - 1)) - 0.5)) * float(sc_b) * (2.0 ** (-(B - 1)))
        assert abs(float(_u16_to_f16(got0)) - ideal0) <= 4e-3 * max(1.0, abs(ideal0))
        assert abs(float(_u16_to_f16(got1)) - ideal1) <= 4e-3 * max(1.0, abs(ideal1))


@pytest.mark.parametrize("B", range(2, 9))
def test_turboquant_codebook_pair_and_scalar_lookup_match(B: int):
    defs = _parse_defines(FORMAT_HDR.read_text(encoding="utf-8"))
    magic2 = int(defs["QDEC_FP16_MAGIC2"].rstrip("u"), 16)
    n = 1 << B
    rng = np.random.default_rng(200 + B)
    cb = rng.uniform(-1.5, 1.5, size=n).astype(np.float16)
    cb_u16 = cb.view(np.uint16)

    # Build pair table exactly as qdec_tq_pair_pack<B> does
    cb_pairs = np.empty(1 << (2 * B), dtype=np.uint32)
    mask = n - 1
    for i in range(1 << (2 * B)):
        cb_pairs[i] = np.uint32(int(cb_u16[i & mask]) | (int(cb_u16[i >> B]) << 16))

    sc = np.float16(rng.uniform(0.25, 2.0))
    s2 = _pack_u16_pair(_f16_to_u16(sc), _f16_to_u16(sc))

    # Sample pairs across [0, 2^B) and verify pair-table lookup (CUDA) == scalar lookup (HIP)
    lo_idx = rng.integers(0, n, size=64)
    hi_idx = rng.integers(0, n, size=64)
    for lo, hi in zip(lo_idx, hi_idx):
        raw2 = _pack_u16_pair(int(lo), int(hi))
        raw_m = raw2 | magic2
        # qdec_tq_pair_idx works identically on raw2 AND raw_m (since low B <= 8 bits of 1024 + raw == raw)
        idx_raw = (raw2 & mask) | ((raw2 >> (16 - B)) & (mask << B))
        idx_mag = (raw_m & mask) | ((raw_m >> (16 - B)) & (mask << B))
        assert idx_raw == idx_mag == (int(lo) | (int(hi) << B))
        cuda_pair = int(cb_pairs[idx_mag])
        cuda_scaled = _hmul2(cuda_pair, s2)
        hip_lo = int(cb_u16[raw_m & 0x3FF])
        hip_hi = int(cb_u16[(raw_m >> 16) & 0x3FF])
        hip_scaled = _hmul2(hip_lo | (hip_hi << 16), s2)
        assert cuda_scaled == hip_scaled


def test_h32_walsh_hadamard_roundtrip():
    defs = _parse_defines(FORMAT_HDR.read_text(encoding="utf-8"))
    dim = int(defs["QDEC_H32_DIM"])
    assert dim == 32
    # Construct normalized 32x32 Walsh-Hadamard matrix (H32 = H_32 / sqrt(32))
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < dim:
        h = np.block([[h, h], [h, -h]])
    h32_f16 = (h / math.sqrt(dim)).astype(np.float16)
    hs = h32_f16.astype(np.float32)

    # Orthogonality check (within fp16 precision of 1/sqrt(32))
    eye = hs @ hs.T
    assert np.allclose(eye, np.eye(dim, dtype=np.float32), atol=2e-3)

    # Simulate qdec_h32_dot_u16 (prologue) followed by qdec_h32_dot_f32 (combine epilogue)
    rng = np.random.default_rng(32)
    x_f16 = rng.standard_normal(dim).astype(np.float16)
    x_rot = np.array([np.sum(x_f16.astype(np.float32) * hs[:, c], dtype=np.float32) for c in range(dim)], dtype=np.float32)
    x_rot_f16 = x_rot.astype(np.float16).astype(np.float32)
    x_back = np.array([np.sum(x_rot_f16 * hs[:, c], dtype=np.float32) for c in range(dim)], dtype=np.float32)
    assert np.allclose(x_back, x_f16.astype(np.float32), atol=5e-3)


# ---- 3. Opt-in GPU parity test (for 06:00 CUDA / ROCm gates)

@pytest.mark.skipif(not _has_gpu(), reason="CUDA/ROCm GPU required for live qdec parity")
def test_qdec_gpu_parity(monkeypatch):
    import torch
    from kyojin_core.ext.attn_fn import triton_paged as tp

    dev = torch.device("cuda")
    torch.manual_seed(0)
    hd, kb, vb, nqh, nkv, qlen, ctx, page = 128, 4, 4, 32, 4, 1, 512, 256
    gpt = nkv * hd // 32
    npg = (ctx + 64 + page - 1) // page
    tot = npg + 2
    kc = torch.randint(-2**31, 2**31 - 1, (tot, page, gpt * kb), dtype=torch.int32, device=dev)
    vc = torch.randint(-2**31, 2**31 - 1, (tot, page, gpt * vb), dtype=torch.int32, device=dev)
    ks = (torch.rand(tot, page, gpt, device=dev) + 0.1).to(torch.float16)
    vs = (torch.rand(tot, page, gpt, device=dev) + 0.1).to(torch.float16)
    bt = torch.arange(npg, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    seqs = torch.tensor([ctx], dtype=torch.int32, device=dev)
    q = torch.randn(1, qlen, nqh, hd, device=dev, dtype=torch.float16)
    scale = 1.0 / math.sqrt(hd)
    qc = (ks, vs, kb, vb)

    def run():
        return tp.paged_attn_triton_decode(q, kc, vc, bt, seqs, softmax_scale=scale, qc=qc, n_kv_heads=nkv, max_kv_len=ctx)

    QD = tp.qdec                                           # the module the decode entry calls (the tests above import fresh copies)
    if QD._NO_BINDINGS or not QD.runs_on(dev):
        pytest.skip("no tensor-core kernel on this card")
    monkeypatch.setattr(QD, "ENABLED", False)
    ref = run()
    monkeypatch.setattr(QD, "ENABLED", True)
    built = QD.STATS["built"]
    out = run()
    assert QD.STATS["built"] > built or QD._kernels

    assert not torch.isnan(out).any()
    diff = (ref.float() - out.float()).abs().max().item()
    assert diff < 2e-2, f"qdec vs triton max|d|={diff:.4e}"
