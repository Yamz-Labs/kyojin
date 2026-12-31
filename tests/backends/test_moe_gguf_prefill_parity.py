# SPDX-License-Identifier: MIT
"""Parity, contract, and ABBA benchmark tests for shared Triton grouped GGUF/ModelOpt MoE prefill.

CPU tests (pure NumPy + AST, always run on Mac CPU):
  - GGUF NVFP4 (type 40, 36B blocks: 4 UE4M3 scales + 4x8 nibble bytes) dequantization
  - GGUF Q8_0 (type 8, 34B blocks: fp16 d + 32 int8) dequantization
  - ModelOpt NVFP4 (nibbles + e4m3fn scale planes, interleaved & concat rows) dequantization
  - Softcap SwiGLU / SiTU (`beta * tanh(g / beta) * sigmoid(g) * (lb * tanh(u / lb) | u)`) and clamped SwiGLU
  - Expert-grouped tile plan & end-to-end MoE prefill reference parity
  - Static AST / portability contract checks on `kyojin_core/backends/gguf_nvfp4_moe.py`

Opt-in GPU tests (CUDA + ROCm gfx1151, skipped when torch+triton+GPU are absent):
  - `moe_prefill_gguf_triton` vs fp32 reference across fmt 0 / 1 / 2, inter, scales, activations, tiles
  - `moe_prefill_gguf_triton` vs `moe_gguf_experts_pf.hip` on ROCm gfx1151 + `abba_bench_triton_vs_hip` helper
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
GGUF_MOE_PY = ROOT / "kyojin_core" / "backends" / "gguf_nvfp4_moe.py"
HIP_PF_SRC = ROOT / "kyojin_core" / "backends" / "rocm" / "kernels" / "moe_gguf_experts_pf.hip"
HIP_PF_PY = ROOT / "kyojin_core" / "backends" / "rocm" / "kernels" / "moe_gguf_experts_pf.py"

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


# ---- Pure-NumPy reference math (bit-exact twins of Triton & HIP kernels) ----

def ue4m3_to_f32_np(s_u8: np.ndarray) -> np.ndarray:
    """UE4M3 scale byte (bit 7 ignored) -> fp32 via fp16 bit-shift: ((s & 0x7F) << 7) * 256.0."""
    u16 = ((s_u8.astype(np.uint16) & np.uint16(0x7F)) << np.uint16(7))
    return u16.view(np.float16).astype(np.float32) * np.float32(256.0)


def e2m1_to_f32_np(nib: np.ndarray) -> np.ndarray:
    """FP4 E2M1 nibble (0..15) -> fp32 via fp16 bit-spread: (((n & 7) << 9) | ((n & 8) << 12)) * 16384.0."""
    n = nib.astype(np.uint16)
    u16 = ((n & np.uint16(7)) << np.uint16(9)) | ((n & np.uint16(8)) << np.uint16(12))
    return u16.view(np.float16).astype(np.float32) * np.float32(16384.0)


def dequant_gguf_nvfp4_np(raw: np.ndarray) -> np.ndarray:
    """Vectorized NumPy twin of `_tile_gguf_nvfp4`: raw [..., NB * 36] u8 -> [..., NB * 64] fp16."""
    assert raw.dtype == np.uint8 and raw.shape[-1] % 36 == 0
    nb = raw.shape[-1] // 36
    blks = raw.reshape(*raw.shape[:-1], nb, 36)
    sc = ue4m3_to_f32_np(blks[..., :4])                          # [..., nb, 4]
    b3 = blks[..., 4:].astype(np.int32).reshape(*raw.shape[:-1], nb, 4, 8)
    sh = np.array([0, 4], dtype=np.int32).reshape((1,) * (b3.ndim - 1) + (2, 1))
    nib = (b3[..., None, :] >> sh) & 0xF                         # [..., nb, 4, 2, 8]
    val = e2m1_to_f32_np(nib) * sc[..., None, None]
    return val.astype(np.float16).reshape(*raw.shape[:-1], nb * 64)


def dequant_gguf_nvfp4_scalar_ref(raw: np.ndarray) -> np.ndarray:
    """Scalar reference matching `moe_gguf_experts_pf.hip:dec_nv16` element-by-element."""
    nb = raw.shape[-1] // 36
    flat = raw.reshape(-1, nb, 36)
    out = np.empty((flat.shape[0], nb * 64), dtype=np.float16)
    for r in range(flat.shape[0]):
        for b in range(nb):
            blk = flat[r, b]
            for g in range(4):
                sc = float(ue4m3_to_f32_np(blk[g]))
                for i in range(8):
                    byte = int(blk[4 + 8 * g + i])
                    out[r, b * 64 + g * 16 + i] = np.float16(float(E2M1_LUT[byte & 0xF]) * sc)
                    out[r, b * 64 + g * 16 + 8 + i] = np.float16(float(E2M1_LUT[byte >> 4]) * sc)
    return out.reshape(*raw.shape[:-1], nb * 64)


def dequant_q8_0_np(raw: np.ndarray) -> np.ndarray:
    """Vectorized NumPy twin of `_tile_q8_0`: raw [..., NB * 34] u8 -> [..., NB * 32] fp16."""
    assert raw.dtype == np.uint8 and raw.shape[-1] % 34 == 0
    nb = raw.shape[-1] // 34
    blks = raw.reshape(*raw.shape[:-1], nb, 34)
    b0 = blks[..., 0].astype(np.int32)
    b1 = blks[..., 1].astype(np.int32)
    d = (b0 | (b1 << 8)).astype(np.uint16).view(np.float16).astype(np.float32)
    q_u8 = blks[..., 2:].astype(np.int32)
    q = ((q_u8 ^ 128) - 128).astype(np.float32)
    return (q * d[..., None]).astype(np.float16).reshape(*raw.shape[:-1], nb * 32)


def dequant_modelopt_nvfp4_np(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    """Vectorized NumPy twin of `_tile_modelopt_nvfp4`: w [..., K//2] u8, s [..., K//16] u8 -> [..., K] fp16."""
    assert w_u8.dtype == np.uint8 and s_u8.dtype == np.uint8
    k = w_u8.shape[-1] * 2
    assert k % 16 == 0 and s_u8.shape == (*w_u8.shape[:-1], k // 16)
    nb16 = k // 16
    sc = ue4m3_to_f32_np(s_u8)                                   # [..., nb16]
    b3 = w_u8.astype(np.int32).reshape(*w_u8.shape[:-1], nb16, 8)
    sh = np.array([0, 4], dtype=np.int32).reshape((1,) * b3.ndim + (2,))
    nib = (b3[..., None] >> sh) & 0xF                            # [..., nb16, 8, 2]
    val = e2m1_to_f32_np(nib) * sc[..., None, None]
    return val.astype(np.float16).reshape(*w_u8.shape[:-1], k)


def dequant_modelopt_nvfp4_scalar_ref(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    """Scalar reference matching `moe_gguf_experts_pf.hip:dec_mo16` element-by-element."""
    k = w_u8.shape[-1] * 2
    nb16 = k // 16
    wf = w_u8.reshape(-1, nb16, 8)
    sf = s_u8.reshape(-1, nb16)
    out = np.empty((wf.shape[0], k), dtype=np.float16)
    for r in range(wf.shape[0]):
        for b in range(nb16):
            sc = float(ue4m3_to_f32_np(sf[r, b]))
            for i in range(8):
                byte = int(wf[r, b, i])
                out[r, b * 16 + 2 * i] = np.float16(float(E2M1_LUT[byte & 0xF]) * sc)
                out[r, b * 16 + 2 * i + 1] = np.float16(float(E2M1_LUT[byte >> 4]) * sc)
    return out.reshape(*w_u8.shape[:-1], k)


def tanh_portable_np(z: np.ndarray) -> np.ndarray:
    """Exact NumPy twin of `_tanh_portable`."""
    z32 = z.astype(np.float32)
    t = np.exp(np.float32(-2.0) * np.abs(z32))
    r = (np.float32(1.0) - t) / (np.float32(1.0) + t)
    return np.where(z32 < np.float32(0.0), -r, r).astype(np.float32)


def act_epilogue_np(g: np.ndarray, u: np.ndarray, beta: float, lb: float, limit: float = 0.0) -> np.ndarray:
    """Exact NumPy twin of `_gu_gguf_grouped_kernel` / `moe_gguf_experts_pf.hip` epilogue -> fp16."""
    g32 = g.astype(np.float32)
    u32 = u.astype(np.float32)
    with np.errstate(over="ignore"):
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-g32))
    if beta > 0.0:
        b = np.float32(beta)
        act = b * tanh_portable_np(g32 / b) * sig
        if lb > 0.0:
            l = np.float32(lb)
            upv = l * tanh_portable_np(u32 / l)
        else:
            upv = u32
    else:
        act = g32 * sig
        upv = u32
        if limit > 0.0:
            lim = np.float32(limit)
            act = np.minimum(act, lim)
            upv = np.clip(upv, -lim, lim)
    return np.clip(act * upv, np.float32(-65504.0), np.float32(65504.0)).astype(np.float16)


def plan_grouped_np(sel: np.ndarray, n_experts: int, tile: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact NumPy twin of graph/grouped_experts.tiles + `backends/moe_sort.padded_rows` (the one grouping plan)."""
    flat = sel.reshape(-1).astype(np.int64)
    P = flat.size
    maxt = P // tile + n_experts
    order = np.argsort(flat, kind="stable")
    es = flat[order]
    counts = np.bincount(flat, minlength=n_experts)
    tp = (counts + tile - 1) // tile
    cum = np.cumsum(tp)
    tstart = cum - tp
    off = np.cumsum(counts) - counts
    pos = tstart[es] * tile + (np.arange(P, dtype=np.int64) - off[es])
    rowmap = np.full((maxt * tile,), -1, dtype=np.int32)
    rowmap[pos] = order.astype(np.int32)
    ar = np.arange(maxt, dtype=np.int64)
    te = np.searchsorted(cum, ar, side="right")
    te = np.where(ar < cum[-1], te, -1).astype(np.int32)
    return te, rowmap, maxt


def _dequant_weights_np(w: np.ndarray, fmt: int, sc: np.ndarray | None = None) -> np.ndarray:
    if fmt == 0:
        return dequant_gguf_nvfp4_np(w)
    if fmt == 1:
        return dequant_q8_0_np(w)
    if fmt == 2:
        assert sc is not None
        return dequant_modelopt_nvfp4_np(w, sc)
    raise ValueError(fmt)


def moe_prefill_ref_np(
    x: np.ndarray,
    sel: np.ndarray,
    wt: np.ndarray,
    gu: np.ndarray,
    dn: np.ndarray,
    s_gu: np.ndarray | None,
    s_dn: np.ndarray | None,
    beta: float,
    lb: float,
    fmt: int,
    gsc: np.ndarray | None = None,
    dsc: np.ndarray | None = None,
    inter: bool = False,
    limit: float = 0.0,
) -> np.ndarray:
    """Direct ungrouped fp32 reference of the MoE prefill contract (deterministic slot order)."""
    T, D = x.shape
    if T == 0:
        return np.empty((0, D), dtype=np.float32)
    K = sel.shape[1]
    x16 = np.clip(x.astype(np.float32), -65504.0, 65504.0).astype(np.float16).astype(np.float32)
    w_gu = _dequant_weights_np(gu, fmt, gsc).astype(np.float32)
    w_dn = _dequant_weights_np(dn, fmt, dsc).astype(np.float32)
    FF = w_gu.shape[1] // 2
    out = np.zeros((T, D), dtype=np.float32)
    for t in range(T):
        acc_t = np.zeros((D,), dtype=np.float32)
        for k in range(K):
            e = int(sel[t, k])
            if inter:
                wg = w_gu[e, 0::2]
                wu = w_gu[e, 1::2]
            else:
                wg = w_gu[e, :FF]
                wu = w_gu[e, FF:]
            g = x16[t] @ wg.T
            u = x16[t] @ wu.T
            if s_gu is not None:
                sg = np.float32(s_gu[e])
                g = g * sg
                u = u * sg
            h = act_epilogue_np(g, u, beta, lb, limit=limit).astype(np.float32)
            y = h @ w_dn[e].T
            f = np.float32(wt[t, k]) * (np.float32(s_dn[e]) if s_dn is not None else np.float32(1.0))
            acc_t = acc_t + (y * f)
        out[t] = acc_t
    return out


def moe_prefill_grouped_np(
    x: np.ndarray,
    sel: np.ndarray,
    wt: np.ndarray,
    gu: np.ndarray,
    dn: np.ndarray,
    s_gu: np.ndarray | None,
    s_dn: np.ndarray | None,
    beta: float,
    lb: float,
    fmt: int,
    gsc: np.ndarray | None = None,
    dsc: np.ndarray | None = None,
    inter: bool = False,
    limit: float = 0.0,
    tile: int = 16,
) -> np.ndarray:
    """Grouped-tile NumPy execution mirroring `_gu_gguf_grouped_kernel` + `_dn_gguf_grouped_kernel`."""
    T, D = x.shape
    if T == 0:
        return np.empty((0, D), dtype=np.float32)
    E = gu.shape[0]
    FF = gu.shape[1] // 2
    K = sel.shape[1]
    te, rowmap, maxt = plan_grouped_np(sel, E, tile)
    x16 = np.clip(x.astype(np.float32), -65504.0, 65504.0).astype(np.float16).astype(np.float32)
    wf = wt.reshape(-1).astype(np.float32)
    w_gu = _dequant_weights_np(gu, fmt, gsc).astype(np.float32)
    w_dn = _dequant_weights_np(dn, fmt, dsc).astype(np.float32)

    hs = np.zeros((maxt * tile, FF), dtype=np.float16)
    Y = np.empty((T * K, D), dtype=np.float32)
    for t_id in range(maxt):
        e = int(te[t_id])
        if e < 0:
            continue
        rm = rowmap[t_id * tile:(t_id + 1) * tile]
        valid = rm >= 0
        p = rm[valid]
        tok = p // K
        wg = w_gu[e, 0::2] if inter else w_gu[e, :FF]
        wu = w_gu[e, 1::2] if inter else w_gu[e, FF:]
        g = x16[tok] @ wg.T
        u = x16[tok] @ wu.T
        if s_gu is not None:
            sg = np.float32(s_gu[e])
            g = g * sg
            u = u * sg
        h = act_epilogue_np(g, u, beta, lb, limit=limit)
        hs[t_id * tile:(t_id + 1) * tile][valid] = h
        y = h.astype(np.float32) @ w_dn[e].T
        f = wf[p] * (np.float32(s_dn[e]) if s_dn is not None else np.float32(1.0))
        Y[p] = y * f[:, None]
    out = Y.reshape(T, K, D)[:, 0].copy()
    for slot in range(1, K):
        out += Y.reshape(T, K, D)[:, slot]
    return out


# ---- Synthetic data generators (pure NumPy) ----

def _make_nvfp4_np(rng: np.random.Generator, E: int, N: int, K: int) -> np.ndarray:
    nb = K // 64
    b = rng.integers(0, 256, size=(E, N, nb, 36), dtype=np.uint8)
    b[..., :4] = rng.integers(0x28, 0x42, size=(E, N, nb, 4), dtype=np.uint8)
    return b.reshape(E, N, nb * 36)


def _make_q8_0_np(rng: np.random.Generator, E: int, N: int, K: int) -> np.ndarray:
    nb = K // 32
    d = (rng.random((E, N, nb)).astype(np.float32) * 0.02 + 0.001).astype(np.float16).view(np.uint8).reshape(E, N, nb, 2)
    q = rng.integers(-128, 128, size=(E, N, nb, 32), dtype=np.int8).view(np.uint8)
    return np.concatenate([d, q], axis=-1).reshape(E, N, nb * 34)


def _make_modelopt_nvfp4_np(rng: np.random.Generator, E: int, N: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    w = rng.integers(0, 256, size=(E, N, K // 2), dtype=np.uint8)
    s = rng.integers(0x28, 0x42, size=(E, N, K // 16), dtype=np.uint8)
    return w, s


# =============================================================================
# 1. Pure-NumPy CPU unit tests (always run on Mac CPU)
# =============================================================================

def test_ue4m3_and_e2m1_bit_decode_exhaustive():
    # Every byte 0..255 for UE4M3 (bit 7 ignored)
    all_s = np.arange(256, dtype=np.uint8)
    got_s = ue4m3_to_f32_np(all_s)
    for b in range(256):
        low7 = b & 0x7F
        exp = (low7 >> 3) & 0xF
        man = low7 & 0x7
        expected = (2.0 ** -9) * man if exp == 0 else (2.0 ** (exp - 7)) * (1.0 + man / 8.0)
        assert float(got_s[b]) == pytest.approx(expected, rel=0.0, abs=0.0), (b, got_s[b], expected)
    # Every nibble 0..15 for FP4 E2M1
    all_n = np.arange(16, dtype=np.uint8)
    got_n = e2m1_to_f32_np(all_n)
    np.testing.assert_array_equal(got_n, E2M1_LUT)


def test_gguf_nvfp4_dequant_matches_hip_scalar():
    rng = np.random.default_rng(101)
    raw = _make_nvfp4_np(rng, 2, 17, 192)
    # Inject boundary scales (subnormal 0x00, 0x01, bit-7 set 0xB8, max 0x7F)
    raw[0, 0, :4] = np.array([0x00, 0x01, 0xB8, 0x7F], dtype=np.uint8)
    vec = dequant_gguf_nvfp4_np(raw)
    ref = dequant_gguf_nvfp4_scalar_ref(raw)
    assert vec.dtype == np.float16 and vec.shape == (2, 17, 192)
    np.testing.assert_array_equal(vec.view(np.uint16), ref.view(np.uint16))


def test_q8_0_dequant_matches_struct_ref():
    rng = np.random.default_rng(102)
    raw = _make_q8_0_np(rng, 2, 13, 128)
    # Explicitly test signed int8 extremes -128, -1, 0, 127
    raw[0, 0, 2:6] = np.array([0x80, 0xFF, 0x00, 0x7F], dtype=np.uint8)
    vec = dequant_q8_0_np(raw)
    nb = 128 // 32
    blks = raw.reshape(2, 13, nb, 34)
    d_ref = np.ascontiguousarray(blks[..., :2]).view("<f2").reshape(2, 13, nb, 1).astype(np.float32)
    q_ref = blks[..., 2:].view(np.int8).astype(np.float32)
    ref = (d_ref * q_ref).astype(np.float16).reshape(2, 13, 128)
    np.testing.assert_array_equal(vec.view(np.uint16), ref.view(np.uint16))


def test_modelopt_nvfp4_dequant_matches_hip_scalar():
    rng = np.random.default_rng(103)
    w, s = _make_modelopt_nvfp4_np(rng, 2, 11, 80)  # K=80 (multiple of 16, not 64)
    vec = dequant_modelopt_nvfp4_np(w, s)
    ref = dequant_modelopt_nvfp4_scalar_ref(w, s)
    assert vec.dtype == np.float16 and vec.shape == (2, 11, 80)
    np.testing.assert_array_equal(vec.view(np.uint16), ref.view(np.uint16))


def test_tanh_portable_and_softcap_swiglu_epilogue():
    z = np.concatenate([
        np.linspace(-100.0, 100.0, 4097, dtype=np.float32),
        np.array([-1e-6, -0.0, 0.0, 1e-6, -65504.0, 65504.0], dtype=np.float32),
    ])
    t_port = tanh_portable_np(z)
    t_ref = np.tanh(z)
    assert np.isfinite(t_port).all()
    assert float(np.max(np.abs(t_port - t_ref))) < 1e-6

    rng = np.random.default_rng(104)
    g = rng.standard_normal(512).astype(np.float32) * 12.0
    u = rng.standard_normal(512).astype(np.float32) * 12.0
    # SiTU softcap with and without linear_beta (exact .hip lines 444-446)
    for beta, lb in [(8.0, 0.0), (8.0, 6.0), (15.0, 10.0)]:
        got = act_epilogue_np(g, u, beta=beta, lb=lb)
        sig = 1.0 / (1.0 + np.exp(-g.astype(np.float64)))
        act_ref = beta * np.tanh(g.astype(np.float64) / beta) * sig
        up_ref = lb * np.tanh(u.astype(np.float64) / lb) if lb > 0 else u.astype(np.float64)
        ref = np.clip(act_ref * up_ref, -65504.0, 65504.0).astype(np.float16)
        assert np.isfinite(got).all()
        assert float(np.max(np.abs(got.astype(np.float32) - ref.astype(np.float32)))) <= 1e-2

    # Clamped SwiGLU (`beta <= 0, limit > 0`)
    got_c = act_epilogue_np(g, u, beta=0.0, lb=0.0, limit=7.0)
    sig64 = 1.0 / (1.0 + np.exp(-g.astype(np.float64)))
    ref_c = np.clip(np.minimum(g.astype(np.float64) * sig64, 7.0) * np.clip(u.astype(np.float64), -7.0, 7.0), -65504.0, 65504.0).astype(np.float16)
    assert float(np.max(np.abs(got_c.astype(np.float32) - ref_c.astype(np.float32)))) <= 2e-2


@pytest.mark.parametrize("tile", [16, 32, 64])
def test_plan_grouped_invariants(tile):
    rng = np.random.default_rng(200 + tile)
    E, T, K = 16, 37, 4
    # Leave experts 0 and E-1 unrouted; force multi-tile experts
    sel = rng.integers(1, E - 1, size=(T, K), dtype=np.int32)
    te, rowmap, maxt = plan_grouped_np(sel, E, tile)
    assert te.shape == (maxt,) and rowmap.shape == (maxt * tile,)
    seen = []
    flat = sel.reshape(-1)
    for t_id in range(maxt):
        e = int(te[t_id])
        rows = rowmap[t_id * tile:(t_id + 1) * tile]
        if e < 0:
            assert (rows == -1).all()
        else:
            valid = rows[rows >= 0]
            assert valid.size > 0
            assert (flat[valid] == e).all()
            # Valid rows form a prefix within each tile
            assert np.array_equal(rows >= 0, np.arange(tile) < valid.size)
            seen.extend(valid.tolist())
    assert sorted(seen) == list(range(T * K))


@pytest.mark.parametrize("fmt", [0, 1, 2])
@pytest.mark.parametrize("inter", [False, True])
@pytest.mark.parametrize("lb", [0.0, 6.0])
@pytest.mark.parametrize("scaled", [False, True])
def test_moe_grouped_reference_parity_cpu(fmt, inter, lb, scaled):
    rng = np.random.default_rng(300 + fmt * 16 + int(inter) * 8 + int(lb > 0) * 4 + int(scaled))
    E, FF, D, T, K = 6, 64, 128, 25, 3
    gsc = dsc = None
    if fmt == 0:
        gu = _make_nvfp4_np(rng, E, 2 * FF, D)
        dn = _make_nvfp4_np(rng, E, D, FF)
    elif fmt == 1:
        gu = _make_q8_0_np(rng, E, 2 * FF, D)
        dn = _make_q8_0_np(rng, E, D, FF)
    else:
        gu, gsc = _make_modelopt_nvfp4_np(rng, E, 2 * FF, D)
        dn, dsc = _make_modelopt_nvfp4_np(rng, E, D, FF)
    x = (rng.standard_normal((T, D)) * 0.25).astype(np.float32)
    sel = np.stack([rng.permutation(E - 1)[:K] for _ in range(T)]).astype(np.int32)
    wt = rng.random((T, K)).astype(np.float32)
    wt = wt / wt.sum(axis=1, keepdims=True)
    s_gu = (rng.random(E).astype(np.float32) + 0.5) if scaled else None
    s_dn = (rng.random(E).astype(np.float32) + 0.5) if scaled else None

    ref = moe_prefill_ref_np(x, sel, wt, gu, dn, s_gu, s_dn, beta=8.0, lb=lb, fmt=fmt, gsc=gsc, dsc=dsc, inter=inter)
    grp = moe_prefill_grouped_np(x, sel, wt, gu, dn, s_gu, s_dn, beta=8.0, lb=lb, fmt=fmt, gsc=gsc, dsc=dsc, inter=inter, tile=16)
    assert grp.shape == (T, D) and grp.dtype == np.float32 and np.isfinite(grp).all()
    cos = _cosine(grp, ref)
    rel = float(np.linalg.norm(grp - ref) / max(float(np.linalg.norm(ref)), 1e-12))
    assert cos >= 0.999999 and rel < 1e-4, (fmt, inter, lb, scaled, cos, rel)


# =============================================================================
# 2. Static AST & contract checks (always run on Mac CPU)
# =============================================================================

def _ast_names_and_attrs(node: ast.AST) -> set[str]:
    found: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            found.add(n.id)
        elif isinstance(n, ast.Attribute):
            found.add(n.attr)
    return found


def test_gguf_nvfp4_moe_ast_and_portability_contract():
    src = GGUF_MOE_PY.read_text(encoding="utf-8")
    assert src.startswith("# SPDX-License-Identifier: MIT\n"), "missing MIT SPDX header"
    tree = ast.parse(src, filename=str(GGUF_MOE_PY))

    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    expected_public = {
        "dequant_gguf_nvfp4_experts",
        "moe_prefill_gguf",
        "choose_tile_gguf",
        "moe_prefill_gguf_triton",
    }
    assert expected_public.issubset(defs), expected_public - set(defs)

    grouped_kernels = {
        "_tile_gguf_nvfp4",
        "_tile_q8_0",
        "_tile_modelopt_nvfp4",
        "_gu_gguf_grouped_kernel",
        "_dn_gguf_grouped_kernel",
    }
    assert grouped_kernels.issubset(defs), grouped_kernels - set(defs)

    # Every new grouped kernel must be @triton.jit and must NOT reference PTX inline asm or CUDA-only libdevice
    for name in grouped_kernels:
        fn = defs[name]
        decs = [ast.unparse(d) for d in fn.decorator_list]
        assert any("triton.jit" in d for d in decs), f"{name} missing @triton.jit"
        syms = _ast_names_and_attrs(fn)
        assert "inline_asm_elementwise" not in syms, f"{name} must not contain PTX inline asm"
        assert "libdevice" not in syms, f"{name} must not depend on CUDA libdevice"

    # the shared portable tanh (moe_common.tanh_f32, one copy for every moe variant) is jit and libdevice / asm free
    common = {n.name: n for n in ast.parse((GGUF_MOE_PY.parent / "moe_common.py").read_text()).body if isinstance(n, ast.FunctionDef)}
    assert "_tanh_portable" not in defs and any("triton.jit" in ast.unparse(d) for d in common["tanh_f32"].decorator_list)
    assert not {"inline_asm_elementwise", "libdevice"} & _ast_names_and_attrs(common["tanh_f32"])

    # the one expert-grouping plan (backends/moe_sort, shared by every torch kernel) must remain host-sync-free (no torch.bincount or .tolist())
    plan_syms = _ast_names_and_attrs(ast.parse((GGUF_MOE_PY.parent / "moe_sort.py").read_text()))
    assert "bincount" not in plan_syms and "tolist" not in plan_syms
    assert "plan_grouped" not in defs, "the grouping plan lives in graph/grouped_experts.tiles only"

    # Zero new KYOJIN_* env knobs in the shared grouped path
    for name in (*grouped_kernels, "choose_tile_gguf", "moe_prefill_gguf_triton"):
        fn_src = ast.get_source_segment(src, defs[name]) or ""
        assert not re.search(r"\bKYOJIN_[A-Z0-9_]+\b", fn_src), f"unexpected env knob in {name}"

    # Verify moe_prefill_gguf_triton supports the full moe_gguf_experts_pf.hip parameter contract
    sig = defs["moe_prefill_gguf_triton"].args
    arg_names = [a.arg for a in sig.args] + [a.arg for a in sig.kwonlyargs]
    for param in ("x", "sel", "wt", "gu", "dn", "s_gu", "s_dn", "beta", "lb", "q8", "fmt", "gsc", "dsc", "inter"):
        assert param in arg_names, f"missing parameter {param}"

    # .hip fallback must stay intact until the 06:00 gfx1151 ABBA gate proves Triton >= .hip
    assert HIP_PF_SRC.is_file() and HIP_PF_PY.is_file()


# =============================================================================
# 3. Opt-in GPU parity tests + ABBA benchmark helper (CUDA + ROCm gfx1151)
# =============================================================================

def _has_gpu_triton() -> bool:
    try:
        import torch
        import triton  # noqa: F401
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _has_rocm_hip_pf() -> bool:
    if not _has_gpu_triton():
        return False
    try:
        import torch
        if not getattr(torch.version, "hip", None):
            return False
        from kyojin_core.backends.rocm.kernels import so_path
        return Path(so_path("libmoe_gguf_experts_pf.so", "INK2_PF_SO")).is_file()
    except Exception:
        return False


gpu_triton = pytest.mark.skipif(not _has_gpu_triton(), reason="requires GPU + PyTorch + Triton")
rocm_hip_pf = pytest.mark.skipif(not _has_rocm_hip_pf(), reason="requires ROCm GPU + libmoe_gguf_experts_pf.so")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return 1.0 if denom == 0.0 else float(np.dot(af, bf) / denom)


@gpu_triton
@pytest.mark.parametrize("fmt", [0, 1, 2])
@pytest.mark.parametrize("inter", [False, True])
@pytest.mark.parametrize("lb", [0.0, 6.0])
@pytest.mark.parametrize("scaled", [False, True])
def test_gpu_triton_matches_fp32_ref(fmt, inter, lb, scaled):
    import torch
    from kyojin_core.backends.gguf_nvfp4_moe import moe_prefill_gguf_triton

    rng = np.random.default_rng(400 + fmt * 16 + int(inter) * 8 + int(lb > 0) * 4 + int(scaled))
    E, FF, D, T, K = 8, 128, 192, 48, 4
    gsc_np = dsc_np = None
    if fmt == 0:
        gu_np = _make_nvfp4_np(rng, E, 2 * FF, D)
        dn_np = _make_nvfp4_np(rng, E, D, FF)
    elif fmt == 1:
        gu_np = _make_q8_0_np(rng, E, 2 * FF, D)
        dn_np = _make_q8_0_np(rng, E, D, FF)
    else:
        gu_np, gsc_np = _make_modelopt_nvfp4_np(rng, E, 2 * FF, D)
        dn_np, dsc_np = _make_modelopt_nvfp4_np(rng, E, D, FF)
    x_np = (rng.standard_normal((T, D)) * 0.25).astype(np.float32)
    sel_np = np.stack([rng.permutation(E - 1)[:K] for _ in range(T)]).astype(np.int32)
    wt_np = rng.random((T, K)).astype(np.float32)
    wt_np = wt_np / wt_np.sum(axis=1, keepdims=True)
    s_gu_np = (rng.random(E).astype(np.float32) + 0.5) if scaled else None
    s_dn_np = (rng.random(E).astype(np.float32) + 0.5) if scaled else None

    ref = moe_prefill_ref_np(x_np, sel_np, wt_np, gu_np, dn_np, s_gu_np, s_dn_np, beta=8.0, lb=lb, fmt=fmt, gsc=gsc_np, dsc=dsc_np, inter=inter)

    dev = torch.device("cuda")
    got = moe_prefill_gguf_triton(
        torch.from_numpy(x_np).to(dev),
        torch.from_numpy(sel_np).to(dev),
        torch.from_numpy(wt_np).to(dev),
        torch.from_numpy(gu_np).to(dev),
        torch.from_numpy(dn_np).to(dev),
        None if s_gu_np is None else torch.from_numpy(s_gu_np).to(dev),
        None if s_dn_np is None else torch.from_numpy(s_dn_np).to(dev),
        beta=8.0,
        lb=lb,
        fmt=fmt,
        gsc=None if gsc_np is None else torch.from_numpy(gsc_np).to(dev),
        dsc=None if dsc_np is None else torch.from_numpy(dsc_np).to(dev),
        inter=inter,
    ).cpu().numpy()

    assert got.shape == (T, D) and np.isfinite(got).all()
    cos = _cosine(got, ref)
    rel = float(np.linalg.norm(got - ref) / max(float(np.linalg.norm(ref)), 1e-12))
    assert cos >= 0.9999 and rel < 5e-3, (fmt, inter, lb, scaled, cos, rel)


@gpu_triton
def test_gpu_triton_swiglu_clamp_and_zero_rows():
    import torch
    from kyojin_core.backends.gguf_nvfp4_moe import moe_prefill_gguf_triton

    rng = np.random.default_rng(505)
    E, FF, D, T, K = 4, 64, 128, 20, 2
    gu_np = _make_nvfp4_np(rng, E, 2 * FF, D)
    dn_np = _make_nvfp4_np(rng, E, D, FF)
    x_np = (rng.standard_normal((T, D)) * 0.3).astype(np.float32)
    sel_np = np.stack([rng.permutation(E)[:K] for _ in range(T)]).astype(np.int32)
    wt_np = rng.random((T, K)).astype(np.float32)
    dev = torch.device("cuda")
    gu_t, dn_t = torch.from_numpy(gu_np).to(dev), torch.from_numpy(dn_np).to(dev)

    # T=0 empty input
    y0 = moe_prefill_gguf_triton(
        torch.empty((0, D), dtype=torch.float32, device=dev),
        torch.empty((0, K), dtype=torch.int32, device=dev),
        torch.empty((0, K), dtype=torch.float32, device=dev),
        gu_t, dn_t, None, None, beta=0.0, lb=0.0, limit=7.0, fmt=0,
    )
    assert y0.shape == (0, D) and y0.dtype == torch.float32

    # Clamped SwiGLU (beta=0, limit=7.0)
    ref = moe_prefill_ref_np(x_np, sel_np, wt_np, gu_np, dn_np, None, None, beta=0.0, lb=0.0, fmt=0, limit=7.0)
    got = moe_prefill_gguf_triton(
        torch.from_numpy(x_np).to(dev),
        torch.from_numpy(sel_np).to(dev),
        torch.from_numpy(wt_np).to(dev),
        gu_t, dn_t, None, None, beta=0.0, lb=0.0, limit=7.0, fmt=0,
    ).cpu().numpy()
    assert _cosine(got, ref) >= 0.9999


@rocm_hip_pf
@pytest.mark.parametrize("fmt,inter", [(0, False), (1, False), (2, True)])
@pytest.mark.parametrize("E,D,FF,K,T", [(128, 2304, 1152, 8, 64), (64, 2048, 1024, 6, 64), (20, 1024, 448, 4, 700), (40, 4096, 1408, 16, 64)])
def test_gpu_triton_matches_hip_pf_on_rocm(fmt, inter, E, D, FF, K, T):
    """Direct ROCm gfx1151 parity: shared Triton grouped prefill vs `moe_gguf_experts_pf.hip`, several geometries, 64- and 128-row tiles."""
    import torch
    from kyojin_core.backends.gguf_nvfp4_moe import moe_prefill_gguf_triton
    from kyojin_core.backends.rocm.kernels.moe_gguf_experts_pf import GgufMoeExpertsPF

    rng = np.random.default_rng(600 + fmt * 4 + int(inter))
    gsc_np = dsc_np = None
    if fmt == 0:
        gu_np = _make_nvfp4_np(rng, E, 2 * FF, D)
        dn_np = _make_nvfp4_np(rng, E, D, FF)
    elif fmt == 1:
        gu_np = _make_q8_0_np(rng, E, 2 * FF, D)
        dn_np = _make_q8_0_np(rng, E, D, FF)
    else:
        gu_np, gsc_np = _make_modelopt_nvfp4_np(rng, E, 2 * FF, D)
        dn_np, dsc_np = _make_modelopt_nvfp4_np(rng, E, D, FF)
    x_np = (rng.standard_normal((T, D)) * 0.2).astype(np.float32)
    sel_np = np.stack([rng.permutation(E)[:K] for _ in range(T)]).astype(np.int32)
    wt_np = rng.random((T, K)).astype(np.float32)
    wt_np = wt_np / wt_np.sum(axis=1, keepdims=True) * 8.0
    s_gu_np = rng.random(E).astype(np.float32) + 0.5
    s_dn_np = rng.random(E).astype(np.float32) + 0.5

    dev = torch.device("cuda")
    x_t = torch.from_numpy(x_np).to(dev)
    sel_t = torch.from_numpy(sel_np).to(dev)
    wt_t = torch.from_numpy(wt_np).to(dev)
    gu_t = torch.from_numpy(gu_np).to(dev)
    dn_t = torch.from_numpy(dn_np).to(dev)
    s_gu_t = torch.from_numpy(s_gu_np).to(dev)
    s_dn_t = torch.from_numpy(s_dn_np).to(dev)
    gsc_t = None if gsc_np is None else torch.from_numpy(gsc_np).to(dev)
    dsc_t = None if dsc_np is None else torch.from_numpy(dsc_np).to(dev)

    hip_pf = GgufMoeExpertsPF(dict(D=D, FF=FF, K=K))
    y_hip = hip_pf.moe(x_t, sel_t, wt_t, gu_t, dn_t, s_gu_t, s_dn_t, 8.0, 6.0, q8=(fmt == 1), fmt=fmt, gsc=gsc_t, dsc=dsc_t, inter=inter)
    y_tri = moe_prefill_gguf_triton(x_t, sel_t, wt_t, gu_t, dn_t, s_gu_t, s_dn_t, 8.0, 6.0, q8=(fmt == 1), fmt=fmt, gsc=gsc_t, dsc=dsc_t, inter=inter)
    torch.cuda.synchronize()

    a, b = y_tri.cpu().numpy(), y_hip.cpu().numpy()
    cos = _cosine(a, b)
    rel = float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-12))
    assert cos >= 0.9999 and rel < 3e-3, (fmt, inter, cos, rel)


def abba_bench_triton_vs_hip(
    T: int = 512,
    fmt: int = 0,
    inter: bool = False,
    iters: int = 10,
    warmup: int = 3,
    tile: int | None = 64,
    BN: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
) -> dict:
    """ABBA benchmark helper for the ROCm gfx1151 gate (`A = moe_gguf_experts_pf.hip`, `B = moe_prefill_gguf_triton`).
    Returns dict with `hip_ms`, `triton_ms`, `ratio` (hip / triton; >= 1.0 means Triton >= HIP), `cos`, `rel_l2`."""
    import torch
    from kyojin_core.backends.gguf_nvfp4_moe import moe_prefill_gguf_triton
    from kyojin_core.backends.rocm.kernels.moe_gguf_experts_pf import GgufMoeExpertsPF

    rng = np.random.default_rng(700 + T + fmt * 13)
    E, D, FF, K = 128, 2304, 1152, 8
    gsc_np = dsc_np = None
    if fmt == 0:
        gu_np = _make_nvfp4_np(rng, E, 2 * FF, D)
        dn_np = _make_nvfp4_np(rng, E, D, FF)
    elif fmt == 1:
        gu_np = _make_q8_0_np(rng, E, 2 * FF, D)
        dn_np = _make_q8_0_np(rng, E, D, FF)
    else:
        gu_np, gsc_np = _make_modelopt_nvfp4_np(rng, E, 2 * FF, D)
        dn_np, dsc_np = _make_modelopt_nvfp4_np(rng, E, D, FF)

    dev = torch.device("cuda")
    x_t = torch.from_numpy((rng.standard_normal((T, D)) * 0.2).astype(np.float32)).to(dev)
    sel_t = torch.from_numpy(np.stack([rng.permutation(E)[:K] for _ in range(T)]).astype(np.int32)).to(dev)
    wt_np = rng.random((T, K)).astype(np.float32)
    wt_t = torch.from_numpy(wt_np / wt_np.sum(axis=1, keepdims=True) * 8.0).to(dev)
    gu_t = torch.from_numpy(gu_np).to(dev)
    dn_t = torch.from_numpy(dn_np).to(dev)
    s_gu_t = torch.from_numpy(rng.random(E).astype(np.float32) + 0.5).to(dev)
    s_dn_t = torch.from_numpy(rng.random(E).astype(np.float32) + 0.5).to(dev)
    gsc_t = None if gsc_np is None else torch.from_numpy(gsc_np).to(dev)
    dsc_t = None if dsc_np is None else torch.from_numpy(dsc_np).to(dev)

    hip_pf = GgufMoeExpertsPF(dict(D=D, FF=FF, K=K))

    def run_hip():
        return hip_pf.moe(x_t, sel_t, wt_t, gu_t, dn_t, s_gu_t, s_dn_t, 8.0, 6.0, q8=(fmt == 1), fmt=fmt, gsc=gsc_t, dsc=dsc_t, inter=inter)

    def run_tri():
        return moe_prefill_gguf_triton(
            x_t, sel_t, wt_t, gu_t, dn_t, s_gu_t, s_dn_t, 8.0, 6.0,
            q8=(fmt == 1), fmt=fmt, gsc=gsc_t, dsc=dsc_t, inter=inter,
            tile=tile, BN=BN, num_warps=num_warps, num_stages=num_stages,
        )

    def time_fn(fn):
        for _ in range(warmup):
            out = fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            out = fn()
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1))
        return float(np.median(times)), out

    # ABBA order
    a1, y_hip = time_fn(run_hip)
    b1, y_tri = time_fn(run_tri)
    b2, _ = time_fn(run_tri)
    a2, _ = time_fn(run_hip)
    hip_ms = 0.5 * (a1 + a2)
    tri_ms = 0.5 * (b1 + b2)
    a_np, b_np = y_tri.cpu().numpy(), y_hip.cpu().numpy()
    return {
        "T": T,
        "fmt": fmt,
        "inter": inter,
        "tile": tile,
        "BN": BN,
        "num_warps": num_warps,
        "num_stages": num_stages,
        "hip_ms": hip_ms,
        "triton_ms": tri_ms,
        "ratio": hip_ms / max(tri_ms, 1e-9),
        "cos": _cosine(a_np, b_np),
        "rel_l2": float(np.linalg.norm(a_np - b_np) / max(float(np.linalg.norm(b_np)), 1e-12)),
    }


@pytest.mark.parametrize("tile", [16, 64, 128])
def test_one_grouping_plan_matches_numpy(tile):
    """tiles + padded_rows (the single grouping plan) equal the NumPy twin, also re-padded (pad = P, idle = E)"""
    torch = pytest.importorskip("torch")
    from kyojin_core.backends import moe_sort as MG
    from kyojin_core.graph.grouped_experts import tiles
    from kyojin_core.graph.ops import get_ops
    E, T, K = 37, 53, 6
    sel = np.stack([np.random.default_rng(t).choice(E, K, replace=False) for t in range(T)]).astype(np.int32)
    flat = torch.from_numpy(sel).reshape(-1)
    t = tiles(get_ops("torch"), flat, E, tile, T * K)
    (te, rowmap), nt = MG.padded_rows(t, flat), t.n
    te_n, rm_n, nt_n = plan_grouped_np(sel, E, tile)
    assert nt == nt_n and (te.numpy() == te_n).all() and (rowmap.numpy() == rm_n).all()
    P = T * K
    be, sp = MG.padded_rows(t, flat, P, E)
    assert (sp.numpy() == np.where(rm_n < 0, P, rm_n)).all() and (be.numpy() == np.where(te_n < 0, E, te_n)).all()
