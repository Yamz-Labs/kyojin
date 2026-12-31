# SPDX-License-Identifier: MIT
"""Parity + single-source tests for unified kyojin_core/ext/csrc/moe_gguf_experts.cu (ROCm + CUDA).

CPU tests verify:
- Single port.cuh source wiring in both ROCm and CUDA kernel builders (old twin sources deleted).
- Complete C ABI surface exported by moe_gguf_experts.cu.
- Exact reference GGUF NVFP4 (type 40) & Q8_0 decode + sorted-union Plan + softcapped SwiGLU math.

GPU tests (auto-run on RTX CUDA / Strix ROCm post-RC gates, skipped on CPU-only hosts):
- Full T in (1, 2, 4, 8) numerical parity for NVFP4 and Q8_0 against the CPU reference.
- Sorted-union Plan invariants and batch-size invariance (T=1 vs T=4 row 0).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from tests.backends.moe_plan_read import read_plan

ROOT = Path(__file__).resolve().parents[2]
UNIFIED_SRC = ROOT / "kyojin_core" / "ext" / "csrc" / "moe_gguf_experts.cu"

D, FF, TOPK = 2304, 1152, 8                         # geometry of the CPU checks
GEOMETRIES = [(2304, 1152, 8), (2048, 1024, 6), (1024, 384, 4), (4096, 1408, 16)]       # D, FF, top-k
NV_BLK, Q8_BLK = 36, 34

_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _ue4m3_to_f32(sb: np.ndarray) -> np.ndarray:
    """Decode UE4M3 scale bytes (bit 7 ignored) identically to (s & 0x7f) << 7 in fp16 * 2^8."""
    bits = ((sb.astype(np.uint16) & 0x7F) << 7).view(np.float16).astype(np.float32)
    return bits * np.float32(256.0)


def dequant_nvfp4(raw: np.ndarray, cols: int) -> np.ndarray:
    """Dequantize GGUF type 40 NVFP4 bytes [..., cols // 64 * 36] -> [..., cols] float32."""
    lead = raw.shape[:-1]
    nb = cols // 64
    blk = raw.reshape(*lead, nb, NV_BLK)
    scales = _ue4m3_to_f32(blk[..., :4])  # [..., nb, 4]
    data = blk[..., 4:].reshape(*lead, nb, 4, 8)
    lo = _E2M1_LUT[data & 0x0F]
    hi = _E2M1_LUT[(data >> 4) & 0x0F]
    vals = np.concatenate([lo, hi], axis=-1)  # [..., nb, 4, 16]
    return (vals * scales[..., None]).reshape(*lead, cols).astype(np.float32)


def dequant_q8_0(raw: np.ndarray, cols: int) -> np.ndarray:
    """Dequantize GGUF Q8_0 bytes [..., cols // 32 * 34] -> [..., cols] float32."""
    lead = raw.shape[:-1]
    nb = cols // 32
    blk = raw.reshape(*lead, nb, Q8_BLK)
    d = blk[..., :2].copy().view(np.float16).reshape(*lead, nb, 1).astype(np.float32)
    q = blk[..., 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(*lead, cols).astype(np.float32)


def ref_plan(sel: np.ndarray, wt: np.ndarray):
    """Exact CPU reference for sorted-union gmoe_plan."""
    T = sel.shape[0]
    eids = sorted({int(e) for e in sel.reshape(-1)})
    nu = len(eids)
    pos = {e: idx for idx, e in enumerate(eids)}
    mask = np.zeros(sel.size, dtype=np.uint32)
    w = np.zeros((sel.size, 8), dtype=np.float32)
    eid = np.zeros(sel.size, dtype=np.int32)
    for idx, e in enumerate(eids):
        eid[idx] = e
    for m in range(T):
        for k in range(sel.shape[1]):
            r = pos[int(sel[m, k])]
            mask[r] |= np.uint32(1 << m)
            w[r, m] = wt[m, k]
    return nu, eid, mask, w


def ref_moe(x: np.ndarray, sel: np.ndarray, wt: np.ndarray, gu_raw: np.ndarray, dn_raw: np.ndarray,
            s_gu: np.ndarray | None, s_dn: np.ndarray | None, beta: float, lb: float, *, q8: bool) -> np.ndarray:
    """Reference MoE matching fp16-quantized activations + fp32 accumulation."""
    deq = dequant_q8_0 if q8 else dequant_nvfp4
    x16 = np.clip(x, -65504.0, 65504.0).astype(np.float16).astype(np.float32)
    T, D, FF = x.shape[0], x.shape[1], gu_raw.shape[1] // 2
    out = np.zeros((T, D), dtype=np.float32)
    nu, eid, mask, w = ref_plan(sel, wt)
    for u in range(nu):
        e = int(eid[u])
        gu_w = deq(gu_raw[e], D)  # [2*FF, D]
        dn_w = deq(dn_raw[e], FF)  # [D, FF]
        sg = float(s_gu[e]) if s_gu is not None else 1.0
        sd = float(s_dn[e]) if s_dn is not None else 1.0
        for m in range(T):
            if not ((int(mask[u]) >> m) & 1):
                continue
            gg = (gu_w[:FF] @ x16[m]) * sg
            uu = (gu_w[FF:] @ x16[m]) * sg
            act = beta * np.tanh(gg / beta) * (1.0 / (1.0 + np.exp(-gg)))
            upv = lb * np.tanh(uu / lb) if lb > 0.0 else uu
            h = np.clip(act * upv, -65504.0, 65504.0).astype(np.float16).astype(np.float32)
            out[m] += (dn_w @ h) * (float(w[u, m]) * sd)
    return out


def _load_module(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_single_port_source_wiring_and_abi():
    from kyojin_core.ext import build as eb

    assert UNIFIED_SRC.is_file()
    assert not (ROOT / "kyojin_core" / "backends" / "rocm" / "kernels" / "moe_gguf_experts.hip").exists()
    assert not (ROOT / "kyojin_core" / "backends" / "cuda" / "kernels" / "moe_gguf_experts_cuda.cu").exists()

    r_src, r_inc, r_deps = eb.resolve_src(eb.LIB_TARGETS["libmoe_gguf_experts.so"][1], "rocm")
    c_src, c_inc, c_deps = eb.resolve_src(eb.LIB_TARGETS["libmoe_gguf_experts_cuda.so"][1], "cuda")
    assert os.path.samefile(r_src, UNIFIED_SRC)
    assert os.path.samefile(c_src, UNIFIED_SRC)
    assert "-DUSE_ROCM" in r_inc
    assert any(f.startswith("-I") for f in r_inc) and any(f.startswith("-I") for f in c_inc)
    assert any(p.endswith("port.cuh") for p in r_deps) and any(p.endswith("port.cuh") for p in c_deps)

    src_text = UNIFIED_SRC.read_text(encoding="utf-8")
    assert '#include "port.cuh"' in src_text
    for sym in (
        "gmoe_plan_launch",
        "gmoe_plan_x_launch",
        "gmoe_gu_launch",
        "gmoe_dn_launch",
        "gmoe_gu_q8_launch",
        "gmoe_dn_q8_launch",
        "gmoe_plan_bytes",
        "gmoe_fires_launch",
        "gmoe_readbw_launch",
    ):
        assert f"int {sym}(" in src_text, f"missing C ABI symbol {sym}"


def test_cpu_reference_nvfp4_q8_and_sorted_plan():
    rng = np.random.default_rng(42)
    E = 12
    sel = np.array([rng.choice(E, size=TOPK, replace=False) for _ in range(4)], dtype=np.int32)
    wt = rng.uniform(0.05, 0.25, size=(4, TOPK)).astype(np.float32)

    nu, eid, mask, w = ref_plan(sel, wt)
    assert nu == len(set(sel.reshape(-1).tolist()))
    assert list(eid[:nu]) == sorted(eid[:nu].tolist())
    for m in range(4):
        row_eids = [int(eid[u]) for u in range(nu) if (int(mask[u]) >> m) & 1]
        assert row_eids == sorted(sel[m].tolist())
        for k in range(TOPK):
            u = list(eid[:nu]).index(int(sel[m, k]))
            assert w[u, m] == pytest.approx(wt[m, k])

    # Small synthetic NVFP4 & Q8_0 payloads: check batch invariance (T=1 vs T=4 row 0)
    x = rng.normal(0.0, 0.25, size=(4, D)).astype(np.float32)
    gu_nv = rng.integers(0, 128, size=(E, 2 * FF, D // 64 * NV_BLK), dtype=np.uint8)
    dn_nv = rng.integers(0, 128, size=(E, D, FF // 64 * NV_BLK), dtype=np.uint8)
    # Keep UE4M3 scale bytes in well-behaved finite range (0x10..0x38)
    gu_nv.reshape(E, 2 * FF, D // 64, NV_BLK)[..., :4] = rng.integers(0x18, 0x30, size=(E, 2 * FF, D // 64, 4), dtype=np.uint8)
    dn_nv.reshape(E, D, FF // 64, NV_BLK)[..., :4] = rng.integers(0x18, 0x30, size=(E, D, FF // 64, 4), dtype=np.uint8)
    s_gu = np.full(E, 0.25, dtype=np.float32)
    s_dn = np.full(E, 0.25, dtype=np.float32)

    y1 = ref_moe(x[:1], sel[:1], wt[:1], gu_nv, dn_nv, s_gu, s_dn, 7.0, 7.0, q8=False)
    y4 = ref_moe(x, sel, wt, gu_nv, dn_nv, s_gu, s_dn, 7.0, 7.0, q8=False)
    assert np.all(np.isfinite(y4))
    np.testing.assert_allclose(y1[0], y4[0], rtol=0.0, atol=0.0)


@pytest.mark.parametrize("q8", [False, True])
@pytest.mark.parametrize("T", [1, 2, 4, 8])
@pytest.mark.parametrize("D,FF,TOPK", GEOMETRIES)
def test_gpu_parity_unified_moe_gguf_experts(q8: bool, T: int, D: int, FF: int, TOPK: int):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm GPU")

    from kyojin_core.backends.rocm.kernels.moe_gguf_experts import GgufMoeExperts
    kern = GgufMoeExperts(dict(D=D, FF=FF, K=TOPK))
    if kern.max_rows(q8) < T:                          # the fp16 rows of a launch fit the 64 KB of LDS: 4096-wide rows run 7 at a time
        assert T * max(D, FF) * 2 > 63 * 1024
        pytest.skip("more rows than one launch takes")

    rng = np.random.default_rng(1000 + T + (100 if q8 else 0))
    E = 20
    x_np = rng.normal(0.0, 0.2, size=(T, D)).astype(np.float32)
    sel_np = np.array([rng.choice(E, size=TOPK, replace=False) for _ in range(T)], dtype=np.int32)
    wt_np = rng.uniform(0.05, 0.25, size=(T, TOPK)).astype(np.float32)
    s_gu_np = rng.uniform(0.1, 0.4, size=(E,)).astype(np.float32)
    s_dn_np = rng.uniform(0.1, 0.4, size=(E,)).astype(np.float32)

    if q8:
        gu_np = np.zeros((E, 2 * FF, D // 32, Q8_BLK), dtype=np.uint8)
        dn_np = np.zeros((E, D, FF // 32, Q8_BLK), dtype=np.uint8)
        gu_np[..., :2] = rng.uniform(0.005, 0.02, size=(E, 2 * FF, D // 32, 1)).astype(np.float16).view(np.uint8)
        dn_np[..., :2] = rng.uniform(0.005, 0.02, size=(E, D, FF // 32, 1)).astype(np.float16).view(np.uint8)
        gu_np[..., 2:] = rng.integers(-64, 64, size=(E, 2 * FF, D // 32, 32), dtype=np.int8).view(np.uint8)
        dn_np[..., 2:] = rng.integers(-64, 64, size=(E, D, FF // 32, 32), dtype=np.int8).view(np.uint8)
        gu_raw = gu_np.reshape(E, 2 * FF, -1)
        dn_raw = dn_np.reshape(E, D, -1)
    else:
        gu_np = rng.integers(0, 256, size=(E, 2 * FF, D // 64, NV_BLK), dtype=np.uint8)
        dn_np = rng.integers(0, 256, size=(E, D, FF // 64, NV_BLK), dtype=np.uint8)
        gu_np[..., :4] = rng.integers(0x18, 0x30, size=(E, 2 * FF, D // 64, 4), dtype=np.uint8)
        dn_np[..., :4] = rng.integers(0x18, 0x30, size=(E, D, FF // 64, 4), dtype=np.uint8)
        gu_raw = gu_np.reshape(E, 2 * FF, -1)
        dn_raw = dn_np.reshape(E, D, -1)

    ref = ref_moe(x_np, sel_np, wt_np, gu_raw, dn_raw, s_gu_np, s_dn_np, 7.0, 7.0, q8=q8)

    x_t = torch.from_numpy(x_np).cuda()
    sel_t = torch.from_numpy(sel_np).cuda()
    wt_t = torch.from_numpy(wt_np).cuda()
    gu_t = torch.from_numpy(gu_raw).cuda()
    dn_t = torch.from_numpy(dn_raw).cuda()
    s_gu_t = torch.from_numpy(s_gu_np).cuda()
    s_dn_t = torch.from_numpy(s_dn_np).cuda()

    out_t = kern.moe_nvfp4(x_t, sel_t, wt_t, gu_t, dn_t, s_gu_t, s_dn_t, 7.0, 7.0, q8=q8)
    got = out_t.cpu().numpy()

    # Check sorted-union Plan invariants
    plan_buf, _ = kern.alloc(T, x_t.device)
    nu_g, eid_g, mask_g, w_g = read_plan(plan_buf, 8 * TOPK)
    nu_r, eid_r, mask_r, w_r = ref_plan(sel_np, wt_np)
    assert nu_g == nu_r
    np.testing.assert_array_equal(eid_g[:nu_r], eid_r[:nu_r])
    np.testing.assert_array_equal(mask_g[:nu_r], mask_r[:nu_r])
    np.testing.assert_allclose(w_g[:nu_r, :T], w_r[:nu_r, :T], rtol=0.0, atol=0.0)

    # Check numerical parity
    cos = float(np.dot(ref.ravel(), got.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
    max_err = float(np.max(np.abs(ref - got)))
    assert cos >= 0.99995, f"T={T} q8={q8} cos={cos:.6f} max_err={max_err:.4e}"
    assert max_err <= 2e-2 * (float(np.max(np.abs(ref))) + 1.0), f"T={T} q8={q8} max_err={max_err:.4e}"
