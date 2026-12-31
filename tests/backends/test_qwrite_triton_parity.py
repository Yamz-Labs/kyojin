# SPDX-License-Identifier: MIT
"""Parity and wiring tests for unified pure-Triton paged quantized KV cache (`qwrite_triton.py`).

CPU tests run without `torch` or `triton` (pure-NumPy Triton shim executing the real
`qwrite_triton.py` kernels bit-for-bit against the fp32 op order of the retired
`cache/q_cache_kernels.cuh`). GPU tests run on CUDA and ROCm when available."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
QWRITE_PATH = REPO_ROOT / "kyojin_core" / "ext" / "attn_fn" / "qwrite_triton.py"
EXT_BUILD_PATH = REPO_ROOT / "kyojin_core" / "ext" / "build.py"
BINDINGS_PATH = REPO_ROOT / "kyojin_core" / "ext" / "csrc" / "kyojin_bindings.cpp"
QC_STATIC_PATH = REPO_ROOT / "kyojin_core" / "backends" / "torch_kv" / "qc_static.py"
TRITON_PAGED_PATH = REPO_ROOT / "kyojin_core" / "ext" / "attn_fn" / "triton_paged.py"

R32 = np.float32(0.17677669529663688)


# ---------------------------------------------------------------------------
# Pure-NumPy Triton shim (torch-free, executes real qwrite_triton.py kernels)
# ---------------------------------------------------------------------------


class _TA(np.ndarray):
    def to(self, dt, bitcast: bool = False):
        a = np.asarray(self)
        if bitcast:
            return a.view(dt).view(_TA)
        return a.astype(dt).view(_TA)


def _ta(x):
    return np.asarray(x).view(_TA)


class _Ptr:
    def __init__(self, arr: np.ndarray):
        self.arr = np.ascontiguousarray(arr)
        self.flat = self.arr.reshape(-1)
        self.dtype = types.SimpleNamespace(element_ty=self.flat.dtype)

    def __add__(self, off):
        return _PtrA(self.flat, _ta(off))

    __radd__ = __add__


class _PtrA:
    def __init__(self, flat: np.ndarray, off):
        self.flat = flat
        self.off = off

    def __add__(self, off):
        return _PtrA(self.flat, self.off + off)

    __radd__ = __add__


class _TL(types.ModuleType):
    int32, int64, float32, float16 = np.int32, np.int64, np.float32, np.float16
    constexpr = int

    def __init__(self):
        super().__init__("triton.language")
        self.pid = (0, 0, 0)
        self.math = types.SimpleNamespace(
            div_rn=lambda a, b: _ta(np.asarray(a, np.float32) / np.asarray(b, np.float32))
        )

    def program_id(self, axis: int):
        return _ta(np.int32(self.pid[axis]))

    def arange(self, a: int, b: int):
        return _ta(np.arange(a, b, dtype=np.int32))

    def load(self, p: _PtrA, mask=None, other=0):
        off = np.asarray(p.off)
        if mask is None:
            return _ta(p.flat[off])
        m = np.broadcast_to(mask, off.shape)
        safe = np.where(m, off, 0)
        assert (off[m] >= 0).all() and (off[m] < p.flat.size).all(), "out of bounds load"
        v = p.flat[safe]
        return _ta(np.where(m, v, np.asarray(other).astype(v.dtype)))

    def store(self, p: _PtrA, v, mask=None):
        off = np.asarray(p.off)
        val = np.broadcast_to(np.asarray(v), off.shape)
        m = np.ones(off.shape, bool) if mask is None else np.broadcast_to(mask, off.shape)
        assert (off[m] >= 0).all() and (off[m] < p.flat.size).all(), "out of bounds store"
        p.flat[off[m]] = val[m].astype(p.flat.dtype)

    def full(self, shape, v, dt):
        return _ta(np.full(shape, v, dt))

    def zeros(self, shape, dtype):
        return _ta(np.zeros(shape, dtype))

    def reshape(self, x, shape):
        return _ta(np.reshape(np.asarray(x), shape))

    def permute(self, x, dims):
        return _ta(np.transpose(np.asarray(x), dims))

    def split(self, x):
        a = np.asarray(x)
        return _ta(a[..., 0]), _ta(a[..., 1])

    def join(self, a, b):
        return _ta(np.stack((np.asarray(a), np.asarray(b)), axis=-1))

    def floor(self, x):
        return _ta(np.floor(np.asarray(x)))

    def abs(self, x):
        return _ta(np.abs(np.asarray(x)))

    def minimum(self, a, b):
        return _ta(np.minimum(np.asarray(a), np.asarray(b)))

    def maximum(self, a, b):
        return _ta(np.maximum(np.asarray(a), np.asarray(b)))

    def max(self, a, axis=None):
        return _ta(np.max(np.asarray(a), axis=axis))

    def sum(self, a, axis=None):
        arr = np.asarray(a)
        if np.issubdtype(arr.dtype, np.integer):
            return _ta((np.sum(arr.astype(np.int64), axis=axis) & 0xFFFFFFFF).astype(np.uint32).view(np.int32))
        return _ta(np.sum(arr, axis=axis, dtype=np.float32))


def _make_jit(tl_inst: _TL):
    class _Jit:
        def __init__(self, fn):
            self.fn = fn

        def __call__(self, *args, **kwargs):
            return self.fn(*args, **kwargs)

        def __getitem__(self, grid):
            g = (grid, 1, 1) if isinstance(grid, int) else tuple(grid) + (1,) * (3 - len(grid))

            def launch(*args, **kwargs):
                for kw in ("num_warps", "num_stages", "enable_fp_fusion"):
                    kwargs.pop(kw, None)
                wrapped = [_Ptr(a) if isinstance(a, np.ndarray) else a for a in args]
                for x in range(g[0]):
                    for y in range(g[1]):
                        for z in range(g[2]):
                            tl_inst.pid = (x, y, z)
                            self.fn(*wrapped, **kwargs)
                for orig, w in zip(args, wrapped):
                    if isinstance(orig, np.ndarray):
                        orig[...] = w.arr

            return launch

    return _Jit


@pytest.fixture(scope="function")
def qwrite_cpu():
    tl_inst = _TL()
    tr = types.ModuleType("triton")
    tr.jit = _make_jit(tl_inst)
    tr.language = tl_inst
    tr.cdiv = lambda a, b: -(-int(a) // int(b))
    mod_name = "_test_qwrite_triton_cpu"
    unpack = "kyojin_core.ext.attn_fn.qc_unpack"    # imported by qwrite_triton: must be re-imported under the shim
    old = {k: sys.modules.get(k) for k in ("triton", "triton.language", mod_name, unpack)}
    sys.modules["triton"] = tr
    sys.modules["triton.language"] = tl_inst
    sys.modules.pop(unpack, None)
    try:
        spec = importlib.util.spec_from_file_location(mod_name, QWRITE_PATH)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod
    finally:
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ---------------------------------------------------------------------------
# Reference fp32 implementation matching retired cache/q_cache_kernels.cuh
# ---------------------------------------------------------------------------


def _h32_ref(x: np.ndarray) -> np.ndarray:
    """In-order 5-stage unnormalised H32 butterfly (W=1,2,4,8,16) in float32."""
    v = np.asarray(x, dtype=np.float32).copy()
    G = v.shape[0]
    for W in (1, 2, 4, 8, 16):
        N = 16 // W
        y = v.reshape(G, N, 2, W)
        lo = y[:, :, 0, :]
        hi = y[:, :, 1, :]
        v = np.stack((lo + hi, lo - hi), axis=2).reshape(G, 32)
    return v


def _quant_group_ref(x_fp16: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """x_fp16: [G, 32] float16 -> (words [G, bits] int32, scales [G] float16)."""
    G = x_fp16.shape[0]
    x = _h32_ref(x_fp16.astype(np.float32)) * R32
    s = np.max(np.abs(x), axis=1).astype(np.float32) + np.float32(1.0e-10)
    inv = np.float32(1.0) / s
    v = x * inv[:, None]
    M = np.float32(1 << (bits - 1))
    c = np.floor(v * M + M)
    c = np.clip(c, np.float32(0.0), np.float32((1 << bits) - 1)).astype(np.int32)
    planes = []
    if bits & 8:
        f = ((c >> (bits - 8)) & 255).reshape(G, 8, 4)
        w = np.sum(f.astype(np.int64) << (np.arange(4, dtype=np.int64) * 8), axis=2)
        planes.append((w & 0xFFFFFFFF).astype(np.uint32).view(np.int32))
    if bits & 4:
        f = ((c >> (bits & 3)) & 15).reshape(G, 4, 8)
        w = np.sum(f.astype(np.int64) << (np.arange(8, dtype=np.int64) * 4), axis=2)
        planes.append((w & 0xFFFFFFFF).astype(np.uint32).view(np.int32))
    if bits & 2:
        f = ((c >> (bits & 1)) & 3).reshape(G, 2, 16)
        w = np.sum(f.astype(np.int64) << (np.arange(16, dtype=np.int64) * 2), axis=2)
        planes.append((w & 0xFFFFFFFF).astype(np.uint32).view(np.int32))
    if bits & 1:
        f = (c & 1).reshape(G, 1, 32)
        w = np.sum(f.astype(np.int64) << np.arange(32, dtype=np.int64), axis=2)
        planes.append((w & 0xFFFFFFFF).astype(np.uint32).view(np.int32))
    return np.concatenate(planes, axis=1), s.astype(np.float16)


def _dequant_group_ref(words: np.ndarray, scales: np.ndarray, bits: int) -> np.ndarray:
    """words [G, bits] int32, scales [G] fp16 -> [G, 32] fp16 matching dequant_block_x4."""
    G = words.shape[0]
    q = np.zeros((G, 32), dtype=np.int32)
    po = 0
    if bits & 8:
        w = words[:, po:po + 8]
        p = ((w[:, :, None] >> (np.arange(4, dtype=np.int32) * 8)) & 255).reshape(G, 32)
        q = (q << 8) | p
        po += 8
    if bits & 4:
        w = words[:, po:po + 4]
        p = ((w[:, :, None] >> (np.arange(8, dtype=np.int32) * 4)) & 15).reshape(G, 32)
        q = (q << 4) | p
        po += 4
    if bits & 2:
        w = words[:, po:po + 2]
        p = ((w[:, :, None] >> (np.arange(16, dtype=np.int32) * 2)) & 3).reshape(G, 32)
        q = (q << 2) | p
        po += 2
    if bits & 1:
        w = words[:, po:po + 1]
        p = (w >> np.arange(32, dtype=np.int32)[None, :]) & 1
        q = (q << 1) | p
    s = scales.astype(np.float32) * R32
    mh = np.float32((1 << (bits - 1)) - 0.5)
    inv_mf = np.float32(1.0 / (1 << (bits - 1)))
    sm = s * inv_mf
    x = (q.astype(np.float32) - mh) * sm[:, None]
    x = _h32_ref(x)
    return x.astype(np.float16)


# ---------------------------------------------------------------------------
# Static wiring checks
# ---------------------------------------------------------------------------


def test_q_cache_cu_retired_and_qwrite_triton_wired():
    assert not (REPO_ROOT / "kyojin_core" / "ext" / "csrc" / "cache" / "q_cache.cu").exists()
    assert not (REPO_ROOT / "kyojin_core" / "ext" / "csrc" / "cache").exists()

    spec = importlib.util.spec_from_file_location("_test_ext_build", EXT_BUILD_PATH)
    assert spec and spec.loader
    ext_build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext_build)

    for is_rocm in (False, True):
        srcs = ext_build._collect_sources(is_rocm)
        assert not any("q_cache.cu" in s for s in srcs), f"q_cache.cu still in build (is_rocm={is_rocm})"

    bindings_src = BINDINGS_PATH.read_text(encoding="utf-8")
    assert "cache/q_cache.cuh" not in bindings_src
    assert '"quant_cache_paged"' not in bindings_src
    assert '"dequant_cache_paged_window"' not in bindings_src

    qc_static_src = QC_STATIC_PATH.read_text(encoding="utf-8")
    assert "qwrite_triton" in qc_static_src
    assert 'hasattr(ext, "quant_cache_paged")' not in qc_static_src

    tp_src = TRITON_PAGED_PATH.read_text(encoding="utf-8")
    assert "from .qwrite_triton import dequant_cache_paged_window" in tp_src
    assert 'hasattr(_e, "dequant_cache_paged_window")' not in tp_src


# ---------------------------------------------------------------------------
# Bit-exact CPU parity tests (via pure-NumPy Triton shim)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kb,vb", [(2, 2), (3, 5), (4, 4), (5, 3), (6, 2), (7, 8), (8, 8)])
def test_quant_cache_paged_bitwise_parity_against_q_cache_kernels(qwrite_cpu, kb, vb):
    rng = np.random.default_rng(kb * 31 + vb)
    bsz, page_size, num_pages, T, G = 2, 8, 5, 5, 19  # G=19 tests partial BG=16 tile
    dim = G * 32
    k_in = (rng.standard_normal((bsz, T, dim)) * 3.0).astype(np.float16)
    v_in = (rng.standard_normal((bsz, T, dim)) * 2.0).astype(np.float16)
    k_out = np.zeros((num_pages, page_size, G * kb), dtype=np.int32)
    v_out = np.zeros((num_pages, page_size, G * vb), dtype=np.int32)
    k_sc = np.zeros((num_pages, page_size, G), dtype=np.float16)
    v_sc = np.zeros((num_pages, page_size, G), dtype=np.float16)
    # Cross page boundary for batch 0 (tok 6..10 -> pages 3, 1) and stay in page for batch 1 (tok 2..6 -> page 4)
    seqlens = np.array([6, 2], dtype=np.int32)
    btable = np.array([[3, 1], [4, 0]], dtype=np.int32)

    qwrite_cpu.quant_cache_paged(
        k_in, k_out, k_sc, v_in, v_out, v_sc,
        seqlens, btable, page_size, T,
    )

    touched = set()
    for b in range(bsz):
        for t in range(T):
            tok = int(seqlens[b]) + t
            pg = int(btable[b, tok // page_size])
            slot = tok % page_size
            touched.add((pg, slot))
            wk, sk = _quant_group_ref(k_in[b, t].reshape(G, 32), kb)
            wv, sv = _quant_group_ref(v_in[b, t].reshape(G, 32), vb)
            assert np.array_equal(k_out[pg, slot], wk.reshape(-1))
            assert np.array_equal(k_sc[pg, slot].view(np.uint16), sk.view(np.uint16))
            assert np.array_equal(v_out[pg, slot], wv.reshape(-1))
            assert np.array_equal(v_sc[pg, slot].view(np.uint16), sv.view(np.uint16))

    for pg in range(num_pages):
        for slot in range(page_size):
            if (pg, slot) not in touched:
                assert not k_out[pg, slot].any() and not v_out[pg, slot].any()


@pytest.mark.parametrize("kb,vb", [(2, 2), (3, 5), (4, 4), (5, 3), (6, 2), (7, 8), (8, 8)])
def test_dequant_cache_paged_window_bitwise_parity_and_compact_mapping(qwrite_cpu, kb, vb):
    rng = np.random.default_rng(kb * 97 + vb)
    bsz, page_size, num_pages, pages_per_seq, G = 2, 8, 5, 2, 18  # G=18 -> 2 tiles (16 + 2)
    dim = G * 32
    k_in = (rng.standard_normal((bsz, 12, dim)) * 3.0).astype(np.float16)
    v_in = (rng.standard_normal((bsz, 12, dim)) * 1.5).astype(np.float16)
    qk = np.zeros((num_pages, page_size, G * kb), dtype=np.int32)
    qv = np.zeros((num_pages, page_size, G * vb), dtype=np.int32)
    sk = np.zeros((num_pages, page_size, G), dtype=np.float16)
    sv = np.zeros((num_pages, page_size, G), dtype=np.float16)
    btable = np.array([[4, 1], [2, 0]], dtype=np.int32)
    # Write 12 tokens starting at 0 for each sequence
    qwrite_cpu.quant_cache_paged(
        k_in, qk, sk, v_in, qv, sv,
        np.array([0, 0], dtype=np.int32), btable, page_size, 12,
    )

    # Dequant window: batch 0 has cache_seqlen=7 + bonus=3 -> 10 tokens (pages 0 & 1);
    # batch 1 has cache_seqlen=4 + bonus=3 -> 7 tokens (page 0 only).
    seqlens = np.array([7, 4], dtype=np.int32)
    bonus = 3
    sentinel = np.float16(-123.5)
    kd = np.full((bsz * pages_per_seq, page_size, dim), sentinel, dtype=np.float16)
    vd = np.full((bsz * pages_per_seq, page_size, dim), sentinel, dtype=np.float16)

    qwrite_cpu.dequant_cache_paged_window(
        qk, sk, kd, qv, sv, vd,
        seqlens, btable, page_size, bonus,
    )

    for b in range(bsz):
        max_tok = int(seqlens[b]) + bonus
        for tok in range(pages_per_seq * page_size):
            p = tok // page_size
            slot = tok % page_size
            compact_page = b * pages_per_seq + p
            if tok < max_tok:
                phys_page = int(btable[b, p])
                ref_k = _dequant_group_ref(qk[phys_page, slot].reshape(G, kb), sk[phys_page, slot], kb).reshape(-1)
                ref_v = _dequant_group_ref(qv[phys_page, slot].reshape(G, vb), sv[phys_page, slot], vb).reshape(-1)
                assert np.array_equal(kd[compact_page, slot].view(np.uint16), ref_k.view(np.uint16))
                assert np.array_equal(vd[compact_page, slot].view(np.uint16), ref_v.view(np.uint16))
                # Roundtrip accuracy check in original space
                err_k = np.max(np.abs(ref_k.astype(np.float32) - k_in[b, tok].astype(np.float32)))
                assert err_k < 4.5 / (1 << kb) * max(1.0, float(np.max(np.abs(k_in[b, tok]))))
            else:
                assert np.all(kd[compact_page, slot].view(np.uint16) == sentinel.view(np.uint16))
                assert np.all(vd[compact_page, slot].view(np.uint16) == sentinel.view(np.uint16))


def test_validation_guards(qwrite_cpu):
    z = np.zeros((1, 4, 32), dtype=np.float16)
    zi = np.zeros((1, 4, 4), dtype=np.int32)
    zs = np.zeros((1, 4, 1), dtype=np.float16)
    seq = np.array([0], dtype=np.int32)
    bt = np.array([[0]], dtype=np.int32)
    with pytest.raises(ValueError, match="unsupported K/V bitrates"):
        qwrite_cpu.quant_cache_paged(z, np.zeros((1, 4, 1), dtype=np.int32), zs, z, zi, zs, seq, bt, 4, 1)


# ---------------------------------------------------------------------------
# GPU parity tests (CUDA & ROCm)
# ---------------------------------------------------------------------------


def _has_gpu() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _has_gpu(), reason="Requires CUDA or ROCm GPU")
@pytest.mark.parametrize("kb,vb", [(2, 2), (4, 4), (4, 8), (8, 8)])
def test_qwrite_triton_gpu_quant_and_dequant_window_parity(kb, vb):
    import torch
    from kyojin_core.ext.attn_fn import qwrite_triton as qw

    torch.manual_seed(kb * 17 + vb)
    dev = "cuda"
    bsz, page_size, num_pages, pages_per_seq = 2, 256, 4, 2
    n_kv, hd = 2, 256
    G = n_kv * hd // 32
    T = 12
    k_in = (torch.randn(bsz, T, n_kv, hd, device=dev) * 2.5).half().contiguous()
    v_in = (torch.randn(bsz, T, n_kv, hd, device=dev) * 1.5).half().contiguous()
    qk = torch.zeros(num_pages, page_size, G * kb, dtype=torch.int32, device=dev)
    qv = torch.zeros(num_pages, page_size, G * vb, dtype=torch.int32, device=dev)
    sk = torch.zeros(num_pages, page_size, G, dtype=torch.half, device=dev)
    sv = torch.zeros(num_pages, page_size, G, dtype=torch.half, device=dev)
    seqlens = torch.tensor([250, 5], dtype=torch.int32, device=dev)
    btable = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device=dev)

    qw.quant_cache_paged(k_in, qk, sk, v_in, qv, sv, seqlens, btable, page_size, T)

    kd = torch.zeros(bsz * pages_per_seq, page_size, n_kv, hd, dtype=torch.half, device=dev)
    vd = torch.zeros(bsz * pages_per_seq, page_size, n_kv, hd, dtype=torch.half, device=dev)
    qw.dequant_cache_paged_window(qk, sk, kd, qv, sv, vd, seqlens, btable, page_size, T)
    torch.cuda.synchronize()

    k_np = k_in.cpu().numpy().reshape(bsz, T, G, 32)
    qk_np, sk_np = qk.cpu().numpy(), sk.cpu().numpy()
    kd_np = kd.cpu().numpy().reshape(bsz * pages_per_seq, page_size, G * 32)
    bt_np = btable.cpu().numpy()
    seq_np = seqlens.cpu().numpy()
    for b in range(bsz):
        for t in range(T):
            tok = int(seq_np[b]) + t
            p = tok // page_size
            slot = tok % page_size
            phys_pg = int(bt_np[b, p])
            wk, sk_ref = _quant_group_ref(k_np[b, t], kb)
            assert np.array_equal(qk_np[phys_pg, slot], wk.reshape(-1))
            assert np.array_equal(sk_np[phys_pg, slot].view(np.uint16), sk_ref.view(np.uint16))
            dk_ref = _dequant_group_ref(wk, sk_ref, kb).reshape(-1)
            assert np.array_equal(kd_np[b * pages_per_seq + p, slot].view(np.uint16), dk_ref.view(np.uint16))
