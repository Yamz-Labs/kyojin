# SPDX-License-Identifier: MIT
"""CPU unit tests for mission m285: generic ROCm & HeadArena Python/Triton fast paths.

Covers:
  1. kpool_pf.topn & kpool_triton.kpool_topn -> portable_glue.try_portable_topn routing, R caps, and fallbacks.
  2. wdtype_mm.hip_mm -> default exact (block_exp=False) + opt-in block_exp=True routing, caching, 16-bit opt-out, MultiRouter exactness.
  3. small_m_triton.q8_blocks(lossy=True) accuracy & overflow/edge guards + mla_absorb._q8_register card policy, f16=False, capture & headroom guards.
  4. HeadArena.attn_gqa_batch -> triton_gqa.attn_decode_sessions routing (cap=min(cap,ctx_b), KYOJIN_ATTN_IMPL=torch) + _init_budget empty_cache retry guard.
  5. kda_triton.gdn_gates_proj_ok HIP opt-in via KYOJIN_ROCM_GDN_GATES_PROJ=1 (default off, CUDA never reads os.environ).
"""
from __future__ import annotations

import ast
import importlib.util
import os
import sys
import types
from types import SimpleNamespace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tests.module_stub import drop_stubbed_triton_imports, stub_module  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _no_import_keeps_the_stub():
    yield                                   # set up before the test's monkeypatch, so this runs once the stubs are undone
    drop_stubbed_triton_imports()


def _fake_cuda_tensor(t: torch.Tensor) -> torch.Tensor:
    """Wrap a CPU tensor subclass pretending is_cuda=True for dispatch tests on CPU hosts."""
    class _FakeCuda(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    return t.as_subclass(_FakeCuda)


def _install_triton_stub(monkeypatch):
    """Minimal triton / triton.language stub so pure-PyTorch helpers in Triton modules import on Mac/CPU."""
    tl = types.ModuleType("triton.language")
    tl.constexpr = object
    tl.dtype = object
    tr = types.ModuleType("triton")
    tr.jit = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
    tr.cdiv = lambda a, b: (a + b - 1) // b
    tr.next_power_of_2 = lambda n: 1 << (max(1, n) - 1).bit_length()
    tr.language = tl
    monkeypatch.setitem(sys.modules, "triton", tr)
    monkeypatch.setitem(sys.modules, "triton.language", tl)


def _load_fresh(name: str, rel_path: str, monkeypatch):
    """Load a module directly from source under a temporary name to test with stubbed triton."""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def _caps_stub(monkeypatch, *, hip_mm: bool, topn_select_rows: int = 2560):
    from kyojin_core.backends import caps
    c = caps.Caps(
        "rocm" if hip_mm else "cuda", True, not hip_mm, True, hip_mm, hip_mm,
        not hip_mm, not hip_mm, not hip_mm, not hip_mm, hip_mm, hip_mm,
        2048 if hip_mm else 0, not hip_mm, hip_mm, "CUDA", topn_select_rows=topn_select_rows,
    )
    monkeypatch.setattr(caps, "build", lambda torch_mod=None: c)
    monkeypatch.setattr(caps, "of", lambda dev, torch_mod=None: c)
    return caps


# ------------------------------------------------------------------ 1. kpool_pf.topn & kpool_topn -> portable_topn
def test_kpool_pf_topn_routes_large_n_and_caps_r(monkeypatch):
    from kyojin_core.backends import kpool_pf
    from kyojin_core.ext import portable_glue

    _caps_stub(monkeypatch, hip_mm=True, topn_select_rows=2560)
    calls = []

    def fake_portable(sc, n):
        calls.append((tuple(sc.shape), n))
        tv, ti = torch.sort(sc.as_subclass(torch.Tensor), dim=1, descending=True, stable=True)
        v, i = tv[:, :n], ti[:, :n]
        return v, i, torch.isfinite(v)

    monkeypatch.setattr(portable_glue, "try_portable_topn", fake_portable)
    # n = 511, P = 4096, R = 2 (past 2K ctx): hits try_portable_topn (radix select) even without kpool_triton
    sc = _fake_cuda_tensor(torch.randn(2, 4096))
    sc[0, 100:120] = float("-inf")
    v, i, ok = kpool_pf.topn(sc, 511)
    assert calls == [((2, 4096), 511)]
    tv, ti = torch.sort(sc.as_subclass(torch.Tensor), dim=1, descending=True, stable=True)
    assert torch.equal(v, tv[:, :511]) and torch.equal(i, ti[:, :511]) and torch.equal(ok, torch.isfinite(v))

    # P = 4096 (>= topn_select_rows): R = 64 allowed
    kpool_pf.topn(_fake_cuda_tensor(torch.randn(64, 4096)), 511)
    assert calls[-1] == ((64, 4096), 511)

    # P = 2048 (< topn_select_rows = 2560): R = 16 allowed
    kpool_pf.topn(_fake_cuda_tensor(torch.randn(16, 2048)), 511)
    assert calls[-1] == ((16, 2048), 511)

    # R caps prevent O(R * P^2) prefill regression into rank/select kernels
    _install_triton_stub(monkeypatch)
    fake_kt = types.ModuleType("kyojin_core.backends.kpool_triton")
    kt_calls = []
    fake_kt.kpool_topn = lambda s, n: kt_calls.append((tuple(s.shape), n)) or ("kt", s, n)
    stub_module(monkeypatch, "kyojin_core.backends.kpool_triton", fake_kt)
    n_before = len(calls)

    for shape, n in [
        ((17, 2048), 511),    # P < topn_select_rows, R > 16
        ((65, 4096), 511),    # P >= topn_select_rows, R > 64
        ((128, 4096), 511),   # batched/prefill chunk
        ((2048, 4096), 511),  # full prefill chunk from kpool_block._rank_rows
        ((65, 1024), 16),     # n <= 64, R > 64
        ((4, 2048), 32),      # n <= 64 -> kpool_triton
        ((2, 512), 512),      # n == P -> zero-launch _row_ids
        ((1, 4096), 1025),    # n > 1024
        ((1, 9000), 511),     # P > 8192
    ]:
        assert kpool_pf.topn(_fake_cuda_tensor(torch.randn(*shape)), n)[0] == "kt", (shape, n)
    assert len(calls) == n_before and len(kt_calls) == 9


def test_kpool_pf_topn_fallback_when_portable_none_or_no_triton(monkeypatch):
    from kyojin_core.backends import kpool_pf, torch_topk
    from kyojin_core.ext import portable_glue

    monkeypatch.setattr(portable_glue, "try_portable_topn", lambda sc, n: None)
    stub_module(monkeypatch, "kyojin_core.backends.kpool_triton", None)
    sc = _fake_cuda_tensor(torch.randn(2, 1024))
    v, i, ok = kpool_pf.topn(sc, 128)
    tv, ti = torch_topk.top_sorted(sc.as_subclass(torch.Tensor), 128)
    assert torch.equal(v, tv) and torch.equal(i, ti) and torch.equal(ok, torch.isfinite(tv))

    cpu_sc = torch.randn(3, 50)
    cv, ci, cok = kpool_pf.topn(cpu_sc, 10)
    tv2, ti2 = torch_topk.top_sorted(cpu_sc, 10)
    assert torch.equal(cv, tv2) and torch.equal(ci, ti2) and torch.equal(cok, torch.isfinite(tv2))


def test_kpool_triton_kpool_topn_routes_and_caps_r(monkeypatch):
    _install_triton_stub(monkeypatch)
    _caps_stub(monkeypatch, hip_mm=True, topn_select_rows=2560)
    kt = _load_fresh("_kpool_triton_m285", "kyojin_core/backends/kpool_triton.py", monkeypatch)
    from kyojin_core.ext import portable_glue

    calls = []
    monkeypatch.setattr(portable_glue, "try_portable_topn", lambda sc, n: calls.append((tuple(sc.shape), n)) or ("pg", sc, n))
    sc = _fake_cuda_tensor(torch.randn(1, 4096))
    assert kt.kpool_topn(sc, 511)[0] == "pg"
    assert kt.kpool_topn(_fake_cuda_tensor(torch.randn(16, 2048)), 511)[0] == "pg"
    assert calls == [((1, 4096), 511), ((16, 2048), 511)]
    assert not kt.kpool_topn_ok(sc, 511)

    # Large R / rank-over-cap skips try_portable_topn -> falls back to torch_topk.top_ids
    from kyojin_core.backends import torch_topk
    tk_calls = []
    monkeypatch.setattr(torch_topk, "top_ids", lambda s, n: tk_calls.append((tuple(s.shape), n)) or torch.sort(s.as_subclass(torch.Tensor), dim=1, descending=True, stable=True).indices[:, :n])
    for shape in ((17, 2048), (65, 4096), (128, 4096), (2048, 4096)):
        raw = torch.randn(*shape)
        v, i, ok = kt.kpool_topn(_fake_cuda_tensor(raw), 511)
        assert v.shape == (shape[0], 511) and torch.equal(v, raw.gather(1, i)) and torch.equal(ok, torch.isfinite(v))
    assert len(calls) == 2 and [c[0] for c in tk_calls] == [(17, 2048), (65, 4096), (128, 4096), (2048, 4096)]

    # When try_portable_topn returns None, falls back to torch_topk.top_ids
    monkeypatch.setattr(portable_glue, "try_portable_topn", lambda sc, n: None)
    raw = torch.randn(1, 4096)
    v, i, ok = kt.kpool_topn(_fake_cuda_tensor(raw), 511)
    assert torch.equal(v, raw.gather(1, i)) and torch.equal(ok, torch.isfinite(v))
    assert torch.equal(i.sort(1).values, torch.sort(raw, dim=1, descending=True, stable=True).indices[:, :511].sort(1).values)


# ------------------------------------------------------------------ 2. wdtype_mm.hip_mm default exact + opt-in block_exp
def test_hip_mm_default_exact_and_opt_in_block_exp(monkeypatch):
    from kyojin_core.backends import wdtype_mm as WD

    caps = _caps_stub(monkeypatch, hip_mm=True)
    monkeypatch.setattr(caps, "on_accel", lambda _x: True)
    monkeypatch.setattr(WD, "_hip_lib", lambda: pytest.fail("hip_lib must not be hit for M <= 8 fast path"))
    monkeypatch.setattr(WD, "_W12", {})

    packed, be_gemvs, gt_gemvs = [], [], []

    class FakeBlockExp:
        @staticmethod
        def pack(w, bits=12, cols=None):
            packed.append((tuple(w.shape), bits, w.dtype))
            return ("planes", w, bits)

        @staticmethod
        def gemv(x, planes, xround=None, out_dtype=None, through=True, out=None):
            be_gemvs.append((tuple(x.shape), planes[2], out_dtype))
            y = x.float() @ planes[1].float().T
            return y if out_dtype is None else y.to(out_dtype)

    fake_gt = types.ModuleType("kyojin_core.backends.gemv_triton")
    fake_gt.gemv_ok = lambda x, w, g: True
    fake_gt.gemv = lambda x, w, g=1, out_dtype=None: gt_gemvs.append((tuple(x.shape), tuple(w.shape), out_dtype)) or (x.float() @ w.float().T).to(out_dtype or x.dtype)

    stub_module(monkeypatch, "kyojin_core.backends.block_exp_triton", FakeBlockExp)
    stub_module(monkeypatch, "kyojin_core.backends.gemv_triton", fake_gt)
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)

    w = torch.randn(2048, 2048, dtype=torch.bfloat16)  # 8 MiB
    x = torch.randn(2, 3, 2048, dtype=torch.float16)   # M = 6 <= 8, lead = (2, 3)

    # Default hip_mm (and mm_f32 / mm_wdtype) stays 100% exact -> gemv_triton, never block_exp
    y_def = WD.hip_mm(x, w)
    assert y_def.shape == (2, 3, 2048) and y_def.dtype == torch.float32
    assert not packed and not be_gemvs and len(gt_gemvs) == 1
    WD.mm_f32(x[0, :1], w)
    WD.mm_wdtype(x[0, :1], w)
    assert not packed and not be_gemvs and len(gt_gemvs) == 3

    # Explicit block_exp=True opts into 8.25-bit block_exp and caches
    y = WD.hip_mm(x, w, block_exp=True)
    assert y.shape == (2, 3, 2048) and y.dtype == torch.float32
    assert packed == [((2048, 2048), 8, torch.bfloat16)]
    assert be_gemvs == [((6, 2048), 8, torch.float32)] and len(gt_gemvs) == 3

    # Second call reuses cached planes (no repack)
    y2 = WD.hip_mm(x[0, :1], w, block_exp=True)
    assert y2.shape == (1, 2048) and len(packed) == 1 and len(be_gemvs) == 2

    # KYOJIN_DENSE_BITS=12 routes to 12-bit block_exp
    monkeypatch.setenv("KYOJIN_DENSE_BITS", "12")
    WD.hip_mm(x[0, :1], w, block_exp=True)
    assert packed[-1] == ((2048, 2048), 12, torch.bfloat16) and be_gemvs[-1] == ((1, 2048), 12, torch.float32)

    # KYOJIN_DENSE_BITS=16 exact opt-out bypasses block_exp even when block_exp=True
    monkeypatch.setenv("KYOJIN_DENSE_BITS", "16")
    WD.hip_mm(x[0, :1], w, block_exp=True)
    assert len(be_gemvs) == 3 and len(gt_gemvs) == 4

    # Small weight (< 8 MiB) skips block_exp even when block_exp=True
    monkeypatch.setenv("KYOJIN_DENSE_BITS", "8")
    WD.hip_mm(torch.randn(1, 1024, dtype=torch.float16), torch.randn(1024, 1024, dtype=torch.bfloat16), block_exp=True)
    assert len(be_gemvs) == 3 and len(gt_gemvs) == 5

    # pack() returning None falls back to gemv_triton
    FakeBlockExp.pack = staticmethod(lambda w, bits=12, cols=None: None)
    WD.hip_mm(x[0, :1], torch.randn(2048, 2048, dtype=torch.float16), block_exp=True)
    assert len(be_gemvs) == 3 and len(gt_gemvs) == 6


def test_multirouter_stored_stays_exact_default(monkeypatch):
    from kyojin_core.backends import torch_fastops, wdtype_mm

    seen = []
    monkeypatch.setattr(torch.version, "hip", "6.4")
    monkeypatch.setattr(wdtype_mm, "hip_mm", lambda x, w, **kw: seen.append(kw) or torch.zeros(x.shape[0], w.shape[0]))
    torch_fastops.MultiRouter._stored(torch.zeros(2, 1024, dtype=torch.bfloat16), torch.zeros(2048, 1024, dtype=torch.bfloat16))
    assert seen == [{}]


# ------------------------------------------------------------------ 3. 8-bit MLA absorb
def test_q8_blocks_lossy_accuracy_and_guards(monkeypatch):
    _install_triton_stub(monkeypatch)
    sm = _load_fresh("_small_m_triton_m285", "kyojin_core/backends/small_m_triton.py", monkeypatch)

    g = torch.Generator().manual_seed(42)
    B, N, K = 8, 128, 192
    w = torch.randn(B, N, K, generator=g, dtype=torch.float32) * 0.04
    assert sm.q8_blocks(w, kn=True, lossy=False) is None
    assert sm.q8_blocks(w, kn=True) is None

    for kn in (True, False):
        for dt in (torch.float32, torch.bfloat16, torch.float16):
            wd = w.to(dt)
            q, s = sm.q8_blocks(wd, kn=kn, lossy=True)
            assert q.dtype == torch.int8 and s.dtype == torch.float16
            assert int(q.min()) >= -127 and int(q.max()) <= 127
            if kn:
                assert q.shape == (B, K, N) and s.shape == (B, K // 32, N)
                qn, sn = q.transpose(1, 2), s.transpose(1, 2)
            else:
                assert q.shape == (B, N, K) and s.shape == (B, N, K // 32)
                qn, sn = q, s
            recon = (qn.float().reshape(B, N, K // 32, 32) * sn.float()[..., None]).reshape(B, N, K)
            ref = wd.float()
            rel = float((recon - ref).norm() / ref.norm())
            cos = float(torch.nn.functional.cosine_similarity(recon.flatten(), ref.flatten(), dim=0))
            assert rel < 0.01 and cos > 0.9999, (kn, dt, rel, cos)
            x = torch.randn(B, 2, K, generator=g).float()
            y_ref = torch.bmm(x, ref.transpose(1, 2))
            y_q8 = torch.bmm(x, recon.transpose(1, 2))
            assert float((y_q8 - y_ref).norm() / y_ref.norm()) < 0.015

    # All-zero and tiny subnormal blocks stay finite and accurate
    w_edge = w.clone()
    w_edge[0, 0, :32] = 0.0
    w_edge[0, 1, :32] = 1e-7
    q, s = sm.q8_blocks(w_edge, kn=False, lossy=True)
    assert torch.isfinite(s).all() and (q[0, 0, :32] == 0).all() and (q[0, 1, :32] == 0).all()

    # fp16 dequant overflow guard: 65504/127 = 515.7795 rounds to 516.0 in fp16 -> 127 * 516.0 = 65532 > 65504 -> inf
    w_ovf = w.clone()
    w_ovf[0, 0, 0] = 65504.0
    assert sm.q8_blocks(w_ovf, lossy=True) is None

    # Refuses odd K and non-finite / huge values
    assert sm.q8_blocks(torch.randn(2, 16, 48), lossy=True) is None
    w_nan = w.clone()
    w_nan[0, 0, 0] = float("nan")
    assert sm.q8_blocks(w_nan, lossy=True) is None
    w_inf = w.clone()
    w_inf[0, 0, 0] = 1e20
    assert sm.q8_blocks(w_inf, lossy=True) is None


def test_mla_absorb_q8_policy_capture_and_headroom(monkeypatch):
    from kyojin_core.backends import mla_absorb as MA

    caps = _caps_stub(monkeypatch, hip_mm=False)
    monkeypatch.setattr(caps, "on_accel", lambda _d: True)
    monkeypatch.setattr(caps, "capturing", lambda: False)
    seen = []

    class FakeSM:
        MAX_M = 16

        @staticmethod
        def q8_blocks(src, kn=True, lossy=False):
            seen.append((tuple(src.shape), kn, lossy))
            return ("q", "s") if lossy else None

    monkeypatch.setattr(MA, "_caps", caps)
    monkeypatch.setattr(MA, "_sm", FakeSM)
    monkeypatch.setattr(MA, "_q8_fits", lambda _d: True)
    monkeypatch.delenv("KYOJIN_TRAINED_FP8", raising=False)
    monkeypatch.delenv("KYOJIN_MLA_ABSORB_Q8", raising=False)
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)

    def _run(allow_lossy=True):
        der = torch.zeros(4, 32, 16, dtype=torch.float16)
        src = torch.zeros(4, 16, 32, dtype=torch.float32)
        MA._Q8.pop(id(der), None)
        MA._q8_register(der, src, allow_lossy=allow_lossy)
        return MA._q8_of(der) is not None

    # CUDA default OFF (matches CUDA.block_exp == (0, 0))
    assert _run() is False and seen[-1][2] is False
    # CUDA explicit KYOJIN_DENSE_BITS=8 -> ON
    monkeypatch.setenv("KYOJIN_DENSE_BITS", "8")
    assert _run() is True and seen[-1][2] is True
    # CUDA explicit KYOJIN_MLA_ABSORB_Q8=1 with unset DENSE_BITS -> ON, but DENSE_BITS=16 still wins
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)
    monkeypatch.setenv("KYOJIN_MLA_ABSORB_Q8", "1")
    assert _run() is True and seen[-1][2] is True
    monkeypatch.setenv("KYOJIN_DENSE_BITS", "16")
    assert _run() is False and seen[-1][2] is False

    # ROCm default ON, respecting opt-out, 12/16-bit, trained_fp8, and allow_lossy=False (f16=False)
    caps = _caps_stub(monkeypatch, hip_mm=True)
    monkeypatch.setattr(caps, "on_accel", lambda _d: True)
    monkeypatch.setattr(caps, "capturing", lambda: False)
    monkeypatch.setattr(MA, "_caps", caps)
    monkeypatch.delenv("KYOJIN_MLA_ABSORB_Q8", raising=False)
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)
    assert _run(allow_lossy=True) is True and seen[-1][2] is True
    assert _run(allow_lossy=False) is False and seen[-1][2] is False  # f16=False always exact

    monkeypatch.setenv("KYOJIN_MLA_ABSORB_Q8", "0")
    assert _run() is False and seen[-1][2] is False
    monkeypatch.delenv("KYOJIN_MLA_ABSORB_Q8", raising=False)
    monkeypatch.setenv("KYOJIN_DENSE_BITS", "12")
    assert _run() is False and seen[-1][2] is False
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)
    monkeypatch.setenv("KYOJIN_TRAINED_FP8", "1")
    assert _run() is False and seen[-1][2] is False

    # Graph capture guard: skips q8_blocks completely (no allocation or host sync)
    monkeypatch.delenv("KYOJIN_TRAINED_FP8", raising=False)
    monkeypatch.setattr(caps, "capturing", lambda: True)
    n_before = len(seen)
    assert _run() is False and len(seen) == n_before

    # Headroom guard: skips lossy allocation when _q8_fits returns False
    monkeypatch.setattr(caps, "capturing", lambda: False)
    monkeypatch.setattr(MA, "_q8_fits", lambda _d: False)
    assert _run() is False and len(seen) == n_before


def test_mla_absorb_q8_fits_uses_block_exp_headroom(monkeypatch):
    from kyojin_core.backends import mla_absorb as MA

    caps = _caps_stub(monkeypatch, hip_mm=True)
    monkeypatch.setattr(MA, "_caps", caps)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (1 << 30, 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 23 << 30)
    monkeypatch.setattr(caps, "alloc_free_bytes", lambda dev=None: 1 << 30)
    big = torch.zeros(16, 1024, 512, dtype=torch.float16)
    assert MA._q8_fits(big) is False

    monkeypatch.setattr(caps, "alloc_free_bytes", lambda dev=None: 16 << 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: 8 << 30)
    assert MA._q8_fits(big) is True


# ------------------------------------------------------------------ 4. HeadArena split-K + _init_budget empty_cache retry
def test_head_arena_init_budget_empty_cache_retry_and_device_guard(monkeypatch):
    from kyojin_core.engine import runtime_iface
    from kyojin_core.spec.heads.mtp_gqa import HeadArena

    events = []
    monkeypatch.setattr(runtime_iface, "empty_cache", lambda dev=None, *, sync=False: events.append(("empty_cache", dev, sync)))

    # Retry succeeds on accelerator device once empty_cache frees enough room
    monkeypatch.setattr(runtime_iface, "accel_free_bytes", lambda dev=None: events.append(("free", dev)) or (4 << 30))
    ha = HeadArena.__new__(HeadArena)
    assert ha._init_budget(4, 2, 64, 1.0, int(0.05 * (1 << 30)), dev="cuda:0") is True
    assert ha.why is None and events == [("empty_cache", "cuda:0", True), ("free", "cuda:0")]

    # Retry still short -> refuses with margin message
    events.clear()
    monkeypatch.setattr(runtime_iface, "accel_free_bytes", lambda dev=None: events.append(("free", dev)) or int(0.05 * (1 << 30)))
    ha2 = HeadArena.__new__(HeadArena)
    assert ha2._init_budget(4, 2, 64, 1.0, int(0.05 * (1 << 30)), dev="cuda:0") is False
    assert "margin" in ha2.why and ha2.t is None
    assert events == [("empty_cache", "cuda:0", True), ("free", "cuda:0")]

    # Injected free_bytes with dev=None or dev="cpu" must NEVER call empty_cache or overwrite free_bytes
    for dev in (None, "cpu"):
        events.clear()
        ha_cpu = HeadArena.__new__(HeadArena)
        assert ha_cpu._init_budget(4, 2, 64, 1.0, int(0.05 * (1 << 30)), dev=dev) is False
        assert "margin" in ha_cpu.why and events == []

    # free_bytes=None: no empty_cache retry
    events.clear()
    ha3 = HeadArena.__new__(HeadArena)
    assert ha3._init_budget(4, 2, 64, 0.0, None, dev="cpu") is True
    assert events == []


@pytest.mark.parametrize("R", [1, 4])
def test_head_arena_attn_gqa_batch_routes_to_splitk_and_falls_back(monkeypatch, R):
    from kyojin_core.spec.heads import mtp_gqa
    from kyojin_core.spec.heads.mtp_gqa import HeadArena

    _install_triton_stub(monkeypatch)
    fake_tg = types.ModuleType("kyojin_core.backends.triton_gqa")
    tg_calls = []

    def fake_decode_sessions(q, k_new, v_new, pos, stores, sess, cap, n_head, n_kv, head_dim, window=0, rows=1, slots=None):
        tg_calls.append(dict(q=tuple(q.shape), k=tuple(k_new.shape), v=tuple(v_new.shape), pos=pos.tolist(),
                             pos_dtype=pos.dtype, sess=sess.tolist(), cap=cap, n_head=n_head, n_kv=n_kv,
                             head_dim=head_dim, window=window, rows=rows, slots=slots.tolist(),
                             k_base=stores[0].t is ha.t["pad"], v_base=stores[1].t is ha.t["pad"], reach=stores[0].ptr_range()))
        return torch.full((q.shape[0], n_head * head_dim), 3.0, dtype=torch.float32)

    fake_tg.attn_decode_sessions = fake_decode_sessions
    stub_module(monkeypatch, "kyojin_core.backends.triton_gqa", fake_tg)
    monkeypatch.delenv("KYOJIN_ATTN_IMPL", raising=False)

    # two heads over their own stores of different lengths: each address row holds its own rows, the launch is bounded by ctx_b alone
    nslots, ctx_b, n_head, n_kv, hd, B = 3, 1024, 4, 2, 64, 2
    ha = HeadArena(nslots, n_kv, hd, "cpu", margin_gib=0.0)
    heads = {slot: SimpleNamespace(state={"kv": {k: torch.zeros((n_kv, rows, hd), dtype=torch.float16) for k in ("kk", "vv")}})
             for slot, rows in ((2, 4096), (0, 2048))}
    for slot, m in heads.items():
        assert ha.adopt(slot, m)
    pad, tab = ha.t["pad"], ha.t["tab"]
    ha.B, ha.ctx_b = B, ctx_b
    ha.t = {"pad": _fake_cuda_tensor(pad), "tab": _fake_cuda_tensor(tab)}
    ha.slots = _fake_cuda_tensor(torch.tensor([2, 0], dtype=torch.int64))

    q = _fake_cuda_tensor(torch.randn(B * R, n_head * hd, dtype=torch.float32))
    k = _fake_cuda_tensor(torch.randn(B * R, n_kv * hd, dtype=torch.float32))
    v = _fake_cuda_tensor(torch.randn(B * R, n_kv * hd, dtype=torch.float32))
    pos = _fake_cuda_tensor(torch.arange(B * R, dtype=torch.int32))

    real_o = mtp_gqa._o()
    class _GuardOps:
        def __getattr__(self, name):
            if name in ("gather", "slot_attend"):
                pytest.fail(f"HeadArena fallback {name} should not run when split-K is eligible")
            return getattr(real_o, name)
    monkeypatch.setattr(mtp_gqa, "_o", lambda: _GuardOps())

    out = ha.attn_gqa_batch(q, k, v, pos, n_head=n_head, n_kv=n_kv, head_dim=hd)
    assert out.shape == (B * R, n_head * hd) and out.dtype == torch.float32 and torch.equal(out, torch.full_like(out, 3.0))
    assert len(tg_calls) == 1
    c = tg_calls[0]
    assert c["cap"] == ctx_b and c["rows"] == R and c["window"] == 0 and c["slots"] == [2, 0]
    assert c["pos_dtype"] == torch.int64 and c["pos"] == list(range(B * R))
    assert c["k_base"] and c["v_base"] and c["reach"] == 1 << 48
    off = lambda t: (t.data_ptr() - ha.t["pad"].data_ptr()) // 2
    for slot, m in heads.items():
        assert c["sess"][slot] == [off(m.state["kv"]["kk"]), off(m.state["kv"]["vv"]), m.state["kv"]["kk"].shape[1]]
    assert c["sess"][nslots] == [0, 0, 16] and c["sess"][1] == [0, 0, 0]        # the dummy slot is the padding store; a slot never adopted

    # KYOJIN_ATTN_IMPL=torch forces fallback
    monkeypatch.setenv("KYOJIN_ATTN_IMPL", "torch")
    assert ha._attn_gqa_splitk(q, k, v, pos, n_head=n_head, n_kv=n_kv, head_dim=hd, B=B, R=R) is None
    monkeypatch.delenv("KYOJIN_ATTN_IMPL", raising=False)

    # Fallback on unsupported head_dim (not a power of 2)
    assert ha._attn_gqa_splitk(q, k, v, pos, n_head=n_head, n_kv=n_kv, head_dim=96, B=B, R=R) is None

    # Fallback on CPU tensors
    ha_cpu = HeadArena(2, n_kv, hd, "cpu", margin_gib=0.0)
    for slot in (0, 1):
        assert ha_cpu.adopt(slot, SimpleNamespace(state={"kv": {}}))
    ha_cpu.B, ha_cpu.slots, ha_cpu.ctx_b = 2, torch.tensor([1, 0], dtype=torch.int64), 1024
    monkeypatch.setattr(mtp_gqa, "_o", lambda: real_o)
    y_cpu = ha_cpu.attn_gqa_batch(torch.randn(B * R, n_head * hd), torch.randn(B * R, n_kv * hd),
                                  torch.randn(B * R, n_kv * hd), torch.arange(B * R), n_head=n_head, n_kv=n_kv, head_dim=hd)
    assert y_cpu.shape == (B * R, n_head * hd) and y_cpu.dtype == torch.float32 and len(tg_calls) == 1


# ------------------------------------------------------------------ 5. kda_triton.gdn_gates_proj_ok HIP gate + CUDA short-circuit
def test_gdn_gates_proj_ok_hip_env_gate_and_cuda_short_circuit(monkeypatch):
    src = ROOT / "kyojin_core" / "backends" / "kda_triton.py"
    body = [n for n in ast.parse(src.read_text()).body
            if (isinstance(n, ast.FunctionDef) and n.name == "gdn_gates_proj_ok")
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "GATES_PROJ_ROWS")]

    class Rows:
        is_cuda, dtype, device = True, "fp16", "cuda:0"
        def __init__(self, *shape): self.shape = shape
        def dim(self): return len(self.shape)
        def stride(self, i): return 1
        def is_contiguous(self): return True
        def numel(self): return self.shape[0]

    def pred(hip):
        ft = types.SimpleNamespace(version=types.SimpleNamespace(hip=hip), float32="fp32", float16="fp16", bfloat16="bf16",
                                   is_tensor=lambda x: isinstance(x, Rows))
        scope = {"torch": ft}
        exec(compile(ast.Module(body=body, type_ignores=[]), str(src), "exec"), scope)
        return scope["gdn_gates_proj_ok"]

    w, v = Rows(32, 2048), Rows(32)
    monkeypatch.delenv("KYOJIN_ROCM_GDN_GATES_PROJ", raising=False)
    assert pred("6.4")(Rows(4, 2048), w, w, v, v) is False
    monkeypatch.setenv("KYOJIN_ROCM_GDN_GATES_PROJ", "0")
    assert pred("6.4")(Rows(4, 2048), w, w, v, v) is False
    monkeypatch.setenv("KYOJIN_ROCM_GDN_GATES_PROJ", "1")
    assert pred("6.4")(Rows(4, 2048), w, w, v, v) is True
    assert pred("6.4")(Rows(17, 2048), w, w, v, v) is False

    # CUDA must never touch os.environ for KYOJIN_ROCM_GDN_GATES_PROJ
    real_env = os.environ

    class _NoEnv:
        def get(self, key, default=None):
            if key == "KYOJIN_ROCM_GDN_GATES_PROJ":
                raise AssertionError("CUDA must not read os.environ in gdn_gates_proj_ok")
            return real_env.get(key, default)

        def __getattr__(self, name):
            return getattr(real_env, name)

    with monkeypatch.context() as mp:
        mp.setattr(os, "environ", _NoEnv())
        assert pred(None)(Rows(4, 2048), w, w, v, v) is True
