# SPDX-License-Identifier: MIT
"""DSA latent gather & SWA+pool prefill parity and tune.core Op contract tests.

Covers:
  1. Pure-CPU tests (run on Mac without torch or triton):
     - `dsa_lat_gather_pf` and `swa_prefill` Op registration via `kyojin_core.tune.core.Op`
     - Shape support matrices, row bucketing, and Tuner selection / persistence / validation
     - Pure-NumPy reference math check for gathered latent attention and SWA+pool visibility
     - Zero new `KYOJIN_*` knobs in `triton_dsa_ops.py`
  2. Live GPU parity tests (CUDA + ROCm):
     - `dsa_lat_gather_pf.hip` vs Triton `triton_dsa_gather.latent_attn` (and fp64 ref)
     - `swa_prefill` HIP WMMA route vs Triton `_swa_prefill_kernel` (and fp64 ref)
     - End-to-end GPU `Tuner` roundtrip on both Ops
  3. 1-hold gfx1151 ABBA benchmark helper: `abba_bench_dsa_swa_triton_vs_hip(...)`.
"""
from __future__ import annotations

import math
import pathlib
import statistics

import numpy as np
import pytest

from tests.backends.cuda_gate import bench_ms
from kyojin_core.backends import triton_dsa_ops as DSO
from kyojin_core.tune.core import Close, CpuBackend, Op, Store, Tuner, key_str

try:
    import torch
except ImportError:
    torch = None

try:
    import triton
except ImportError:
    triton = None

_CUDA = torch is not None and triton is not None and torch.cuda.is_available()
_HIP = _CUDA and bool(getattr(torch.version, "hip", None))
_REPO = pathlib.Path(__file__).resolve().parents[2]


# -------------------------------------------------------------------------------------- CPU contract tests
def test_dsa_and_swa_op_registration():
    op_dsa = DSO.DSA_LAT_GATHER_PF_OP
    assert isinstance(op_dsa, Op)
    assert op_dsa.name == "dsa_lat_gather_pf"
    assert op_dsa.version == DSO.DSA_LAT_GATHER_PF_VERSION
    assert set(op_dsa.variants) == {"hip", "triton"}
    assert op_dsa.reference == "triton"
    assert isinstance(op_dsa.check, Close)
    assert op_dsa.margin == pytest.approx(0.03)

    op_swa = DSO.SWA_PREFILL_OP
    assert isinstance(op_swa, Op)
    assert op_swa.name == "swa_prefill"
    assert op_swa.version == DSO.SWA_PREFILL_VERSION
    assert set(op_swa.variants) == {"hip", "triton"}
    assert op_swa.reference == "triton"
    assert isinstance(op_swa.check, Close)
    assert op_swa.margin == pytest.approx(0.03)

    kd = DSO.dsa_lat_gather_pf_key(64, 512, 512, 300, "torch.bfloat16", False, 2048)
    assert kd == (64, 512, 512, 512, "bfloat16", 0, 2048)
    assert key_str(kd) == "64|512|512|512|bfloat16|0|2048"
    # prompt passes of any length past the cap are one key: a new length must not queue a new measure (the next request waits for it)
    assert {DSO.dsa_lat_gather_pf_key(64, 512, 512, t, "float16", False, 2048)[3] for t in (1025, 3000, 4096, 8320, 16384)} == {1024}
    assert [DSO.dsa_lat_gather_pf_key(64, 512, 512, t, "float16", False, 2048)[3] for t in (1, 64, 65, 512, 513, 1024)] == [64, 64, 128, 512, 1024, 1024]
    # short and long key lists are measured apart, and the measure runs on lists of the key's width
    assert [DSO.dsa_lat_gather_pf_key(64, 512, 512, 300, "float16", False, k)[-1] for k in (1, 16, 17, 256, 257, 2048)] == [16, 16, 32, 256, 512, 2048]
    pytest.importorskip("torch")
    for k in (256, 2048):
        _, pool, idx = DSO.make_dsa_lat_gather_pf_op("cpu").make_inputs((16, 512, 512, 64, "float16", 0, k))[:3]
        assert idx.shape == (64, k)
        # lists like captured ones: ascending, scattered over a longer pool, neighbour rows share more than half of their keys and not all
        assert pool.shape[0] >= 8 * k and idx.min() >= 0 and idx.max() < pool.shape[0] and (idx[:, 1:] > idx[:, :-1]).all()
        assert 0.5 < (idx[1:] == idx[:-1]).float().mean().item() < 0.9

    ks = DSO.swa_prefill_key(64, 512, 128, 128, 50, "torch.float16", True, True)
    assert ks == (64, 512, 128, 128, 64, "float16", 1, 1)
    assert key_str(ks) == "64|512|128|128|64|float16|1|1"


def test_shape_support_matrices_cpu():
    # DSA latent gather shapes
    for H, D, d_c in ((64, 512, 512), (32, 576, 512), (128, 512, 512), (48, 576, 512)):
        assert DSO.dsa_hip_shape_supported(H, D, d_c)
        assert DSO.dsa_triton_shape_supported(H, D, d_c)
    assert DSO.dsa_hip_shape_supported(64, 256, 256) and DSO.dsa_hip_shape_supported(16, 512, 256) and DSO.dsa_hip_shape_supported(64, 416, 384)
    assert not DSO.dsa_hip_shape_supported(16, 128, 128) and not DSO.dsa_hip_shape_supported(64, 1024, 1024)      # a wave's 16 rows; the LDS
    assert DSO.dsa_triton_shape_supported(64, 256, 256)
    assert DSO.dsa_hip_shape_supported(64, 640, 512) and not DSO.dsa_hip_shape_supported(64, 768, 512)
    assert not DSO.dsa_hip_shape_supported(24, 512, 512)

    # SWA prefill shapes
    for H, hd in ((64, 512), (32, 512), (16, 512)):
        assert DSO.swa_hip_shape_supported(H, hd, "bfloat16")
        assert DSO.swa_triton_shape_supported(H, hd)
    assert not DSO.swa_hip_shape_supported(8, 512, "bfloat16")
    assert DSO.swa_triton_shape_supported(8, 512)
    assert DSO.swa_hip_shape_supported(64, 256, "float16") and not DSO.swa_hip_shape_supported(64, 1024, "float16")
    assert DSO.swa_triton_shape_supported(64, 256)
    assert not DSO.swa_triton_shape_supported(64, 64)

    # Op.applicable offers triton on CPU hosts without ROCm
    op_dsa = DSO.make_dsa_lat_gather_pf_op("cpu")
    op_swa = DSO.make_swa_prefill_op("cpu")
    assert "triton" in op_dsa.applicable(DSO.dsa_lat_gather_pf_key(64, 512, 512, 256, "bfloat16", False, 256))
    assert "triton" in op_swa.applicable(DSO.swa_prefill_key(64, 512, 128, 128, 256, "bfloat16", True, True))


@pytest.mark.parametrize("op_name", ["dsa_lat_gather_pf", "swa_prefill"])
def test_tuner_selection_and_persistence_cpu(op_name, tmp_path):
    """Verify tune.core.Tuner pick, margin, validity check, and JSON persistence for both Ops."""
    def tri_fn(x):
        return [v * 2.0 for v in x]

    def hip_fn(x):
        return [v * 2.0 + 1e-4 for v in x]

    def bad_fn(x):
        return [v * 7.0 for v in x]

    op = Op(
        name=op_name,
        version=1,
        variants={"triton": tri_fn, "hip": hip_fn},
        reference="triton",
        check=Close(2e-3, 1e-2),
        make_inputs=lambda key: ([0.25, -0.5, 0.75, 1.0],),
        margin=0.03,
    )
    be = CpuBackend()
    store = Store(be.validators(), dir=str(tmp_path), seed_dir="")
    times = {tri_fn: 1.5, hip_fn: 0.8}
    tuner = Tuner(be, store=store, mode="first", reps=1, warm=0, timer=lambda fn, inp: times[fn], rounds=1)
    k = (64, 512, 512, 256, "bfloat16", 0)
    assert tuner.pick(op, k) == "hip"
    assert Tuner(be, store=store, mode="idle", reps=1, warm=0).lookup(op, k, queue=False) == "hip"

    # Margin protects reference on noise-level 1% win
    times_close = {tri_fn: 1.00, hip_fn: 0.99}
    op_m = Op(
        name=f"{op_name}_margin",
        version=1,
        variants={"triton": tri_fn, "hip": hip_fn},
        reference="triton",
        check=Close(2e-3, 1e-2),
        make_inputs=lambda key: ([0.25, -0.5, 0.75, 1.0],),
        margin=0.03,
    )
    t_m = Tuner(be, store=store, mode="first", reps=1, warm=0, timer=lambda fn, inp: times_close[fn], rounds=1)
    assert t_m.pick(op_m, k) == "triton"

    # Invalid variant is rejected
    op_bad = Op(
        name=f"{op_name}_bad",
        version=1,
        variants={"triton": tri_fn, "hip": bad_fn},
        reference="triton",
        check=Close(2e-3, 1e-2),
        make_inputs=lambda key: ([0.25, -0.5, 0.75, 1.0],),
        margin=0.03,
    )
    t_bad = Tuner(be, store=store, mode="first", reps=1, warm=0, timer=lambda fn, inp: 0.1, rounds=1)
    assert t_bad.pick(op_bad, k) == "triton"
    assert t_bad.entries(op_bad)[key_str(k)]["invalid"]["hip"] == "check"


def test_swa_gather_index_equivalence_cpu():
    """Verify the [keys ; pool] gathered index list built by `_hip_swa` matches SWA visibility rules exactly."""
    n0, T, W, ratio = 150, 40, 32, 16
    tail = min(n0, W - 1)
    kbase = n0 - tail
    NK = tail + T
    NP = (n0 + T) // ratio
    p = n0 + np.arange(T, dtype=np.int64)

    # Vectorized index construction mirroring triton_swa_prefill._hip_swa
    j0 = np.maximum(p - W + 1 - kbase, 0)
    nw = np.maximum(np.minimum(p - kbase + 1, NK) - j0, 0)
    npv = np.minimum((p + 1) // ratio, NP)
    cnt = nw + npv
    c = np.arange(W + NP, dtype=np.int64)
    idx = np.where(c[None, :] < nw[:, None], j0[:, None] + c[None, :], NK + c[None, :] - nw[:, None])

    for r in range(T):
        pr = int(p[r])
        win_ref = [j for j in range(NK) if pr - W < j + kbase <= pr]
        pool_ref = [NK + j for j in range(NP) if (j + 1) * ratio <= pr + 1]
        expected = win_ref + pool_ref
        got = idx[r, : int(cnt[r])].tolist()
        assert got == expected
        assert got == sorted(got)  # strictly ascending into [keys ; pool]


def test_no_new_env_knobs_in_triton_dsa_ops():
    src = (_REPO / "kyojin_core" / "backends" / "triton_dsa_ops.py").read_text(encoding="utf-8")
    assert "KYOJIN_" not in src


# -------------------------------------------------------------------------------------- GPU helpers & parity
def _rel_err(a, b) -> float:
    af, bf = a.double(), b.double()
    denom = float(bf.norm())
    return float((af - bf).norm()) / max(denom, 1e-12)


def _dsa_ref_fp64(q_hm, pool, idx, cnt, scale: float, d_c: int, sinks):
    H, T, _ = q_hm.shape
    out = torch.zeros(H, T, d_c, dtype=torch.float64)
    q_c = q_hm.cpu().double()
    p_c = pool.cpu().double()
    sk_c = sinks.cpu().double() if sinks is not None else None
    for r in range(T):
        c = int(cnt[r])
        if c == 0:
            continue
        ids = idx[r, :c].long().cpu()
        k = p_c[ids]
        s = (q_c[:, r] @ k.T) * scale
        if sk_c is not None:
            s = torch.cat([s, sk_c[:, None]], 1)
        p = torch.softmax(s, 1)[:, :c]
        out[:, r] = p @ k[:, :d_c]
    return out


def _make_dsa_case(H: int, P: int, T: int, N: int, K: int, sinks: bool, dt, seed: int = 0):
    D = 512 + P
    g = torch.Generator(device="cuda").manual_seed(seed)
    q_hm = (torch.randn(H, T, D, device="cuda", generator=g) * 0.5).to(dt).contiguous()
    pool = (torch.randn(N, D, device="cuda", generator=g) * 0.5).to(dt).contiguous()
    base = torch.arange(K, dtype=torch.int32)
    stride = max(1, (N - K) // max(1, T))
    idx = torch.stack([base + ((r * stride) % max(1, N - K)) for r in range(T)]).to(device="cuda").contiguous()
    cnt = torch.full((T,), K, dtype=torch.int32, device="cuda")
    sk = torch.randn(H, device="cuda", generator=g) if sinks else None
    scale = 1.0 / math.sqrt(D)
    return q_hm, pool, idx, cnt, scale, sk


def _make_swa_case(n0: int, T: int, ratio: int, H: int, hd: int, W: int, dt, sinks: bool = True, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    tail = min(n0, W - 1)
    keys = (torch.randn(tail + T, hd, generator=g) * 0.5).to(device="cuda", dtype=dt).contiguous()
    q = (torch.randn(T, H, hd, generator=g) * 0.5).to(device="cuda", dtype=dt).contiguous()
    npool = (n0 + T) // ratio if ratio else 0
    pool = (torch.randn(npool, hd, generator=g) * 0.5).to(device="cuda", dtype=dt).contiguous() if npool > 0 else None
    p = (n0 + torch.arange(T, dtype=torch.int64)).to(device="cuda")
    sk = torch.randn(H, generator=g).to(device="cuda") if sinks else None
    return dict(q=q, keys=keys, pool=pool, p=p, kbase=n0 - tail, W=W, ratio=ratio, scale=hd ** -0.5, sinks=sk)


def _swa_ref_fp64(c):
    q = c["q"].cpu().double()
    keys = c["keys"].cpu().double()
    pool = None if c["pool"] is None else c["pool"].cpu().double()
    p = c["p"].cpu().long()
    kbase, W, ratio, scale = c["kbase"], c["W"], c["ratio"], c["scale"]
    sinks = None if c["sinks"] is None else c["sinks"].cpu().double()
    T, H, hd = q.shape
    NK = keys.shape[0]
    NP = 0 if pool is None else pool.shape[0]
    out = torch.zeros(T, H, hd, dtype=torch.float64)
    for r in range(T):
        pr = int(p[r])
        j0 = max(pr - W + 1 - kbase, 0)
        j1 = min(pr - kbase + 1, NK)
        ks_parts = [keys[j0:j1]] if j1 > j0 else []
        if NP and ratio:
            npv = min((pr + 1) // ratio, NP)
            if npv > 0:
                ks_parts.append(pool[:npv])
        if not ks_parts:
            continue
        kv = torch.cat(ks_parts, 0)
        s = (q[r] @ kv.T) * scale
        if sinks is not None:
            s = torch.cat([s, sinks[:, None]], 1)
        prb = torch.softmax(s, 1)[:, : kv.shape[0]]
        out[r] = prb @ kv
    return out


@pytest.mark.skipif(not _CUDA, reason="CUDA/ROCm GPU + triton required")
@pytest.mark.parametrize("H,P,T,K,sinks,dt_name", [
    (64, 0, 64, 256, False, "float16"),
    (32, 64, 64, 256, True, "bfloat16"),
])
def test_dsa_triton_vs_fp64_gpu(H, P, T, K, sinks, dt_name):
    from kyojin_core.backends import triton_dsa_gather as G

    dt = getattr(torch, dt_name)
    q_hm, pool, idx, cnt, scale, sk = _make_dsa_case(H, P, T, 1024, K, sinks, dt, seed=H + P + T)
    o_tri = G.latent_attn(q_hm, pool, idx, cnt, scale, 512, sk)
    ref = _dsa_ref_fp64(q_hm, pool, idx, cnt, scale, 512, sk)
    tol = 5e-3 if dt == torch.bfloat16 else 1.5e-3
    assert _rel_err(o_tri.cpu(), ref) < tol


@pytest.mark.skipif(not _HIP, reason="ROCm gfx11 GPU required")
@pytest.mark.parametrize("H,P,T,N,K,sinks,dt_name", [
    (64, 0, 64, 2048, 256, False, "float16"),
    (64, 0, 256, 4096, 1024, False, "bfloat16"),
    (32, 64, 128, 2048, 512, True, "float16"),
    (128, 0, 64, 2048, 512, True, "bfloat16"),
])
def test_dsa_gather_hip_vs_triton_parity(H, P, T, N, K, sinks, dt_name):
    """Live ROCm parity: `dsa_lat_gather_pf.hip` vs Triton `triton_dsa_gather.latent_attn`."""
    from kyojin_core.backends import triton_dsa_gather as G
    from kyojin_core.backends.rocm.kernels import dsa_lat_gather_pf as HK

    if not HK.covers_shape(H, 512 + P, 512, "cuda"):
        pytest.skip("dsa_lat_gather_pf library not available")
    dt = getattr(torch, dt_name)
    q_hm, pool, idx, cnt, scale, sk = _make_dsa_case(H, P, T, N, K, sinks, dt, seed=H * 7 + P + T)
    o_hip = HK.latent_attn(q_hm, pool, idx, cnt, scale, 512, sk)
    assert o_hip is not None and o_hip.shape == (H, T, 512) and not torch.isnan(o_hip).any()
    o_tri = G.latent_attn(q_hm, pool, idx, cnt, scale, 512, sk)
    assert o_tri.shape == (H, T, 512) and not torch.isnan(o_tri).any()
    tol = 5e-3 if dt == torch.bfloat16 else 1.5e-3
    rel = _rel_err(o_hip, o_tri)
    assert rel < tol, f"DSA H={H} P={P} T={T} K={K} {dt_name}: rel={rel:.5f}"


@pytest.mark.skipif(not _CUDA, reason="CUDA/ROCm GPU + triton required")
@pytest.mark.parametrize("n0,T,ratio,H,W,dt_name", [
    (0, 128, 128, 64, 128, "bfloat16"),
    (2048, 128, 128, 64, 128, "float16"),
])
def test_swa_triton_vs_fp64_gpu(n0, T, ratio, H, W, dt_name):
    from kyojin_core.backends import triton_swa_prefill as tsp

    dt = getattr(torch, dt_name)
    c = _make_swa_case(n0, T, ratio, H, 512, W, dt, sinks=True, seed=n0 + T)
    has_pool = c["pool"] is not None and c["pool"].shape[0] > 0 and bool(ratio)
    o_tri = tsp._triton_swa(c["q"], c["keys"], c["pool"], c["p"], c["kbase"], c["W"], c["ratio"], c["scale"], c["sinks"], has_pool, tsp.SWA_PREFILL)
    ref = _swa_ref_fp64(c)
    tol = 1e-2 if dt == torch.bfloat16 else 2e-3
    assert _rel_err(o_tri.cpu(), ref) < tol


@pytest.mark.skipif(not _HIP, reason="ROCm gfx11 GPU required")
@pytest.mark.parametrize("n0,T,ratio,H,W,dt_name", [
    (0, 256, 128, 64, 128, "bfloat16"),
    (8192, 512, 128, 64, 128, "bfloat16"),
    (8192, 256, 128, 64, 128, "float16"),
    (32768, 512, 128, 64, 128, "bfloat16"),
])
def test_swa_prefill_hip_vs_triton_parity(n0, T, ratio, H, W, dt_name):
    """Live ROCm parity: `triton_swa_prefill._hip_swa` (`dsa_lat_gather_pf.hip`) vs Triton `_swa_prefill_kernel`."""
    from kyojin_core.backends import triton_swa_prefill as tsp
    from kyojin_core.backends.rocm.kernels import dsa_lat_gather_pf as HK

    if not HK.covers_shape(H, 512, 512, "cuda"):
        pytest.skip("dsa_lat_gather_pf library not available")
    dt = getattr(torch, dt_name)
    c = _make_swa_case(n0, T, ratio, H, 512, W, dt, sinks=True, seed=n0 + T + H)
    has_pool = c["pool"] is not None and c["pool"].shape[0] > 0 and bool(ratio)
    o_hip = tsp._hip_swa(c["q"], c["keys"], c["pool"], c["p"], c["kbase"], c["W"], c["ratio"], c["scale"], c["sinks"], has_pool)
    assert o_hip is not None and o_hip.shape == (T, H, 512) and not torch.isnan(o_hip).any()
    o_tri = tsp._triton_swa(c["q"], c["keys"], c["pool"], c["p"], c["kbase"], c["W"], c["ratio"], c["scale"], c["sinks"], has_pool, tsp.SWA_PREFILL)
    assert o_tri.shape == (T, H, 512) and not torch.isnan(o_tri).any()
    tol = 1e-2 if dt == torch.bfloat16 else 2.5e-3
    rel = _rel_err(o_hip, o_tri)
    assert rel < tol, f"SWA n0={n0} T={T} H={H} {dt_name}: rel={rel:.5f}"


@pytest.mark.skipif(not _CUDA, reason="CUDA/ROCm GPU + triton required")
def test_dsa_and_swa_tuner_gpu_roundtrip(tmp_path):
    """End-to-end tune.core.Tuner run for `dsa_lat_gather_pf` and `swa_prefill` into an isolated store."""
    from kyojin_core.backends.torch_tune_hooks import TorchBackend

    be = TorchBackend("cuda")
    store = Store(be.validators(), dir=str(tmp_path), seed_dir="")
    tuner = Tuner(be, store=store, mode="first", reps=2, warm=1, rounds=1)

    op_dsa = DSO.make_dsa_lat_gather_pf_op("cuda", pool_len=512)
    kd = DSO.dsa_lat_gather_pf_key(64, 512, 512, 64, "float16", False, 128)
    assert tuner.pick(op_dsa, kd) in ("hip", "triton")
    assert "triton" in tuner.entries(op_dsa)[key_str(kd)]["ms"]

    op_swa = DSO.make_swa_prefill_op("cuda")
    ks = DSO.swa_prefill_key(64, 512, 128, 128, 64, "bfloat16", True, True)
    assert tuner.pick(op_swa, ks) in ("hip", "triton")
    assert "triton" in tuner.entries(op_swa)[key_str(ks)]["ms"]


# -------------------------------------------------------------------------------------- 1-hold ABBA benchmark helper
def abba_bench_dsa_swa_triton_vs_hip(
    dsa_cases: tuple[tuple[int, int, int, int, int, bool, str], ...] = (
        (64, 0, 256, 4096, 1024, False, "float16"),
        (64, 0, 1024, 8192, 2048, False, "bfloat16"),
        (32, 64, 512, 8192, 2048, True, "float16"),
    ),
    swa_cases: tuple[tuple[int, int, int, int, int, str], ...] = (
        (0, 1024, 128, 64, 128, "bfloat16"),
        (8192, 2048, 128, 64, 128, "bfloat16"),
        (32768, 2048, 128, 64, 128, "bfloat16"),
        (8192, 2048, 128, 64, 128, "float16"),
    ),
    warmup: int = 3,
    iters: int = 12,
    hold_reps: int = 1,
    print_table: bool = True,
) -> dict[str, list[dict]]:
    """1-hold gfx1151 ABBA benchmark comparing HIP WMMA (A) vs Triton (B) for DSA latent gather and SWA prefill.

    Per case runs A -> B -> B -> A (`hold_reps` brackets), checks output parity, and reports
    median latency (ms) for both arms plus `triton / hip` ratio.
    """
    if not _HIP:
        raise RuntimeError("abba_bench_dsa_swa_triton_vs_hip requires a ROCm GPU with torch + triton")
    from kyojin_core.backends import triton_dsa_gather as G
    from kyojin_core.backends import triton_swa_prefill as tsp
    from kyojin_core.backends.rocm.kernels import dsa_lat_gather_pf as HK

    if not HK.covers_shape(64, 512, 512, "cuda"):
        raise RuntimeError("dsa_lat_gather_pf library not available on this device")

    dsa_rows: list[dict] = []
    if print_table:
        hdr = f"[dsa_lat_gather_pf] {'H':>4s} {'P':>3s} {'T':>5s} {'K':>5s} {'dtype':>8s} {'hip_ms':>9s} {'tri_ms':>9s} {'tri/hip':>8s} {'rel_err':>9s}"
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)

    for H, P, T, N, K, sinks, dt_name in dsa_cases:
        dt = getattr(torch, dt_name)
        q_hm, pool, idx, cnt, scale, sk = _make_dsa_case(H, P, T, N, K, sinks, dt, seed=11)
        fn_hip = lambda: HK.latent_attn(q_hm, pool, idx, cnt, scale, 512, sk)
        fn_tri = lambda: G.latent_attn(q_hm, pool, idx, cnt, scale, 512, sk)
        o_hip, o_tri = fn_hip(), fn_tri()
        torch.cuda.synchronize()
        rel = _rel_err(o_hip, o_tri)
        max_abs = float((o_hip.float() - o_tri.float()).abs().max())
        a_ms, b_ms = [], []
        for _ in range(max(1, int(hold_reps))):
            a_ms.append(bench_ms(fn_hip, warmup, iters))
            b_ms.append(bench_ms(fn_tri, warmup, iters))
            b_ms.append(bench_ms(fn_tri, warmup, iters))
            a_ms.append(bench_ms(fn_hip, warmup, iters))
        hip_med, tri_med = float(statistics.median(a_ms)), float(statistics.median(b_ms))
        ratio = tri_med / max(hip_med, 1e-9)
        dsa_rows.append(
            {
                "H": H,
                "P": P,
                "T": T,
                "N": N,
                "K": K,
                "sinks": sinks,
                "dtype": dt_name,
                "hip_ms": hip_med,
                "triton_ms": tri_med,
                "ratio_tri_over_hip": ratio,
                "rel_err": rel,
                "max_abs_err": max_abs,
            }
        )
        if print_table:
            print(f"{'':20s}{H:4d} {P:3d} {T:5d} {K:5d} {dt_name:>8s} {hip_med:9.4f} {tri_med:9.4f} {ratio:8.2f}x {rel:9.2e}", flush=True)

    swa_rows: list[dict] = []
    if print_table:
        hdr = f"[swa_prefill]       {'n0':>6s} {'T':>5s} {'H':>4s} {'W':>4s} {'dtype':>8s} {'hip_ms':>9s} {'tri_ms':>9s} {'tri/hip':>8s} {'rel_err':>9s}"
        print("\n" + hdr, flush=True)
        print("-" * len(hdr), flush=True)

    for n0, T, ratio_p, H, W, dt_name in swa_cases:
        dt = getattr(torch, dt_name)
        c = _make_swa_case(n0, T, ratio_p, H, 512, W, dt, sinks=True, seed=13)
        has_pool = c["pool"] is not None and c["pool"].shape[0] > 0 and bool(ratio_p)
        fn_hip = lambda: tsp._hip_swa(c["q"], c["keys"], c["pool"], c["p"], c["kbase"], c["W"], c["ratio"], c["scale"], c["sinks"], has_pool)
        fn_tri = lambda: tsp._triton_swa(c["q"], c["keys"], c["pool"], c["p"], c["kbase"], c["W"], c["ratio"], c["scale"], c["sinks"], has_pool, tsp.SWA_PREFILL)
        o_hip, o_tri = fn_hip(), fn_tri()
        torch.cuda.synchronize()
        rel = _rel_err(o_hip, o_tri)
        max_abs = float((o_hip.float() - o_tri.float()).abs().max())
        a_ms, b_ms = [], []
        for _ in range(max(1, int(hold_reps))):
            a_ms.append(bench_ms(fn_hip, warmup, iters))
            b_ms.append(bench_ms(fn_tri, warmup, iters))
            b_ms.append(bench_ms(fn_tri, warmup, iters))
            a_ms.append(bench_ms(fn_hip, warmup, iters))
        hip_med, tri_med = float(statistics.median(a_ms)), float(statistics.median(b_ms))
        ratio = tri_med / max(hip_med, 1e-9)
        swa_rows.append(
            {
                "n0": n0,
                "T": T,
                "ratio": ratio_p,
                "H": H,
                "W": W,
                "dtype": dt_name,
                "hip_ms": hip_med,
                "triton_ms": tri_med,
                "ratio_tri_over_hip": ratio,
                "rel_err": rel,
                "max_abs_err": max_abs,
            }
        )
        if print_table:
            print(f"{'':20s}{n0:6d} {T:5d} {H:4d} {W:4d} {dt_name:>8s} {hip_med:9.4f} {tri_med:9.4f} {ratio:8.2f}x {rel:9.2e}", flush=True)

    return {"dsa_lat_gather_pf": dsa_rows, "swa_prefill": swa_rows}


if __name__ == "__main__":
    abba_bench_dsa_swa_triton_vs_hip()
