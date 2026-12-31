# SPDX-License-Identifier: MIT
"""Gathered sparse QSA prefill attention (`qsa_prefill`):
- CPU unit tests for `kyojin_core.tune.core.Op` variant registration, fallback behavior, and input contract (no torch/triton needed).
- Live GPU parity tests comparing `.hip` (`qsa_pf_wmma.hip`) vs Triton (`triton_qsa_prefill.py`) via the unified `BlockRows` adapter
  across real QSA shapes (16/2 and 24/2 heads, hd=256, r=4, block_topk=512, dense+sparse boundary, local & random selection).
- 1-hold gfx1151 ABBA benchmark helper (`abba_bench_qsa_triton_vs_hip`, runnable via `python -m tests.backends.test_qsa_prefill_parity`).
"""
from __future__ import annotations

import argparse
import math
import statistics

import pytest

from kyojin_core.backends import triton_qsa_op as QOP
from kyojin_core.graph.qsa_allow import RowIndexAllow, rows_from_topk
from kyojin_core.tune.core import Close, CpuBackend, Op, Store, Tuner


class _FakeBackend(CpuBackend):
    def __init__(self, arch: str = "gfx1151"):
        self._arch = arch

    def validators(self) -> dict:
        return {"backend": "cpu", "arch": self._arch, "runtime": "test"}


def _gpu_qsa_hip_ready() -> bool:
    try:
        import torch
        import triton  # noqa: F401
        if not (torch.cuda.is_available() and getattr(torch.version, "hip", None)):
            return False
        from kyojin_core.backends.rocm.kernels import qsa_pf_wmma as hq
        return hq._lib() is not None
    except Exception:
        return False


def _parity_metrics(a, b) -> tuple[float, float, float]:
    """Return `(max_abs_diff, min_row_cosine, max_row_kl)` between two `[T, H, hd]` outputs."""
    import torch
    af, bf = a.float(), b.float()
    max_abs = float((af - bf).abs().max().item())
    a_flat = af.reshape(-1, af.shape[-1])
    b_flat = bf.reshape(-1, bf.shape[-1])
    cos = torch.nn.functional.cosine_similarity(a_flat, b_flat, dim=-1, eps=1e-8)
    min_cos = float(cos.min().item())
    pa = torch.softmax(a_flat, dim=-1).clamp_min(1e-8)
    pb = torch.softmax(b_flat, dim=-1).clamp_min(1e-8)
    kl_ab = (pa * (pa.log() - pb.log())).sum(dim=-1)
    kl_ba = (pb * (pb.log() - pa.log())).sum(dim=-1)
    max_kl = float((0.5 * (kl_ab + kl_ba)).max().item())
    return max_abs, min_cos, max_kl


# ------------------------------------------------------------------------------------------------ CPU unit tests
def test_op_registration_and_variants():
    op = QOP.make_op(
        device="cpu",
        triton_fn=lambda *a: [1.0, 2.0],
        hip_fn=lambda *a: [1.0, 2.0],
        triton_available=lambda: True,
        hip_available=lambda: True,
        make_inputs_fn=lambda key: (key,),
    )
    assert isinstance(op, Op)
    assert op.name == QOP.OP_NAME == "qsa_prefill"
    assert op.version == QOP.OP_VERSION >= 1
    assert set(op.variants) == {"triton", "hip"}
    assert op.reference == "triton"
    assert isinstance(op.check, Close)
    assert op.margin == pytest.approx(QOP.DEFAULT_MARGIN)


def test_op_supports_shape_contract():
    op_both = QOP.make_op(
        device="cpu",
        triton_available=lambda: True,
        hip_available=lambda: True,
        make_inputs_fn=lambda k: (k,),
    )
    op_no_hip = QOP.make_op(
        device="cpu",
        triton_available=lambda: True,
        hip_available=lambda: False,
        make_inputs_fn=lambda k: (k,),
    )

    # HIP-covered shapes: T>=64, n_kv=2, hd=256, 4<=n_head<=24 even, r=4, block_topk<=512
    for n_head, btk in ((16, 512), (24, 512), (8, 256), (4, 64)):
        k = QOP.key_of(256, 8192, n_head, 2, 256, 4, btk)
        assert op_both.applicable(k) == ["triton", "hip"]
        assert op_no_hip.applicable(k) == ["triton"]

    # Shapes outside HIP contract (Triton still covers)
    for key_tri_only in (
        QOP.key_of(256, 8192, 16, 2, 128, 4, 512),     # hd=128 != 256
        QOP.key_of(256, 8192, 32, 4, 256, 4, 512),     # n_kv=4 != 2
        QOP.key_of(256, 8192, 32, 2, 256, 4, 512),     # group=16 > 12
        QOP.key_of(256, 8192, 16, 2, 256, 8, 512),     # r=8 != 4
        QOP.key_of(256, 8192, 16, 2, 256, 4, 1024),    # block_topk > 512 (exceeds KPAD=2080)
    ):
        assert op_both.applicable(key_tri_only) == ["triton"]

    # Short T < 64 fails hip_shape_ok even though bucket_len floors at 64
    assert not QOP.hip_shape_ok(32, 16, 2, 256, 4, 512)
    assert QOP.hip_shape_ok(64, 16, 2, 256, 4, 512)


def test_key_bucketing():
    assert QOP.bucket_len(1, 64) == 64
    assert QOP.bucket_len(64, 64) == 64
    assert QOP.bucket_len(65, 64) == 128
    assert QOP.bucket_len(2048, 64) == 2048
    assert QOP.key_of(300, 5000, 16, 2, 256, 4, 512) == (512, 8192, 16, 2, 256, 4, 512)


def test_input_contract_validation():
    assert QOP.validate_inputs(
        (256, 16, 256), (2, 8192, 256), (2, 8192, 256), (256, 512), (256,),
        P=2048, r=4, block_topk=512,
    ) == (256, 8192, 16, 2, 256, 512)

    with pytest.raises(ValueError, match="q must be 3D"):
        QOP.validate_inputs((256, 16 * 256), (2, 8192, 256), (2, 8192, 256), (256, 512), (256,), P=2048, r=4, block_topk=512)
    with pytest.raises(ValueError, match="K and V must be matching"):
        QOP.validate_inputs((256, 16, 256), (2, 8192, 256), (2, 4096, 256), (256, 512), (256,), P=2048, r=4, block_topk=512)
    with pytest.raises(ValueError, match="invalid GQA dims"):
        QOP.validate_inputs((256, 15, 256), (2, 8192, 256), (2, 8192, 256), (256, 512), (256,), P=2048, r=4, block_topk=512)
    with pytest.raises(ValueError, match="head_dim mismatch"):
        QOP.validate_inputs((256, 16, 256), (2, 8192, 128), (2, 8192, 128), (256, 512), (256,), P=2048, r=4, block_topk=512)
    with pytest.raises(ValueError, match="top_b must be"):
        QOP.validate_inputs((256, 16, 256), (2, 8192, 256), (2, 8192, 256), (128, 512), (256,), P=2048, r=4, block_topk=512)
    with pytest.raises(ValueError, match="q_ends must be"):
        QOP.validate_inputs((256, 16, 256), (2, 8192, 256), (2, 8192, 256), (256, 512), (128,), P=2048, r=4, block_topk=512)
    with pytest.raises(ValueError, match="invalid block config"):
        QOP.validate_inputs((256, 16, 256), (2, 8192, 256), (2, 8192, 256), (256, 512), (256,), P=2048, r=0, block_topk=512)


def test_dispatch_fallback_and_tuner_selection(tmp_path, monkeypatch):

    def _mk(sub: str, times: dict[str, float], *, hip_bad: bool = False, hip_boom: bool = False, mode: str = "idle"):
        def triton_fn(x):
            return [x, 2.0 * x]
        triton_fn.variant = "triton"

        def hip_fn(x):
            if hip_boom:
                raise RuntimeError("qsa_pf_launch failed")
            return [x, 2.0 * x + (100.0 if hip_bad else 0.0)]
        hip_fn.variant = "hip"

        op = QOP.make_op(
            device="cpu",
            triton_fn=triton_fn,
            hip_fn=hip_fn,
            triton_available=lambda: True,
            hip_available=lambda: True,
            make_inputs_fn=lambda key: (float(key[0]),),
        )
        be = _FakeBackend()
        st = Store(be.validators(), dir=str(tmp_path / f"u_{sub}"), seed_dir=str(tmp_path / f"s_{sub}"))
        tu = Tuner(be, st, mode=mode, timer=lambda fn, inp: times[fn.variant])
        return op, tu

    # 1. Both covered + unmeasured -> keeps existing ROCm default ("hip") and queues for idle
    op, tu = _mk("a", {"triton": 1.0, "hip": 1.8})
    assert QOP.choose_variant("cpu", 1024, 8192, 16, 2, 256, 4, 512, triton_ok=True, hip_ok=True, tuner=tu, op=op) == "hip"
    assert tu.pending() == 1
    assert tu.idle(10.0) == 1
    # After idle finds Triton faster, dispatch switches to "triton"
    assert QOP.choose_variant("cpu", 1024, 8192, 16, 2, 256, 4, 512, triton_ok=True, hip_ok=True, tuner=tu, op=op) == "triton"

    # 2. When HIP beats Triton by > 3% margin, HIP wins
    op2, tu2 = _mk("b", {"triton": 2.0, "hip": 1.1}, mode="first")
    assert QOP.choose_variant("cpu", 1024, 8192, 24, 2, 256, 4, 512, triton_ok=True, hip_ok=True, tuner=tu2, op=op2) == "hip"


    # 4. CUDA (hip_ok=False) bypasses tuner completely (0 queued keys)
    op3, tu3 = _mk("c", {"triton": 1.0, "hip": 0.5})
    assert QOP.choose_variant("cpu", 1024, 8192, 16, 2, 256, 4, 512, triton_ok=True, hip_ok=False, tuner=tu3, op=op3) == "triton"
    assert tu3.pending() == 0

    # 5. Invalid or crashing HIP variant rejected in favor of Triton
    op_bad, tu_bad = _mk("d", {"triton": 2.0, "hip": 0.5}, hip_bad=True)
    ent_bad = tu_bad.tune(op_bad, QOP.key_of(256, 4096, 16, 2, 256, 4, 512))
    assert ent_bad["pick"] == "triton" and ent_bad["invalid"] == {"hip": "check"}

    op_boom, tu_boom = _mk("e", {"triton": 2.0, "hip": 0.5}, hip_boom=True)
    ent_boom = tu_boom.tune(op_boom, QOP.key_of(256, 4096, 16, 2, 256, 4, 512))
    assert ent_boom["pick"] == "triton" and ent_boom["invalid"]["hip"].startswith("RuntimeError")


# ------------------------------------------------------------------------------------------------ Live GPU parity tests
def _make_qsa_case(T: int, n0: int, n_head: int, n_kv: int, head_dim: int, r: int, block_topk: int, seed: int, *, local: bool = True, q_dtype: str = "float16"):
    import torch
    from kyojin_core.backends.torch_block_ops import TorchBlockOps
    from kyojin_core.graph.qsa_allow import BlockRows

    need = n0 + T
    P = need // r
    g = torch.Generator(device="cpu").manual_seed(seed)
    dt = getattr(torch, q_dtype)
    q = (torch.randn(T, n_head, head_dim, generator=g) * 0.5).to(device="cuda", dtype=dt)
    K = (torch.randn(n_kv, need + 64, head_dim, generator=g) * 0.5).to(device="cuda", dtype=torch.float16)
    V = (torch.randn(n_kv, need + 64, head_dim, generator=g) * 0.5).to(device="cuda", dtype=torch.float16)
    q_ends = torch.arange(n0 + 1, need + 1, device="cuda", dtype=torch.long)
    if local:
        base = torch.rand(P, generator=g)
        sc = (base[None, :] + 0.05 * torch.rand(T, P, generator=g)).to(device="cuda")
    else:
        sc = torch.rand(T, P, generator=g).to(device="cuda")
    cc = ((q_ends - 1) // r)[:, None]
    sc = sc.masked_fill(torch.arange(P, device="cuda")[None, :] >= cc, -math.inf)
    top_b = sc.topk(min(block_topk, P), dim=1).indices
    return q, K, V, BlockRows(TorchBlockOps("cuda"), top_b, q_ends, P, r, block_topk), need


GPU_PARITY_CASES = [
    # (T, n0, n_head, n_kv, head_dim, r, block_topk, local, q_dtype)
    # fn / q35-class 16/2 heads (padded to 24 in HIP, native G=8 in Triton)
    (256, 3840, 16, 2, 256, 4, 512, True, "float16"),
    (256, 1900, 16, 2, 256, 4, 512, True, "bfloat16"),   # crosses dense -> sparse boundary (cc <= 512 -> > 512)
    (256, 3840, 16, 2, 256, 4, 512, False, "float16"),   # worst-case disjoint union
    (1024, 7168, 16, 2, 256, 4, 512, True, "float16"),
    # native 24/2 heads (full 12-head group in HIP, G=12 in Triton)
    (256, 3840, 24, 2, 256, 4, 512, True, "float16"),
    (256, 3840, 24, 2, 256, 4, 512, False, "bfloat16"),
    (1024, 7168, 24, 2, 256, 4, 512, True, "float16"),
    # smaller group (8/2) and sub-max block_topk (256)
    (129, 4000, 8, 2, 256, 4, 256, True, "float16"),
    # long contexts: union bitmap near its LDS capacity (~417K-token cache) and past it (sorted union)
    (64, 417000, 24, 2, 256, 4, 512, False, "float16"),
    (64, 450000, 16, 2, 256, 4, 512, False, "float16"),
]


@pytest.mark.skipif(not _gpu_qsa_hip_ready(), reason="ROCm gfx11 GPU + Triton + qsa_pf_wmma.hip")
@pytest.mark.parametrize("T,n0,n_head,n_kv,head_dim,r,btk,local,q_dtype", GPU_PARITY_CASES)
def test_gpu_qsa_hip_vs_triton_parity(T, n0, n_head, n_kv, head_dim, r, btk, local, q_dtype):
    import torch
    from kyojin_core.backends import triton_qsa_prefill as QP
    from kyojin_core.backends.rocm.kernels import qsa_pf_wmma as HQ

    q, K, V, allow, need = _make_qsa_case(
        T, n0, n_head, n_kv, head_dim, r, btk,
        seed=T * 13 + n0 + n_head * 7 + int(local),
        local=local,
        q_dtype=q_dtype,
    )
    assert QP.covers(q.shape, n_head, n_kv, head_dim, K, V, allow)
    assert HQ.covers(n_head, n_kv, head_dim, K, q.device)

    # Mask equivalence between BlockRows and lazily adapted RowIndexAllow
    row_allow = allow.token_rows()
    assert torch.equal(row_allow.to_dense_mask(need), allow.to_dense_mask(need))

    scale = head_dim ** -0.5
    out_tri = QP.prefill(q, K, V, allow, scale)
    out_hip = HQ.prefill(q.half().contiguous(), K, V, row_allow, scale)

    assert out_hip.shape == out_tri.shape == (T, n_head, head_dim)
    assert out_hip.dtype == out_tri.dtype == torch.float16
    assert torch.isfinite(out_hip).all() and torch.isfinite(out_tri).all()

    max_abs, min_cos, max_kl = _parity_metrics(out_hip, out_tri)
    assert max_abs < 4e-3, f"max_abs={max_abs:.3e} (T={T} n0={n0} {n_head}/{n_kv} local={local} {q_dtype})"
    assert min_cos > 0.9999, f"min_cos={min_cos:.6f} (T={T} n0={n0} {n_head}/{n_kv} local={local} {q_dtype})"
    assert max_kl < 1e-4, f"max_kl={max_kl:.3e} (T={T} n0={n0} {n_head}/{n_kv} local={local} {q_dtype})"


@pytest.mark.skipif(not _gpu_qsa_hip_ready(), reason="ROCm gfx11 GPU + Triton + qsa_pf_wmma.hip")
@pytest.mark.parametrize("T,n0,local", [(256, 3840, False), (257, 1900, True), (7, 100, True), (130, 0, True)])
def test_gpu_qsa_hip_union_paths_bitwise(T, n0, local):
    """The union is built from an LDS bitmap for caches up to ~417K tokens and sorted past that: both must give the same output bits."""
    import torch
    from kyojin_core.backends.rocm.kernels import qsa_pf_wmma as HQ

    q, K, V, allow, need = _make_qsa_case(T, n0, 24, 2, 256, 4, 512, seed=T + n0, local=local)
    row_allow = allow.token_rows()
    big = 450_000
    Kb = torch.zeros((2, big, 256), dtype=torch.float16, device="cuda")
    Vb = torch.zeros_like(Kb)
    Kb[:, : K.shape[1]] = K
    Vb[:, : V.shape[1]] = V
    q16 = q.half().contiguous()
    out_bitmap = HQ.prefill(q16, K, V, row_allow, 256 ** -0.5)
    out_sorted = HQ.prefill(q16, Kb, Vb, row_allow, 256 ** -0.5)
    assert torch.isfinite(out_bitmap).all()
    assert torch.equal(out_bitmap, out_sorted)


@pytest.mark.skipif(not _gpu_qsa_hip_ready(), reason="ROCm gfx11 GPU + Triton + qsa_pf_wmma.hip")
def test_gpu_qsa_tuner_end_to_end(tmp_path):
    from kyojin_core.backends.torch_tune_hooks import TorchBackend

    be = TorchBackend("cuda")
    st = Store(be.validators(), dir=str(tmp_path / "u"), seed_dir="")
    tu = Tuner(be, st, mode="first", reps=2, warm=1, rounds=2)
    op = QOP.make_op("cuda")
    key = QOP.key_of(256, 4096, 16, 2, 256, 4, 512)
    ent = tu.tune(op, key)
    assert ent["pick"] in ("triton", "hip")
    assert set(ent["ms"]) == {"triton", "hip"}
    assert not ent["invalid"]


# ------------------------------------------------------------------------------------------------ 1-hold gfx1151 ABBA bench
DEFAULT_ABBA_SHAPES = (
    # (label, T, ctx, n_head, n_kv, head_dim, r, block_topk, local)
    ("fn_16x2_T256_8K_loc", 256, 8192, 16, 2, 256, 4, 512, True),
    ("fn_16x2_T1024_8K_loc", 1024, 8192, 16, 2, 256, 4, 512, True),
    ("fn_16x2_T2048_8K_loc", 2048, 8192, 16, 2, 256, 4, 512, True),
    ("fn_16x2_T2048_32K_loc", 2048, 32768, 16, 2, 256, 4, 512, True),
    ("fn_16x2_T1024_8K_rnd", 1024, 8192, 16, 2, 256, 4, 512, False),
    ("qsa_24x2_T1024_8K_loc", 1024, 8192, 24, 2, 256, 4, 512, True),
    ("qsa_24x2_T2048_8K_loc", 2048, 8192, 24, 2, 256, 4, 512, True),
    ("qsa_24x2_T2048_32K_loc", 2048, 32768, 24, 2, 256, 4, 512, True),
)


def abba_bench_qsa_triton_vs_hip(shapes=None, *, iters: int = 5, rounds: int = 3, warmup: int = 2) -> list[dict]:
    """1-hold interleaved ABBA microbench of Triton `triton_qsa_prefill` (A) vs `.hip` `qsa_pf_wmma` (B) on gfx1151.

    A = `triton_qsa_prefill.prefill` (includes `union_blocks`).
    B = `rows_from_topk` + `qsa_pf_wmma.prefill` (apples-to-apples E2E from `BlockRows`).
    Also reports `hip_kern` (pre-built `RowIndexAllow`) and `tri_union` breakdown, plus parity metrics.
    """
    import torch
    from kyojin_core.backends import triton_qsa_prefill as QP
    from kyojin_core.backends.rocm.kernels import qsa_pf_wmma as HQ

    assert torch.cuda.is_available() and getattr(torch.version, "hip", None), "requires ROCm GPU"
    assert HQ._lib() is not None, "qsa_pf_wmma.hip library failed to load"

    def _time_ms(fn) -> float:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / iters

    results: list[dict] = []
    hdr = (
        f"{'shape':24s} {'tri_e2e':>9s} {'hip_e2e':>9s} {'tri/hip':>8s} "
        f"{'hip_krn':>9s} {'tri_uni':>9s} {'max_abs':>9s} {'min_cos':>9s} {'verdict':>12s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for (label, T, ctx, n_head, n_kv, hd, r, btk, local) in (shapes or DEFAULT_ABBA_SHAPES):
        n0 = ctx - T
        q, K, V, allow, _ = _make_qsa_case(
            T, n0, n_head, n_kv, hd, r, btk,
            seed=T * 19 + ctx + n_head * 3 + int(local),
            local=local,
            q_dtype="float16",
        )
        scale = hd ** -0.5
        q16 = q.half().contiguous()
        row_pre = RowIndexAllow(rows_from_topk(allow.top_b, allow.q_ends, allow.r, allow.block_topk))

        def run_tri():
            return QP.prefill(q16, K, V, allow, scale)

        def run_hip_e2e():
            ra = RowIndexAllow(rows_from_topk(allow.top_b, allow.q_ends, allow.r, allow.block_topk))
            return HQ.prefill(q16, K, V, ra, scale)

        def run_hip_kern():
            return HQ.prefill(q16, K, V, row_pre, scale)

        out_tri = run_tri()
        out_hip = run_hip_e2e()
        for _ in range(max(0, warmup - 1)):
            run_tri()
            run_hip_e2e()
        torch.cuda.synchronize()
        max_abs, min_cos, max_kl = _parity_metrics(out_hip, out_tri)

        tri_runs: list[float] = []
        hip_runs: list[float] = []
        for _ in range(rounds):
            tri_runs.append(_time_ms(run_tri))
            hip_runs.append(_time_ms(run_hip_e2e))
            hip_runs.append(_time_ms(run_hip_e2e))
            tri_runs.append(_time_ms(run_tri))

        hip_kern_ms = _time_ms(run_hip_kern)
        rows_cfg = QP._cfg(hd, n_head // n_kv, r)[0]
        tri_uni_ms = _time_ms(lambda: QP.union_blocks(allow, rows_cfg))

        tri_med = statistics.median(tri_runs)
        hip_med = statistics.median(hip_runs)
        ratio = tri_med / hip_med if hip_med > 0 else 0.0
        verdict = "KEEP_HIP" if ratio > 1.03 else "TRITON_WINS"
        row = {
            "label": label, "T": T, "ctx": ctx, "n_head": n_head, "n_kv": n_kv, "local": local,
            "tri_e2e_med_ms": round(tri_med, 4), "hip_e2e_med_ms": round(hip_med, 4),
            "tri_e2e_min_ms": round(min(tri_runs), 4), "hip_e2e_min_ms": round(min(hip_runs), 4),
            "hip_kern_ms": round(hip_kern_ms, 4), "tri_union_ms": round(tri_uni_ms, 4),
            "speedup_hip_vs_tri": round(ratio, 3),
            "max_abs": max_abs, "min_cos": min_cos, "max_kl": max_kl, "verdict": verdict,
        }
        results.append(row)
        print(
            f"{label:24s} {tri_med:8.3f}ms {hip_med:8.3f}ms {ratio:7.2f}x "
            f"{hip_kern_ms:8.3f}ms {tri_uni_ms:8.3f}ms {max_abs:9.2e} {min_cos:9.6f} {verdict:>12s}"
        )
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="1-hold ABBA bench: Triton triton_qsa_prefill vs .hip qsa_pf_wmma on gfx1151")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ns = ap.parse_args()
    abba_bench_qsa_triton_vs_hip(iters=ns.iters, rounds=ns.rounds, warmup=ns.warmup)
