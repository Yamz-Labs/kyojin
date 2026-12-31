# SPDX-License-Identifier: MIT
"""MLA full-context decode parity (16-bit + Q8 KV) and tune.core Op contract tests.

Covers:
  1. Pure-CPU tests (run on Mac without torch or triton):
     - `mla_full_decode` Op registration via `kyojin_core.tune.core.Op` (`hip_wmma` vs `triton`)
     - Q8 scale-group layout & math contract matching `mla_dec_wmma.hip` and `kv/mla_q8.py`
     - `kpool_triton.py` kernel signature / fallback contract (no hard RuntimeError on Q8)
  2. Live GPU parity tests (CUDA + ROCm):
     - Triton `mla_full_decode` (T rows, 16-bit + Q8 KV) vs fp64 reference
     - ROCm `mla_dec_wmma.hip` vs Triton `mla_full_decode` (16-bit + Q8 KV) across real
       GLM (`H=64, DA=512, DR=0`) and DS41 (`H=128, DA=512, DR=64`) shapes for
       `kv_len in (1024, 8192, 32768)` and `B in (1, 4, 8)`
  3. 1-hold gfx1151 ABBA benchmark helper: `abba_bench_mla_dec_triton_vs_hip(...)`.
"""
from __future__ import annotations

import ast
import math
import pathlib
import statistics

import numpy as np
import pytest

from tests.backends.cuda_gate import bench_ms
from kyojin_core.backends import kpool_mla_op as MLO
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
def test_mla_full_decode_op_registration():
    op = MLO.MLA_FULL_DECODE_OP
    assert isinstance(op, Op)
    assert op.name == "mla_full_decode"
    assert op.version == MLO.MLA_FULL_DECODE_VERSION
    assert set(op.variants) == {"hip_wmma", "triton"}
    assert op.reference == "triton"
    assert isinstance(op.check, Close)
    assert op.margin == pytest.approx(0.03)
    k = MLO.mla_full_decode_key(1, 64, 512, 64, "torch.bfloat16", "q8")
    assert k == (1, 64, 512, 64, "bfloat16", "q8")
    assert key_str(k) == "1|64|512|64|bfloat16|q8"


def test_mla_full_decode_shape_support_matrix():
    # Valid GLM (H=64, DA=512, DR=0) and DS41 (H=128, DA=512, DR=64) in both 16-bit and Q8
    for H, da, dr in ((64, 512, 0), (128, 512, 64), (64, 512, 64), (32, 256, 128)):
        assert MLO.q8_shape_supported(H, da, dr)
        assert MLO.triton_shape_supported(H, da, dr, "q8")
        assert MLO.triton_shape_supported(H, da, dr, "bfloat16")
        assert MLO.hip_wmma_shape_supported(H, da, dr, "q8")
        assert MLO.hip_wmma_shape_supported(H, da, dr, "float16")
    # Invalid Q8 shapes rejected
    assert not MLO.q8_shape_supported(64, 512, 32)
    assert not MLO.q8_shape_supported(24, 512, 64)
    assert not MLO.q8_shape_supported(64, 384, 64)
    assert not MLO.triton_shape_supported(64, 512, 32, "q8")
    assert MLO.triton_shape_supported(64, 512, 32, "bfloat16")
    assert not MLO.hip_wmma_shape_supported(64, 128, 64, "q8")
    assert MLO.triton_shape_supported(64, 128, 64, "q8")
    # Op.applicable always offers triton for valid keys even on CPU hosts without ROCm
    op = MLO.make_mla_full_decode_op("cpu")
    k = MLO.mla_full_decode_key(4, 64, 512, 0, "bfloat16", "q8")
    assert "triton" in op.applicable(k)


def test_mla_full_decode_tuner_selection_cpu(tmp_path):
    """Verify tune.core.Tuner pick, margin hysteresis, validity rejection, and store persistence on CPU."""
    def ref_fn(x):
        return [v * 1.5 for v in x]

    def fast_fn(x):
        return [v * 1.5 + 1e-4 for v in x]

    def bad_fn(x):
        return [v * 9.0 for v in x]

    op = Op(
        name="mla_full_decode",
        version=MLO.MLA_FULL_DECODE_VERSION,
        variants={"triton": ref_fn, "hip_wmma": fast_fn},
        reference="triton",
        check=Close(2e-3, 1e-2),
        make_inputs=lambda key: ([0.1, -0.2, 0.3, 0.4],),
        margin=0.03,
    )
    times = {ref_fn: 2.0, fast_fn: 1.0}
    be = CpuBackend()
    store = Store(be.validators(), dir=str(tmp_path), seed_dir="")
    tuner = Tuner(be, store=store, mode="first", reps=1, warm=0, timer=lambda fn, inp: times[fn], rounds=1)
    k = MLO.mla_full_decode_key(1, 64, 512, 64, "bfloat16", "q8")
    assert tuner.pick(op, k) == "hip_wmma"
    ent = tuner.entries(op)[key_str(k)]
    assert ent["pick"] == "hip_wmma" and not ent["invalid"]

    # Reload from persisted store
    tuner2 = Tuner(be, store=store, mode="idle", reps=1, warm=0)
    assert tuner2.lookup(op, k, queue=False) == "hip_wmma"

    # Invalid variant is rejected and reference ("triton") is kept
    op_bad = Op(
        name="mla_full_decode_bad",
        version=1,
        variants={"triton": ref_fn, "hip_wmma": bad_fn},
        reference="triton",
        check=Close(2e-3, 1e-2),
        make_inputs=lambda key: ([0.1, -0.2, 0.3, 0.4],),
        margin=0.03,
    )
    tuner_bad = Tuner(be, store=store, mode="first", reps=1, warm=0, timer=lambda fn, inp: 0.1, rounds=1)
    assert tuner_bad.pick(op_bad, k) == "triton"
    assert tuner_bad.entries(op_bad)[key_str(k)]["invalid"]["hip_wmma"] == "check"


def _np_q8_quant(x: np.ndarray, da: int, dr: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy mirror of `kyojin_core/kv/mla_q8.py` and `_mla_kv_write_q8_kernel`."""
    n, d = x.shape
    assert d == da + dr
    ng = MLO.q8_num_groups(da, dr)
    codes = np.empty((n, d), dtype=np.int8)
    scales = np.empty((n, ng), dtype=np.float16)
    xf = x.astype(np.float32)
    for g in range(da // 64):
        a, b = g * 64, (g + 1) * 64
        seg = xf[:, a:b]
        s16 = np.maximum(np.max(np.abs(seg), axis=1) / 127.0, 1e-8).astype(np.float16)
        scales[:, g] = s16
        q = np.clip(np.round(seg / s16.astype(np.float32)[:, None]), -127.0, 127.0)
        codes[:, a:b] = q.astype(np.int8)
    if dr > 0:
        seg = xf[:, da:da + dr]
        s16 = np.maximum(np.max(np.abs(seg), axis=1) / 127.0, 1e-8).astype(np.float16)
        scales[:, da // 64] = s16
        q = np.clip(np.round(seg / s16.astype(np.float32)[:, None]), -127.0, 127.0)
        codes[:, da:da + dr] = q.astype(np.int8)
    return codes, scales


def _np_q8_dequant(codes: np.ndarray, scales: np.ndarray, da: int) -> np.ndarray:
    """Exact NumPy mirror of `mla_dec_wmma.hip::deq` and Triton Q8 dequant."""
    d = codes.shape[1]
    grp = np.array([MLO.q8_group_index(c, da) for c in range(d)], dtype=np.int64)
    return codes.astype(np.float32) * scales[:, grp].astype(np.float32)


@pytest.mark.parametrize("da,dr", [(512, 0), (512, 64), (512, 128), (256, 64)])
def test_q8_layout_and_math_contract_cpu(da, dr):
    assert MLO.q8_num_groups(da, dr) == da // 64 + (1 if dr > 0 else 0)
    # Every column maps to the exact group index used by mla_dec_wmma.hip and kpool_triton.py
    for col in range(da + dr):
        hip_grp = (col if col < da else da) // 64
        assert MLO.q8_group_index(col, da) == hip_grp
        assert 0 <= hip_grp < MLO.q8_num_groups(da, dr)
    # Quant/dequant roundtrip and attention score/value contract
    rng = np.random.default_rng(da + dr)
    n_kv, H = 96, 8
    k = (rng.standard_normal((n_kv, da + dr)) * 0.5).astype(np.float32)
    q = (rng.standard_normal((H, da + dr)) * 0.5).astype(np.float32)
    codes, scales = _np_q8_quant(k, da, dr)
    assert codes.dtype == np.int8 and scales.dtype == np.float16
    assert scales.shape == (n_kv, MLO.q8_num_groups(da, dr))
    k_deq = _np_q8_dequant(codes, scales, da)
    # Per-group max error <= 0.5 * scale (+ fp16 scale rounding)
    for g in range(da // 64):
        sl = slice(g * 64, (g + 1) * 64)
        err = np.max(np.abs(k[:, sl] - k_deq[:, sl]), axis=1)
        assert np.all(err <= scales[:, g].astype(np.float32) * 0.51 + 1e-6)
    # Attention output using dequantized Q8 KV matches fp32 unquantized attention closely
    sc = 1.0 / math.sqrt(da + dr)
    s_ref = (q @ k.T) * sc
    p_ref = np.exp(s_ref - np.max(s_ref, axis=-1, keepdims=True))
    p_ref /= np.sum(p_ref, axis=-1, keepdims=True)
    o_ref = p_ref @ k[:, :da]
    s_q8 = (q @ k_deq.T) * sc
    p_q8 = np.exp(s_q8 - np.max(s_q8, axis=-1, keepdims=True))
    p_q8 /= np.sum(p_q8, axis=-1, keepdims=True)
    o_q8 = p_q8 @ k_deq[:, :da]
    rel = np.linalg.norm(o_q8 - o_ref) / np.linalg.norm(o_ref)
    assert rel < 2.5e-2


def test_kpool_triton_q8_full_decode_ast_contract():
    """Verify the sparse (`_mla_dec_kernel`, with the row library's score) and full (`_latent_dec_kernel`) kernels carry Q8 dequant and the HIP path no RuntimeError trap."""
    src = (_REPO / "kyojin_core" / "backends" / "kpool_triton.py").read_text(encoding="utf-8")
    funcs = {n.name: n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
    fn = funcs["_mla_dec_kernel"]
    args = [a.arg for a in fn.args.args]
    assert "KS" in args and "sks" in args and "Q8" in args, args
    lib = (_REPO / "kyojin_core" / "backends" / "triton_row_ops.py").read_text(encoding="utf-8")
    rows = (_REPO / "kyojin_core" / "backends" / "triton_attn_rows.py").read_text(encoding="utf-8")
    full = next(n for n in ast.parse(rows).body if isinstance(n, ast.FunctionDef) and n.name == "_latent_dec_kernel")
    assert {"KS", "sks", "Q8"} <= {a.arg for a in full.args.args}
    assert "c0 // 64" in lib and "tl.arange(0, N)) // 64" in rows
    assert "RuntimeError" not in ast.get_source_segment(src, funcs["_mla_dec_hip"])
    # Zero KYOJIN_* env knobs in kpool_mla_op.py
    op_src = (_REPO / "kyojin_core" / "backends" / "kpool_mla_op.py").read_text(encoding="utf-8")
    assert "KYOJIN_" not in op_src


# -------------------------------------------------------------------------------------- GPU helpers & parity
def _ref_full_fp64(q, k_deq, pos, scale: float, da: int, sinks=None):
    outs = []
    for t in range(q.shape[0]):
        hi = int(pos[t]) + 1
        s = q[t].double() @ k_deq[:hi].double().t() * scale
        if sinks is not None:
            s = torch.cat([s, sinks.double()[:, None]], 1)
        outs.append(torch.softmax(s, -1)[:, :hi] @ k_deq[:hi, :da].double())
    return torch.stack(outs)


def _rel_err(a, b) -> float:
    af, bf = a.double(), b.double()
    denom = float(bf.norm())
    return float((af - bf).norm()) / max(denom, 1e-12)


def _make_gpu_case(B: int, H: int, da: int, dr: int, kv_len: int, dt, q8: bool, seed: int = 0, poison_tail: bool = True):
    from kyojin_core.kv import mla_q8 as MQ

    D = da + dr
    pad = 17 if poison_tail else 0
    g = torch.Generator(device="cuda").manual_seed(seed)
    k_raw = (torch.randn(kv_len + pad, D, device="cuda", generator=g) * 0.5).to(dt)
    q = (torch.randn(B, H, D, device="cuda", generator=g) * 0.5).to(dt)
    pos = torch.tensor([kv_len - 1 - min(t * 7, kv_len - 1) for t in range(B)], dtype=torch.int64, device="cuda")
    if q8:
        k_buf, ks = MQ.quant(k_raw, da, dr)
        if poison_tail:
            ks[kv_len:] = float("nan")
        k_deq = MQ.dequant(k_buf[:kv_len], ks[:kv_len], da, dr, dt)
    else:
        k_buf, ks = k_raw, None
        if poison_tail:
            k_buf[kv_len:] = float("nan")
        k_deq = k_raw[:kv_len]
    scale = 1.0 / math.sqrt(D)
    return q, k_buf, ks, k_deq, pos, scale


# GLM (H=64, DA=512, DR=0) and DS41 (H=128, DA=512, DR=64) shapes
_TRITON_GPU_CASES = [
    (1, 64, 512, 0, 1024, "bfloat16", False),
    (1, 64, 512, 0, 1024, "bfloat16", True),
    (4, 64, 512, 0, 8192, "float16", True),
    (1, 128, 512, 64, 1024, "bfloat16", True),
    (4, 128, 512, 64, 8192, "bfloat16", True),
    (8, 64, 512, 64, 8192, "float16", True),
    (1, 64, 512, 64, 40000, "float16", False),
    (2, 48, 256, 64, 1500, "float16", False),
    (1, 64, 512, 64, 40000, "float16", True),
    (1, 16, 512, 64, 70000, "bfloat16", False),
]


@pytest.mark.skipif(not _CUDA, reason="CUDA/ROCm GPU + triton required")
@pytest.mark.parametrize("q8", [False, True])
@pytest.mark.parametrize("kv_len", [1500, 9000, 20000])
def test_triton_mla_full_decode_verify_row_is_the_one_row_step(kv_len, q8):
    """8 rows in one launch: each row has the bits of the same row decoded alone"""
    from kyojin_core.backends import kpool_triton as KP

    q, k_buf, ks, _, pos, scale = _make_gpu_case(8, 64, 512, 64, kv_len, torch.float16, q8)
    many = KP._mla_full_triton(q, k_buf, pos, scale, None, 512, torch.float16, ks=ks)
    for t in range(8):
        assert torch.equal(many[t:t + 1], KP._mla_full_triton(q[t:t + 1], k_buf, pos[t:t + 1], scale, None, 512, torch.float16, ks=ks))


@pytest.mark.skipif(not _CUDA, reason="CUDA/ROCm GPU + triton required")
@pytest.mark.parametrize("B,H,da,dr,kv_len,dt_name,q8", _TRITON_GPU_CASES)
def test_triton_mla_full_decode_q8_vs_fp64(B, H, da, dr, kv_len, dt_name, q8):
    """Portable Triton full MLA decode (16-bit and Q8 KV, T=1 and T>1) matches fp64 ref on CUDA & ROCm."""
    from kyojin_core.backends import kpool_triton as KP

    dt = getattr(torch, dt_name)
    q, k_buf, ks, k_deq, pos, scale = _make_gpu_case(B, H, da, dr, kv_len, dt, q8, seed=B * 17 + H + kv_len)
    qc = KP._full_q(q, k_buf, ks)
    out = KP._mla_full_triton(qc, k_buf, pos, scale, None, da, dt, ks=ks)
    assert out.shape == (B, H, da) and out.dtype == dt and not torch.isnan(out).any()
    ref = _ref_full_fp64(q, k_deq, pos, scale, da)
    tol = 3.5e-3 if dt == torch.bfloat16 else 1e-3
    assert _rel_err(out, ref) < tol


# Full parity sweep: GLM (H=64, DA=512, DR=0) & DS41 (H=128, DA=512, DR=64) x kv_len=(1024, 8192, 32768) x B=(1, 4, 8)
_HIP_VS_TRITON_CASES = [
    (B, H, 512, dr, kv_len, dt_name, q8)
    for (H, dr) in ((64, 0), (128, 64))
    for kv_len in (1024, 8192, 32768)
    for B in (1, 4, 8)
    for dt_name, q8 in (("bfloat16", False), ("bfloat16", True), ("float16", True))
    if not (kv_len == 32768 and B == 8 and H == 128 and not q8)  # keep pytest wall time tight; ABBA covers full grid
]


@pytest.mark.skipif(not _HIP, reason="ROCm gfx11 GPU required")
@pytest.mark.parametrize("B,H,da,dr,kv_len,dt_name,q8", _HIP_VS_TRITON_CASES)
def test_hip_wmma_vs_triton_mla_full_decode_parity(B, H, da, dr, kv_len, dt_name, q8):
    """Live ROCm parity: mla_dec_wmma.hip vs Triton mla_full_decode (16-bit AND Q8 KV) on GLM/DS41 shapes."""
    from kyojin_core.backends import kpool_triton as KP
    from kyojin_core.backends.rocm.kernels import mla_dec_wmma as MW

    if MW._lib() is None:
        pytest.skip("mla_dec_wmma library not available")
    dt = getattr(torch, dt_name)
    q, k_buf, ks, _, pos, scale = _make_gpu_case(B, H, da, dr, kv_len, dt, q8, seed=B * 31 + H + kv_len + int(q8))
    qc = KP._full_q(q, k_buf, ks)
    o_hip = KP._mla_dec_hip(qc, k_buf, pos, scale, None, da, dt, ks=ks)
    assert o_hip is not None and o_hip.shape == (B, H, da) and not torch.isnan(o_hip).any()
    o_tri = KP._mla_full_triton(qc, k_buf, pos, scale, None, da, dt, ks=ks)
    assert o_tri.shape == (B, H, da) and not torch.isnan(o_tri).any()
    tol = 4e-3 if dt == torch.bfloat16 else 1.5e-3
    rel = _rel_err(o_hip, o_tri)
    assert rel < tol, f"B={B} H={H} DR={dr} kv={kv_len} {dt_name} q8={q8}: rel={rel:.5f}"


@pytest.mark.skipif(not _CUDA, reason="CUDA/ROCm GPU + triton required")
def test_mla_full_decode_tuner_gpu_roundtrip(tmp_path):
    """End-to-end tune.core.Tuner run on `mla_full_decode` Op with Q8 KV into an isolated store."""
    from kyojin_core.backends.torch_tune_hooks import TorchBackend

    be = TorchBackend("cuda")
    store = Store(be.validators(), dir=str(tmp_path), seed_dir="")
    op = MLO.make_mla_full_decode_op("cuda", kv_len=1024)
    tuner = Tuner(be, store=store, mode="first", reps=2, warm=1, rounds=1)
    k = MLO.mla_full_decode_key(1, 64, 512, 64, "bfloat16", "q8")
    pick = tuner.pick(op, k)
    assert pick in ("hip_wmma", "triton")
    ent = tuner.entries(op)[key_str(k)]
    assert "triton" in ent["ms"] and "triton" not in ent["invalid"]


# -------------------------------------------------------------------------------------- 1-hold ABBA benchmark helper
def abba_bench_mla_dec_triton_vs_hip(
    shapes: tuple[tuple[int, int, int], ...] = ((64, 512, 0), (128, 512, 64)),
    kv_lens: tuple[int, ...] = (1024, 8192, 32768),
    batches: tuple[int, ...] = (1, 4, 8),
    dtypes: tuple[str, ...] = ("bfloat16", "float16"),
    q8_modes: tuple[bool, ...] = (False, True),
    warmup: int = 5,
    iters: int = 20,
    hold_reps: int = 1,
    print_table: bool = True,
) -> list[dict]:
    """1-hold gfx1151 ABBA benchmark comparing `mla_dec_wmma.hip` (A) vs Triton `mla_full_decode` (B).

    Per case runs A -> B -> B -> A (`hold_reps` brackets), checks output parity, and reports
    median latency (ms) for both arms plus `triton / hip` ratio.
    """
    if not _HIP:
        raise RuntimeError("abba_bench_mla_dec_triton_vs_hip requires a ROCm GPU with torch + triton")
    from kyojin_core.backends import kpool_triton as KP
    from kyojin_core.backends.rocm.kernels import mla_dec_wmma as MW

    if MW._lib() is None:
        raise RuntimeError("mla_dec_wmma library not available on this device")

    rows: list[dict] = []
    if print_table:
        hdr = f"{'H':>4s} {'DA':>4s} {'DR':>3s} {'kv_len':>7s} {'B':>2s} {'dtype':>8s} {'kv':>4s} {'hip_ms':>9s} {'tri_ms':>9s} {'tri/hip':>8s} {'rel_err':>9s}"
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)

    for H, da, dr in shapes:
        for kv_len in kv_lens:
            for B in batches:
                for dt_name in dtypes:
                    dt = getattr(torch, dt_name)
                    for q8 in q8_modes:
                        q, k_buf, ks, _, pos, scale = _make_gpu_case(B, H, da, dr, kv_len, dt, q8, seed=7, poison_tail=False)
                        qc = KP._full_q(q, k_buf, ks)
                        fn_hip = lambda: KP._mla_dec_hip(qc, k_buf, pos, scale, None, da, dt, ks=ks)
                        fn_tri = lambda: KP._mla_full_triton(qc, k_buf, pos, scale, None, da, dt, ks=ks)
                        o_hip = fn_hip()
                        o_tri = fn_tri()
                        torch.cuda.synchronize()
                        rel = _rel_err(o_hip, o_tri)
                        max_abs = float((o_hip.float() - o_tri.float()).abs().max())
                        a_ms, b_ms = [], []
                        for _ in range(max(1, int(hold_reps))):
                            a_ms.append(bench_ms(fn_hip, warmup, iters))
                            b_ms.append(bench_ms(fn_tri, warmup, iters))
                            b_ms.append(bench_ms(fn_tri, warmup, iters))
                            a_ms.append(bench_ms(fn_hip, warmup, iters))
                        hip_med = float(statistics.median(a_ms))
                        tri_med = float(statistics.median(b_ms))
                        ratio = tri_med / max(hip_med, 1e-9)
                        rec = {
                            "H": H,
                            "DA": da,
                            "DR": dr,
                            "kv_len": kv_len,
                            "B": B,
                            "dtype": dt_name,
                            "q8": q8,
                            "hip_ms": hip_med,
                            "triton_ms": tri_med,
                            "ratio_tri_over_hip": ratio,
                            "rel_err": rel,
                            "max_abs_err": max_abs,
                        }
                        rows.append(rec)
                        if print_table:
                            kv_tag = "q8" if q8 else "16b"
                            print(
                                f"{H:4d} {da:4d} {dr:3d} {kv_len:7d} {B:2d} {dt_name:>8s} {kv_tag:>4s} "
                                f"{hip_med:9.4f} {tri_med:9.4f} {ratio:8.2f}x {rel:9.2e}",
                                flush=True,
                            )
    return rows


if __name__ == "__main__":
    abba_bench_mla_dec_triton_vs_hip()
