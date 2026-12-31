"""2nd-family proof for tools/mac_verify_bisect.py: tiny Qwen3 (dense GQA) and Qwen3-MoE graphs from the core builder, real MLXBackend + Stepper on mx.cpu.
Clean model: T=1 vs chunked shows no divergence, t1:t1 is bit-identical. A row-count dependent perturbation injected into ONE op is found at that op."""
import importlib.util
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
import qwen_tiny as Q  # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
spec_ = importlib.util.spec_from_file_location("mac_verify_bisect", os.path.join(HERE, "..", "..", "tools", "mac_verify_bisect.py"))
BI = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(BI)

FAM = [False, True]
ID = lambda moe: "qwen3moe" if moe else "qwen3"


@pytest.fixture(autouse=True)
def _fp32_stream(monkeypatch):
    """these tests pin the batch/row-count LOGIC on fp32 toy weights at fp32 tolerances: the 16-bit default residual stream (V1 numerics, 4df15fcc1) has an
    fp16 rounding floor between a gemv and a gemm that is not what they check"""
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")
IDS = [int(x) for x in np.random.default_rng(0).integers(0, Q.V, 40)]


class PerturbBE(MLXBackend):
    """linear / dense_mlp-free: the weight object `target` gets a relative error that exists only when the call has more than one row (what a T-dependent kernel does)"""
    target = None
    err = 0.0

    def linear(self, x, *, weight, bias=None):
        y = MLXBackend.linear(self, x, weight=weight, bias=bias)
        if self.err and weight is self.target and x.shape[0] > 1:
            y = y * (1 + self.err * mx.sin(mx.arange(x.shape[0], dtype=mx.float32)[:, None] * 1.7 + mx.arange(y.shape[1], dtype=mx.float32)[None] * 2.3 + 1))
        return y


def stepper(moe, target=None, err=0.0, compile=False):
    W = Q.weights(moe)
    be = PerturbBE()
    be.target, be.err = (W[target] if target else None), err
    g, _, w, ns = Q.make(moe, be, W)
    return Stepper(Executor(g, be, w, ns), chunk=7, compile=compile, max_rows=8)


def run(st, pairs, compile=False, center=20, win=30, level="sub", thr=1e-3):
    pr = BI.Probe(st, level, None, compile=compile)
    return BI.bisect_row(pr, IDS, center, win, pairs, thr, "logits", log=lambda *a, **k: None)


@pytest.mark.parametrize("moe", FAM, ids=ID)
def test_clean_model_has_no_gap(moe):
    win, reps = run(stepper(moe), ["t1:c5", "t1:t1", "c5:c5"])
    for k, r in reps.items():
        assert r["first_over_thr"] is None, (k, r["first_over_thr"])
        assert r["set_mismatch"]["total"] == 0 and r["logits"]["top1_agree"] == 1.0, k
    assert reps["t1:t1"]["worst5"][0]["rel"] == 0 and reps["c5:c5"]["worst5"][0]["rel"] == 0


@pytest.mark.parametrize("moe", FAM, ids=ID)
def test_row_count_dependent_error_found_at_its_op(moe):
    tgt = "blk.1.attn_output.weight"
    node = next(n.id for n in Q.make(moe)[0].nodes if n.weights.get("weight") == tgt)
    win, reps = run(stepper(moe, tgt, 0.3), ["t1:c5"])
    r = reps["t1:c5"]
    assert r["first_over_thr"] is not None
    assert r["refined"]["first_over_thr"]["op"] == node == "l1.o", r["refined"]["first_over_thr"]
    g0 = [g for g in r["groups"] if g["group"] == "l0"][0]
    assert g0["max_rel"] < 1e-5                                                 # layer 0 (before the injected op) is exact
