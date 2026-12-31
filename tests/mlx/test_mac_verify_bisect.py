"""CPU smoke of tools/mac_verify_bisect.py on a toy graph run by the real Executor + Stepper: embed -> running-mean attention -> linear -> router top-k -> expert mix -> head.
The toy backend can inject a chunk-only relative error into one linear (l1.lin) and run-to-run noise: the bisect must name that node."""
import importlib.util
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph import spec  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402
from kyojin_core.graph.spec import Graph, Node  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
spec_ = importlib.util.spec_from_file_location("mac_verify_bisect", os.path.join(HERE, "..", "..", "tools", "mac_verify_bisect.py"))
BI = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(BI)

V, D, E, K = 16, 8, 8, 2


@pytest.fixture(autouse=True)
def toy_block():
    spec.CATALOG["toy_mix"] = spec.BlockSpec("toy_mix", "sum_k w_k table[sel_k]", (), ("table",), "", 1)
    yield
    spec.CATALOG.pop("toy_mix", None)


class ToyBE:
    def __init__(self, chunk_err=0.0, noise=0.0):
        self.chunk_err, self.noise = chunk_err, noise

    def embed(self, tok, *, norm_eps, table, norm=None):
        return table[tok]

    def attn_gqa(self, x, *, state, **kw):
        cs = state["s"] + mx.cumsum(x, 0) if "s" in state else mx.cumsum(x, 0)
        n = (state["n"] if "n" in state else mx.array(0.0)) + mx.arange(1, x.shape[0] + 1, dtype=mx.float32)
        state["s"], state["n"] = cs[-1], n[-1]
        return cs / n[:, None]

    def add(self, a, b):
        return a + b

    def linear(self, x, *, weight, bias=None):
        y = x @ weight.T
        if x.shape[0] > 1 and self.chunk_err and getattr(self, "_err_on", False):
            y = y * (1 + self.chunk_err * mx.sin(mx.arange(x.shape[0], dtype=mx.float32)[:, None] * 1.7 + mx.arange(y.shape[1], dtype=mx.float32)[None] * 2.3 + 1))
        if self.noise and getattr(self, "_err_on", False):
            y = y * (1 + self.noise * mx.random.normal(y.shape))
        return y

    def moe_route(self, x, *, top_k, score, norm, router, bias=None, scale=None):
        sc = mx.sigmoid(x @ router.T)
        sel = mx.argsort(-sc, axis=-1)[..., :top_k]
        w = mx.take_along_axis(sc, sel, -1)
        return sel.astype(mx.int32), w / w.sum(-1, keepdims=True)

    def toy_mix(self, x, sel, w, *, table):
        return (table[sel] * w[..., None]).sum(1) * x

    def row_select(self, x, rows):
        return x if rows == "all" else x[-1:]

    def lm_head(self, x, *, vocab, softcap, weight):
        return x @ weight.T


def make_stepper(chunk_err=0.0, noise=0.0, compile=True):
    r = np.random.default_rng(3)
    Wt = {"emb": r.normal(size=(V, D)), "w": r.normal(size=(D, D)) / 2, "router": r.normal(size=(E, D)) * 0.3, "table": r.normal(size=(E, D)), "head": r.normal(size=(V, D))}
    Wt = {k: mx.array(v.astype(np.float32)) for k, v in Wt.items()}
    N = lambda i, b, ins, outs, p=None, w=None, st="": Node(i, b, tuple(ins), tuple(outs), p or {}, w or {}, st, {})
    nodes = [N("embed", "embed", ["tokens"], ["e"], {"norm_eps": 0.0}, {"table": "emb"}),
             N("l0.attn", "attn_gqa", ["e"], ["l0.a"], {"n_head": 1, "n_kv": 1, "head_dim": D, "window": 0}, {}, "kv0"),
             N("l0.res", "add", ["e", "l0.a"], ["l0.out"]),
             N("l1.lin", "linear", ["l0.out"], ["l1.h"], {}, {"weight": "w"}),
             N("l1.route", "moe_route", ["l1.h"], ["l1.sel", "l1.w"], {"top_k": K, "score": "sigmoid", "norm": True}, {"router": "router"}),
             N("l1.mix", "toy_mix", ["l1.h", "l1.sel", "l1.w"], ["l1.m"], {}, {"table": "table"}),
             N("l1.res", "add", ["l0.out", "l1.m"], ["l1.out"]),
             N("head_rows", "row_select", ["l1.out", "head_rows"], ["xr"]),
             N("head", "lm_head", ["xr"], ["logits"], {"vocab": V, "softcap": 0.0}, {"weight": "head"})]
    g = Graph("toy", {}, ("tokens", "pos", "head_rows"), ("logits",), nodes, {"kv0": {"kind": "kv"}})
    be = ToyBE(chunk_err, noise)
    ex = Executor(g, be, lambda n: Wt[n], lambda s, sp: {})
    be._err_on = False
    orig = be.linear

    def linear(x, *, weight, bias=None):                         # the error is injected in l1.lin only (the other linear-free graph has no other user)
        be._err_on = True
        return orig(x, weight=weight, bias=bias)
    be.linear = linear
    return Stepper(ex, chunk=7, compile=compile, max_rows=8)


IDS = [int(x) for x in np.random.default_rng(0).integers(0, V, 60)]


def run(st, pairs, compile=True, center=30, win=48, level="sub", thr=1e-3):
    pr = BI.Probe(st, level, None, compile=compile)
    return BI.bisect_row(pr, IDS, center, win, pairs, thr, "logits", log=lambda *a, **k: None)


def test_align_window():
    lo, hi = BI.align_window(27, 35, 60, [5, 64])
    assert lo == 1 and hi == 60                                   # chunk 64 spans the whole body
    lo, hi = BI.align_window(27, 35, 60, [5])
    assert (lo - 1) % 5 == 0 and (hi - 1) % 5 == 0 and lo <= 27 and hi >= 35


@pytest.mark.parametrize("compile", [True, False])
def test_clean_toy_has_no_gap(compile):
    st = make_stepper(compile=compile)
    win, reps = run(st, ["t1:c5", "t1:t1", "c5:c5"], compile)
    for k, r in reps.items():
        assert r["first_over_thr"] is None, (k, r["first_over_thr"])
        assert r["set_mismatch"]["total"] == 0 and r["logits"]["top1_agree"] == 1.0, k
    assert reps["t1:t1"]["worst5"][0]["rel"] == 0 and reps["c5:c5"]["worst5"][0]["rel"] == 0         # bit-identical reruns


def test_chunk_error_found_at_its_node_and_pinning_removes_flips():
    st = make_stepper(chunk_err=0.4)
    win, reps = run(st, ["t1:c5", "t1:c5+pin"])
    r, p = reps["t1:c5"], reps["t1:c5+pin"]
    assert r["first_over_thr"]["group"] == "l1", r["first_over_thr"]                                  # coarse level: the first captured op of the group
    assert r["refined"]["first_over_thr"]["op"] == "l1.lin", r["refined"]["first_over_thr"]           # refinement names the exact sub-op
    assert r["refined"]["born_at"]["by_op"][0][0] == "l1.lin"
    assert r["set_mismatch"]["total"] > 0 and r["set_mismatch"]["first"]["op"] == "l1.route", r["set_mismatch"]
    assert p["set_mismatch"]["total"] == 0                                                            # routing pinned to the T=1 decisions
    assert p["refined"]["first_over_thr"]["op"] == "l1.lin"                                                      # numeric drift remains, flips are gone
    assert p["logits"]["mean_kl"] < r["logits"]["mean_kl"]
    # positions are reported absolute and inside the window
    assert win["lo"] <= r["worst5"][0]["pos"] < win["hi"]
    # layer 0 is exact
    g0 = [g for g in r["groups"] if g["group"] == "l0"][0]
    assert g0["max_rel"] < 1e-5


def test_run_to_run_noise_is_detected():
    st = make_stepper(noise=1e-2, compile=False)
    win, reps = run(st, ["t1:t1"], compile=False)
    r = reps["t1:t1"]
    assert r["first_over_thr"] is not None and r["refined"]["first_over_thr"]["op"] == "l1.lin", r["first_over_thr"]


def test_levels_and_ops():
    st = make_stepper()
    for lvl, has in (("block", False), ("sub", True), ("all", True)):
        win, reps = run(st, ["t1:c5"], level=lvl)
        names = {o["op"] for o in reps["t1:c5"]["ops"]}
        assert ("l0.attn" in names) == has or lvl == "block", (lvl, names)
        assert "l1.route" in names                                                                    # integer outputs are always captured
    assert {"l1.res", "head"} <= names


def test_centers_from_kl_json(tmp_path):
    import argparse
    import json
    j = tmp_path / "kl.json"
    j.write_text(json.dumps({"diag": [{"row": 2, "T1_vs_T5": {"worst_pos": [301, 5]}}], "per_row": [{"row": 5, "worst_pos": [410]}]}))
    a = argparse.Namespace(len=512, kl_json=str(j), center="5:99")
    assert BI.centers_from(a, [2, 5, 7]) == {2: 301, 5: 99, 7: 256}
