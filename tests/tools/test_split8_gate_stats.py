"""tools/mac_verify_kl.py --split8-gate: pooled block bootstrap, per-context and next-token guards, VOID rules, npz round trip and the forced-token schedule, on a
numpy fake engine, plus the /v1/stats split fields. Pure CPU, mlx blocked."""
import argparse
import copy
import importlib.util
import json
import os
import sys
import types

import numpy as np
import pytest

TOOLS = os.path.join(os.path.dirname(__file__), "..", "..", "tools")
sys.path.insert(0, TOOLS)
import quality_gate as Q                                              # noqa: E402

spec = importlib.util.spec_from_file_location("mac_verify_kl", os.path.join(TOOLS, "mac_verify_kl.py"))
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)

V = 32
CASES = [(c, r) for c in (1024, 20480) for r in (3, 4, 6)]


@pytest.fixture(autouse=True)
def no_mlx(monkeypatch):
    for name in ("mlx", "mlx.core"):
        monkeypatch.setitem(sys.modules, name, None)


def arrays(n=16384):
    """6 cases of equal arms: KL 1e-3, a flip every 100 positions, loss 2 nat"""
    flip = np.zeros(n)
    flip[::100] = 1.0
    block = np.arange(n) // 4 // K.BLOCK
    cases = {}
    for ctx, rows in CASES:
        arm = {"kl": np.full(n, 1e-3), "flip": flip.copy(), "nll": np.full(n, 2.0)}
        cases[ctx, rows] = {"block": ctx * 1000000 + block, "group": np.zeros(n), "lane": np.zeros(n), "pos": np.arange(n), "served": arm,
                            "split8": copy.deepcopy(arm), "noise": {"served": 0.0, "split8": 0.0}, "calls": {"served": 0, "split8": 1}}
    return {"cases": cases, "ref_noise": {1024: 0.0, 20480: 0.0}}


def test_equal_arms_pass():
    r = K.judge(arrays())
    assert r["verdict"] == "PASS" and not r["failed"] and len(r["cases"]) == 6


@pytest.mark.parametrize("kl,want", [(1.09e-3, "PASS"), (1.2e-3, "FAIL")])
def test_kl_is_judged_case_by_case(kl, want):
    d = arrays()
    d["cases"][20480, 3]["split8"]["kl"][:] = kl                      # the 5 other cases are equal: pooling would hide it
    r = K.judge(d)
    assert r["verdict"] == want and r["failed"] == ([] if want == "PASS" else ["KL ctx 20480 4x3"])


def test_one_bad_shape_is_diluted_by_the_pooled_flips():
    d = arrays()
    f = d["cases"][1024, 3]["split8"]["flip"]
    f[1::1000] = 1.0                                                  # +10 % in one case: under the margin once pooled
    assert K.judge(d)["verdict"] == "PASS"


def test_pooled_flips_fail():
    d = arrays()
    for c in d["cases"].values():
        c["split8"]["flip"][1::500] = 1.0                             # +20 % everywhere
    r = K.judge(d)
    assert "pooled top-1 flips" in r["failed"] and r["verdict"] == "FAIL"


def test_per_context_mean_guards_the_pooled_flips():
    d = arrays()
    for (ctx, _), c in d["cases"].items():
        if ctx == 1024:
            c["split8"]["flip"][:] = 0.0                              # much better at 1K ...
        else:
            c["split8"]["flip"][1::500] = 1.0                         # ... hides +20 % at 20K from the pooled bound
    r = K.judge(d)
    assert r["top1_flip_pooled"]["noninferior"] and r["failed"] == ["top-1 flips mean ctx 20480"]


@pytest.mark.parametrize("extra,want", [(0.004, "PASS"), (0.006, "FAIL")])
def test_next_token_loss_margin(extra, want):
    d = arrays()
    for c in d["cases"].values():
        c["split8"]["nll"] += extra
    r = K.judge(d)
    assert r["verdict"] == want and r["nll_pooled"]["split8_mean"] == pytest.approx(2.0 + extra)


def test_blocks_shared_across_shapes_widen_the_pooled_bound():
    d = arrays()
    rng = np.random.default_rng(0)
    shared = np.repeat(rng.normal(0, 0.05, 16384 // 48 + 1), 48)[:16384]        # one error per slice, the same for every shape
    for c in d["cases"].values():
        c["split8"]["nll"] += shared - shared.mean()
    r = K.judge(d)["nll_pooled"]
    blocks = np.concatenate([c["block"] for c in d["cases"].values()])
    own = blocks * 10 + np.repeat(np.arange(6), 16384)                          # as if each case had its own blocks
    diff = np.concatenate([c["split8"]["nll"] - c["served"]["nll"] - K.NLL_MARGIN for c in d["cases"].values()])
    assert r["upper95"] - r["margin_mean"] > 1.3 * (Q.ni_bound(diff, 0 * diff, 0.0, blocks=own)["upper95"] - diff.mean())


@pytest.mark.parametrize("edit", [
    lambda d: d["cases"][1024, 3]["noise"].update(served=2e-4),
    lambda d: d["ref_noise"].update({20480: float("nan")}),
    lambda d: d["cases"][1024, 4]["calls"].update(split8=0),
    lambda d: d["cases"][1024, 6]["calls"].update(served=1),
    lambda d: d["cases"].pop((20480, 6)),
    lambda d: d["cases"][20480, 4].update(block=d["cases"][20480, 4]["block"][:512])])
def test_void(edit):
    d = arrays()
    edit(d)
    if len(d["cases"].get((20480, 4), {}).get("block", [0] * 16384)) == 512:      # cut every array of that case alike
        for a in ("served", "split8"):
            d["cases"][20480, 4][a] = {k: v[:512] for k, v in d["cases"][20480, 4][a].items()}
    r = K.judge(d)
    assert r["verdict"] == "VOID" and r["void_reasons"]


def test_void_wins_over_fail_and_noise_at_the_floor_is_fine():
    d = arrays()
    d["cases"][1024, 3]["noise"]["split8"] = 1e-4
    assert K.judge(d)["verdict"] == "PASS"
    d["cases"][1024, 3]["split8"]["kl"] *= 2
    assert K.judge(d)["verdict"] == "FAIL"
    assert K.judge(d, void=["x"])["verdict"] == "VOID" and K.EXIT == {"PASS": 0, "FAIL": 1, "VOID": 3}


def test_npz_round_trip_rejudges_the_same(tmp_path):
    d = arrays()
    d["cases"][20480, 3]["split8"]["kl"][::7] *= 3
    K.save_npz(tmp_path / "a.npz", d)
    assert K.judge(K.load_npz(tmp_path / "a.npz")) == K.judge(d)


def test_distinct_tokens_sees_overlap():
    a = np.arange(1000)
    assert K.distinct_tokens([a, a + 5000]) == 2000
    assert K.distinct_tokens([a, a]) == 1000
    assert K.distinct_tokens([a, np.arange(900, 1900)]) == 1900


def rows_of(n, length):
    return np.arange(n * length, dtype=np.int32).reshape(n, length)


def test_corpus_rules():
    need = 20000 + 1024 + 5
    assert K.MIN_DISTINCT == 16 * need
    texts, d, why = K.check_corpus(rows_of(16, need + 100), [1000, 20000], 1024)
    assert not why and d == K.MIN_DISTINCT and len(texts) == 16 and len(texts[0]) == need
    x = rows_of(16, need)
    x[5] = x[4]
    assert K.check_corpus(x, [1000, 20000], 1024)[2]
    assert K.check_corpus(rows_of(4, need), [1000, 20000], 1024)[2]
    assert K.check_corpus(rows_of(16, need - 1), [1000, 20000], 1024)[2]


class Fake:
    """logits are a function of (context tokens so far, the token); served and split8 add their own perturbation to verify rows"""

    def __init__(self, served=0.01, split=0.01, jitter=0.0, splits=True):
        self.eps, self.jitter, self.splits = {False: served, True: split}, jitter, splits
        self.pos, self.on, self.calls, self.log, self.passes = [[] for _ in range(4)], False, 0, [], 0

    def _row(self, ids, eps=0.0):
        seed = [len(ids), ids[-1], sum(ids) % 9973]
        base = np.random.default_rng(seed).normal(0, 2, V)
        return (base + eps * np.random.default_rng(seed + [1]).normal(0, 1, V)).astype(np.float32)

    def prefill(self, i, ids):
        self.pos[i] = list(ids)
        return list(ids)

    def restore(self, i, snap):
        self.pos[i] = list(snap)

    def step1(self, i, tok):
        self.pos[i].append(tok)
        return self._row(self.pos[i])

    def verify(self, rows):
        self.passes += 1
        self.log.append((self.on, [list(r) for r in rows], [len(p) for p in self.pos]))
        self.calls += bool(self.on and self.splits)
        out = []
        for i, toks in enumerate(rows):
            got = []
            for t in toks:
                self.pos[i].append(t)
                got.append(self._row(self.pos[i], self.eps[self.on] + self.jitter * (self.passes % 7)))
            out.append(np.stack(got))
        return out

    def set_split8(self, on):
        self.on = on

    def split_calls(self):
        return self.calls


def texts():
    return [list(range(1000 * i + 1, 1000 * i + 200)) for i in range(16)]


def gate(fake, positions=48, contexts=(10, 30), **kw):
    return K.run_gate(fake, texts(), list(contexts), positions, topk=0, log=lambda *a, **k: None, **kw)


def test_schedule_is_4_groups_of_4_lanes_of_3_4_6_forced_tokens():
    fake, t = Fake(), texts()
    data = gate(fake, positions=20, contexts=(10,), noise_positions=128)
    want = []
    for g in range(4):
        for on in (False, True):
            for rows in (3, 4, 6):
                for limit in (20, 8):                                       # scored pass, then 8 positions x 16 texts = 128
                    for at in range(0, limit, rows):
                        want.append((on, [x[10 + at:10 + at + rows] for x in t[4 * g:4 * g + 4]], [10 + at] * 4))
    assert fake.log == want
    assert list(data["cases"]) == [(10, 3), (10, 4), (10, 6)]
    for c in data["cases"].values():
        assert len(c["served"]["kl"]) == len(c["split8"]["nll"]) == 320 and len(np.unique(c["block"])) == 8      # 4 groups x 2 slices
    a, b = data["cases"][10, 3], data["cases"][10, 6]
    order = lambda c: np.lexsort((c["pos"], c["lane"], c["group"]))
    assert np.array_equal(a["block"][order(a)], b["block"][order(b)])                                             # shared across shapes


def test_loss_is_on_the_real_next_token():
    fake, t = Fake(served=0.0, split=0.0), texts()
    c = gate(fake, positions=12, contexts=(10,))["cases"][10, 4]
    i = int(np.flatnonzero((c["group"] == 1) & (c["lane"] == 2) & (c["pos"] == 5))[0])
    x = fake._row(t[6][:16]).astype(np.float64)                             # 10 context tokens + positions 0..5
    assert c["served"]["nll"][i] == pytest.approx(np.log(np.exp(x).sum()) - x[t[6][16] % V])


@pytest.fixture(autouse=True)
def small_vocab(monkeypatch):
    real = K.nll_rows
    monkeypatch.setattr(K, "nll_rows", lambda lg, tg: real(lg, [t % V for t in tg]))


@pytest.mark.parametrize("kw,want", [({}, "PASS"), ({"split": 0.05}, "FAIL"), ({"jitter": 0.05}, "VOID"), ({"splits": False}, "VOID")])
def test_gate_end_to_end(kw, want):
    assert K.judge(gate(Fake(**kw)), min_positions=4 * 4 * 48)["verdict"] == want


def args(tmp_path, ids):
    from safetensors.numpy import save_file
    save_file({"input_ids": ids}, tmp_path / "c.safetensors")
    return argparse.Namespace(pack="p", data=str(tmp_path / "c.safetensors"), out=str(tmp_path / "g.json"), npz_out=None, contexts="10,30", positions=8, topk=0)


@pytest.mark.parametrize("ids,reason", [(rows_of(16, 64), "distinct"), (rows_of(4, 64), "shape")])
def test_bad_corpus_is_void_before_any_load(tmp_path, monkeypatch, ids, reason):
    pytest.importorskip("safetensors")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    assert K.gate_main(args(tmp_path, ids), make_arm=lambda *a: pytest.fail("loaded")) == 3
    rep = json.loads((tmp_path / "g.json").read_text())
    assert rep["verdict"] == "VOID" and reason in rep["void_reasons"][0]


def test_crash_is_void_not_fail(tmp_path, monkeypatch):
    pytest.importorskip("safetensors")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(K, "check_corpus", lambda *a: ([], 1, []))

    def boom(*a):
        raise RuntimeError("no device")

    assert K.gate_main(args(tmp_path, rows_of(16, 64)), make_arm=boom) == 3


def test_gate_main_writes_report_and_npz(tmp_path, monkeypatch):
    pytest.importorskip("safetensors")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(K, "check_corpus", lambda *a: (texts(), 1, []))
    assert K.gate_main(args(tmp_path, rows_of(16, 64)), make_arm=lambda *a: Fake()) == 3      # 8 positions a text: too few to judge
    rep = json.loads((tmp_path / "g.json").read_text())
    assert rep["npz"] == "g.npz" and not any("crash" in w for w in rep["void_reasons"])
    assert K.judge(K.load_npz(tmp_path / "g.npz"))["cases"] == rep["cases"]


def test_stats_split_fields(monkeypatch):
    from kyojin_core.server.app import moe_split_stats
    name = "kyojin_core.ext.mlx.moe"
    monkeypatch.delitem(sys.modules, name, raising=False)
    assert moe_split_stats() == {"moe_split8": None, "split_calls": None} and name not in sys.modules
    monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(split8_on=lambda: True, SPLIT8_CALLS=7))
    assert moe_split_stats() == {"moe_split8": True, "split_calls": 7}
