"""PLE (per-layer n-gram embedding) host rows in the compiled batch paths: the batch decode program and the batch verify program
must take every lane's PLE rows as program inputs (as Stepper.step does), not read host tokens inside a trace. MLX CPU, fp32 stream."""
import os
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state_fixed  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph import Executor  # noqa: E402
from kyojin_core.graph.spec import Graph, Node  # noqa: E402

HC, D, NH, RD, V, CAP = 2, 8, 4, 4, 64, 32


class _RowTable:
    def __init__(self, a):
        self.a = np.asarray(a, np.float32)

    def rows(self, ids):
        return mx.array(self.a[[int(i) for i in ids]])


def _graph():
    nodes = [
        Node("e", "embed", ("tokens",), ("e",), {"norm_eps": 0.0}, {"table": "embed.weight"}),
        Node("x", "expand_streams", ("e",), ("x",), {"hc": HC}),
        Node("ple", "ple_ngram", ("x", "tokens"), ("xp",),
             {"hc": HC, "eps": 1e-6, "ngram_size": 3, "heads_per_ngram": 2, "eos_token_id": 0, "conv_k": 2},
             {"key": "ple.key", "value": "ple.value", "norm_key": "ple.norm_key", "norm_query": "ple.norm_query",
              "norm_conv": "ple.norm_conv", "conv1d": "ple.conv1d", "head_bias": "ple.head_bias",
              "head_offsets": "ple.head_offsets", "head_vocab_sizes": "ple.head_vocab_sizes",
              "layer_multipliers": "ple.layer_multipliers", "table": "ple.table"}, state="ple0"),
        Node("col", "hc_collapse", ("xp",), ("h",), {"hc": HC}),
        Node("head", "lm_head", ("h",), ("logits",), {"vocab": V, "softcap": 0.0}, {"weight": "head.weight"}),
    ]
    return Graph("ple_test", {}, ("tokens",), ("logits",), nodes, {"ple0": {"kind": "ple"}})


def _weights():
    rs = np.random.RandomState(3)
    return {
        "embed.weight": mx.array(rs.normal(0, 0.2, (V, D)).astype(np.float32)),
        "ple.key": mx.array(rs.normal(0, 0.05, (HC * D, NH * RD)).astype(np.float32)),
        "ple.value": mx.array(rs.normal(0, 0.05, (D, NH * RD)).astype(np.float32)),
        "ple.norm_key": mx.array(rs.normal(0, 0.05, (HC * D,)).astype(np.float32)),
        "ple.norm_query": mx.array(rs.normal(0, 0.05, (HC * D,)).astype(np.float32)),
        "ple.norm_conv": mx.array(rs.normal(0, 0.05, (HC * D,)).astype(np.float32)),
        "ple.conv1d": mx.array(rs.normal(0, 0.05, (HC * D, 2)).astype(np.float32)),
        "ple.head_bias": mx.array(np.zeros((NH, RD), np.float32)),
        "ple.head_offsets": mx.array(np.array([0, 32, 64, 96], np.int32)),
        "ple.head_vocab_sizes": mx.array(np.array([32, 32, 32, 32], np.int32)),
        "ple.layer_multipliers": mx.array(np.array([1, 3, 5], np.int32)),
        "ple.table": _RowTable(rs.normal(0, 0.1, (128, RD)).astype(np.float32)),
        "head.weight": mx.array(rs.normal(0, 0.1, (V, D)).astype(np.float32)),
    }


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")


def _lanes(W):
    wget, be = W.get, MLXBackend()
    out = []
    for _ in range(2):
        g = _graph()
        st = Stepper(Executor(g, be, wget, new_state_fixed(CAP)), chunk=8, compile=True)
        out.append(st)
    return out


def test_plain_batch_compiled_with_ple_rows(monkeypatch):
    import kyojin_core.backends.mlx_batch_decode as BD
    W = _weights()
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", True)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
    BD.ROUNDS._PROGS.clear(); BD.ROUNDS._SEEN.clear(); BD.ROUNDS._SPEED.clear(); BD.ROUNDS._NO_COMPILE.clear()
    ref, lanes = _lanes(W), _lanes(W)
    for st in ref:
        st.compile = False
    for st in ref + lanes:
        st.prefill([3, 7, 11])
    a, b = 21, 22
    for _ in range(3):
        am_ref, lg_ref = BD.batch_step(ref, [a, b])
        am_c, lg_c = BD.batch_step(lanes, [a, b])
        assert am_c.tolist() == am_ref.tolist()
        np.testing.assert_allclose(np.asarray(lg_c), np.asarray(lg_ref), rtol=1e-4, atol=1e-5)
        a, b = (a * 3 + 1) % V, (b * 5 + 2) % V
    assert len(BD.ROUNDS._PROGS) == 1 and not BD.ROUNDS._NO_COMPILE


def test_a_program_moves_to_users_with_other_tokens(monkeypatch):
    """the token tail of an n-gram context differs for every user: a joining set runs the program traced for the first one, with its own rows"""
    import kyojin_core.backends.mlx_batch_decode as BD
    W = _weights()
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", True)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
    BD.ROUNDS._PROGS.clear(); BD.ROUNDS._SEEN.clear(); BD.ROUNDS._SPEED.clear(); BD.ROUNDS._NO_COMPILE.clear()
    first, ref, lanes = _lanes(W), _lanes(W), _lanes(W)
    for st in lanes:
        st.ex.w = first[0].ex.w                                    # one pack: every user's executor holds the same weights
    for st in ref:
        st.compile = False
    for st in first:
        st.prefill([3, 7, 11])
    BD.batch_step(first, [21, 22])
    for st, ids in zip(ref + lanes, ([5, 9, 13, 17], [8, 2]) * 2):
        st.prefill(ids)
    traces, moves = BD.ROUNDS.STAT["traces"], BD.ROUNDS.STAT["moves"]
    a, b = 31, 14
    for _ in range(3):
        am_ref, lg_ref = BD.batch_step(ref, [a, b])
        am_c, lg_c = BD.batch_step(lanes, [a, b])
        assert am_c.tolist() == am_ref.tolist()
        np.testing.assert_allclose(np.asarray(lg_c), np.asarray(lg_ref), rtol=1e-4, atol=1e-5)
        a, b = (a * 3 + 1) % V, (b * 5 + 2) % V
    assert BD.ROUNDS.STAT["traces"] == traces and BD.ROUNDS.STAT["moves"] == moves + 1


def test_verify_compiled_with_ple_rows(monkeypatch):
    import kyojin_core.backends.mlx_batch_decode as BD
    W = _weights()
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", True)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
    BD.ROUNDS._VPROGS.clear(); BD.ROUNDS._VSEEN.clear(); BD.ROUNDS._VNO.clear()
    ref, lanes = _lanes(W), _lanes(W)
    for st in ref + lanes:
        st.prefill([3, 7, 11])
    # reference lanes are made eager for the verification pass (same state, same rows)
    for st in ref:
        st.compile = False
    rows = [[21, 22, 23], [31, 32, 33]]
    am_ref, taps_ref = BD.batch_verify(ref, rows)
    am_c, taps_c = BD.batch_verify(lanes, rows)
    assert am_c == am_ref and (taps_c is None) == (taps_ref is None)
    assert len(BD.ROUNDS._VPROGS) == 1 and not BD.ROUNDS._VNO


class _DevTable(_RowTable):
    """a row table the Stepper may read on the device (raw_dev_ok): take_raw gathers the same rows as the host read"""
    def __init__(self, a):
        super().__init__(a)
        self.t = mx.array(self.a)
        self.host_reads = 0

    def raw_dev_ok(self):
        return True

    def materialize_raw(self):
        pass

    def take_raw(self, ids):
        return mx.take(self.t, ids.astype(mx.int32), axis=0)

    def rows(self, ids):
        self.host_reads += 1
        return super().rows(ids)


def test_plain_batch_compiled_reads_ple_rows_on_device(monkeypatch):
    """every lane can read its PLE rows on the device: the compiled batch program hashes + gathers them itself (no host row read per lane per
    step), same tokens / logits as the eager host-row step, and the host token tail is current after each step"""
    import kyojin_core.backends.mlx_batch_decode as BD
    W = _weights()
    W["ple.table"] = _DevTable(W["ple.table"].a)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", True)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
    BD.ROUNDS._PROGS.clear(); BD.ROUNDS._SEEN.clear(); BD.ROUNDS._SPEED.clear(); BD.ROUNDS._NO_COMPILE.clear()
    ref, lanes = _lanes(W), _lanes(W)
    for st in ref:
        st.compile = False
    for st in ref + lanes:
        st.prefill([3, 7, 11])
    a, b = 21, 22
    for i in range(4):
        n0 = W["ple.table"].host_reads
        am_c, lg_c = BD.batch_step(lanes, [a, b])
        if i:
            assert W["ple.table"].host_reads == n0                     # traced program: device rows only
        am_ref, lg_ref = BD.batch_step(ref, [a, b])
        assert am_c.tolist() == am_ref.tolist()
        np.testing.assert_allclose(np.asarray(lg_c), np.asarray(lg_ref), rtol=1e-4, atol=1e-5)
        for x, y in zip(lanes, ref):
            sx, sy = x.ex.state["ple0"], y.ex.state["ple0"]
            assert sx._ahead == 0 and list(dict.__getitem__(sx, "toks")) == list(sy["toks"]) and dict.__getitem__(sx, "ntok") == sy["ntok"]
        a, b = (a * 3 + 1) % V, (b * 5 + 2) % V
    assert len(BD.ROUNDS._PROGS) == 1 and "pledev" in next(iter(BD.ROUNDS._PROGS)) and not BD.ROUNDS._NO_COMPILE
    # server/mlx_batch._fresh_state replaces ex.state with fresh FixedPleState objects while _ple_dev is already True:
    # ple_dev_ok() must re-arm dev_init on those fresh states so dev_begin() never raises AttributeError
    from kyojin_core.server.mlx_batch import _fresh_state
    ref2 = _lanes(W)
    for st in ref2:
        st.compile = False
        st.prefill([3, 7, 11])
    for st in lanes:
        _fresh_state(st)
        st.prefill([3, 7, 11])
    am_after, _ = BD.batch_step(lanes, [21, 22])
    am_ref2, _ = BD.batch_step(ref2, [21, 22])
    assert am_after.tolist() == am_ref2.tolist()


def _dev_stepper():
    W = _weights()
    W["ple.table"] = _DevTable(W["ple.table"].a)
    return _lanes(W)[0]


def test_verify_ahead_over_device_ple_rows():
    """a pass prepared before the round (a launch asked for is prepared only) equals step(); a dropped one leaves the token tails, host counters included, as they were"""
    from kyojin_core.engine import verify_ahead as VA
    a, b = _dev_stepper(), _dev_stepper()
    for s in (a, b):
        s.prefill([3, 7, 11])
        s.step([1, 2, 3], rows="all", return_argmax=True)                     # traces the 3-row program
    assert a.ple_dev_ok()

    def tails(s):
        st = s.ex.state["ple0"]
        return st._ahead, st["toks"].tolist(), st["ntok"]
    for toks, held in (([5, 6, 7], [5, 6, 7]), ([8, 9, 10], [8, 1, 1]), ([11, 12, 13], [11, 12, 13])):      # the second is prepared for other tokens
        p = a.verify_ahead(held[0], [mx.array([float(t)]) for t in held[1:]], True)
        assert p is not None and p.snaps is None
        p.ids = held
        assert a.n == b.n
        x, y = (s.step(list(toks), rows="all", return_argmax=True) for s in (a, b))
        assert x == y and a.n == b.n and not a.ahead and tails(a) == tails(b)
    a.verify_ahead(4, [mx.array([1.0]), mx.array([2.0])], True).ids = [4, 1, 2]
    VA.drop(a)                                                                # a plain launch instead of the round
    assert tails(a) == tails(b)
    for t in (4, 9, 2):
        assert a.step([t], rows="last", return_argmax=True) == b.step([t], rows="last", return_argmax=True)
        assert tails(a) == tails(b)


@pytest.mark.parametrize("kind", ["plain", "rows1", "argmax"])
@pytest.mark.parametrize("n_rows", [1, 5])
def test_pipelined_ple_snapshot_flushes_device_tail(kind, n_rows):
    """snapshot_state_map must flush FixedPleState before copying v.items(), else a restored session hashes an outdated token tail"""
    from kyojin_core.engine.kv_disk_adapters import mlx_dump, mlx_restore
    s = _dev_stepper()
    s.prefill([3, 7, 11])
    tok, fed = 21, [3, 7, 11]
    for _ in range(n_rows):
        out = s._launch_one(mx.array([tok]), kind)
        fed.append(tok)
        tok = int(np.asarray(out[0] if isinstance(out, tuple) else out).reshape(-1)[0])
    assert s.ex.state["ple0"]._ahead == n_rows
    snap = s.snapshot()
    ref = _dev_stepper()
    ref.compile = False
    ref.prefill(fed)

    def cont(st):
        return np.stack([np.array(st.step([t], rows="last")).reshape(-1) for t in (5, 9, 2, 14)])
    want = cont(ref)
    for label, st in (("fresh", _dev_stepper()), ("disk", _dev_stepper()), ("same", s)):
        if label == "disk":
            st.restore(mlx_restore(mlx_dump(snap)[0]))
        else:
            st.restore(snap)
        got = cont(st)
        rel = float(np.abs(got - want).max() / max(float(np.abs(want).max()), 1e-12))
        assert rel < 1e-5, f"{kind} n={n_rows} {label}: rel={rel}"
