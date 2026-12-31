"""MTP drafter prompt state kept in the MLX prefix cache (spec/tap_prompt): a request that restores a cached prompt prefix resumes the MTP layer
there instead of re-reading every prompt pair; the resumed state is bitwise the re-read one, tokens unchanged."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.spec.heads import paired_mtp as GM  # noqa: E402
from kyojin_core.engine.stepper_ops import snapshot_state_map  # noqa: E402

from tests.backends.test_mlx_graph_mtp import D, V, _engine, _head, _serve, _weights  # noqa: E402
from kyojin_core.server.mlx_engine import MlxEngine  # noqa: E402

_INGEST = MlxEngine._draft_ingest


@pytest.fixture(autouse=True)
def _fp32_stream(monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")


def _arrays(st):
    """{slot path: np array} of every mx array in a snapshot_state_map value"""
    out = {}

    def walk(o, p):
        if isinstance(o, mx.array):
            out[p] = np.array(o)
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{p}.{k}")
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(v, f"{p}[{i}]")
        elif hasattr(o, "__dict__"):
            for k, v in vars(o).items():
                if k not in ("spec",):
                    walk(v, f"{p}.{k}")
    walk(st, "")
    return out


def _same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].shape == b[k].shape and np.array_equal(a[k], b[k]), k


def test_prompt_state_resume_equals_reading_on():
    """drafter level: the prompt state at a chunk end, restored into a new drafter fed the rest, is bitwise the drafter that read it all"""
    mx.set_default_device(mx.cpu)
    hd = _head(_weights()[0])
    rng = np.random.default_rng(7)
    ids = [int(t) for t in rng.integers(0, V, 24)]
    taps = mx.array(rng.normal(size=(24, D)).astype(np.float32))
    a = GM.ConfMtpDrafter(hd)
    a.reset(ids)
    snap = None
    for p in range(0, 24, 8):
        a.feed(taps[p:p + 8], p)
        if p == 8:
            snap = a.prompt_state()
    assert snap is not None and snap["q"] == 16 and snap["mv"] == 15
    b = GM.ConfMtpDrafter(hd)
    b.reset(ids)
    assert b.prompt_restore(snap) == 16
    b.feed(taps[16:24], 16)
    assert (a.mv, b.mv) == (23, 23)
    _same(_arrays(snapshot_state_map(a.ex.state)), _arrays(snapshot_state_map(b.ex.state)))
    _same({"h": np.array(a._pend_cat())}, {"h": np.array(b._pend_cat())})
    a.push(ids[:1])
    b.push(ids[:1])
    assert a.propose(3) == b.propose(3)


def _run(w, prompts, resume: bool, monkeypatch):
    """serve prompts in order on one engine; per request: (tokens, drafter state right after ingestion, resumed q)"""
    eng = _engine(w, True)
    rec = []

    def ingest(self, dr, ids):
        if not resume:
            self._pc_draft = None
            dr.reset([])
        q = []
        pr = dr.prompt_restore
        dr.prompt_restore = lambda snap: q.append(pr(snap)) or q[-1]
        try:
            _INGEST(self, dr, ids)
        finally:
            del dr.prompt_restore
        rec.append((_arrays(snapshot_state_map(dr.ex.state)), dr.mv, np.array(dr._pend_cat()), q[0] if q else 0))

    monkeypatch.setattr(type(eng), "_draft_ingest", ingest)
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        outs = [_serve(eng, p, 6) for p in prompts]
        assert all(o[1][0] == "done" for o in outs), [o[1] for o in outs]
        toks = [o[0] for o in outs]
    finally:
        eng.stop()
    return toks, rec


def test_engine_resumes_the_cached_prefix_drafter_bitwise(monkeypatch):
    """engine level: the second prompt extends the first (a cached prefix): with the kept drafter state the MTP layer reads only the new pairs,
    and its state after ingestion is bitwise the full re-read's; the tokens are the same"""
    w, _, _ = _weights()
    rng = np.random.default_rng(11)
    p1 = [int(t) for t in rng.integers(0, V, 37)]
    p2 = p1 + [int(t) for t in rng.integers(0, V, 13)]
    t_on, r_on = _run(w, [p1, p2], True, monkeypatch)
    t_off, r_off = _run(w, [p1, p2], False, monkeypatch)
    assert t_on == t_off
    assert r_on[0][3] == 0 and r_on[1][3] > 0                            # the second request resumed from a kept prompt state
    assert r_off[1][3] == 0
    for (sa, mva, ha, _), (sb, mvb, hb, _) in zip(r_on, r_off):
        assert mva == mvb
        _same(sa, sb)
        assert np.array_equal(ha, hb)


@pytest.mark.parametrize("cached", [12, 20, 24, 25])
def test_live_state_continues_a_prompt_that_leaves_it_early(cached):
    """a follow-up prompt that shares `cached` tokens with what the drafter read (a chat template that rewrites the end of the last turn): the live
    state is taken back there, reads only the new taps, and drafts what a drafter that read the whole prompt drafts"""
    mx.set_default_device(mx.cpu)
    hd = _head(_weights()[0])
    rng = np.random.default_rng(3)
    ids = [int(t) for t in rng.integers(0, V, 24)]
    taps = mx.array(rng.normal(size=(40, D)).astype(np.float32))
    a = GM.ConfMtpDrafter(hd)
    a.reset(ids)
    a.feed(taps[:24], 0)
    a.push([7])
    a.propose_conf(3)
    a.feed(taps[24:26])                                                  # a round: 2 rows kept, a chain open again
    a.push([9, 4])
    a.propose_conf(3)
    seq = ids + [7, 9, 4]
    new = seq[:cached] + [(seq[cached] + 1) % V, 5, 6, 8]
    assert a.continues(new) == cached
    assert a.reuse_prefix(new, cached) and a.mv == cached - hd.shift
    b = GM.ConfMtpDrafter(hd)
    b.reset(new)
    new_taps = mx.concatenate([taps[:cached], taps[30:34]])
    a.feed(new_taps[cached:], cached)
    b.feed(new_taps, 0)
    a.push([3])
    b.push([3])
    (da, pa), (db, pb) = a.propose_conf(3), b.propose_conf(3)
    assert da == db and np.allclose(pa, pb, atol=1e-5)
    assert GM.ConfMtpDrafter(hd).continues(new) == 0                     # nothing read: the caller resets it
