"""Multi-session correctness on a tiny random ERNIE graph (CPU): each session's greedy ids when N share the pool == its solo run; the cache arithmetic of the 1M plan."""
import json
import os

import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.backends.torch_ref import _O
from kyojin_core.graph.mla_state import grow_rows
from kyojin_core.engine.hybrid_cache_plan import budget
from kyojin_core.backends.torch_ref import TorchRef, new_state
from kyojin_core.graph.builders import build
from kyojin_core.graph.builders import hc_hybrid as B55
from kyojin_core.graph.sessions import SessionPool
import synth


def _pool(monkeypatch, max_sessions=4, max_ctx=1024):
    monkeypatch.setattr(B55, "map_config", lambda c: None)          # the strict checks pin the 43-layer 4096-wide model
    c = synth.config()
    g = build(c)
    be = TorchRef()

    def run(ex, ids, p0):
        out = ex.run(tokens=torch.tensor(ids), pos=torch.arange(p0, p0 + len(ids)))["logits"]
        return out.reshape(-1, out.shape[-1])[-1]
    return SessionPool(g, be, synth.weights(c), new_state, max_ctx=max_ctx, max_sessions=max_sessions, run=run, chunk=96)


def test_n4_equals_solo(monkeypatch):
    torch.manual_seed(1)
    prompts = {i: torch.randint(0, 96, (n,)).tolist() for i, n in enumerate([300, 37, 150, 200], start=1)}   # 300 / 200 / 150 pass one pool block (ratio 128)
    am = lambda l: int(l.argmax())
    solo = {}
    for sid, ids in prompts.items():
        p = _pool(monkeypatch, 1)
        s = p.open()
        solo[sid] = p.generate({s: ids}, 12, am)[s]
    p = _pool(monkeypatch, 4)
    got = p.generate({p.open(): ids for ids in prompts.values()}, 12, am)
    assert len({tuple(v) for v in got.values()}) > 1                   # sessions really differ
    assert [got[i] for i in (1, 2, 3, 4)] == [solo[i] for i in (1, 2, 3, 4)]
    p.close(1)
    assert 1 not in p.sess and len(p.sess) == 3


def test_n4_batched_equals_solo(monkeypatch):
    """one graph pass for all sessions (decode_batch, row i = session i at its own position) == each session decoded alone"""
    torch.manual_seed(1)
    prompts = {i: torch.randint(0, 96, (n,)).tolist() for i, n in enumerate([300, 37, 150, 200], start=1)}
    am = lambda l: int(l.argmax())
    solo = {}
    for sid, ids in prompts.items():
        p = _pool(monkeypatch, 1)
        s = p.open()
        solo[sid] = p.generate({s: ids}, 12, am)[s]
    p = _pool(monkeypatch, 4)
    got = p.generate({p.open(): ids for ids in prompts.values()}, 12, am, batched=True)
    assert [got[i] for i in (1, 2, 3, 4)] == [solo[i] for i in (1, 2, 3, 4)]


def test_context_cap_and_pool_full(monkeypatch):
    p = _pool(monkeypatch, 1, max_ctx=64)
    s = p.open()
    try:
        p.prefill(s, list(range(65)))
        assert False
    except ValueError:
        pass
    try:
        p.open()
        assert False
    except RuntimeError:
        pass


def test_grow_cap_does_not_double_past_context():
    cap, buf, n = 1_000_001, torch.empty(256, 2), 0
    while n < cap:
        t = min(8192, cap - n)
        buf = grow_rows(_O, buf, n, t, cap=cap)
        n += t
    assert buf.shape[0] == cap
    buf, n = torch.empty(256, 2), 0
    while n < cap:
        t = min(8192, cap - n)
        buf = grow_rows(_O, buf, n, t)
        n += t
    assert buf.shape[0] == 2 ** 20 * 2 // 2 * 2 or buf.shape[0] > cap            # without the cap the capacity doubles past the context


def test_budget_1m_matches_formula():
    c = json.load(open(os.path.join(os.path.dirname(__file__), "data", "config.json")))
    b = budget(c, 1 << 20)
    assert b["bytes"]["mla_latent_total"] == 6 * ((1 << 20) + 1) * 576 * 2
    assert abs(b["total_bytes"] / 2**30 - 7.87) < 0.01


def test_batched_decode_equals_solo(monkeypatch):
    torch.manual_seed(2)
    prompts = {i: torch.randint(0, 96, (n,)).tolist() for i, n in enumerate([300, 37, 150, 200, 129, 12, 260, 90], start=1)}
    am = lambda l: int(l.argmax())
    solo = {}
    for sid, ids in prompts.items():
        p = _pool(monkeypatch, 1)
        s = p.open()
        solo[sid] = p.generate({s: ids}, 14, am)[s]
    p = _pool(monkeypatch, 8)
    got = p.generate({p.open(): ids for ids in prompts.values()}, 14, am, batched=True)
    assert len({tuple(v) for v in got.values()}) > 1
    assert [got[i] for i in prompts] == [solo[i] for i in prompts]


def test_graph_path_off_on_cpu(monkeypatch):
    p = _pool(monkeypatch, 2)
    assert p._graph_ok() is False                                      # CPU torch backend: eager batched pass
    assert p._graph_ok() is False                                      # default ON, but it still needs a capture-safe CUDA backend


def test_generate_defaults_to_batched_for_many_sessions(monkeypatch):
    p = _pool(monkeypatch, 3)
    calls = {"b": 0, "r": 0}
    ob, orr = p.decode_batch, p.decode_round
    p.decode_batch = lambda n: (calls.__setitem__("b", calls["b"] + 1), ob(n))[1]
    p.decode_round = lambda n: (calls.__setitem__("r", calls["r"] + 1), orr(n))[1]
    am = lambda l: int(l.argmax())
    p.generate({p.open(): [1, 2, 3, 4], p.open(): [5, 6, 7]}, 4, am)
    assert calls == {"b": 3, "r": 0}


def test_mixed_step_decode_rows_plus_prefill_slice_equal_solo(monkeypatch):
    """write while reading: ONE forward per tick = the decode rows of A, B, C + a 64-row slice of D's 300-token prompt; every stream == the same prompt alone"""
    torch.manual_seed(2)
    prompts = {1: torch.randint(0, 96, (150,)).tolist(), 2: torch.randint(0, 96, (37,)).tolist(), 3: torch.randint(0, 96, (200,)).tolist(), 4: torch.randint(0, 96, (300,)).tolist()}
    am = lambda l: int(l.argmax())
    N = 12
    solo = {}
    for sid, ids in prompts.items():
        p = _pool(monkeypatch, 1)
        s = p.open()
        solo[sid] = p.generate({s: ids}, N, am)[s]
    p = _pool(monkeypatch, 4)
    sids = {k: p.open() for k in prompts}
    out = {k: [] for k in prompts}
    for k in (1, 2, 3):
        out[k].append(am(p.prefill(sids[k], prompts[k])))
    off, ticks, widths = 0, 0, []
    while any(len(v) < N for v in out.values()):
        items = [(sids[k], [out[k][-1]], True) for k in (1, 2, 3, 4) if out[k] and len(out[k]) < N]
        if off < len(prompts[4]):
            part = prompts[4][off:off + 64]
            off += len(part)
            items.append((sids[4], part, off >= len(prompts[4])))
        widths.append(sum(len(i[1]) for i in items))
        lg = p.step_mixed(items)
        for sid, row in lg.items():
            out[next(k for k, v in sids.items() if v == sid)].append(am(row))
        ticks += 1
    assert max(widths) == 3 + 64                                        # decode rows + slice in one forward
    assert [out[k] for k in (1, 2, 3, 4)] == [solo[k] for k in (1, 2, 3, 4)]


def test_pool_without_driver_run_prefills_and_decodes(monkeypatch):
    """the server builds its pool with no run callable: prefill / decode_round / decode_batch / step_mixed must still work (default plain graph pass)"""
    am = lambda l: int(l.argmax())
    ids = torch.randint(0, 96, (70,)).tolist()
    ref = _pool(monkeypatch, 1)
    r = ref.open()
    want = ref.generate({r: ids}, 6, am)[r]
    p = _pool(monkeypatch, 2)
    p.run = None
    p.__init__(p.g, p.be, p.w, p._ns, max_ctx=1024, max_sessions=2)      # same pool, no run callable
    assert p.run is not None
    s = p.open()
    out = [am(p.prefill(s, ids))]
    for _ in range(5):
        out.append(am(p.decode_round({s: out[-1]})[s]))
    assert out == want


def test_run_batch_rows_per_session_equals_solo(monkeypatch):
    """run_batch(rows=M): every session feeds M rows (a batched spec verify) at its own positions == that session's M-row pass alone"""
    from kyojin_core.graph.batch import run_batch
    torch.manual_seed(3)
    M = 3
    prompts = [torch.randint(0, 96, (n,)).tolist() for n in (40, 17, 63)]
    nxt = [torch.randint(0, 96, (M,)).tolist() for _ in prompts]

    def sessions():
        p = _pool(monkeypatch, 3)
        sids = [p.open() for _ in prompts]
        for s, ids in zip(sids, prompts):
            p.prefill(s, ids)
        return [p.sess[s]["ex"] for s in sids]
    solo = []
    for ex, ids, t in zip(sessions(), prompts, nxt):
        o = ex.run(tokens=torch.tensor(t), pos=torch.arange(len(ids), len(ids) + M), head_rows="all")["logits"]
        solo.append(o.reshape(M, -1))
    execs = sessions()
    tok = torch.tensor([x for t in nxt for x in t])
    pos = torch.tensor([len(ids) + j for ids in prompts for j in range(M)])
    lg = run_batch(execs, rows=M, tokens=tok, pos=pos)["logits"].reshape(len(prompts), M, -1)
    for i in range(len(prompts)):
        assert torch.allclose(lg[i], solo[i], atol=1e-4, rtol=1e-4), i


def test_batch_spec_off_by_default_and_on_cpu(monkeypatch):
    """batched spec needs a capture-safe CUDA backend: the CPU pool never takes the batched-spec path"""
    p = _pool(monkeypatch, 2)
    assert not p._batch_spec_ok()


def test_batch_spec_size_cap(monkeypatch):
    """default cap stays at 8 (ABBA-verified); KYOJIN_BATCH_SPEC_MAXN raises or lowers it"""
    from kyojin_core.engine.lanes import spec_lane_cap_ok
    from kyojin_core.graph.sessions import SessionPool
    monkeypatch.delenv("KYOJIN_BATCH_SPEC_MAXN", raising=False)
    assert SessionPool._batch_spec_maxn() == 8
    assert not spec_lane_cap_ok(10, max_lanes=SessionPool._batch_spec_maxn())
    monkeypatch.setenv("KYOJIN_BATCH_SPEC_MAXN", "16")
    assert all(spec_lane_cap_ok(n, max_lanes=SessionPool._batch_spec_maxn()) for n in (10, 12, 16))
