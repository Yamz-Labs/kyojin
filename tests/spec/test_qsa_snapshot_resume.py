"""A QSA MTP head (flashnext: pooled blocks blk_k + partial-block tail_k) is snapshotted at the prefix cache point, so a prefix hit after the head moved
on rewinds it exactly (tail_k restored, n reset) instead of 'qsa head state cannot rewind' (strix flashnext 8K: reps 2-3 plain)."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec.heads import mtp_gqa as M  # noqa: E402


class FakeHead:
    def __init__(self):
        self.state = {"kv": {"kk": torch.zeros(1, 64, 2), "vv": torch.zeros(1, 64, 2), "n": 0},
                      "qsa": {"n": 0, "tail_k": torch.zeros(4, 3), "blk_k": torch.zeros(32, 3)}}
        self.rows = []

    def ensure(self, *a):
        pass

    def set_n(self, n):
        self.state["kv"]["n"] = int(n)
        self.state["qsa"]["n"] = int(n)

    def forward(self, toks, h, pos, head=None):                       # a commit: writes rows, moves n, mutates the partial block
        n = int(toks.shape[0])
        qs = self.state["qsa"]
        qs["n"] = int(pos[0]) + n
        qs["tail_k"] += float(n)
        self.state["kv"]["n"] = qs["n"]


def _dr(monkeypatch):
    d = object.__new__(M.PackMTPDrafter)
    d.m, d.dev, d.depth = FakeHead(), "cpu", 3
    d._taps, d._marks, d.pend, d._anchor, d.mv, d._hold_at, d.n_eager_rows, d._ext = [], {}, [], True, 0, None, 0, None
    d.ids = list(range(100))
    return d


def _cache_point(d, end=40):
    d._hold_at = end
    d.prefill_chunk(torch.ones(end, 2), 0)                           # a prefill chunk ending at the mark: head committed to end-1, row end-1 queued
    d.mark_prefix(end, torch.ones(1, 2))


def _move_on(d):
    d.m.forward(torch.zeros(20, dtype=torch.long), None, torch.arange(39, 59))   # decode: the head moved well past the cache point
    d.mv = 59


def test_qsa_hit_after_the_head_moved_on_resumes_exactly(monkeypatch):
    d = _dr(monkeypatch)
    _cache_point(d)
    tail_at_cache = d.m.state["qsa"]["tail_k"].clone()
    _move_on(d)
    assert not torch.equal(d.m.state["qsa"]["tail_k"], tail_at_cache)
    ids = list(range(60))
    assert d._exact_refusal(ids, 40) is None and d.can_reuse_prefix(ids, 40)
    assert d.reuse_prefix(ids, 40)
    assert torch.equal(d.m.state["qsa"]["tail_k"], tail_at_cache) and d.m.state["qsa"]["n"] == 39 and d.mv == 39


def test_other_tokens_or_other_point_refuse(monkeypatch):
    d = _dr(monkeypatch)
    _cache_point(d)
    _move_on(d)
    other = list(range(60)); other[10] = 999
    assert d._exact_refusal(other, 40) is not None                    # the snapshot belongs to other tokens
    assert d._exact_refusal(list(range(60)), 45) is not None          # no snapshot at that point


def test_clone_into_another_slot_needs_the_snapshot_or_a_live_tail(monkeypatch):
    d = _dr(monkeypatch)
    _cache_point(d)
    _move_on(d)
    assert d.can_reuse_prefix_exact(list(range(60)), 40) is True        # snapshot at the cache point (clone_from copies it)
    assert d.can_reuse_prefix_exact(list(range(60)), 45) is False       # none at that point


def _clone_dst(monkeypatch):
    d = _dr(monkeypatch)
    d.ids = []
    return d


def test_qsa_clone_from_a_slot_whose_head_moved_on_uses_the_snapshot(monkeypatch):
    """16 same-prefix users: the clone source decoded past the cache point; its slot-mates clone the prefix (blk_k + snapshotted tail_k) instead of 'clone_from refused' -> plain batch"""
    src = _dr(monkeypatch)
    _cache_point(src)
    src.m.state["qsa"]["blk_k"][:12] = 7.0
    tail_at_cache = src.m.state["qsa"]["tail_k"].clone()
    _move_on(src)
    ids = list(range(60))
    dst = _clone_dst(monkeypatch)
    assert src.can_reuse_prefix_exact(ids, 40)
    assert dst.clone_from(src, ids, 40)
    q = dst.m.state["qsa"]
    assert torch.equal(q["tail_k"], tail_at_cache) and q["n"] == 39 and dst.mv == 39
    assert torch.equal(q["blk_k"][:10], src.m.state["qsa"]["blk_k"][:10])
    assert not torch.equal(src.m.state["qsa"]["tail_k"], tail_at_cache)          # the source is untouched


def test_qsa_clone_refused_without_snapshot(monkeypatch):
    src = _dr(monkeypatch)
    _cache_point(src)
    _move_on(src)
    src._qsnaps = {}
    ids = list(range(60))
    assert not src.can_reuse_prefix_exact(ids, 40) and not _clone_dst(monkeypatch).clone_from(src, ids, 40)

