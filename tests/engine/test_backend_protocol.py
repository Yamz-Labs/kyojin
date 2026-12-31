"""One scenario on two toy state engines (a row-counter KV like torch AppendKV, a marks-only recurrent state like MLX GDP) through the StateOps protocol."""
import pytest

from kyojin_core.engine.backend import MEMORY_PLAN, STATE_OPS, Caps, PoolState, StateOps, missing


class RowToy:
    """row-counter state: rewind moves the counter, fork copies nothing (shares the prefix)"""
    caps = Caps(rewinds_in_place=True)

    def __init__(self):
        self.lanes, self.n = {}, 0

    def alloc(self):
        self.n += 1
        self.lanes[self.n] = []
        return self.n

    def erase(self, lane):
        self.lanes.pop(lane)

    def snapshot(self, lane, n):
        return tuple(self.lanes[lane][:n])

    def restore(self, lane, h, n):
        self.lanes[lane] = list(h[:n])
        return len(self.lanes[lane])

    def fork_by_ref(self, src, dst, ids, fed):
        n = _lcp(fed, ids, len(ids) - 1, len(self.lanes[src]))
        self.lanes[dst] = self.lanes[src][:n]
        return n

    def rewind(self, lane, ids, fed):
        n = _lcp(fed, ids, len(ids) - 1, len(self.lanes[lane]))
        del self.lanes[lane][n:]
        return n

    def dump(self, lane):
        return list(self.lanes[lane])

    def load(self, lane, payload, n):
        self.lanes[lane] = list(payload[:n])
        return n

    def nbytes(self, h):
        return 4 * len(h)


class MarkToy(RowToy):
    """recurrent state: no in-place rewind, only a mark taken at a cut restores an earlier length"""
    caps = Caps(rewinds_in_place=False, needs_marks=True)

    def __init__(self):
        super().__init__()
        self.marks = {}

    def mark(self, lane, n):
        self.marks.setdefault(lane, {})[n] = self.snapshot(lane, n)

    def rewind(self, lane, ids, fed):
        n = _lcp(fed, ids, len(ids) - 1, len(self.lanes[lane]))
        if n == len(self.lanes[lane]):
            return n
        got = max((m for m in self.marks.get(lane, {}) if m <= n), default=0)
        self.lanes[lane] = list(self.marks[lane][got]) if got else []
        return got

    def fork_by_ref(self, src, dst, ids, fed):
        n = _lcp(fed, ids, len(ids) - 1, len(self.lanes[src]))
        got = max((m for m in self.marks.get(src, {}) if m <= n), default=0)
        if n == len(self.lanes[src]):
            got = n
        self.lanes[dst] = self.lanes[src][:got]
        return got


def _lcp(a, b, *caps):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return min(n, *caps)


@pytest.mark.parametrize("cls", [RowToy, MarkToy])
def test_scenario(cls):
    s = cls()
    assert isinstance(s, StateOps) and missing(s) == []
    a = s.alloc()
    s.lanes[a] = [1, 2, 3, 4, 5, 6]
    if hasattr(s, "mark"):
        s.mark(a, 4)
    fed = [1, 2, 3, 4, 5, 6]
    ids = [1, 2, 3, 4, 9, 9, 9]
    b = s.alloc()
    n = s.fork_by_ref(a, b, ids, fed)                      # fork at the shared prefix (a mark at 4 for the recurrent one)
    assert n == 4 and s.lanes[b] == [1, 2, 3, 4] and s.lanes[a] == fed
    assert s.rewind(a, ids, fed) == 4 and s.lanes[a] == [1, 2, 3, 4]
    h = s.snapshot(a, 3)
    assert s.nbytes(h) == 12
    c = s.alloc()
    assert s.restore(c, h, 3) == 3 and s.lanes[c] == [1, 2, 3]
    d = s.alloc()
    assert s.load(d, s.dump(c), 3) == 3 and s.lanes[d] == [1, 2, 3]
    s.erase(a)
    assert a not in s.lanes and b in s.lanes
    if cls is RowToy:                                      # a mark-less recurrent lane cannot cut: 0 rows kept
        pass
    else:
        e = s.alloc()
        s.lanes[e] = [1, 2, 3, 4, 5]
        assert s.rewind(e, [1, 2, 3, 7], [1, 2, 3, 4, 5]) == 0


def test_caps_distinguish():
    assert RowToy.caps.rewinds_in_place and not MarkToy.caps.rewinds_in_place and MarkToy.caps.needs_marks


def test_pool_state_maps_the_pool_calls():
    calls = []

    class Pool:
        sess = {}

        def open(self): calls.append("open"); return 7
        def close(self, s): calls.append(("close", s))
        def clone_prefix(self, a, b, ids, fed): calls.append(("clone", a, b)); return 3
        def reuse_prefix(self, s, ids, fed): calls.append(("reuse", s)); return 2

    p = PoolState(Pool())
    assert missing(p) == [] and isinstance(p, StateOps)
    assert p.alloc() == 7 and p.fork_by_ref(1, 7, [1], [1]) == 3 and p.rewind(7, [1], [1]) == 2
    p.erase(7)
    assert calls == ["open", ("clone", 1, 7), ("reuse", 7), ("close", 7)]
    with pytest.raises(NotImplementedError):
        p.dump(7)


def test_real_pools_are_state_ops_shaped():
    from kyojin_core.graph.sessions import SessionPool
    for n in ("open", "close", "clone_prefix", "reuse_prefix"):
        assert callable(getattr(SessionPool, n))
    assert set(MEMORY_PLAN) and set(STATE_OPS)
