"""SSD row read-ahead of the prefill loops: the read-ahead of each next chunk matching that chunk's ids exactly (prefetched rows are taken by key),
the first chunk read first, the chunk plan unchanged (full chunks), and the read-ahead carried across prefill calls (prefill(ahead=),
batch_engine._ahead, Executor.ssd_row_reads)."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph.exec import Executor  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402


class _Rows:
    """a HostRows whose tables keep one request per pending block (weights/rowtable.SsdRowTable): `got` = the reads really started"""

    def __init__(self):
        self.calls, self.got, self.pending = [], [], []

    def read_ahead(self, part, nxt=()):
        self.calls.append((list(part), list(nxt)))
        for c in (list(part), list(nxt)):
            if c and c not in self.pending:
                self.got.append(c)
                self.pending.append(c)
        self.pending.remove(list(part))                          # the forward takes its own rows


class _Ex:
    def __init__(self, ssd):
        self.ssd, self.state, self._host_rows = ssd, {}, _Rows()

    def ssd_row_reads(self):
        return self.ssd


def _table(prefetch):
    return SimpleNamespace(prefetch=lambda ids: None) if prefetch else torch.zeros(4, 4)


@pytest.mark.parametrize("block,pf,want", [("ple_ngram", True, True), ("engram", True, True), ("ple_ngram", False, False), ("mlp", True, False)])
def test_executor_ssd_row_reads(block, pf, want):
    tab = _table(pf)
    node = SimpleNamespace(id="n", block=block, params={}, weights={"table": "t"}, state=None)
    ex = SimpleNamespace(g=SimpleNamespace(nodes=[node]), w=lambda name: tab)
    assert Executor.ssd_row_reads(ex) is want
    assert ex._ssd_rr is want                              # probed once


def _pool(ex, ch):
    pool = SessionPool.__new__(SessionPool)
    pool.sess = {0: {"pos": 0, "ex": ex, "logits": None}}
    pool.max_ctx, pool._chunk, pool.be, pool._last_taps = 1 << 20, ch, None, {}
    runs = []

    def run(e, part, p0):
        runs.append((p0, list(part)))
        return torch.zeros(1)
    pool.run = run
    return pool, runs


@pytest.mark.parametrize("ssd,n,sizes", [(True, 8192, [2048] * 4), (False, 8192, [2048] * 4),
                                         (True, 5000, [2048, 2048, 904]), (True, 900, [900])])
def test_pool_prefill_chunk_plan_and_readahead(ssd, n, sizes):
    ex = _Ex(ssd)
    pool, runs = _pool(ex, 2048)
    ids = list(range(1, n + 1))
    pool.prefill(0, ids)
    assert [len(p) for _, p in runs] == sizes
    assert [p0 for p0, _ in runs] == [sum(sizes[:i]) for i in range(len(sizes))]
    assert sum((p for _, p in runs), []) == ids and pool.sess[0]["pos"] == n
    rows = [p for _, p in runs]
    assert ex._host_rows.calls == list(zip(rows, rows[1:] + [[]]))      # every read-ahead = exactly the chunk that runs next
    assert ex._host_rows.got == rows                                    # each chunk read once, the first one first


def test_pool_readahead_across_calls():
    ex = _Ex(True)
    pool, runs = _pool(ex, 2048)
    ids = list(range(1, 8193))
    pool.prefill(0, ids[:4096], ahead=ids[4096:8192])
    assert [len(p) for _, p in runs] == [2048, 2048]
    got = ex._host_rows.got
    assert got[-1] == ids[4096:6144]                                        # the next call's first chunk, read during this call's last one
    pool.prefill(0, ids[4096:8192])
    assert [len(p) for _, p in runs[2:]] == [2048, 2048]
    assert got == [p for _, p in runs]                                      # started warm: no second read of its first chunk
    assert sum((p for _, p in runs), []) == ids


def test_pool_readahead_mismatch_or_moved_session():
    ex = _Ex(True)
    pool, runs = _pool(ex, 2048)
    ids = list(range(1, 8193))
    pool.prefill(0, ids[:4096], ahead=ids[5000:7000])                       # the caller fed something else next
    n_pf = len(ex._host_rows.got)
    pool.prefill(0, ids[4096:8192])
    assert [len(p) for _, p in runs[2:]] == [2048, 2048]                    # cold again: its first chunk read first
    assert ex._host_rows.got[n_pf:] == [ids[4096:6144], ids[6144:8192]]


def test_batch_engine_ahead_slice():
    from kyojin_core.server.batch_engine import BatchGraphEngine
    feed = list(range(10000))
    sch = SimpleNamespace(_prefill_end=lambda pre, budget: min(len(feed), pre.off + 4096, 9000 if pre.off < 9000 else len(feed)))
    eng = SimpleNamespace(_feed=lambda s: feed, _mix_budget=lambda: 256, _prefill_end=sch._prefill_end)   # _prefill_end is the Tick default
    pre = SimpleNamespace(off=0, s=None)
    assert BatchGraphEngine._ahead(eng, pre, 4096) == feed[4096:8192] and pre.off == 0
    pre.off = 8192
    assert BatchGraphEngine._ahead(eng, pre, 808) == feed[9000:10000]       # the next slice as the next tick cuts it
    pre.off = 9000
    assert BatchGraphEngine._ahead(eng, pre, 1000) == [] and pre.off == 9000


def _spec(ex, ch):
    from kyojin_core.spec.graph_spec import GraphSpec
    runs = []

    def rows(part, a):
        runs.append((a, list(part)))
        return {"logits": torch.zeros(len(part), 3)}
    ns = GraphSpec.__new__(GraphSpec)
    ns.__dict__.update(taps=[], vram_off=False, dr=None, ex=ex, _rows=rows, _prefill_chunk=lambda n: ch, _graph_tail_rows=lambda: 0)
    return ns, runs, GraphSpec.prefill


@pytest.mark.parametrize("ssd,n,marks,sizes", [(True, 8192, None, [2048] * 4), (False, 8192, None, [2048] * 4),
                                               (True, 6000, [3000], [2048, 952, 2048, 952]), (True, 6000, [300], [300, 2048, 2048, 1604])])
def test_spec_prefill_chunk_plan_and_readahead(monkeypatch, ssd, n, marks, sizes):
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK", "2048")                    # the 8192-row big chunk is free-VRAM gated (prefill_big_chunk): pin the plan on a GPU host
    monkeypatch.delenv("KYOJIN_PREFILL_CHUNK_PROFILE", raising=False)
    ex = _Ex(ssd)
    ns, runs, prefill = _spec(ex, 2048)
    ids = list(range(1, n + 1))
    prefill(ns, ids, mark_at=marks)
    assert [len(p) for _, p in runs] == sizes
    assert sum((p for _, p in runs), []) == ids
    assert ex._host_rows.got[0] == runs[0][1]             # the first chunk read first
    if marks is None:
        assert ex._host_rows.got == [p for _, p in runs]  # then exactly the chunk that runs next
