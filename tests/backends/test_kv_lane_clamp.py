"""A lane's stores stop at the served context (+ the verify rows, one page), not at the next growth step: first allocation, growth, clone after a reset, drafter,
and the admission bills the rows the lane really holds."""
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import tokidx_static as TS  # noqa: E402
from kyojin_core.engine import kv_ring  # noqa: E402
from kyojin_core.kv import qc_static as QC  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402

CTX, N, TOP = 33280, 33000, 33536                                          # by live length alone N rows take 36864; TOP = CTX + 16 in whole pages
H, D = 2, 8


def _kv(st, need, n0=0):
    QC.ensure(st, need, n0, H, D, "cpu", None)
    return st["kk"]


def _packed(st, need, n0=0):
    QC.ensure(st, need, n0, 1, 32, "cpu", (4, 4))
    assert st["sk"].shape[1] == st["vv"].shape[1] == st["kk"].shape[1]
    return st["kk"]


def _window(st, need, n0=0):
    kv_ring.ensure_static_kv(st, torch, H, D, need, 0, False, "cpu")
    return st["kk"]


def _index(st, need, n0=0):
    TS.ensure(st, need, D, "cpu")
    return st["ikbuf"]


STORES = [(_kv, 1), (_packed, 1), (_window, 1), (_index, 0)]


@pytest.mark.parametrize("store,axis", STORES)
def test_a_store_stops_at_the_context(store, axis):
    rows = lambda st, need: store(st, need).shape[axis]
    assert rows({"max_ctx": CTX}, N) == TOP                                 # first allocation
    st = {"max_ctx": CTX}
    assert rows(st, 1000) == 1024                                           # a short session stays live-sized
    st["n"] = 1000
    assert rows(st, N) == TOP                                               # growth
    buf = store(st, CTX + 16)
    assert store(st, CTX) is buf                                            # the last rows and the drafts past them: no other growth
    assert rows(st, TOP + 1) > TOP                                          # a need past the bound still gets its rows
    assert rows({}, N) == 36864                                             # context unknown: by live length, as before


def test_the_last_row_and_the_draft_rows_past_it_are_written():
    T = 8
    k = torch.arange(1, T + 1, dtype=torch.float32).reshape(T, 1, 1).expand(T, H, D)
    st = {"max_ctx": CTX}
    _window(st, N)
    st["n"] = CTX - 1
    _window(st, CTX - 1 + T)
    kv_ring.write_window_kv(st, torch, k, -k, CTX - 1, 0, False)            # row CTX - 1 (the last of the context) and T - 1 drafts
    assert st["kk"].shape[1] == TOP and st["n"] == CTX - 1 + T
    assert torch.equal(st["kk"][0, CTX - 1:CTX - 1 + T, 0].float(), k[:, 0, 0]) and torch.equal(st["vv"], -st["kk"])
    ix = {"max_ctx": CTX}
    _index(ix, N)
    ix["n"] = CTX - 1
    _index(ix, CTX - 1 + T)
    TS.append(ix, k[:, 0], CTX - 1)
    assert ix["ikbuf"].shape[0] == TOP and torch.equal(ix["ikbuf"][CTX - 1:CTX - 1 + T].float(), k[:, 0])


def _lane():
    return {"kv0": {"spec": {"kind": "kv"}, "max_ctx": CTX}, "ix0": {"spec": {"kind": "ix"}, "max_ctx": CTX}}


def test_a_clone_after_a_reset_keeps_the_clamp():
    src, dst = _lane(), _lane()
    _kv(src["kv0"], N)[:, N - 1] = 3
    _index(src["ix0"], N)[N - 1] = 5
    src["kv0"]["n"] = src["ix0"]["n"] = N
    SI.reset_states(dst)                                                    # what SessionPool._clone_prefix does to its target
    assert all(st["max_ctx"] == CTX for st in dst.values())
    snaps = {"kv0": ("n", N), "ix0": ("hook", "token_index_static", TS.mark(src["ix0"], N))}
    assert SI.clone_prefix(src, dst, N, src_pos=N, psnap=snaps)
    kv, ix = dst["kv0"], dst["ix0"]
    assert kv["kk"].shape[1] == kv["vv"].shape[1] == ix["ikbuf"].shape[0] == TOP
    assert bool((kv["kk"][:, N - 1] == 3).all()) and bool((ix["ikbuf"][N - 1] == 5).all()) and kv["n"] == ix["n"] == N
    bufs = kv["kk"], ix["ikbuf"]
    assert _kv(kv, CTX + 16, N) is bufs[0] and _index(ix, CTX + 16) is bufs[1]      # the clone reads and drafts to the end in place


def test_a_mark_that_moves_the_index_keeps_the_clamp():
    st = {"max_ctx": CTX}
    _index(st, N)
    st["n"] = CTX
    marks = [TS.mark(st, CTX), TS.mark(st, N)]
    TS.own(st, N)                                                           # back under the longer mark: the session takes a fresh buffer
    assert st["ikbuf"].shape[0] == TOP and marks[1]["ikbuf"].data_ptr() == st["ikbuf"].data_ptr()


def test_the_drafter_grows_to_the_context(monkeypatch):
    from kyojin_core.backends import caps
    from kyojin_core.spec.heads.mtp_head import PackMTPHead
    monkeypatch.setattr(caps, "on_accel", lambda dev: True)
    m = object.__new__(PackMTPHead)
    m.store, m.nkv, m.nh, m.hd, m.ctx, m.max_ctx = "keys", H, H, D, None, CTX
    m.be = NS(static_kv_ok=lambda *a: True)
    m.state = {"kv": {"kk": torch.zeros(H, 2048, D), "vv": torch.zeros(H, 2048, D), "n": 5}}
    m.ensure(N, "cpu")
    assert m.kv_rows() == 33792                                             # N in the head's 1024-row steps, no slack past the context


def test_admission_bills_the_rows_a_lane_holds(monkeypatch):
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.test_batch_engine import BPool
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=CTX, slots=4, log=lambda *a: None)
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))     # not unified: the 1 GiB margin
    lane = {"max_ctx": CTX}
    held = _kv(lane, CTX).shape[1]
    assert held == TOP
    row = 2 * H * D * lane["kk"].element_size()
    eng.pool.sess = {1: {"ex": NS(state={"kv0": lane}), "pos": 512}}
    eng.act = {1: NS(sid=1, dr=None, s=NS(ids=[0] * N, max_new=CTX - N))}                   # at the clamp: owes nothing
    free = {"b": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free["b"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    new = NS(ids=[0] * N, max_new=CTX - N)
    free["b"] = (1 << 30) + held * row + 10
    assert eng._vram_admits(new)                                            # its own store is the whole bill
    free["b"] = (1 << 30) + (held - 1) * row
    assert not eng._vram_admits(new)
    assert not eng.stats.get("admit_vram_error")
