"""Captured graphs kept across score-window buckets (Round._park): requests of alternating lengths (fn rocm-apu-b 10K / 8K / 8.6K) moved the
QSA / k-pool window (`_qcap`, part of every capture key) between buckets and recaptured every verify width + the draft chain inside each
request's decode (0.66-0.77 s, 12 % of it). A key that differs only in the window addresses the same buffers: its graph is parked and swapped
back; any other key change (capacity, buffer pointer) still drops everything. Fake graphs: no device needed."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.cuda import graph_decode as GD  # noqa: E402
from kyojin_core.engine import graph_decode_ops as GDO  # noqa: E402


class FakeGraph:
    n = 0

    def __init__(self):
        FakeGraph.n += 1
        self.id = FakeGraph.n
        self.replays = 0

    def replay(self):
        self.replays += 1


@pytest.fixture
def fake(monkeypatch):
    FakeGraph.n = 0
    monkeypatch.setattr(GDO.Round, "_new_graph", lambda self: FakeGraph())
    monkeypatch.setattr(GDO, "capture_into", lambda o, g, fn, pool=None, owner="graph", states=(): fn())
    monkeypatch.setattr(GDO.Round, "_may_warm", lambda self: False)
    monkeypatch.setattr(GDO, "pos_tables", lambda: ())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a, **k: None)
    monkeypatch.setattr(GDO, "GRAPH_WINDOW_KEYS", 3)


def key(qcap, cap=16648, rec=8):
    return (("kk", 66560), ("blk_k", cap, rec, qcap))


def slot(cur, pool: object = "shared"):
    out = {"n": 0}

    def fn():
        out["n"] += 1
        return {"cap": cur[0]}
    return GD.GraphFn(fn, key_fn=lambda: cur[0], warmups=0, pool=pool), out


def test_window_free_drops_only_the_window_fields():
    trunk = (("kda", (8, 1), (1, 2)), ("kk", 65792), ("blk_k", 16392, (8, 3), 4096), ("pk", 9, (4, 5), 2048), ("rope", ()))
    assert GD.window_free(trunk) == (("kda", (8, 1), (1, 2)), ("kk", 65792), ("blk_k", 16392, (8, 3)), ("pk", 9, (4, 5)), ("rope", ()))
    head = (key(4096), (("rope", ()),))                                   # GraphFn key: (key_fn(), _pos_tables())
    assert GD.window_free(head) == GD.window_free((key(2048), (("rope", ()),)))
    assert GD.window_free(key(4096, cap=20000)) != GD.window_free(key(4096))
    assert GD.window_free(None) is None and GD.window_free("head") == "head"


def test_window_bucket_back_and_forth_swaps_instead_of_recapturing(fake):
    cur = [key(4096)]
    s, ran = slot(cur)
    s.run(); s.run()                                                       # capture 4096 + replay
    g4096 = s.g
    cur[0] = key(2048)
    s.run()                                                                # new window: one capture, the 4096 graph parked
    assert (s.n_capture, s.n_swap) == (2, 0) and s.live()
    g2048 = s.g
    cur[0] = key(4096)
    out = s.run()                                                          # back: swapped in, no capture
    assert (s.n_capture, s.n_swap) == (2, 1) and s.g is g4096 and out == {"cap": key(4096)}
    cur[0] = key(2048)
    s.run()
    assert (s.n_capture, s.n_swap) == (2, 2) and s.g is g2048
    assert ran["n"] == 2                                                   # the body ran only inside the two captures


def test_capacity_change_drops_the_parked_graphs(fake):
    cur = [key(4096)]
    s, _ = slot(cur)
    s.run()
    cur[0] = key(2048)
    s.run()
    cur[0] = key(2048, cap=20000)                                          # KV / index buffer regrown: other buffers
    s.run()
    assert s.n_capture == 3 and not s._parked
    cur[0] = key(4096)                                                     # the old-buffer graphs are gone for good
    s.run()
    assert s.n_capture == 4 and s.n_swap == 0


def test_no_parking_without_a_shared_pool_or_when_disabled(fake, monkeypatch):
    cur = [key(4096)]
    s, _ = slot(cur, pool=None)                                            # private pools: keeping graphs would keep their memory
    s.run(); cur[0] = key(2048); s.run(); cur[0] = key(4096); s.run()
    assert (s.n_capture, s.n_swap) == (3, 0) and not s._parked
    monkeypatch.setattr(GDO, "GRAPH_WINDOW_KEYS", 0)
    cur[0] = key(4096)
    s, _ = slot(cur)
    s.run(); cur[0] = key(2048); s.run(); cur[0] = key(4096); s.run()
    assert (s.n_capture, s.n_swap) == (3, 0) and not s._parked


def test_parked_graphs_are_bounded_lru(fake):
    cur = [key(2048)]
    s, _ = slot(cur)
    for q in (2048, 4096, 8192, 16384, 32768):
        cur[0] = key(q)
        s.run()
    assert len(s._parked) == 3 and (key(2048), ()) not in s._parked           # 3 parked + the current one
    cur[0] = key(4096)
    s.run()
    assert s.n_swap == 1


def test_retire_parks_on_a_window_change_and_drops_on_a_capacity_change(fake):
    cur = [key(4096)]
    s, _ = slot(cur)
    s.run()
    s.retire((key(2048), ()))                                              # a slot key: GraphFn = (key_fn(), _pos_tables())
    assert s.g is None and (key(4096), ()) in s._parked and s.live()
    cur[0] = key(4096)
    s.run()
    assert s.n_swap == 1
    s.retire((key(4096, cap=20000), ()))
    assert s.g is None and not s._parked and not s.live()


def ikey(side, ptr=7):
    return ((("ikbuf", 8448, ptr, side), ("kk", 8448)), ())


def test_only_a_count_inside_the_crossing_is_a_passing_key():
    from kyojin_core.backends.tokidx_static import MOST_ROWS
    for side in (0, MOST_ROWS, True, False):                                # all keys kept, all selected, or a yes / no of known rows
        assert not GDO.passing_key(ikey(side)), side
    for side in range(1, MOST_ROWS):
        assert GDO.passing_key(ikey(side)), side
    assert not GDO.passing_key(None) and not GDO.passing_key(("head_pick", 6.0)) and not GDO.passing_key(key(4096))


def test_a_reply_crossing_the_top_k_and_the_next_one_capture_each_side_once(fake):
    """the side of a draft head's token index goes MOST_ROWS .. 0 during one reply and back with the next: the counts in between run eagerly beside
    the program in the slot, the two ends are captured once and swapped from then on"""
    cur = [ikey(8)[0]]
    s, ran = slot(cur)
    for reply in range(3):
        for side in (8, 8, 5, 3, 1, 0, 0):
            cur[0] = ikey(side)[0]
            s.run()
    assert s.n_capture == 2 and s.n_swap == 4 and s.n_eager == 9
    assert ran["n"] == 2 + 9                                                # the body: inside the two captures and on every passing count
    assert s.settled()
