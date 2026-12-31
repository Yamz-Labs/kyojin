"""A parked latent KV takes the rows it holds, not the capacity of its buffer."""
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.engine import host_park as HP  # noqa: E402
from kyojin_core.engine.kv_disk_adapters import torch_restore  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402


def _session(n, rows=400016, **extra):
    k = torch.zeros(rows, 64, dtype=torch.float16)
    k[:n - extra.get("_base", 0)] = torch.randn(n - extra.get("_base", 0), 64).half()
    state = {"kv0": {"k": k, "n": n, "max_ctx": 400000, "_latent": 1, **extra}}
    ids = list(range(n))
    return {"ex": SimpleNamespace(state=state, rope_delta=0), "psnap": (ids, {"kv0": ("n", n)}), "pos": n}, ids


def _bytes(tree):
    return sum(a.numel() * a.element_size() for a in HP._arrays(tree))


def test_a_short_prompt_parks_its_rows_and_restores():
    sess, ids = _session(2500)
    marks, held, by_row = HP.held_marks(sess, ids)
    tree = marks[0][1]
    assert by_row and held == ids and _bytes(tree) == 2500 * 64 * 2
    fresh, _ = _session(1, rows=1)
    assert torch_restore(fresh, tree, ids, 2500)
    st = fresh["ex"].state["kv0"]
    assert st["n"] == 2500 and torch.equal(st["k"][:2500], sess["ex"].state["kv0"]["k"][:2500])


def test_a_mark_whose_window_was_shifted_out_is_refused():
    sess, ids = _session(3000, rows=4096, _swin=512, _base=1024, base=torch.tensor([1024], dtype=torch.int32))
    tree = HP.held_marks(sess, ids)[0][0][1]
    assert _bytes(tree["kv0"][1]["k"]) == (3000 - 1024) * 64 * 2
    fresh, _ = _session(1, rows=1)
    assert torch_restore(fresh, dict(tree), ids, 2000)
    assert not torch_restore(_session(1, rows=1)[0], dict(tree), ids, 1200)
    assert SI.rings_hold(sess["ex"].state, 3000, 2000) and not SI.rings_hold(sess["ex"].state, 3000, 1200)


def test_the_latent_store_is_the_growth_a_context_is_billed_for():
    from kyojin_core.engine import runtime_iface as RI
    glob = {"k": torch.zeros(1024, 64, dtype=torch.float16), "n": 5, "_latent": 1}
    windowed = {"k": torch.zeros(2048, 64, dtype=torch.float16), "n": 5, "_latent": 1, "_swin": 512}
    st = {"a": glob, "b": dict(glob), "c": windowed}
    assert RI.kv_row_bytes(st) == 2 * 64 * 2 and RI.kv_rows_held(st) == 1024


def _ringed(rows, cap=1024, win=512):
    kv = {"kk": torch.zeros(1, rows, 1), "vv": torch.zeros(1, rows, 1), "n": 0}
    swa = {"kk": torch.zeros(1, cap, 1), "vv": torch.zeros(1, cap, 1), "n": 0, "_ring": cap, "_ring_win": win}
    return {"ex": SimpleNamespace(state={"kv": kv, "swa": swa}, rope_delta=0), "pos": 0}


def _read(sess, upto, salt):
    """rows [pos, upto) of conversation `salt` are written, the window ring by position"""
    for i in range(sess["pos"], upto, 256):
        at = torch.arange(i, min(upto, i + 256))
        for name, st in sess["ex"].state.items():
            to = at % st["_ring"] if "_ring" in st else at
            st["kk"][0, to, 0] = (at + salt).float()
            st["vv"][0, to, 0] = (at - salt).float()
    for st in sess["ex"].state.values():
        st["n"] = upto
    sess["pos"] = upto


def _window(sess, n, win=512):
    st = sess["ex"].state["swa"]
    return st["kk"][0, torch.arange(n - win, n) % st["_ring"], 0]


def _turn(n, salt, reply=2000, lead=None):
    """a turn: an optional earlier cut, the prompt-end mark at n, then a reply long enough to write over the mark's window"""
    sess = _ringed(n + reply)
    ids = [salt * 1000000 + i for i in range(n)]
    for at in filter(None, (lead,)):
        _read(sess, at, salt)
        SI.mark_prefix(sess, ids[:at], lead=True)
    _read(sess, n, salt)
    SI.mark_prefix(sess, ids)
    _read(sess, n + reply, salt)
    assert not SI.rings_hold(sess["ex"].state, sess["pos"], n)
    return sess, ids


def _back(park, ids, n, salt):
    tree, _ = park.load(ids + [1], n)
    fresh = _ringed(8)
    assert torch_restore(fresh, tree, ids, n)
    assert torch.equal(_window(fresh, n), torch.arange(n - 512, n).float() + salt)
    assert torch.equal(fresh["ex"].state["kv"]["kk"][0, :n, 0], torch.arange(n).float() + salt)


def test_a_written_over_prompt_end_parks_from_its_durable_copy():
    sess, ids = _turn(3000, 7)
    said = []
    park = HP.HostPark(log=said.append, free=lambda: 1 << 30)
    assert park.save(sess, ids, [99], keep=4, least=128)
    assert park.peek(ids + [1]) == 3000 and len(said) == 1
    _back(park, ids, 3000, 7)


def test_an_uncopyable_deepest_mark_falls_back_to_an_earlier_one():
    sess, ids = _turn(3000, 7, lead=2000)
    sess["lead_snaps"] = [e for e in sess["lead_snaps"] if len(e[0]) == 2000]     # (the durable copy went to the byte cap)
    said = []
    park = HP.HostPark(log=said.append, free=lambda: 1 << 30)
    assert park.save(sess, ids, [99], keep=4, least=128)
    assert park.peek(ids + [1]) == 2000 and "written over" in said[0] and "falling back to 2000" in said[0]
    _back(park, ids[:2000], 2000, 7)


def test_a_lost_prompt_end_mark_still_parks_the_earlier_cut():
    sess, ids = _turn(3000, 7, lead=2000)
    sess.pop("psnap")
    sess["lead_snaps"] = [e for e in sess["lead_snaps"] if len(e[0]) == 2000]
    park = HP.HostPark(log=lambda *_: None, free=lambda: 1 << 30)
    assert park.save(sess, ids, [99], keep=4, least=128) and park.peek(ids + [1]) == 2000


def test_the_two_reasons_are_told_apart():
    sess, ids = _turn(3000, 7)
    sess["lead_snaps"] = []
    said = []
    park = HP.HostPark(log=said.append, free=lambda: 1 << 30)
    assert not park.save(sess, ids, [99], keep=4, least=128)
    sess.pop("psnap")
    assert not park.save(sess, ids, [99], keep=4, least=128)
    assert "state cannot be copied: the window ring" in said[0] and "no prompt-end mark" not in said[0]
    assert "no prompt-end mark" in said[1] and "cannot be copied" not in said[1]


def test_four_100k_conversations_all_come_back():
    n = 100_000
    turns = [_turn(n, salt) for salt in (1, 2, 3, 4)]
    one = HP.HostPark(log=lambda *_: None, free=lambda: 1 << 30)
    assert one.save(*turns[0], [99], keep=8, least=128)
    size = one.bytes()
    park = HP.HostPark(log=lambda *_: None)
    park.free = lambda: 8 * size - park.bytes()                        # a quarter of this holds 2 of them, RAM_SHARE holds 4
    for sess, ids in turns:
        assert park.save(sess, ids, [99], keep=8, least=128)
    assert len(park) == 4
    for salt, (_, ids) in zip((1, 2, 3, 4), turns):
        assert park.peek(ids + [1]) == n
        _back(park, ids, n, salt)


def test_the_budget_never_passes_the_floor(monkeypatch):
    from kyojin_core.graph import sessions
    monkeypatch.setattr(sessions, "_host_mem", lambda: (31 << 30, 62 << 30))
    above_u = HP._ram_free(unified=True)
    assert above_u == (31 << 30) - (62 << 30) // HP.FLOOR_FRAC
    assert int(above_u * HP.RAM_SHARE) <= min(above_u, int((31 << 30) * 0.6))
    above_d = HP._ram_free(unified=False)
    assert above_d == (31 << 30) - min((62 << 30) // HP.FLOOR_FRAC, HP.DISCRETE_FLOOR_CAP)
    assert int(above_d * HP.RAM_SHARE) <= min(above_d, int((31 << 30) * 0.6))


def test_a_saved_prefix_of_500k_token_ids_is_walked_without_asking_each_id(monkeypatch):
    """a drafter's parked payload holds token id lists: asking is_array of every id took 743 s at 523K tokens"""
    ids, h = list(range(500_000)), torch.arange(4.0)
    tree = {"__dr__": {"ids": ids, "marks": {len(ids): (ids, h)}, "n": len(ids), "ctx": None, "tag": ("q", b"", 1.5, True)}}
    asked, real = [], HP.is_array
    monkeypatch.setattr(HP, "is_array", lambda x: asked.append(type(x)) or real(x))
    t0 = time.perf_counter()
    found, got = list(HP._arrays(tree)), HP._copy(tree, {}, {})
    assert time.perf_counter() - t0 < 1.0
    assert not {int, float, str, bytes, bool, type(None)} & set(asked)
    assert len(found) == 1 and found[0] is h
    dr = got["__dr__"]
    copy = dr["marks"][len(ids)][1]
    assert dr["ids"] == ids and dr["marks"][len(ids)][0] == ids and torch.equal(copy, h) and copy.data_ptr() != h.data_ptr()
    assert (dr["n"], dr["ctx"], dr["tag"]) == (len(ids), None, ("q", b"", 1.5, True)) and type(dr["tag"][3]) is bool
