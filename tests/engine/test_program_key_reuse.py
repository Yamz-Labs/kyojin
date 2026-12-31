"""A batch program is found by the ids of its lanes' state maps. After a reset, new maps can get the ids of older ones: the program must then read the new
slots, or be traced again, never the slots of the earlier wave."""
from types import SimpleNamespace as NS

import pytest

from kyojin_core.engine import graph_decode_ops as ops


@pytest.fixture
def wave(monkeypatch):
    r = object.__new__(ops.CompiledRounds)
    r._ACTIVE_POOL, r.STAT, r.XP = None, {"moves": 0}, NS(is_dev=lambda a: False)
    lanes = [NS(ex=NS(w=None, state={"rec": {}, "kv": {"k": i}})) for i in range(2)]
    key = (tuple(id(ln.ex.state) for ln in lanes), (1024, 1024), ((), ()))
    pool = {"rec": {"rec": {"S": None, "hist": None}}, "qsa_tail": {}}
    monkeypatch.setattr(ops.decode_plan, "lanes_sig", lambda lanes, is_dev: "now")

    def progs(slots, sig):
        return {key: ("prog", list(lanes), [], (pool, slots), [pool, slots], sig)}
    return r, lanes, key, pool, progs


def test_the_same_wave_keeps_its_program(wave):
    r, lanes, key, pool, progs = wave
    p = progs(r._unpooled(lanes, pool), "traced")
    assert r._adopt(p, key, lanes) is p[key] and r.STAT["moves"] == 0


def test_reused_ids_read_the_slots_of_the_new_wave(wave):
    r, lanes, key, pool, progs = wave
    p = progs([{}, {}], "now")
    e = r._adopt(p, key, lanes)
    assert e is p[key] and all(a is b for a, b in zip(e[4][1], r._unpooled(lanes, pool), strict=True))


def test_reused_ids_with_another_structure_are_traced_again(wave):
    r, lanes, key, pool, progs = wave
    p = progs([{}, {}], "older")
    assert r._adopt(p, key, lanes) is None and key not in p
