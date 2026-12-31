"""A chat continued in place is billed for the KV it does not hold yet, under the usual margin (billed for all of it, a 327K chat was dropped and
read again from 0 with 6.4 GiB free). kv_budget.admit_bytes on a fake card."""
from types import SimpleNamespace

import pytest

from kyojin_core.engine import kv_budget as KB

M = KB.MIB


def admit(kv, free, held, *, kept=1, running=False, in_place=True, holder=True, fixed=512, active=(), freed=0):
    """a request asking `kv` MiB of rows (one row = 1 MiB), the first of `kept` kept sessions holding its prefix and `held` MiB of KV; each session evicted
    frees `freed` MiB -> (admitted, sessions left, notes)"""
    left, notes = list(range(kept)), []

    def evict_one(spare):
        victim = next((s for s in left if s not in spare), None)
        if victim is not None:
            left.remove(victim)
        return victim is not None
    ops = SimpleNamespace(cached=lambda: 0, flush=lambda: None, kept=lambda: len(left), running=lambda: running, note=notes.append,
                          trace=lambda *a: None, spare=lambda: [0] if holder else [], in_place=lambda: in_place, held_kv=lambda: (held * M, 0),
                          evict_one=evict_one, drop_kept=left.clear, solo_over=lambda m: False, reset_solo=lambda: None, evict=True)
    ok = KB.admit_bytes(M, fixed * M, 0, False, kv, list(active), row_bytes=0, mix_rows=1, unified=True,
                        dev_free=lambda unified: (free + freed * (kept - len(left))) * M, ops=ops)
    return ok, left, notes


# (KV asked, free, held) in MiB: measured bills and free RAM; `held` follows the 12.5% growth rule (15.02 KiB/token)
@pytest.mark.parametrize("kv, free, held", [(5479, 9248, 4326),       # follow-up at 262K
                                            (6562, 10906, 4337),      # 262K -> 327K
                                            (6849, 6586, 5407)])      # follow-up at 327K
def test_a_chat_continued_in_place_is_kept(kv, free, held):
    ok, left, notes = admit(kv, free, held)
    assert ok and left == [0] and "admit_vram_drop_kept" not in notes


def test_the_others_go_first_then_the_holder_stays():
    ok, left, notes = admit(6849, 5500, 5407, kept=3, freed=400)   # 1 eviction (400 MiB) already covers the 38 MiB reuse gap -> session 2 stays!
    assert ok and left == [0, 2] and notes[-1] == "admit_vram_reuse_kept"
    ok, left, notes = admit(6849, 5500, 5407, kept=3, freed=30)    # 2 evictions (60 MiB) needed -> both others go, holder stays
    assert ok and left == [0] and notes[-1] == "admit_vram_reuse_kept"
    ok, left, notes = admit(6849, 5500 + 1086, 5407, kept=3)       # they fit: nobody goes
    assert ok and left == [0, 1, 2] and notes == ["admit_vram_reuse_kept"]


@pytest.mark.parametrize("case", [dict(free=5400),                          # the delta would eat into the 4 GiB margin
                                  dict(free=6586, held=0),                  # nothing held: all of it is billed
                                  dict(free=6586, in_place=False),          # a clone takes its own rows
                                  dict(free=6586, holder=False)])           # not this request's chat
def test_otherwise_it_is_dropped(case):
    ok, left, notes = admit(**{"kv": 6849, "held": 5407, **case})
    assert ok and left == []


def test_a_longer_chat_does_not_pay_for_the_running_requests():
    """the kept chat holds more rows than this request asks: the surplus does not offset what a running lane still grows"""
    lane = (6000, 0, 0, 0, False)                                           # 6000 rows still to come
    ok, left, notes = admit(1000, 9000, 8000, running=True, fixed=0, active=[lane])
    assert not ok
