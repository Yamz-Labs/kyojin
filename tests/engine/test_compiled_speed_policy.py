# SPDX-License-Identifier: MIT
"""engine/decode_plan.speed_note: the eager / compiled verdict of a batched decode step, from round walls alone (no array library)."""
from types import SimpleNamespace as NS

from kyojin_core.engine import decode_plan

N = 8


def lanes(k: int = 4):
    ex = NS(w=object(), vision=None)
    return [NS(ex=ex, compile=True, aux=(), max_rows=8, drafter=None) for _ in range(k)]


def feed(tab, L, compiled, walls):
    for w in walls:
        decode_plan.speed_note(tab, L, compiled, w, 0, speed_n=N)
    return tab[id(L[0].ex.w), len(L)]


def test_a_loss_against_stale_eager_rounds_is_measured_again():
    """eager rounds of the warm-up (22 ms, another context) then compiled rounds while the clock ramps (32 -> 21 ms), then the steady 19.6:
    the compiled step stays"""
    tab, L = {}, lanes()
    feed(tab, L, False, [31.9, 22.4, 22.0, 21.7, 21.8, 21.9, 21.6, 21.6])
    rec = feed(tab, L, True, [32.1, 29.6, 25.8, 25.0, 23.5, 22.9, 22.1, 21.1])
    assert not rec["off"] and not rec["again"]                # still getting faster: no verdict
    rec = feed(tab, L, True, [19.6] * N)
    assert rec["kept"] and not rec["off"]


def test_a_slower_compiled_step_is_turned_off_after_fresh_eager_rounds():
    tab, L = {}, lanes()
    key = (id(L[0].ex.w), len(L))
    feed(tab, L, False, [1.0] * N)
    rec = feed(tab, L, True, [1.5] * N)
    assert rec["again"] and not rec["off"] and decode_plan.speed_eager(tab, key)
    rec = feed(tab, L, False, [1.0] * N)
    assert rec["off"] and not rec["again"] and decode_plan.speed_eager(tab, key)


def test_fresh_eager_rounds_that_lose_keep_the_compiled_step():
    tab, L = {}, lanes()
    feed(tab, L, False, [20.0] * N)
    assert feed(tab, L, True, [25.0] * N)["again"]
    rec = feed(tab, L, False, [27.0] * N)
    assert rec["kept"] and not decode_plan.speed_eager(tab, (id(L[0].ex.w), len(L)))


def test_one_verdict_per_pair():
    tab, L = {}, lanes()
    feed(tab, L, False, [2.0] * N)
    assert feed(tab, L, True, [1.0] * N)["kept"]
    assert not feed(tab, L, True, [9.0] * (4 * N))["off"]
