# SPDX-License-Identifier: MIT
"""N concurrent users on one long shared prefix (the 8u@32K / 134K cells): after the prefix is cached once, EVERY user must resume at the
common prefix, not only the first slots (users past the slot count used to fall back to a grid mark and re-prefill the rest)."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from tests.server.test_prefix_lead_marks import OPEN, SYS, RingPool, _wave, ask, ref, user  # noqa: E402

SHARED = SYS + [(i * 7) % 50 + 2 for i in range(200)]


@pytest.mark.parametrize("users,slots", [(4, 4), (8, 4), (12, 4)])
def test_every_fork_resumes_at_the_shared_prefix(monkeypatch, users, slots):
    monkeypatch.setenv("KYOJIN_PC_MIN", "16")
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 2)
    eng = BatchGraphEngine(RingPool(slots), ctx=1024, slots=slots, log=lambda *a: None)
    eng.start()
    try:
        warm = SHARED + user(99, 0) + OPEN
        ask(eng, warm, sys_len=len(SHARED), n=2)
        prompts = [SHARED + user(k, 1) + OPEN for k in range(users)]
        got = _wave(eng, prompts)
        cached = [c for _, c in got]
        for (toks, c), p in zip(got, prompts):
            assert toks == ref(p, 6)
        assert min(cached) >= 0.95 * len(SHARED), cached
    finally:
        eng.stop()


@pytest.mark.parametrize("users,slots", [(4, 4), (8, 4), (8, 8)])
def test_completions_forks_without_cuts_after_a_previous_wave(monkeypatch, users, slots):
    """no chat cuts (completions API): wave 1 leaves kept sessions marked only by the default tail + grid marks; wave 2 shares the long prefix"""
    monkeypatch.setenv("KYOJIN_PC_MIN", "16")
    monkeypatch.setattr("kyojin_core.engine.sched.pc_grid", lambda: 64)
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 2)
    eng = BatchGraphEngine(RingPool(slots, delay=0.02 if slots == 8 else 0), ctx=1024, slots=slots, log=lambda *a: None)
    eng.start()
    try:
        def wave(tag, n):
            ps = [SHARED + user(k, tag) + OPEN for k in range(n)]
            hs = [eng.submit(list(p), max_new=6, stop_ids=()) for p in ps]
            res = []
            for h in hs:
                while True:
                    e = h.events.get(timeout=20)
                    if e[0] == "done":
                        res.append(e[2]["cached_tokens"]); break
            return res
        c1 = wave(1, min(slots, 4))
        c2 = wave(2, users)
        print("wave1", c1, "wave2", c2, "shared", len(SHARED))
        assert min(c2) >= 0.95 * len(SHARED), (c1, c2)
    finally:
        eng.stop()
