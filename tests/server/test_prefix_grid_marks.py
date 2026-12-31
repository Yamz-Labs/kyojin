# SPDX-License-Identifier: MIT
"""Sequential requests sharing only a LEADING part of a prompt, no template cut (completions API: the same document, another question).
Strix q35 / glm / fn read 6000 shared tokens of a 6200-token prompt again from 0 (cached 0, three models), because the only mark of the kept prompt sat 8
token before its end and a recurrent / ring state restores only at a mark. default_cuts now adds grid marks below it (pc_grid)."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.engine import sched  # noqa: E402
from kyojin_core.engine.sched import default_cuts  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from tests.server.test_prefix_lead_marks import ref  # noqa: E402


def test_default_cuts_grid_marks(monkeypatch):
    monkeypatch.delenv("KYOJIN_PC_KEEP", raising=False)
    assert default_cuts(list(range(1000))) == (999,)                              # below one grid step: the tail mark only (unchanged)
    assert default_cuts(list(range(6200))) == (4096, 6199)
    assert default_cuts(list(range(9000))) == (4096, 8192, 8999)
    assert default_cuts(list(range(6200)), tail=False) == ()                      # row-counter KV rewinds anywhere: no mark
    assert default_cuts(list(range(6200)), (300,)) == (300,)                      # the template's cuts win, no grid
    assert default_cuts(list(range(6200)), (100, 300)) == (100, 300)              # multi-turn / system cuts: kept verbatim even when a cut is inside the tail
    monkeypatch.setenv("KYOJIN_PC_KEEP", "0")
    assert default_cuts(list(range(6200))) == ()


def test_a_grid_mark_inside_the_prompt_tail_is_dropped(monkeypatch):
    """A grid mark with at most PF_TAIL_ROWS rows between it and the prompt-end mark is dropped: the tail chunk reads those rows anyway and the mark
    would only cut one more short forward off, which re-pays the per-chunk fixed cost (RTX 3090 inkling2 raw-MoE 8512-token prompt: 8192 + 319 + 1
    rows = 1530 + 248-460 + 47-119 ms -> one 8511-row chunk + the last token)."""
    monkeypatch.delenv("KYOJIN_PC_KEEP", raising=False)
    g = sched.pc_grid_for(False)                                                  # 8192 on the lone-prefill server
    assert default_cuts(list(range(8705)), grid=g) == (8704,)                     # 8704 - 8192 = 512 = PF_TAIL_ROWS: dropped
    assert default_cuts(list(range(8706)), grid=g) == (8192, 8705)                # 513 rows after it: kept
    assert default_cuts(list(range(8512)), grid=g) == (8511,)                     # the board's 8K prompt


def test_pc_grid_for_only_the_batch_spec_server_keeps_4096():
    import os
    os.environ.pop("KYOJIN_PC_KEEP", None)
    assert sched.pc_grid_for(True) == 4096
    assert sched.pc_grid_for(False) == 8192
    assert default_cuts(list(range(9000)), grid=sched.pc_grid_for(False)) == (8192, 8999)


def test_default_cuts_grid_is_thinned_to_the_max_and_keeps_the_deepest(monkeypatch):
    monkeypatch.delenv("KYOJIN_PC_KEEP", raising=False)
    out = default_cuts(list(range(33000)))
    grid, tailc = out[:-1], out[-1]
    assert tailc == 32999 and len(grid) <= sched.pc_grid_max()
    assert grid[-1] == 28672 and all(c % 4096 == 0 for c in grid) and list(grid) == sorted(grid)   # 32768 was 231 rows before the end mark: dropped
    out = default_cuts(list(range(34200)))                                        # 1231 rows after 32768: kept, and the 8 marks thin to the max
    assert out[-1] == 34199 and len(out) - 1 <= sched.pc_grid_max() and out[-2] == 32768


def ask0(eng, ids, n=6):
    h = eng.submit(list(ids), max_new=n, cuts=(), stop_ids=())
    toks = []
    while True:
        e = h.events.get(timeout=20)
        if e[0] == "tok":
            toks.append(e[1])
        elif e[0] == "done":
            return toks, e[2]["cached_tokens"]


@pytest.mark.parametrize("kind", ["batch", "solo"])
def test_sequential_shared_leading_prefix_is_reused(monkeypatch, kind):
    from tests.server.test_prefix_lead_marks import RingPool, RingSoloPool
    monkeypatch.setenv("KYOJIN_PC_MIN", "16")
    monkeypatch.setattr(sched, "pc_grid", lambda: 128)                      # the toy's scale of 4096
    monkeypatch.setattr(sched, "pc_grid_for", lambda _bs: 128)              # same scale for both serving modes
    batch = kind == "batch"
    pool = RingPool(4) if batch else RingSoloPool(True)
    pool.max_ctx = 2048
    eng = BatchGraphEngine(pool, slots=4 if batch else 1, ctx=2048, log=lambda *a: None)
    eng.start()
    got = []
    try:
        shared = [(i * 11) % 50 + 2 for i in range(1400)]
        for k in range(3):
            ids = shared + [(k * 17 + i * 5) % 50 + 2 for i in range(40)]          # 1400 shared + 40 own tokens
            toks, c = ask0(eng, ids)
            assert toks == ref(ids, 6), k                                          # exact: the restored mark holds the right state
            got.append(c)
    finally:
        eng.stop()
    # end = 1439: the grid marks 1024..1408 sit inside the PF_TAIL_ROWS tail (1439 - 1408 = 31) and are dropped; the deepest kept is 896 (543 rows
    # before the end mark), the deepest grid mark below the divergence that survives the tail rule; the third request may hit the lead mark (1400)
    assert got[0] == 0 and got[1] == 896 and 896 <= got[2] <= 1400, got
