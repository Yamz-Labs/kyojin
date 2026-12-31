# SPDX-License-Identifier: MIT
"""The request side of the context plan (BatchGraphEngine.kv_admit, HTTP 413): every kept session's KV can make way, so a prompt is refused only when
the free memory and all of it together cannot hold it; else it goes on to admission, which queues and evicts. CPU, stubbed memory readings."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("torch")
from kyojin_core.server import batch_engine as BE  # noqa: E402
from kyojin_core.server import fit  # noqa: E402
from kyojin_core.server.api import PromptTooLong  # noqa: E402

G, ROW = 2 ** 30, 100 * 1024


@pytest.fixture
def engine(monkeypatch):
    """2 GiB free on the card, 8 kept conversations of 30K rows each (about 20 GiB beside the single one)"""
    monkeypatch.setattr(fit, "kv_row_bytes", lambda st: ROW if st else 0.0)
    monkeypatch.setattr(fit, "kv_rows_held", lambda st: st["rows"] if st else 0)
    monkeypatch.setattr(BE, "_rt", lambda: NS(accel=lambda: True))
    monkeypatch.setattr(BE._caps, "alloc_free_bytes", lambda *a: 2 * G)
    e = BE.BatchGraphEngine.__new__(BE.BatchGraphEngine)
    e.pool, e.sid = NS(sess={i: {"ex": NS(state={"rows": 30_000})} for i in range(8)}), 0
    return e


def test_kept_sessions_count_together_as_room(engine):
    engine.kv_admit(100_000)                                           # 9.5 GiB: more than the free memory and any one session


def test_a_prompt_the_card_cannot_hold_is_still_refused(engine):
    with pytest.raises(PromptTooLong, match="out of memory"):
        engine.kv_admit(300_000)                                       # 28.6 GiB against 2 free + 22.9 held


def test_the_start_up_fit_counts_the_warmed_session_alone(engine):
    room, grow = engine._plan_inputs(True)
    assert grow == ROW and room == 2 * G + 30_000 * ROW - fit.reserve_bytes()
