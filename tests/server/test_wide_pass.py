"""batch_engine._pass_budget: a mixed pass takes the big rung when more prompt than one budget waits and the memory holds it."""
import types

import pytest

pytest.importorskip("torch")
from kyojin_core.backends import caps
from kyojin_core.server import batch_engine as B
from kyojin_core.spec import graph_spec

GIB = 2 ** 30
ROW = 0.3 * 2 ** 20


class _Be:
    device_kind = "cuda"
    prefill_chunk = None


def _engine(prompts, row_bytes=ROW):
    lanes = [types.SimpleNamespace(sid=i, nxt=None, off=0, s=types.SimpleNamespace(ids=[0] * n)) for i, n in enumerate(prompts)]
    eng = types.SimpleNamespace(pool=types.SimpleNamespace(be=_Be(), sess={}), _row_bytes=row_bytes, _step_base=0, _lanes=lambda: lanes)
    eng._wide_pass = types.MethodType(B.BatchGraphEngine._wide_pass, eng)
    return eng


def _rows(monkeypatch, free_gib, prompts, **kw):
    monkeypatch.delenv("KYOJIN_PREFILL_BUDGET", raising=False)
    monkeypatch.delenv("KYOJIN_PREFILL_CHUNK", raising=False)
    for mod in (caps, graph_spec):
        monkeypatch.setattr(mod, "alloc_free_bytes", lambda: int(free_gib * GIB))
    # the discrete-card policy: a build with fixed prompt rows (ROCm) takes its own solo rows before this rule
    monkeypatch.setattr(caps, "of", lambda *a, **k: caps._PROFILES[(False, True)])
    return B.BatchGraphEngine._pass_budget(_engine(prompts, **kw))


def test_more_prompt_than_a_budget_takes_the_big_rung(monkeypatch):
    assert _rows(monkeypatch, 4.0, [4000] * 8) == 4096


def test_one_prompt_over_a_budget_is_read_whole(monkeypatch):
    assert _rows(monkeypatch, 4.0, [3000]) == 3000


def test_tight_memory_keeps_the_budget(monkeypatch):
    assert _rows(monkeypatch, 1.2, [4000] * 8) == B.PREFILL_CHUNK


def test_rows_dearer_than_the_rule_keep_the_budget(monkeypatch):
    assert _rows(monkeypatch, 4.0, [4000] * 8, row_bytes=2 ** 20) == B.PREFILL_CHUNK


def test_unmeasured_or_little_prompt_keeps_the_budget(monkeypatch):
    assert _rows(monkeypatch, 5.0, [4000] * 8, row_bytes=0) == B.PREFILL_CHUNK     # an unmeasured pass on a tight card is smaller still
    assert _rows(monkeypatch, 4.0, [900]) == B.PREFILL_CHUNK


def test_rows_set_by_hand_win(monkeypatch):
    engine = _engine([4000] * 8)
    monkeypatch.setenv("KYOJIN_PREFILL_BUDGET", "1024")
    assert B.BatchGraphEngine._pass_budget(engine) == 1024
