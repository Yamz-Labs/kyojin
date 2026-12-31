"""Prompts that END in a mixed step of the real batch wave, on a real (toy, random weights) hybrid pack: greedy and sampled requests read their first token
off that pass (greedy: they go on as they would alone). mx.cpu, no checkpoint."""
import pytest

pytest.importorskip("mlx.core")
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.server.mlx_engine import MlxEngine  # noqa: E402
from tests.server.schedule_fuzz import drain  # noqa: E402
from tests.server.test_mlx_engine_smoke import CAP, CHUNK, _stepper  # noqa: E402

FIRST = [(7 * i + 3) % 96 for i in range(21)]
LATE = [[(11 * i + 5) % 96 for i in range(45)], [(13 * i + 1) % 96 for i in range(38)]]
SAMPLED = Sampling(temperature=1.0, seed=7)


def _make():
    st = _stepper()
    st.rebuild = _make
    return st


def _engine():
    logs = []
    eng = MlxEngine(_make, ctx=CAP - CHUNK, log=lambda *a: logs.append(" ".join(map(str, a))), chunk=CHUNK, slots=3)
    eng._load()
    eng._warm_up()
    return eng, logs


def _run(eng):
    while eng.q or eng._busy():
        eng._guarded_step()


def _reply(h):
    toks, (reason, _stats) = drain(h)
    return toks, reason


@pytest.mark.parametrize("sampling", [None, SAMPLED], ids=["greedy", "sampled"])
def test_a_prompt_that_ends_in_a_mixed_step_gets_its_reply(monkeypatch, sampling):
    monkeypatch.setenv("KYOJIN_MLX_MIX_ROWS", str(CHUNK))
    kw = {} if sampling is None else {"sampling": sampling}
    want = []                                                        # every prompt alone, on a server of its own
    for ids, n in [(FIRST, 30)] + [(p, 6) for p in LATE]:
        eng, _ = _engine()
        h = eng.submit(ids, max_new=n, **kw)
        _run(eng)
        want.append(_reply(h))
    eng, logs = _engine()
    a, late = eng.submit(FIRST, max_new=30, **kw), []
    push = a.session.push

    def pushed(tok):
        out = push(tok)
        if a.session.n_gen >= 2 and not late:                        # both long prompts arrive while the first one decodes
            late.extend(eng.submit(p, max_new=6, **kw) for p in LATE)
        return out
    a.session.push = pushed
    _run(eng)
    got = [_reply(h) for h in [a, *late]]
    assert [reason for _, reason in got] == ["length"] * 3, logs[-3:]
    assert eng.stats["mixed_steps"] > 0 and eng.stats["errors"] == 0, logs[-3:]
    if sampling is None:
        assert got == want
    else:                                                            # sampled: one reply differs from its solo run after 12 tokens on this toy, on d6dc6f484 too
        assert [len(toks) for toks, _ in got] == [30, 6, 6]
