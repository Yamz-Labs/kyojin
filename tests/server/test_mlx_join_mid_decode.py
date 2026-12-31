"""The lone lane of a real (toy, random weights) hybrid pack goes on in the batch wave when company arrives in the middle of its reply: the window ring, the
compressed pool and the latent KV move with the reply so far, and both requests say what they say alone."""
import pytest

pytest.importorskip("mlx.core")
from kyojin_core.server.mlx_engine import MlxEngine  # noqa: E402
from tests.server.schedule_fuzz import drain  # noqa: E402
from tests.server.test_mlx_engine_smoke import CAP, CHUNK, _fresh, _stepper  # noqa: E402

FIRST, SECOND = [(7 * i + 3) % 96 for i in range(45)], [(11 * i + 5) % 96 for i in range(21)]


def _make():
    st = _stepper()
    st.rebuild = _make
    return st


@pytest.fixture(scope="module")
def alone():
    return _fresh(FIRST, 24)[0], _fresh(SECOND, 6)[0]


@pytest.mark.parametrize("at", [1, 2, 9])
def test_a_reply_goes_on_unchanged_when_company_arrives(alone, at):
    logs = []
    eng = MlxEngine(_make, ctx=CAP - CHUNK, log=lambda *a: logs.append(" ".join(map(str, a))), chunk=CHUNK, slots=2)
    eng._load()
    eng._warm_up()
    a, b = eng.submit(FIRST, max_new=24), []
    push = a.session.push

    def pushed(tok):
        out = push(tok)
        if a.session.n_gen >= at and not b:
            b.append(eng.submit(SECOND, max_new=6))
        return out
    a.session.push = pushed
    while eng.q or eng._busy():
        eng._guarded_step()
    assert (drain(a)[0], drain(b[0])[0]) == alone, logs[-3:]
    assert eng.stats["batch_promoted"] == 1, logs[-3:]
