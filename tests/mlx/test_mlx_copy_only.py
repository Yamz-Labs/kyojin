# SPDX-License-Identifier: MIT
"""The copy-only drafter on the MLX engine (no draft head: spec/drafters.CopyDrafter(copy_only=True) under SpecController(head=False)): plain tokens run as
pipelined stretches (engine/lone.LoneRun._plain, the plain greedy decode's rate) that end only when the controller's 16-gram index has a copy that
pays; the copy is verified in one multi-row round. Real compiled Stepper on the swa_pool + MLA toy, virtual clock: tokens == plain greedy,
the state left for the next request is exact, copies happen on repeated text, a seeded request's text does
not depend on the drafts, a penalized one decodes plain."""
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.spec.drafters import CopyDrafter  # noqa: E402
from tests.mlx import test_mlx_be_pipelined as BP  # noqa: E402
from tests.mlx import test_mlx_spec_rewind as TR  # noqa: E402


@pytest.fixture
def copy_stepper(monkeypatch):
    for k in ("KYOJIN_SPEC", "KYOJIN_SPEC_POLICY", "KYOJIN_SPEC_MAXD"):
        monkeypatch.delenv(k, raising=False)
    orig = BP._stepper

    def mk(depth=7, taps=False):
        st = orig(depth=depth, taps=False)
        st.drafter = CopyDrafter(copy_only=True)
        return st
    monkeypatch.setattr(BP, "_stepper", mk)


def _period(n):
    """a prompt whose greedy continuation is a copy of earlier text: the toy's own plain output, fed back as the prompt"""
    base = TR.plain(True, BP.IDS, n)
    return BP.IDS + base


def test_copy_only_equals_plain_and_stays_pipelined(monkeypatch, copy_stepper):
    p2 = _period(40)
    reqs = [(BP.IDS, dict(max_new=60)), (p2, dict(max_new=40))]
    got, stats, launches = BP._serve(monkeypatch, reqs)
    assert got[0][0] == TR.plain(True, BP.IDS, 60) and got[0][1] == "length"
    assert got[1][0] == TR.plain(True, p2, 40)
    for toks, why, fed, n in got:
        assert n == len(fed)                                          # the state the next request reuses is exactly what was fed
    assert stats["spec_pipelined_plain"] > 0, stats
    assert sum(launches) > 0.5 * len(launches)                        # plain tokens one step ahead (lazy token), not synced rounds


def test_copy_only_copies_repeated_text(monkeypatch, copy_stepper):
    from kyojin_core.spec import policy
    seen = []
    orig = policy.SpecController.observe

    def obs(self, accepted, emitted, round_ms, drafted, captured=False):
        if self.mode == "ng":
            seen.append((drafted, accepted))
        return orig(self, accepted, emitted, round_ms, drafted, captured=captured)
    monkeypatch.setattr(policy.SpecController, "observe", obs)
    p2 = _period(60)
    got, stats, _ = BP._serve(monkeypatch, [(p2, dict(max_new=48))])
    assert got[0][0] == TR.plain(True, p2, 48)
    assert seen and sum(a for _, a in seen) > 0, (seen, stats)       # the repeat was copied and accepted


def test_copy_only_seeded_sampled_text_is_the_plain_text(monkeypatch, copy_stepper):
    """a seeded request is drafted like any other (one draw a text position): copies are accepted and the text is plain sampling's"""
    from kyojin_core.server.api import Sampling
    reqs = [(_period(60), dict(max_new=48, sampling=Sampling(t, 1.0, 0, 0.0, seed=s))) for t in (0.15, 0.8) for s in (1, 2, 3)]
    got, stats, _ = BP._serve(monkeypatch, reqs)
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "0")
    ref, ref_stats, _ = BP._serve(monkeypatch, reqs)
    assert [r[0] for r in got] == [r[0] for r in ref]
    assert stats.get("spec_accepted", 0) > 0 and not ref_stats.get("spec_rounds"), (stats, ref_stats)


def test_copy_only_penalized_is_plain_decode(monkeypatch, copy_stepper):
    from kyojin_core.server.api import Sampling
    got, stats, _ = BP._serve(monkeypatch, [(BP.IDS, dict(max_new=20, sampling=Sampling(0.8, 1.0, 0, 0.0, seed=1, repetition_penalty=1.1)))])
    assert len(got[0][0]) == 20
    assert not stats.get("spec_rounds") and "spec_pipelined_plain" not in stats, stats      # the engine's plain decode, no spec round
