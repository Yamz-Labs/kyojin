# SPDX-License-Identifier: MIT
"""Copy drafts of sampled requests on the stepper engine (MlxEngine, lone lane), host rows of numpy logits: no device draw. The joint law of the first tokens is
plain sampling's, the copies are accepted, a seeded request copies too and keeps the text of its seed. Toy law, prompt and chi-square: tests/spec/test_copies_when_sampled.py."""
import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mlx.core")

from kyojin_core.engine.stepper import StepperDefaults  # noqa: E402
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec import sampler as S  # noqa: E402
from kyojin_core.spec.drafters import CopyDrafter  # noqa: E402
from tests.spec import test_copies_when_sampled as T  # noqa: E402

ROWS = T.TABLE.numpy()


class PairStepper(StepperDefaults):
    """logits of a row = TABLE[token before, token]; the state is the text itself"""

    def __init__(self, drafter=None):
        self.chunk, self.hist, self.n = 256, [], 0
        self.drafter, self.spec_depth = drafter, 7 if drafter is not None else 0
        self.ex = type("Ex", (), {"state": {}})()
        self.wide = 0

    def snapshot(self):
        return list(self.hist), self.n

    def restore(self, snap):
        self.hist, self.n = list(snap[0]), snap[1]

    def _rows(self, ids):
        del self.hist[self.n:]                                         # a round that kept fewer rows moved n only
        out = []
        for t in ids:
            out.append(ROWS[(self.hist[-1] if self.hist else 0) % T.V, int(t) % T.V])
            self.hist.append(int(t))
        self.n += len(ids)
        return np.stack(out)

    prefill = _rows

    def step(self, ids, rows="last", return_argmax=False, **kw):
        self.wide += len(ids) > 1
        lg = self._rows(ids)
        return [int(i) for i in lg.argmax(-1)] if return_argmax else lg

    def step_argmax(self, ids, taps=True):
        return int(self.step(ids)[-1].argmax())

    pipeline_ok = pipeline_rows_ok = plain_run_ok = lambda self: False


@pytest.fixture
def serve(monkeypatch):
    from kyojin_core.server import mlx_engine as ME
    for k in ("KYOJIN_SPEC", "KYOJIN_SPEC_POLICY", "KYOJIN_SPEC_MAXD", "KYOJIN_SPEC_LOOKUP"):
        monkeypatch.delenv(k, raising=False)
    fresh = itertools.count(1)
    monkeypatch.setattr(S, "_entropy", lambda sp=None: next(fresh) if getattr(sp, "seed", None) is None else int(sp.seed))
    monkeypatch.setattr(S, "_gpu_gumbel", lambda sp: False)

    def run(drafter, runs, n, **law):
        eng = ME.MlxEngine(lambda: PairStepper(drafter), ctx=256, log=lambda *a: None, pick=ME.mx_argmax)
        eng.start()
        out = []
        try:
            assert eng.ready.wait(20) and eng.load_error is None
            for _ in range(runs):
                h, toks = eng.submit(list(T.PROMPT), max_new=n, sampling=Sampling(**law)), []
                while (ev := h.events.get(timeout=20))[0] == "tok":
                    toks.append(ev[1])
                assert ev[:2] == ("done", "length"), ev
                out.append(toks)
            return out, dict(eng.stats)
        finally:
            eng.stop()
    return run


def _flat_price(monkeypatch) -> list:
    """the controller sees a flat price, so the host's load does not choose -> the (drafted, accepted) of every copy round"""
    from kyojin_core.spec import policy
    seen, orig = [], policy.SpecController.observe

    def observe(self, accepted, emitted, ms, drafted, **kw):
        if self.mode == "ng":
            seen.append((drafted, accepted))
        return orig(self, accepted, emitted, 1.0 + 0.05 * drafted, drafted, **kw)
    monkeypatch.setattr(policy.SpecController, "observe", observe)
    return seen


@pytest.mark.parametrize("kind", ["copy_only", "head"])
def test_joint_law_is_plain_sampling(serve, monkeypatch, kind):
    seen = _flat_price(monkeypatch)
    out, stats = serve(CopyDrafter(copy_only=True) if kind == "copy_only" else T.Head(), 2500, 10, temperature=1.0)
    hist = torch.zeros(T.V ** T.L)
    for toks in out:
        i = 0
        for t in toks[:T.L]:
            i = i * T.V + t
        hist[i] += 1
    assert len(seen) > 250 and 0 < sum(a for _, a in seen) < sum(d for d, _ in seen), (len(seen), stats)
    stat, limit = T.chi2(hist, T.exact(Sampling(temperature=1.0)))
    assert stat < limit


def test_a_seeded_request_copies_and_keeps_the_text_of_its_seed(serve, monkeypatch):
    """the verify rows are drawn once a text position (sampler.Pick): what is drafted does not change a seed's text"""
    _flat_price(monkeypatch)
    out, stats = serve(CopyDrafter(copy_only=True), 2, 40, temperature=1.0, seed=5)
    want, _ = serve(None, 1, 40, temperature=1.0, seed=5)
    assert out == want * 2 and stats.get("spec_drafted")
