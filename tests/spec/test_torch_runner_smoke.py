"""The batched round backends (spec/batch_runner) through run_batch on a toy model, and the torch mHC DSpark kernels against the host, on the
accelerator when there is one."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.spec.batch_runner import DeviceVerify, PlainVerify  # noqa: E402
from kyojin_core.spec.batch_spec import DeviceRows  # noqa: E402
from kyojin_core.spec.round import SpecState, run_batch  # noqa: E402

V, D, M = 17, 8, 3
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _next(t):
    return (t * 3 + 1) % V


def _logits(toks):
    return torch.nn.functional.one_hot(_next(toks), V).float()


class _Graph:
    """BatchGraphDecode stand-in: the oracle model over [N, R] tokens"""
    def run(self, toks, p0s):
        t = toks if torch.is_tensor(toks) else torch.tensor(toks, device=DEV)
        self._hn = torch.zeros(t.numel(), D, device=DEV)
        return _logits(t.reshape(-1))

    def outputs(self):
        return {"hn": self._hn}


class _Drafter:
    def __init__(self):
        self.fed = 0

    def feed(self, taps):
        self.fed += int(taps.shape[0])

    def push(self, toks):
        pass


class _BatchDraft:
    """drafts the true continuation; with `wrong` the first draft of the second row is off (rejects and rewinds run too)"""
    def __init__(self, wrong):
        self.wrong = wrong

    def run(self, last):
        out = [[_next(t), _next(_next(t))] for t in last]
        if self.wrong:
            out[1][0] = (out[1][0] + 1) % V
        return torch.tensor(out, device=DEV)


@pytest.mark.parametrize("kind", ["spec", "reject", "plain"])
def test_batched_round_matches_the_solo_model(kind):
    execs = [SimpleNamespace(be=SimpleNamespace(dev=DEV), state={}) for _ in range(2)]
    drs, last = [_Drafter(), _Drafter()], [3, 5]
    taps = ["hn"]
    if kind == "plain":
        ver, pend, drafts = PlainVerify(execs, _Graph(), taps), None, [[], []]
    else:
        hl = torch.zeros((2, 1), dtype=torch.long)
        ver = DeviceVerify(execs, _BatchDraft(kind == "reject"), lambda ks: (_Graph(), max(ks) + 1, False), hl.to(DEV).clone(), hl, taps)
        pend, drafts = last, "device"
    bc = DeviceRows(range(2), pend, [2, 1], last, drafters=drs)
    items = [(None, SpecState(drafter=d), t, 100, 0) for d, t in zip(drs, last)]
    res = run_batch(ver, bc, items, drafts=drafts, keep=lambda j, em: em)
    for j, r in enumerate(res):
        want, t = [], last[j]
        for _ in range(len(r.emitted)):
            t = _next(t)
            want.append(t)
        assert r.emitted == want
    n = {"spec": [3, 3], "reject": [3, 1], "plain": [1, 1]}[kind]
    assert [len(r.emitted) for r in res] == n
    assert [d.fed for d in drs] == n


@pytest.mark.skipif(DEV == "cpu", reason="needs an accelerator")
def test_mhc_dspark_kernels_match_the_host():
    x = torch.from_numpy((np.random.default_rng(2).normal(size=(1, 2, 7, 64)) * 3).astype(np.float32))
    np.testing.assert_array_equal(get_ops("torch").fq8(x.to(DEV)).cpu().numpy(), get_ops("torch").fq8(x).numpy())
    got = []
    for dev in ("cpu", DEV):
        o = get_ops("torch")
        q = o.pair_rope(16, 10000.0, dev)(x.to(dev), 5)
        kv = x[:, :1].to(dev)
        out = o.sink_attend(q, kv, torch.zeros(1, 1, 7, 7, device=dev), torch.zeros(2, device=dev), 0.125)
        got.append([q.cpu(), out.cpu()])
    for a, b in zip(*got):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-4, atol=1e-4)
