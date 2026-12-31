"""The copy run (engine/lone.copy_run) over really captured graphs: plain steps and copy verify rounds give the eager text. GPU only."""
import itertools
import types

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA graph capture needs a GPU", allow_module_level=True)

from kyojin_core.spec import graph_spec as gsm  # noqa: E402
from kyojin_core.spec.drafters import CopyDrafter  # noqa: E402


class _Ex:
    """next token = (token + 1) mod 8: a periodic text, so a copy is always worth verifying"""

    def __init__(self):
        self.be = types.SimpleNamespace(dev="cuda")
        self.state = {}
        self.g = None

    def run(self, tokens, pos, head_rows="last", **kw):
        return {"logits": torch.nn.functional.one_hot((tokens.long() + 1) % 8, 8).to(torch.float32) * 10.0}


def _decode(graph, copy, n=60, stop=()):
    pd = gsm.PlainDecode(_Ex(), graph=graph, copy=CopyDrafter(copy_only=True) if copy else None)
    pd.clock = itertools.count().__next__          # flat measured cost: the controller's choices do not depend on the host's load
    got = []
    out = pd.generate([1, 2, 3, 4] * 4, n, stop, emit=lambda t: got.extend(t))
    assert got == out[:len(got)] and len(got) == len(out)
    return out, pd


@pytest.mark.parametrize("graph", [True, False])
def test_copy_rounds_give_the_plain_text(graph):
    want, _ = _decode(False, copy=False)
    out, pd = _decode(graph, copy=True)
    assert out == want
    assert pd.vrounds > 0 and pd.acc > 0 and pd.drafted >= pd.acc


def test_graph_spec_warms_and_verifies_on_the_captured_graphs():
    """warmup prices every verify width with real rounds (batch_runner.time_rounds) on the graphs the request then replays: no capture after it"""
    want, _ = _decode(False, copy=False)
    gs = gsm.GraphSpec(_Ex(), CopyDrafter(), [], depth=3, graph=True)
    cost = gs.warmup([1, 2, 3, 4] * 4, extra=80)
    assert [r for r in range(1, gs.vdepth + 2) if cost.get(r, 0) > 0] == list(range(1, gs.vdepth + 2))
    n0 = gs._ncap()
    assert n0 > 0 and gs.generate([1, 2, 3, 4] * 4, 60) == want
    assert gs.acc > 0 and gs._ncap() == n0
