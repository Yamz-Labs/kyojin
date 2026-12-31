"""pick_rows batches the sampled slots of one sampling law: the same tokens as the per-slot make_pick draw (CUDA only)."""
import types

import pytest

torch = pytest.importorskip("torch")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _slots(sps, seeds):
    from kyojin_core.server.graph_engine import make_pick
    return [types.SimpleNamespace(pick=make_pick(sp) if sp is not None else None) for sp, _ in zip(sps, seeds)]


@pytest.mark.parametrize("law", [dict(temperature=1.0), dict(temperature=0.7, top_k=20), dict(temperature=1.0, top_k=20, top_p=0.95),
                                 dict(temperature=0.8, top_p=0.9, min_p=0.05)])
def test_batched_equals_per_slot(law):
    from kyojin_core.server.api import Sampling
    from kyojin_core.server.batch_engine import pick_rows
    g = torch.Generator(device=DEV).manual_seed(7)
    for rnd in range(6):
        rows = [torch.randn(32000, device=DEV, generator=g) * 3 for _ in range(5)]
        sp = [Sampling(seed=100 + k, **law) for k in range(5)]
        a = _slots(sp, range(5))
        b = _slots([Sampling(seed=100 + k, **law) for k in range(5)], range(5))
        got = pick_rows(a, rows)
        ref = [int(s.pick(r)) for s, r in zip(b, rows)]
        assert got == ref, (rnd, got, ref)


def test_mixed_greedy_and_sampled():
    from kyojin_core.server.api import Sampling
    from kyojin_core.server.batch_engine import pick_rows
    rows = [torch.randn(1000, device=DEV) for _ in range(4)]
    s = Sampling(temperature=1.0, top_k=10, seed=3)
    dec = _slots([s, None, s, s], range(4))
    got = pick_rows(dec, rows)
    assert got[1] == int(rows[1].argmax())
