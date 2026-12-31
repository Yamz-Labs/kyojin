"""Cross-lane batched prefill: lanes with prompts of different lengths are read together by batch_verify in equal-R groups
(R = the shortest remaining piece, no padding), each lane's last row yields its first token. Equal to prefilling each lane alone."""
import os
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.qwen3_5_moe")
sys.path.insert(0, os.path.dirname(__file__))
from test_mlx_batch_decode import _factory, tw  # noqa: E402,F401


@pytest.mark.parametrize("budget", [256, 32])
def test_true_ragged_batched_prefill_equals_solo(tw, budget):
    from kyojin_core.backends.mlx_batch_decode import batch_prefill, batch_step
    from kyojin_core.engine.sched import bp_plan_ragged
    mk = _factory(tw)
    rs = np.random.RandomState(7)
    P = [[int(t) for t in rs.randint(0, 97, n)] for n in (30, 41, 23, 23, 9, 9, 1, 17)]
    ref, lanes = [mk() for _ in P], [mk() for _ in P]
    first_ref = [int(mx.argmax(ref[i].prefill(P[i])[-1]).item()) for i in range(len(P))]
    pos = [0] * len(P)
    first = [None] * len(P)
    passes = 0
    while any(pos[i] < len(P[i]) for i in range(len(P))):
        live = [i for i in range(len(P)) if pos[i] < len(P[i])]
        left = [len(P[i]) - pos[i] for i in live]
        rows, ending = bp_plan_ragged(left, left, budget)
        head = ending if ending else "none"
        am, _ = batch_prefill([lanes[i] for i in live], [P[i][pos[i]:pos[i] + r] for i, r in zip(live, rows)], head)
        passes += 1
        for i, r in zip(live, rows):
            pos[i] += r
        if ending:
            for j, k in enumerate(ending):
                first[live[k]] = int(am[j])
    if budget >= sum(len(p) for p in P):
        assert passes == 1
    assert first == first_ref
    assert [ln.n for ln in lanes] == [len(p) for p in P]
    toks = list(first)
    for _ in range(4):
        _, lg = batch_step(lanes, toks)
        got = [int(v) for v in mx.argmax(lg, axis=-1).reshape(-1).tolist()]
        want = []
        for i, st in enumerate(ref):
            o = st.step([toks[i]])
            want.append(int(mx.argmax((o[0] if isinstance(o, tuple) else o).reshape(-1)).item()))
        assert got == want
        toks = got
