# SPDX-License-Identifier: MIT
"""Several verify passes in a row on a block-mean indexer: after each one the ring goes back to the kept rows (the armed record holds the open block after
every row, whatever pass wrote it), so the next logits are those of the same rows decoded one by one."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.batch import run_batch  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402
from kyojin_core.spec.batch_runner import rewind_rows  # noqa: E402
from tests import pack_families  # noqa: E402

M = 4


@pytest.mark.parametrize("n0s", [[20], [33], [20, 25], [25, 30, 35]])
def test_rounds_of_verify_and_rewind_equal_single_rows(n0s):
    make, ids = pack_families.build("qwen3_5_qsa")
    g, L = torch.Generator().manual_seed(0), torch.tensor
    execs = []
    for _ in range(2):
        pool = make(max_ctx=128, max_sessions=4)
        sids = [pool.open() for _ in n0s]
        for s, n in zip(sids, n0s):
            pool.prefill(s, ids[:n])
        execs.append([pool.sess[s]["ex"] for s in sids])
    many, single = execs
    for e in many:
        SI.arm_states(e.state, M)
    pos = list(n0s)
    for r in range(8):
        toks = torch.randint(1, 16, (len(n0s), M), generator=g).tolist()
        keep = torch.randint(1, M + 1, (len(n0s),), generator=g).tolist()
        snaps = [SI.snapshot_states(e.state, light=True) for e in many]
        with SI.verify_pass():
            lg = run_batch(many, rows=M, tokens=L(sum(toks, [])), pos=L([p + j for p in pos for j in range(M)]))["logits"].reshape(len(n0s), M, -1)
        for i, e in enumerate(single):
            for j in range(keep[i]):
                y = e.run(tokens=L([toks[i][j]]), pos=L([pos[i] + j]))["logits"].reshape(-1)
                assert float((y - lg[i, j]).abs().max()) < 1e-3, (r, i, j)
            rewind_rows(many[i].state, snaps[i], keep[i], M)
            pos[i] += keep[i]
