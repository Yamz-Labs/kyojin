# SPDX-License-Identifier: MIT
"""triton_qsa_select: the kept blocks of N sessions = the torch chain's (as sets), whatever the store capacities, one row or many, eager and captured"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")
R, D, H, DEV = 4, 128, 4, "cuda"


def _sets(top, ok):
    return [sorted(t[o].tolist()) for t, o in zip(top, ok)]


@pytest.mark.parametrize("K", [48, 512])
@pytest.mark.parametrize("caps_", [(72,), (1032, 72, 300), (8200, 2056), (4096, 40, 40, 16384)])
def test_selection_equals_the_torch_chain(K, caps_):
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.graph.qsa_allow import block_scores
    torch.manual_seed(len(caps_))
    ops, N = TorchRef().qsa_ops(torch.empty(1, device=DEV)), len(caps_)
    st = [{"blk_k": torch.randn(P, D, device=DEV)} for P in caps_]
    qn = torch.randn(N, H, D, device=DEV)
    for frac in (0.0, 0.03, 0.4, 0.999):
        cc = [int(P * frac) for P in caps_]
        pos = torch.tensor([c * R + 2 for c in cc], device=DEV)
        got = ops.pick_blocks(st, qn, pos, R, D, K)
        assert len(got) == N and len({a.top_p.shape for a in got}) == 1
        for i, (a, s) in enumerate(zip(got, st)):
            ref = block_scores(ops, qn[i:i + 1], s["blk_k"], torch.tensor([[cc[i]]], device=DEV), D)[0]
            want = ref.topk(min(K, cc[i]))[1].tolist() if cc[i] else []
            ids = _sets(a.top_p, a.valid_p)[0]
            assert len(ids) == len(want) == len(set(ids)) and a.top_p[0][a.valid_p[0]].tolist() == ids          # ascending, no block twice
            lost = set(want) ^ set(ids)                          # only blocks within the rounding of the K-th score may differ
            assert not lost or float(max(abs(ref[j] - ref[want[-1]]) for j in lost)) < 1e-4
            one = ops.pick_blocks([s], qn[i:i + 1], pos[i:i + 1], R, D, K)[0]
            assert _sets(one.top_p, one.valid_p)[0] == ids       # alone or among others: the same blocks


def test_equal_scores_keep_the_lower_ids_and_a_capture_follows_the_length():
    from kyojin_core.backends import triton_qsa_select as QS
    blk, qn, pos = torch.zeros(2000, D, device=DEV), torch.ones(1, H, D, device=DEV), torch.tensor([1999 * R], device=DEV)
    blk[1500:1510] = 1.0
    QS.select(qn, blk, pos, R, 2000, 64)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        top, ok = QS.select(qn, blk, pos, R, 2000, 64)
    for cc, want in ((1999, [*range(54), *range(1500, 1510)]), (30, [*range(30)]), (64, [*range(64)]), (1505, [*range(59), *range(1500, 1505)])):
        pos.fill_(cc * R + 1)
        g.replay()
        assert _sets(top, ok) == [want]


def test_rows_of_one_selection_are_read_whole():
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.graph.qsa_allow import PoolRows, sparse_parts
    o = get_ops("torch")
    a = PoolRows(torch.arange(12).reshape(3, 4), torch.ones(3, 4, dtype=torch.bool), torch.arange(3), 4, True)
    r = a.rows()
    assert sparse_parts(o, r, 3)[0] is a.top_p
    for rows in ([r[1], r[0], r[2]], r[:2]):                     # another order, a part of them: put together again
        top = sparse_parts(o, rows, len(rows))[0]
        assert top is not a.top_p and torch.equal(top, torch.cat([x.top_p for x in rows]))
