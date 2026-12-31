"""A pick among equal scores is a function of the scores: the lower id wins, the same ids in the same order on every call, whatever ran before."""
import numpy as np
import pytest

SHAPES = [(1, 2048, 128), (9, 774, 512), (300, 2048, 512), (600, 640, 512), (2048, 774, 512), (2048, 1100, 512), (512, 2048, 100), (130, 4096, 512), (2, 20000, 10), (4, 150000, 10)]


def _scores(T, P, n, seed=0):
    """equal scores across the cut in every row, some rows with fewer than n finite ones"""
    r = np.random.default_rng(seed + P)
    sc = np.maximum(r.standard_normal((T, P)), 0).astype(np.float32) + 1
    sc[:, 3::37] = -np.sort(-sc, 1)[:, n - 1:n]
    sc[::7, n // 2:] = -np.inf
    return sc


def _want(sc, n):
    return np.sort(np.argsort(-sc, axis=1, kind="stable")[:, :n], 1)


def _torch(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    return torch


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("T,P,n", SHAPES)
def test_equal_scores_go_to_the_lower_id_on_every_pass(T, P, n, device):
    torch = _torch(device)
    from kyojin_core.backends.kpool_pf import topn
    a = _scores(T, P, n)
    sc, want = torch.from_numpy(a).to(device), torch.from_numpy(_want(a, n)).to(device)
    first = None
    for turn in range(50 if device == "cuda" else 2):
        if turn % 5 == 1:                                                              # another prompt between
            topn(torch.randn(64 + 31 * turn, 700 + 16 * turn, device=device), 512)
        v, ids, ok = topn(sc, n)
        assert torch.equal(ids.sort(1).values, want), turn
        assert torch.equal(v, sc.gather(1, ids)) and torch.equal(ok, torch.isfinite(v))
        first = ids if first is None else first
        assert torch.equal(ids, first), turn                                           # the attention kernels sum in this order


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("T,P,n", SHAPES)
def test_the_op_table_follows_the_rule(T, P, n, device):
    torch = _torch(device)
    from kyojin_core.graph.ops import get_ops
    a, o = _scores(T, P, n), get_ops("torch")
    sc, want = torch.from_numpy(a).to(device), torch.from_numpy(_want(a, n)).to(device)
    for _ in range(10):
        assert torch.equal(o.top_any(sc, n).sort(1).values, want)
        v, ids = o.top_sorted(sc, n)
        assert torch.equal(ids, torch.sort(sc, dim=1, descending=True, stable=True).indices[:, :n]) and torch.equal(v, sc.gather(1, ids))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_scores_and_one_row_without_a_batch_axis(dtype):
    torch = _torch("cuda")
    from kyojin_core.backends.torch_topk import scan, top_ids
    sc = torch.from_numpy(_scores(300, 3000, 200)).cuda().to(getattr(torch, dtype))
    want = torch.sort(sc, dim=1, descending=True, stable=True).indices[:, :200].sort(1).values
    assert torch.equal(top_ids(sc, 200).sort(1).values, want) and torch.equal(scan(sc, 200).sort(1).values, want)
    assert torch.equal(top_ids(sc[1], 200).sort().values, want[1])


def test_a_row_of_nan_keeps_ids_inside_the_row():
    torch = _torch("cuda")
    from kyojin_core.backends.torch_topk import scan
    sc = torch.randn(300, 2048, device="cuda")
    sc[5] = float("nan")
    ids = scan(sc, 512)
    assert int(ids.min()) >= 0 and int(ids.max()) < 2048


@pytest.mark.parametrize("T,P,n", [(1, 2048, 128), (9, 774, 512), (600, 640, 512), (600, 774, 512), (33, 12345, 100), (16, 9000, 512)])
def test_metal_block_pick(T, P, n):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.graph import qsa_allow as QA
    from kyojin_core.graph.ops import get_ops
    a, o = _scores(T, P, n), get_ops("mlx")
    sc, want = mx.array(a), _want(a, n)
    for turn in range(50):
        if turn % 5 == 1:
            mx.eval(QA.top_ids(o, mx.random.normal((64 + turn, 700 + turn)), 512))
        assert (np.sort(np.array(QA.top_ids(o, sc, n)), 1) == want).all(), turn
    v, ids = o.top_sorted(sc, n)
    assert (np.array(ids) == np.argsort(-a, axis=1, kind="stable")[:, :n]).all() and (np.array(v) == np.take_along_axis(a, np.array(ids), 1)).all()
