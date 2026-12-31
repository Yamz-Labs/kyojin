"""The dense mask of an id selection: padding entries (ok False) never erase a real key, on every backend."""
import importlib

import pytest

IDS = [[0, 1, 0, 0], [2, 3, 0, 0]]
OK = [[True, True, False, False], [True, False, False, False]]
WANT = [[True, True, False, False, False], [False, False, True, False, False]]


def test_mlx_topk_allow_mask_keeps_key_zero():
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.graph.qsa_allow import KeyAllow
    assert KeyAllow(mx.array(IDS), mx.array(OK), 5).mask.tolist() == WANT


def test_torch_sparse_key_allow_mask():
    torch = pytest.importorskip("torch")
    from kyojin_core.graph.qsa_allow import KeyAllow
    a = KeyAllow(torch.tensor(IDS), torch.tensor(OK), 5)
    assert a.to_dense_mask().tolist() == WANT
    assert a.to_dense_mask(7).tolist() == [r + [False, False] for r in WANT]


@pytest.mark.parametrize("fw,mod", [("torch", "torch"), ("mlx", "mlx.core")])
def test_key_mask(fw, mod):
    xp = pytest.importorskip(mod)
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.graph.qsa_allow import key_mask
    arr = xp.tensor if fw == "torch" else xp.array
    assert key_mask(get_ops(fw), arr(IDS), arr(OK), 5).tolist() == WANT


@pytest.mark.parametrize("fw,mod", [("torch", "torch"), ("mlx", "mlx.core")])
@pytest.mark.parametrize("select_tail", [True, False])
def test_block_row_ids(fw, mod, select_tail):
    """the selected blocks before the tail block + the tail block up to each row's position, each key once"""
    xp = pytest.importorskip(mod)
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.graph.qsa_allow import block_row_ids, key_mask
    arr = xp.tensor if fw == "torch" else xp.array
    top, valid, pos, k = [[0, 2], [1, 3], [0, 1]], [[True, True], [True, False], [False, False]], [9, 7, 2], 4
    o = get_ops(fw)
    ids, ok = block_row_ids(o, arr(top), arr(valid), arr(pos), k, select_tail)
    got = [[i for i, keep in zip(r, m) if keep] for r, m in zip(ids.tolist(), ok.tolist())]
    for row, keys in enumerate(got):
        p = pos[row]
        t0 = p - p % k if select_tail else p - (p + 1) % k + 1
        want = {b * k + j for b, v in zip(top[row], valid[row]) if v for j in range(k) if b * k + j < t0} | set(range(t0, p + 1))
        assert len(keys) == len(set(keys)) and set(keys) == want, (row, keys, want)
    m = key_mask(o, ids, ok & (ids < 12), 12).tolist()
    assert [[j for j, x in enumerate(r) if x] for r in m] == [sorted(i for i in r if i < 12) for r in got]
