"""portable_moe_group_core on cuda / rocm (the Metal twin is tests/backends/test_gpu_port_proof.py): a stable-sort-equal grouping of the (token, slot) pairs."""
import numpy as np
import pytest


@pytest.mark.parametrize("S,E,k", [(160, 64, 6), (20480, 512, 10), (30, 1000, 3), (1, 8, 1), (4096, 1024, 8)])
def test_cuda_ext_groups_pairs_like_stable_argsort(S, E, k):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from kyojin_core.ext import portable_glue as pg

    flat_np = np.random.default_rng(S).integers(0, E, S).astype(np.int32)
    out = pg.try_portable_moe_group(torch.from_numpy(flat_np).cuda(), k)
    if out is None:
        pytest.skip("ext not built")
    order, inv, idx, rows = (a.cpu().numpy() for a in out)
    ref = np.argsort(flat_np, kind="stable")
    assert sorted(order.tolist()) == list(range(S))
    assert (idx == flat_np[order]).all() and (idx == flat_np[ref]).all()
    assert (inv[order] == np.arange(S)).all() and (rows == order // k).all()
