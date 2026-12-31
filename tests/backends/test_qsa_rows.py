import pytest
pytest.importorskip("torch")

import torch

pytest.importorskip("torch")
from kyojin_core.backends.torch_block_ops import TorchBlockOps  # noqa: E402
from kyojin_core.graph.qsa_allow import BlockRows  # noqa: E402
from kyojin_core.graph.qsa_allow import KPAD, RowIndexAllow, rows_from_topk
pytest.importorskip("torch")
from kyojin_core.backends.torch_ref import TorchRef


def _case(T, n0, P, r=4, bt=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    n_tot = n0 + T
    pos = torch.arange(n0, n0 + T)
    q_ends = pos + 1
    cc = pos // r
    sc = torch.rand(T, P, generator=g)
    sc = sc.masked_fill(torch.arange(P)[None, :] >= cc[:, None], float("-inf"))
    top_b = sc.topk(min(bt, P), dim=-1).indices
    return top_b, q_ends, n_tot, P


def test_rows_equal_dense_mask():
    for T, n0 in ((64, 3000), (70, 9000), (33, 0), (16, 2040)):
        P = (n0 + T) // 4
        if P <= 512:
            continue
        top_b, q_ends, n_tot, P = _case(T, n0, P)
        want = BlockRows(TorchBlockOps(torch.device("cpu")), top_b, q_ends, P, 4, 512).to_dense_mask(n_tot)
        idx = rows_from_topk(top_b, q_ends, 4, 512)
        assert idx.shape == (T, KPAD) and idx.dtype == torch.int32
        got = RowIndexAllow(idx).to_dense_mask(n_tot)
        assert torch.equal(got, want)
        for t in range(T):
            v = idx[t][idx[t] >= 0]
            assert v.unique().numel() == v.numel()


def test_short_rows_are_dense():
    top_b = torch.zeros(5, 512, dtype=torch.long)
    q_ends = torch.arange(1000, 1005)
    got = RowIndexAllow(rows_from_topk(top_b, q_ends, 4, 512)).to_dense_mask(1005)
    assert torch.equal(got, torch.arange(1005)[None, :] < q_ends[:, None])


def _triton_rows():
    """the one-launch kernel: on a GPU, or on CPU tensors under TRITON_INTERPRET=1"""
    import os
    pytest.importorskip("triton")
    if not (torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"):
        pytest.skip("needs a GPU or TRITON_INTERPRET=1")
    from kyojin_core.backends import triton_qsa_rows
    return triton_qsa_rows.rows_from_topk, ("cuda" if torch.cuda.is_available() else "cpu")


def test_rows_kernel_equals_torch_reference():
    from kyojin_core.graph.qsa_allow import rows_from_topk_ref
    fn, dev = _triton_rows()
    for T, n0, bt in ((64, 3000, 512), (70, 9000, 512), (33, 0, 512), (16, 2040, 512), (48, 2100, 512), (37, 20001, 512)):
        P = (n0 + T) // 4
        top_b, q_ends, n_tot, P = _case(T, n0, max(P, bt + 1), bt=bt)
        want = rows_from_topk_ref(top_b, q_ends, 4, bt)
        got = fn(top_b.to(dev), q_ends.to(dev), 4, bt, KPAD).cpu()
        assert got.dtype == torch.int32 and torch.equal(got, want), (T, n0)
    top_b = torch.zeros(5, 512, dtype=torch.long)                    # short rows (cc <= block_topk) are dense
    q_ends = torch.arange(1000, 1005)
    assert torch.equal(fn(top_b.to(dev), q_ends.to(dev), 4, 512, KPAD).cpu(), rows_from_topk_ref(top_b, q_ends, 4, 512))
