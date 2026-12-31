# SPDX-License-Identifier: MIT
"""kv/tq_static under a QSA allow (Qwen4 qsa_indexer): PoolRows decode / verify rows gather + dequant only the selected rows; a dense mask
prefill runs chunked. References: the unmasked TQ store (full selection) and a plain softmax over the dequantised store rows (subset)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_block_ops import TorchBlockOps  # noqa: E402
from kyojin_core.graph.qsa_allow import BlockRows  # noqa: E402
from kyojin_core.kv import tq_static as TQ  # noqa: E402
from kyojin_core.kv import tq_torch as TT  # noqa: E402
from tests.backends.test_tq_static import CFG, D, DEVS, HK, HQ, _op, _seq, _state  # noqa: E402


class _Sp:
    def __init__(self, top_p, valid_p, pos, k, select_tail=True):
        self.top_p, self.valid_p, self.pos, self.k, self.select_tail = top_p, valid_p, pos, k, select_tail


def _t(a, n0, T, dev):
    return torch.from_numpy(np.ascontiguousarray(a[n0:n0 + T].reshape(T, -1))).to(dev)


def _prefill(dev, q, k, v, L):
    st = _state(dev)
    TQ.attend(st, _t(q, 0, L, dev), _t(k, 0, L, dev), _t(v, 0, L, dev), 0, n_head=HQ, n_kv=HK, head_dim=D, op=_op)
    st["n"] = L
    return st


@pytest.mark.parametrize("dev", DEVS)
def test_sparse_full_selection_equals_unmasked_decode(dev):
    q, k, v = _seq(100)
    a, b = _prefill(dev, q, k, v, 80), _prefill(dev, q, k, v, 80)
    r, n0 = 4, 80
    ref = TQ.attend(a, _t(q, n0, 1, dev), _t(k, n0, 1, dev), _t(v, n0, 1, dev), n0, n_head=HQ, n_kv=HK, head_dim=D, op=_op,
                    pos=torch.tensor([n0], device=dev))
    top = torch.arange(n0 // r, device=dev)[None]
    al = _Sp(top, torch.ones_like(top, dtype=torch.bool), torch.tensor([n0], device=dev), r)
    o = TQ.attend_sparse(b, _t(q, n0, 1, dev), _t(k, n0, 1, dev), _t(v, n0, 1, dev), n0, al, n_head=HQ, n_kv=HK, head_dim=D)
    assert (o - ref).abs().max() / ref.abs().max() <= 4e-3


@pytest.mark.parametrize("dev", DEVS)
def test_sparse_subset_matches_softmax_over_dequant_rows(dev):
    q, k, v = _seq(100)
    st = _prefill(dev, q, k, v, 90)
    r, n0 = 4, 90
    top = torch.tensor([[1, 5, 9, 17]], device=dev)
    valid = torch.tensor([[True, True, True, False]], device=dev)
    al = _Sp(top, valid, torch.tensor([n0], device=dev), r)
    o = TQ.attend_sparse(st, _t(q, n0, 1, dev), _t(k, n0, 1, dev), _t(v, n0, 1, dev), n0, al, n_head=HQ, n_kv=HK, head_dim=D)
    Kd, Vd = TQ._past(st, n0 + 1, "k").float(), TQ._past(st, n0 + 1, "v").float()
    sel = sorted({j * r + i for j in (1, 5, 9) for i in range(r)} | set(range(n0 - n0 % r, n0 + 1)))
    R = TT.rot_matrix(D, torch.device(dev))
    qr = _t(q, n0, 1, dev).reshape(HQ, D).float() @ R.T
    g = HQ // HK
    outs = []
    for h in range(HQ):
        s = (qr[h] @ Kd[h // g][sel].T) * D ** -0.5
        outs.append(torch.softmax(s, -1) @ Vd[h // g][sel])
    ref = (torch.stack(outs) @ R).reshape(1, -1)
    assert (o - ref).abs().max() / ref.abs().max() <= 4e-3


@pytest.mark.parametrize("dev", DEVS)
def test_masked_prefill_causal_mask_equals_unmasked(dev):
    q, k, v = _seq(150)
    n0, T = 100, 40
    a, b = _prefill(dev, q, k, v, n0), _prefill(dev, q, k, v, n0)
    ref = TQ.attend(a, _t(q, n0, T, dev), _t(k, n0, T, dev), _t(v, n0, T, dev), n0, n_head=HQ, n_kv=HK, head_dim=D, op=_op)
    mask = torch.arange(n0 + T, device=dev)[None] <= (n0 + torch.arange(T, device=dev))[:, None]
    o = TQ.attend_masked_prefill(b, _t(q, n0, T, dev), _t(k, n0, T, dev), _t(v, n0, T, dev), n0, mask, n_head=HQ, n_kv=HK, head_dim=D)
    assert (o - ref).abs().max() / ref.abs().max() <= 4e-3


def test_lazy_qsa_allow_equals_dense_vec():
    from kyojin_core.backends.torch_ref import TorchRef
    T, n_tot, r, bt = 40, 300, 4, 16
    P = n_tot // r
    g = torch.Generator().manual_seed(1)
    q_ends = torch.arange(n_tot - T + 1, n_tot + 1)
    cc = (q_ends - 1) // r
    top_b = torch.stack([torch.randperm(P, generator=g)[:bt] for _ in range(T)])
    top_b = torch.minimum(top_b, (cc[:, None] - 1).clamp(min=0))          # selected blocks are always completed ones; duplicates after the clamp are harmless
    dense = BlockRows(TorchBlockOps(torch.device("cpu")), top_b, q_ends, P, r, bt).to_dense_mask(n_tot)
    lazy = BlockRows(TorchBlockOps("cpu"), top_b, q_ends, P, r, bt)
    assert torch.equal(lazy.to_dense_mask(n_tot), dense)
    assert torch.equal(lazy.chunk_mask(37, 211), dense[:, 37:211])
