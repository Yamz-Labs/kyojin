"""triton_qsa_prefill: gathered block-sparse GQA prefill vs an fp32 reference over the same visible set (torch_ref _qsa_allow_vec dense mask):
dense + sparse rows in one chunk, ragged chunk sizes, GQA groups that do not fill a power of two, head dims 64 / 128 / 256, every tuning config."""
import math

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)
from kyojin_core.backends.torch_block_ops import TorchBlockOps  # noqa: E402
from kyojin_core.graph.qsa_allow import BlockRows  # noqa: E402
from kyojin_core.backends import triton_qsa_prefill as QP  # noqa: E402


def _case(T, n0, H, n_kv, hd, r, block_topk, seed, local=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    need = n0 + T
    P = need // r
    K = (torch.randn(n_kv, need + 37, hd, device="cuda", generator=g)).half()
    V = (torch.randn(n_kv, need + 37, hd, device="cuda", generator=g)).half()
    q = torch.randn(T, H, hd, device="cuda", generator=g).half()
    q_ends = torch.arange(n0 + 1, need + 1, device="cuda")
    k_sel = min(block_topk, P)
    if local:                                                        # neighbouring rows pick nearly the same blocks (what a real indexer does)
        base = torch.rand(P, device="cuda", generator=g)
        sc = base[None, :] + 0.05 * torch.rand(T, P, device="cuda", generator=g)
    else:
        sc = torch.rand(T, P, device="cuda", generator=g)
    cc = ((q_ends - 1) // r)[:, None]
    sc = sc.masked_fill(torch.arange(P, device="cuda")[None, :] >= cc, -math.inf)
    top_b = sc.topk(k_sel, dim=1).indices
    return q, K, V, BlockRows(TorchBlockOps("cuda"), top_b, q_ends, P, r, block_topk), need


def _ref(q, K, V, allow, need):
    T, H, hd = q.shape
    G = H // K.shape[0]
    m = allow.to_dense_mask(need, q.device)
    k = K[:, :need].float().repeat_interleave(G, 0)
    v = V[:, :need].float().repeat_interleave(G, 0)
    s = torch.einsum("thd,hnd->htn", q.float(), k) / math.sqrt(hd)
    s = s.masked_fill(~m[None], -math.inf)
    return torch.einsum("htn,hnd->thd", torch.softmax(s, -1), v)


@pytest.mark.parametrize("T,n0,H,n_kv,hd,r,btk", [
    (300, 900, 16, 2, 256, 4, 64),        # q35 group / head dim, sparse rows only
    (200, 100, 16, 2, 256, 4, 64),        # rows crossing the dense -> sparse boundary (cc <= block_topk first)
    (129, 2000, 12, 2, 128, 4, 100),      # group 6 (M lanes padded), ragged chunk
    (77, 640, 8, 8, 64, 8, 20),           # MHA, r = 8
    (90, 700, 8, 2, 32, 4, 32),           # head widths no list named
    (90, 700, 8, 2, 512, 4, 32),
    (64, 4000, 32, 4, 128, 16, 32),       # r = 16, one block per key tile
])
@pytest.mark.parametrize("local", [False, True])
def test_matches_fp32_reference(T, n0, H, n_kv, hd, r, btk, local):
    q, K, V, allow, need = _case(T, n0, H, n_kv, hd, r, btk, seed=T + n0 + hd, local=local)
    assert QP.covers(q.shape, H, n_kv, hd, K, V, allow)
    out = QP.prefill(q, K, V, allow, hd ** -0.5).float()
    ref = _ref(q, K, V, allow, need)
    assert out.shape == ref.shape
    err = (out - ref).abs().max().item()
    assert err < 4e-3, err


@pytest.mark.parametrize("cfg", [(1, 16, 4), (2, 16, 4), (4, 16, 4), (4, 8, 8), (8, 8, 8, 1)])
def test_every_config_same_set(cfg):
    q, K, V, allow, need = _case(150, 1500, 16, 2, 256, 4, 64, seed=3, local=True)
    out = QP.prefill(q, K, V, allow, 256 ** -0.5, cfg=cfg).float()
    assert (out - _ref(q, K, V, allow, need)).abs().max().item() < 4e-3


def test_union_blocks():
    q, K, V, allow, need = _case(10, 400, 16, 2, 256, 4, 16, seed=5)
    U, NU, SEL, CC, QE = QP.union_blocks(allow, 4)
    assert U.shape[0] == 3 and NU.shape == (3,)
    for gi in range(3):
        rows = range(gi * 4, min(10, gi * 4 + 4))
        want = set()
        for t in rows:
            want |= {int(b) for b in allow.top_b[t] if b < CC[t]}
        got = U[gi, :NU[gi]].tolist()
        assert got == sorted(want)
        for t in rows:
            assert {int(b) for b in SEL[t, :allow.P].nonzero().flatten()} == {int(b) for b in allow.top_b[t] if b < CC[t]}


@pytest.mark.parametrize("rows", [1, 2, 4, 64])
def test_union_blocks_masked(rows):
    T = 77 if rows == 64 else 19
    q, K, V, allow, need = _case(T, 400, 16, 2, 256, 4, 16, seed=7 + rows)
    U0, NU0, SEL0, CC0, QE0 = QP.union_blocks(allow, rows)
    U1, M1, NU1, CC1, QE1 = QP.union_blocks_masked(allow, rows)
    assert torch.equal(NU0, NU1) and torch.equal(CC0, CC1) and torch.equal(QE0, QE1)
    for gi in range(U0.shape[0]):
        n = int(NU0[gi])
        assert torch.equal(U0[gi, :n], U1[gi, :n])
        for j in range(n):
            b = int(U1[gi, j])
            mask = int(M1[gi, j])
            for lr in range(rows):
                t = gi * rows + lr
                want = bool(SEL0[t, b]) if t < T else False
                assert bool((mask >> lr) & 1) == want


def test_dense_mask_consumers_unchanged():
    q, K, V, allow, need = _case(40, 600, 16, 2, 256, 4, 32, seed=9)
    from kyojin_core.backends.torch_ref import TorchRef
    m = allow.to_dense_mask(need)
    assert torch.equal(m, BlockRows(TorchBlockOps(q.device), allow.top_b, allow.q_ends, allow.P, allow.r, allow.block_topk).to_dense_mask(need))
    assert not QP.covers(q.shape, 16, 2, 256, K.float(), V.float(), allow)
    assert not QP.covers(q.shape, 16, 2, 256, K, V, m)
