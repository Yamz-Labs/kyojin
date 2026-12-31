# SPDX-License-Identifier: MIT
"""triton_gqa.attn_decode_sessions(query_pos=): the rows that exist are those of the pass that computes every row (bit-equal on CUDA), the others are 0, and every
row is still written to its store"""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA / ROCm device")


SHAPES = [(32, 2, 128, 0), (32, 2, 128, 1024), (16, 4, 128, 0), (8, 8, 128, 0), (12, 2, 256, 0)]
CASES = [(*s, 4096, [700, 3000, 5]) for s in SHAPES]
# a ring that has wrapped: one session's rows straddle the end of the store, one is several turns past it
CASES += [(nh, nkv, hd, 1024, 2048, [2044, 5000, 4093]) for nh, nkv, hd, _ in SHAPES]


@pytest.mark.parametrize("n_head,n_kv,hd,window,cap,p0", CASES)
def test_rows_that_do_not_exist_change_no_other_row(n_head, n_kv, hd, window, cap, p0):
    from kyojin_core.backends import triton_gqa as G
    from kyojin_core.backends.torch_static_store import session_table
    torch.manual_seed(0)
    dev, N, M, ks = "cuda", 3, 8, [2, 0, 7]
    stores = [[(torch.randn(n_kv, cap, hd, device=dev) * 0.5).half() for _ in range(N)] for _ in "kv"]
    q = torch.randn(N * M, n_head * hd, device=dev).half()
    k, v = (torch.randn(N * M, n_kv * hd, device=dev).half() for _ in "kv")
    pos = torch.tensor([p + j for p in p0 for j in range(M)], device=dev)
    qpos = torch.tensor([p + j if j <= n else -1 for p, n in zip(p0, ks) for j in range(M)], device=dev)

    def run(query_pos):
        K, V = ([t.clone() for t in s] for s in stores)
        (bk, bv), tab = session_table([K, V], q.device, [cap] * N)
        y = G.attn_decode_sessions(q, k, v, pos, (bk, bv), tab, cap, n_head, n_kv, hd, window=window, rows=M, query_pos=query_pos)
        return y, torch.stack(K), torch.stack(V)

    (full, K0, V0), (some, K1, V1) = run(None), run(qpos)
    live = qpos >= 0
    if hd <= 128:
        assert torch.equal(full[live], some[live])
    else:                                    # gfx1151, heads of 256: one value in 12 000 or more moves by a rounding (at most 1.5e-5 over 18 draws)
        assert (full[live].float() - some[live].float()).abs().max() <= 3e-5
    assert torch.count_nonzero(some[~live]) == 0
    assert torch.equal(K0, K1) and torch.equal(V0, V1)
