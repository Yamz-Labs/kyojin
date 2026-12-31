# SPDX-License-Identifier: MIT
"""the row kernels under a draft tree's mask = the masked softmax of the same rows (Metal split-K tiles; Triton split-K, CUDA and HIP)"""
import pytest

from kyojin_core.graph.tree_rows import TreeRows
from kyojin_core.spec import tree as ST


def _tree(T):
    lv = [[(10 * d + i, p) for i, p in enumerate((.5, .25, .15, .1))] for d in range(7)]
    t = ST.build(1, [lev[0][0] for lev in lv][:T // 2], lv, rows=T)              # a chain that fills the pass would stay a chain (8 rows)
    assert len(t) == T and t.parent != list(range(-1, T - 1))
    return t


@pytest.mark.parametrize("H,K,D", [(32, 2, 128), (32, 8, 128), (16, 4, 256)])
@pytest.mark.parametrize("T", [16, 32])
def test_metal_tiles(H, K, D, T, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends import mlx_gqa_gdn as G
    from kyojin_core.ext.mlx import sdpa_dec
    if not sdpa_dec.nax_ok():
        pytest.skip("no matrix units")
    N = 4100
    mx.random.seed(T)
    q, k, v = (mx.random.normal(s).astype(mx.float16) for s in ((1, H, T, D), (1, K, N, D), (1, K, N, D)))
    pos = mx.arange(N - T, N)
    m = TreeRows(pos, *TreeRows.inputs(_tree(T), pos)).to_dense_mask(N)
    seen, real = [], sdpa_dec.sdpa_decode
    monkeypatch.setattr(sdpa_dec, "sdpa_decode", lambda q, *a, **kw: seen.append(q.shape[2]) or real(q, *a, **kw))
    got = G._sdpa_dec(q, k, v, scale=D ** -0.5, mask=m).astype(mx.float32)
    ref = mx.fast.scaled_dot_product_attention(*(x.astype(mx.float32) for x in (q, k, v)), scale=D ** -0.5, mask=m)
    assert sum(seen) == T and max(seen) * (H // K) <= sdpa_dec.MAX_ROWS
    assert float(mx.abs(got - ref).max()) < 5e-4


@pytest.mark.parametrize("H,K,D", [(32, 2, 128), (32, 8, 128)])
@pytest.mark.parametrize("T", [8, 12, 16])
def test_metal_rows_equal_their_own_path(H, K, D, T):
    """every row of the tree pass = that row alone over the old keys and the keys of its own path, no mask. The pass's keys are made to outweigh the
    old ones: among thousands of equal keys a wrongly visible one would move the output less than the tolerance"""
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends import mlx_gqa_gdn as G
    from kyojin_core.ext.mlx import sdpa_dec
    if not sdpa_dec.nax_ok():
        pytest.skip("no matrix units")
    N, n0 = 2560, 2560 - T
    mx.random.seed(T)
    q, k, v = (mx.random.normal(s) for s in ((1, H, T, D), (1, K, N, D), (1, K, N, D)))
    k = mx.concatenate([k[:, :, :n0], k[:, :, n0:] * 8], axis=2)
    q, k, v = (x.astype(mx.float16) for x in (q, k, v))
    pos, t = mx.arange(n0, N), _tree(T)
    run = lambda m: G._sdpa_dec(q, k, v, scale=D ** -0.5, mask=m).astype(mx.float32)  # noqa: E731
    got, anc = run(TreeRows(pos, *TreeRows.inputs(t, pos)).to_dense_mask(N)), t.ancestors()
    f = [x.astype(mx.float32) for x in (q, k, v)]
    ref = []
    for r in range(T):
        at = mx.array([*range(n0), *(n0 + j for j in range(T) if anc[r, j])])
        ref.append(mx.fast.scaled_dot_product_attention(f[0][:, :, r:r + 1], f[1][:, :, at], f[2][:, :, at], scale=D ** -0.5))
    ref = mx.concatenate(ref, axis=2)
    assert float(mx.abs(got - ref).max()) < 5e-3
    chain = run(mx.arange(N)[None] <= pos[:, None])
    assert float(mx.abs(chain - ref).max()) > 0.1                          # the test sees a pass that ignores the branches


@pytest.mark.parametrize("n_kv,D", [(2, 128), (8, 128), (4, 256)])
@pytest.mark.parametrize("T", [16, 32])
@pytest.mark.parametrize("n", [5, 500, 3000])
def test_triton_words(n_kv, D, T, n):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / HIP device")
    from kyojin_core.backends.triton_gqa import attn_static_splitk
    torch.manual_seed(n)
    g, cap, dev = 32 // n_kv, 4096, "cuda"
    K, V = (torch.randn(n_kv, cap, D, device=dev).half() for _ in "kv")
    q, pos = torch.randn(n_kv, T * g, D, device=dev).half(), torch.arange(n, n + T, device=dev)
    tr = TreeRows(pos, *TreeRows.inputs(_tree(T), pos))
    m = tr.to_dense_mask(n + T).repeat_interleave(g, 0)[None]
    sc = (q.float() @ K[:, :n + T].float().transpose(1, 2)) * D ** -0.5
    ref = torch.softmax(sc.masked_fill(~m, float("-inf")), -1) @ V[:, :n + T].float()
    got = attn_static_splitk(q, K, V, pos, g, tree=tr.words()).float()
    assert float((got - ref).abs().max()) < 2e-3


@pytest.mark.parametrize("T", [9, 16, 17, 32])
@pytest.mark.parametrize("n", [5, 500, 3000])
def test_static_store_rows_take_the_split_k_kernel(T, n, monkeypatch):
    """causal verify rows of the static store, split-K up to the device's row count (the launch of N sessions, N = 1), else the prompt kernel: both = the masked softmax"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / HIP device")
    from kyojin_core.backends import attn_kernels as AK, triton_gqa
    from kyojin_core.graph import gqa_block as G
    H, KV, D, cap = 32, 2, 128, 4096
    torch.manual_seed(T)
    r = lambda *s: torch.randn(*s, device="cuda").half()  # noqa: E731
    st, q, k, v = {"kk": r(KV, cap, D), "vv": r(KV, cap, D), "n": n}, r(T, H * D), r(T, KV * D), r(T, KV * D)
    calls = []
    for name in ("attn_static_splitk", "attn_decode_sessions"):
        monkeypatch.setattr(triton_gqa, name, lambda *a, _n=name, _f=getattr(triton_gqa, name), **kw: calls.append(_n) or _f(*a, **kw))
    got = G.attn_gqa_static(object.__new__(AK.AttnKernels), q, k, v, torch.arange(n, n + T, device="cuda"), n_head=H, n_kv=KV, head_dim=D, state=st).float()
    K, V = (x[:, :n + T].float().repeat_interleave(H // KV, 0) for x in (st["kk"], st["vv"]))
    m = torch.arange(n + T, device="cuda")[None] <= torch.arange(n, n + T, device="cuda")[:, None]
    ref = torch.softmax((q.float().reshape(T, H, D).transpose(0, 1) @ K.transpose(1, 2) * D ** -0.5).masked_fill(~m, float("-inf")), -1) @ V
    assert calls == (["attn_decode_sessions"] if T <= AK.RowsKern.splitk_rows else []) and st["n"] == n + T
    assert float((got - ref.transpose(0, 1).reshape(T, -1)).abs().max()) < 2e-3
