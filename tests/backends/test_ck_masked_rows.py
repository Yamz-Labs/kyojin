"""ck_masked_rows: the dense-mask CK fmha path in row blocks of a fixed-size fp16 bias (no [T, N] fp32 temporaries, bias offsets < 2^31)."""
import math

import pytest

torch = pytest.importorskip("torch")
ak = pytest.importorskip("kyojin_core.backends.attn_kernels")


def _fake_fmha(calls):
    def f(q, k, v, scale, bias=None, causal=True, out=None, **kw):
        assert bias is not None and not causal and bias.stride(1) == 1 and bias.stride(0) % 8 == 0
        assert int(bias.shape[0]) * int(bias.stride(0)) < (1 << 31)
        calls.append(tuple(bias.shape))
        T, H, D = q.shape
        g = H // k.shape[1]
        s = torch.einsum("thd,nhd->htn", q.float(), k.float().repeat_interleave(g, 1)) * scale + bias.float()[None]
        o = torch.einsum("htn,nhd->thd", torch.softmax(s, -1), v.float().repeat_interleave(g, 1))
        out.copy_(o.half())
        return out
    return f


def _old(q, k, v, m, scale, fmha):
    T, N = m.shape
    full = torch.empty(T, (N + 7) // 8 * 8, dtype=torch.float16)
    full[:, :N] = torch.where(m, 0.0, -30000.0).half()
    o = torch.empty(T, q.shape[1], v.shape[2], dtype=torch.float16)
    return fmha(q, k, v, scale, bias=full[:, :N], causal=False, out=o)


@pytest.mark.parametrize("T,N,elems", [(37, 203, 8 * 203), (64, 64, 1 << 20), (5, 131, 1)])
def test_row_blocks_equal_single_call(T, N, elems):
    g = torch.Generator().manual_seed(0)
    q = torch.randn(T, 4, 16, generator=g).half()
    k, v = torch.randn(N, 1, 16, generator=g).half(), torch.randn(N, 1, 16, generator=g).half()
    m = torch.rand(T, N, generator=g) < 0.3
    m[torch.arange(T), torch.arange(T) % N] = True
    calls = []
    new = ak.ck_masked_rows(q, k, v, m, 0.25, _fake_fmha(calls), elems=elems)
    assert torch.allclose(new.float(), _old(q, k, v, m, 0.25, _fake_fmha([])).float(), atol=2e-3)   # fp32 CPU einsum: not bitwise across row counts
    assert len(calls) == -(-T // ak.ck_bias_rows(N, T, elems))


def test_declined_returns_none():
    m = torch.ones(4, 9, dtype=torch.bool)
    assert ak.ck_masked_rows(torch.zeros(4, 2, 8).half(), torch.zeros(9, 1, 8).half(), torch.zeros(9, 1, 8).half(), m, 1.0, lambda *a, **k: None) is None


@pytest.mark.parametrize("N", [466_000, 524_289, 1_048_576, 4_000_000])
def test_bias_block_stays_below_2_31(N):
    pad = -(-N // 8) * 8
    for elems in (None, 1 << 40):                               # default budget, and an absurd one: still capped below 2^31
        rb = ak.ck_bias_rows(N, 4096, elems)
        assert 1 <= rb <= 4096 and rb * pad < (1 << 31)
    assert ak.ck_bias_rows(N, 4096) * pad <= ak.CK_BIAS_ELEMS or ak.ck_bias_rows(N, 4096) == 1


def test_attend_selected_equals_dense_masked_sdpa():
    from kyojin_core.graph.key_attn import attend_selected
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.graph.qsa_allow import KeyAllow
    from _allow_idx import allow_to_idx
    g = torch.Generator().manual_seed(1)
    T, N, H, D, topk = 40, 200, 4, 16, 24
    q = torch.randn(T, H * D, generator=g)
    K, V = torch.randn(1, 256, D, generator=g), torch.randn(1, 256, D, generator=g)
    pos = torch.arange(N - T, N)
    sc = torch.rand(T, N, generator=g)
    sc[torch.arange(N)[None, :] > pos[:, None]] = -1
    idx = sc.topk(topk, dim=-1).indices
    valid = torch.gather(torch.arange(N)[None, :] <= pos[:, None], 1, idx)
    allow = KeyAllow(idx, valid, N)
    rows = lambda t, n: t[:, :n].permute(1, 0, 2)
    got = attend_selected(get_ops("torch"), q.reshape(T, H, D), rows(K, N), rows(V, N), allow, D ** -0.5).reshape(T, H * D)
    m = allow.to_dense_mask(N)
    ref = torch.nn.functional.scaled_dot_product_attention(q.reshape(T, H, D).transpose(0, 1)[None], K[None, :, :N], V[None, :, :N], attn_mask=m, enable_gqa=True)[0]
    assert torch.allclose(got, ref.transpose(0, 1).reshape(T, H * D), atol=1e-5)
    assert attend_selected(get_ops("torch"), q.reshape(T, H, D), rows(K, N - 1), rows(V, N - 1), allow, D ** -0.5) is None
