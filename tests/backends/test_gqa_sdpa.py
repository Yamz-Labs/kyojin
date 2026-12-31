# SPDX-License-Identifier: MIT
"""gqa_sdpa: the same attention as SDPA enable_gqa, and never a bool mask with enable_gqa (that pair copies K / V to every query head)."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_sdpa_prefill import causal_bias, gqa_sdpa  # noqa: E402

F = torch.nn.functional


def _qkv(B, H, T, n_kv, S, hd=8, batch_kv=1):
    g = torch.Generator().manual_seed(B * 100 + T + S)
    return (torch.randn(B, H, T, hd, generator=g), torch.randn(batch_kv, n_kv, S, hd, generator=g),
            torch.randn(batch_kv, n_kv, S, hd, generator=g))


def _mask(B, T, S):
    g = torch.Generator().manual_seed(T + S)
    m = torch.rand(B, 1, T, S, generator=g) < 0.3
    m[..., -1] = True
    return m


@pytest.mark.parametrize("B,T,batch_kv,shape", [(1, 1, 1, "4d"), (1, 5, 1, "4d"), (1, 5, 1, "2d"), (4, 1, 4, "4d"), (2, 3, 2, "4d"), (1, 4, 1, "row"), (4, 5, 4, "4d"), (4, 9, 4, "4d")])
def test_a_bool_mask_is_folded_and_equals_gqa(monkeypatch, B, T, batch_kv, shape):
    q, k, v = _qkv(B, 8, T, 2, 40, batch_kv=batch_kv)
    m = _mask(B, T, 40)
    if shape == "2d":
        m = m[0, 0]
    elif shape == "row":
        m = m[:, :, :1]                                               # one mask row for all the query rows
    want = F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=0.3, enable_gqa=True)
    calls, real = [], F.scaled_dot_product_attention

    def spy(*a, **kw):
        calls.append((list(a[0].shape), kw.get("enable_gqa", False)))
        return real(*a, **kw)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    got = gqa_sdpa(q, k, v, m, 0.3)
    assert calls == [([B, 2, 4 * T, 8], False)]
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_a_non_contiguous_query_slice():
    q, k, v = _qkv(1, 8, 9, 2, 40)
    part, m = q[:, :, 3:7], _mask(1, 4, 40)
    torch.testing.assert_close(gqa_sdpa(part, k, v, m), F.scaled_dot_product_attention(part, k, v, attn_mask=m, enable_gqa=True), rtol=1e-5, atol=1e-5)


def test_causal_bias_no_mask_and_one_head_group_pass_through():
    q, k, v = _qkv(1, 8, 4, 2, 40)
    bias = causal_bias(4, 40)
    if bias is not None:
        torch.testing.assert_close(gqa_sdpa(q, k, v, bias), F.scaled_dot_product_attention(q, k, v, attn_mask=bias, enable_gqa=True))
    torch.testing.assert_close(gqa_sdpa(q, k, v, None), F.scaled_dot_product_attention(q, k, v, enable_gqa=True))
    q1, k1, v1 = _qkv(1, 2, 4, 2, 40)
    m = _mask(1, 4, 40)
    torch.testing.assert_close(gqa_sdpa(q1, k1, v1, m), F.scaled_dot_product_attention(q1, k1, v1, attn_mask=m))
