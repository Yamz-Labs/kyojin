import pytest
pytest.importorskip("torch")
"""The plain attention fallback must accept a cache left float32 by a batched turn and a half q on the next single row."""
import torch
from kyojin_core.backends.torch_ref import TorchRef


def _run(dtype_first, dtype_next):
    b = object.__new__(TorchRef)
    st = {}
    nh, nkv, hd = 4, 2, 8
    g = torch.Generator().manual_seed(0)
    q1 = torch.randn(2, nh * hd, generator=g).to(dtype_first)
    k1 = torch.randn(2, nkv * hd, generator=g).to(dtype_first)
    v1 = torch.randn(2, nkv * hd, generator=g).to(dtype_first)
    y1 = b.attn_gqa(q1, k1, v1, torch.arange(2), n_head=nh, n_kv=nkv, head_dim=hd, window=0, state=st)
    q2 = torch.randn(1, nh * hd, generator=g).to(dtype_next)
    k2 = torch.randn(1, nkv * hd, generator=g).to(dtype_next)
    v2 = torch.randn(1, nkv * hd, generator=g).to(dtype_next)
    y2 = b.attn_gqa(q2, k2, v2, torch.tensor([2]), n_head=nh, n_kv=nkv, head_dim=hd, window=0, state=st)
    return y1.to(torch.float32), y2.to(torch.float32)


def test_mixed_dtype_cache_single_row():
    _, y_mixed = _run(torch.float32, torch.float16)
    _, y_half = _run(torch.float16, torch.float16)
    assert y_mixed.shape == y_half.shape == (1, 4 * 8)
    assert torch.allclose(y_mixed, y_half, atol=3e-3, rtol=3e-3)


def test_window_cache_stays_bounded_and_matches_full_call():
    b = object.__new__(TorchRef)
    nh, nkv, hd, win = 4, 2, 8, 8
    g = torch.Generator().manual_seed(1)
    q = torch.randn(12, nh * hd, generator=g).to(torch.float16)
    k = torch.randn(12, nkv * hd, generator=g).to(torch.float16)
    v = torch.randn(12, nkv * hd, generator=g).to(torch.float16)
    pos = torch.arange(12)
    full = b.attn_gqa(q, k, v, pos, n_head=nh, n_kv=nkv, head_dim=hd, window=win, state={})
    st = {}
    for a, z in ((0, 6), (6, 12)):
        part = b.attn_gqa(q[a:z], k[a:z], v[a:z], pos[a:z], n_head=nh, n_kv=nkv, head_dim=hd, window=win, state=st)
        assert st["k"].shape[0] <= win + (z - a)
        assert torch.allclose(part, full[a:z], atol=2e-3, rtol=2e-3)
    for t in range(12, 20):
        one = b.attn_gqa(q[:1], k[:1], v[:1], torch.tensor([t]), n_head=nh, n_kv=nkv, head_dim=hd, window=win, state=st)
        assert st["k"].shape[0] <= win + 1
        assert one.shape == (1, nh * hd)
