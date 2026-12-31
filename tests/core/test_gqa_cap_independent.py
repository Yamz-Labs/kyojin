"""Split-K GQA decode over a static KV sized far beyond the live length: dead splits / chunks must never be read (poisoned scratch) and the result
must not depend on the buffer capacity. Needs a GPU + triton (skipped elsewhere)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm device")


def _ref(q, K, V, n_head, n_kv, d, L):
    g = n_head // n_kv
    k = K[:, :L].float().repeat_interleave(g, 0)
    v = V[:, :L].float().repeat_interleave(g, 0)
    s = torch.einsum("hd,hnd->hn", q.float().reshape(n_head, d), k) * d ** -0.5
    return torch.einsum("hn,hnd->hd", s.softmax(-1), v).reshape(1, -1)


@pytest.mark.parametrize("cap", [4096, 70000, 300000])
@pytest.mark.parametrize("live", [1, 700, 3000])
def test_decode_independent_of_cap(cap, live):
    from kyojin_core.backends import triton_gqa as tg
    n_head, n_kv, d, dev = 8, 2, 128, "cuda"
    torch.manual_seed(0)
    K = torch.randn(n_kv, cap, d, device=dev, dtype=torch.float16)
    V = torch.randn_like(K)
    q = torch.randn(1, n_head * d, device=dev, dtype=torch.float16)
    pos = torch.tensor([live - 1], device=dev, dtype=torch.long)
    split = tg.attn_split_for(cap, 512)
    ns = -(-cap // split)
    scratch = tg._attn_scratch(dev, n_kv, n_head // n_kv, d)
    for buf in scratch:
        buf.fill_(float("nan"))                                           # a dead split that is read back would poison the output
    y = tg.attn_decode_static(q, K[:, live - 1:live].transpose(0, 1).contiguous(), V[:, live - 1:live].transpose(0, 1).contiguous(), pos, K, V,
                              n_head, n_kv, d, fold=False)
    ref = _ref(q, K, V, n_head, n_kv, d, live)
    assert torch.isfinite(y).all() and ns >= 1
    assert (y - ref).abs().max() < 2e-2
    qg = q.reshape(n_kv, n_head // n_kv, d).half()
    y2 = tg.attn_static_splitk(qg, K, V, pos, n_head // n_kv)
    assert (y2.float().reshape(1, -1) - ref).abs().max() < 2e-2


@pytest.mark.parametrize("d,n_kv", [(128, 4), (128, 8), (256, 2)])
@pytest.mark.parametrize("live", [100, 1000, 1281, 2561, 6000])
def test_live_chunks_are_as_exact_as_one_chunk_size(d, n_kv, live):
    """the chunk follows the live length: against fp64 the answer is as close as with the largest chunk, on both sides of every threshold"""
    from kyojin_core.backends import triton_gqa as tg
    n_head, cap, dev = 32, 8192, "cuda"
    torch.manual_seed(live)
    K, V = (torch.randn(n_kv, cap, d, device=dev, dtype=torch.float16) for _ in range(2))
    q, pos = torch.randn(1, n_head * d, device=dev, dtype=torch.float16), torch.tensor([live - 1], device=dev)
    k, v = K[:, :live].double(), V[:, :live].double()
    ref = ((q.double().reshape(n_kv, -1, d) @ k.transpose(1, 2)) * d ** -0.5).softmax(-1) @ v
    err = lambda y: float((y.double().reshape(ref.shape) - ref).pow(2).mean().sqrt())      # noqa: E731
    rule, one = tg.live_chunks, lambda dev, cap, n_kv, top, head_dim: (dict(CH=top, TOP=0, lim=0), -(-cap // top))
    last = lambda t: t[:, live - 1:live].transpose(0, 1).contiguous()      # noqa: E731
    step = lambda: err(tg.attn_decode_static(q, last(K), last(V), pos, K, V, n_head, n_kv, d, fold=False))      # noqa: E731
    got = step()
    try:
        tg.live_chunks = one
        base = step()
    finally:
        tg.live_chunks = rule
    assert got <= base * 1.1, (got, base)
