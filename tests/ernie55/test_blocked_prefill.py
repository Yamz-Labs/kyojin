"""graph.swa_block.swa_blocks (many-row sliding window + pool attention) vs a naive fp64 per-row reference, CPU, incl. ring offset (kbase > 0)."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.swa_block import OpKit, swa_blocks


def naive(q, keys, pool, p, kbase, W, ratio, scale, sinks):
    T, H, hd = q.shape
    out = torch.zeros(T, H, hd, dtype=torch.float64)
    for t in range(T):
        pt = int(p[t])
        idx = [j for j in range(keys.shape[0]) if pt - W < j + kbase <= pt]
        K = keys[idx].double()
        sc = [(q[t].double() @ K.T) * scale]
        V = [K]
        if pool is not None and pool.shape[0]:
            npv = min(pool.shape[0], (pt + 1) // ratio)
            sc.append((q[t].double() @ pool[:npv].double().T) * scale)
            V.append(pool[:npv].double())
        s = torch.cat(sc + [sinks.double().view(H, 1)], -1)
        pr = torch.softmax(s, -1)
        out[t] = pr[:, :-1] @ torch.cat(V, 0)
    return out


@pytest.mark.parametrize("n0,T,ratio", [(0, 200, 16), (300, 150, 16), (517, 70, 0), (40, 130, 8)])
def test_blocked_prefill(n0, T, ratio):
    torch.manual_seed(0)
    H, hd, W = 4, 32, 64
    tail = min(n0, W - 1)
    keys = torch.randn(tail + T, hd)
    kbase = n0 - tail
    p = n0 + torch.arange(T)
    q = torch.randn(T, H, hd)
    npool = (n0 + T) // ratio if ratio else 0
    pool = torch.randn(npool, hd) if ratio else None
    sinks = torch.randn(H)
    scale = hd ** -0.5
    o = swa_blocks(get_ops("torch"), OpKit("torch"), q, keys, kbase, p, pool, sinks, window=W, ratio=ratio, scale=scale, qb=32)
    r = naive(q, keys, pool, p, kbase, W, ratio, scale, sinks)
    assert ((o.double() - r).norm() / r.norm()).item() < 1e-5


@pytest.mark.parametrize("ratio", [0, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_ring_store_prompt_without_a_kernel(dtype, ratio):
    """the in-place ring store (graph/swa_ring) on a shape its prompt kernel does not take: chunk after chunk == the fp64 reference of all rows, with
    the ring empty, still filling and full"""
    from kyojin_core.graph import swa_ring as SR
    from kyojin_core.graph.swa_block import swa_params
    H, hd, W, D, T = 4, 32, 96, 24, 400
    g = torch.Generator().manual_seed(3)
    r = lambda *s: torch.randn(*s, generator=g).to(dtype)  # noqa: E731

    class Store(SR.RingStore):
        device_ok = lambda self, *a: False  # noqa: E731
        prefill = lambda self, *a: None  # noqa: E731
        project = lambda self, x, c: (x.float() @ c.ckv.float().T, x.float() @ c.cgate.float().T)  # noqa: E731
        pool_compress = lambda self, kvc, sc, starts, c: (kvc * torch.softmax(sc, 1)).sum(1)  # noqa: E731

    c = swa_params(n_head=H, head_dim=hd, rope_dim=16, window=W, ratio=ratio, eps=1e-6, base=1e4, ckv=r(hd, D), cgate=r(hd, D), cape=r(max(ratio, 1), hd),
                   cnorm=r(hd))
    q, kv, x, sinks = r(T, H * hd), r(T, hd), r(T, D), torch.randn(H, generator=g)
    st, outs, k = {}, [], Store("torch")
    for a, b in ((0, 70), (70, 150), (150, 400)):
        outs.append(SR.attn(k, st, c, q[a:b], kv[a:b], x[a:b], None, sinks))
    pool = st["pool"][:st["np"]] if ratio else None
    ref = naive(q.reshape(T, H, hd), kv, pool, torch.arange(T), 0, W, ratio, hd ** -0.5, sinks).reshape(T, -1)
    got = torch.cat(outs)
    assert got.dtype == dtype
    assert ((got.double() - ref).norm() / ref.norm()).item() < {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 4e-3}[dtype]
