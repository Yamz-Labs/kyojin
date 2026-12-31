"""Gathered sparse latent attention (backends/triton_dsa_gather.py, port of the Kyojin 1.x DSA two-pass latent kernels)
CPU through the numpy Triton shim. the lists of an allow mask against a brute-force list; latent_attn (STORE 1 and 0, ragged head blocks, empty rows,
row-sliced score buffer) and select_prefill over it (absorbed MLA: k_b in, v_b out) against an fp64 reference."""
import math

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph import mla_forward as F  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from tests.tools.fixtures.mla_step import static_step  # noqa: E402
from tests.tq import triton_shim  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def G():
    return triton_shim.load_module("triton_dsa_gather")


def gather_indices(G, am, n):
    """(ids, cnt) of the allow mask's causal keys, through the kernel object select_prefill uses"""
    k = G.TritonLists(get_ops("torch"), torch.float16)
    return k.lists(k.visible(am, n, am.shape[0], am), n)


def masked_prefill(G, monkeypatch, q, ck, k_b, v_b, am, sinks, n, nope, dt):
    """select_prefill on the static store with the kernel of G; None when G does not cover the shape"""
    o, s = static_step(q, ck, k_b, v_b, n, k_b.shape[1], q.shape[-1] - nope)
    k = G.list_kernel(o, s, sinks, dt)
    monkeypatch.setattr(o, "list_kernel", lambda s, sinks: k, raising=False)
    return None if k is None else F.select_prefill(o, s, am, sinks)


def mask_case(T, n, keep, seed, broadcast=False):
    g = torch.Generator().manual_seed(seed)
    N = n + T
    am = torch.rand((1 if broadcast else T), N + 3, generator=g) < keep         # wider than n + T, as the indexer's mask
    return am


def ref_latent(q_hm, pool, am, n, scale, d_c=None, sinks=None):
    """fp64: softmax over the row's allowed causal keys (QK over all columns) [+ the unscaled sink logit, no value], P V over the first d_c"""
    H, T, D = q_hm.shape
    d_c = d_c or D
    out = torch.zeros(H, T, d_c, dtype=torch.float64)
    for t in range(T):
        keys = [j for j in range(n + 1 + t) if bool(am[t if am.shape[0] > 1 else 0, j])]
        if not keys:
            continue
        K = pool[keys].double()
        sc = q_hm[:, t].double() @ K.T * scale
        if sinks is not None:
            sc = torch.cat([sc, sinks.double().view(H, 1)], -1)
        p = torch.softmax(sc, -1)
        out[:, t] = (p[:, :len(keys)]) @ K[:, :d_c]
    return out


@pytest.mark.parametrize("T,n,keep,bc", [(5, 0, 1.0, False), (9, 23, 0.3, False), (7, 40, 0.05, False), (6, 11, 0.5, True)])
def test_gather_indices_brute(G, T, n, keep, bc):
    am = mask_case(T, n, keep, 3, bc)
    idx, cnt = gather_indices(G, am.expand(T, am.shape[1]), n)
    for t in range(T):
        want = [j for j in range(n + 1 + t) if bool(am[t if not bc else 0, j])]
        assert int(cnt[t]) == len(want)
        assert idx[t, :len(want)].tolist() == want and (idx[t, len(want):] == -1).all()
    assert idx.dtype == torch.int32 and cnt.dtype == torch.int32 and idx.shape[1] == max(int(cnt.max()), 1)


@pytest.mark.parametrize("cfg", ["4:8:4:4:4:8", "8:16:4:8:4:16"])
@pytest.mark.parametrize("T,n,H,keep", [(6, 17, 6, 0.4), (4, 0, 3, 1.0), (5, 30, 4, 0.02)])
def test_latent_attn_vs_fp64(G, monkeypatch, cfg, T, n, H, keep):
    monkeypatch.setattr(G, "_CFG", tuple(int(x) for x in cfg.split(":")))
    D = 32
    g = torch.Generator().manual_seed(T * 100 + n)
    q = (torch.randn(H, T, D, generator=g) * 0.4).half()
    pool = (torch.randn(n + T, D, generator=g) * 0.4).half()
    am = mask_case(T, n, keep, n + 1)
    idx, cnt = gather_indices(G, am, n)
    scale = 1.0 / math.sqrt(48)
    o = G.latent_attn(q.contiguous(), pool.contiguous(), idx, cnt, scale)
    r = ref_latent(q, pool, am, n, scale)
    assert o.shape == (H, T, D) and o.dtype == torch.float16
    assert torch.allclose(o.double(), r, atol=4e-3, rtol=1e-2), float((o.double() - r).abs().max())
    empty = [t for t in range(T) if int(cnt[t]) == 0]
    for t in empty:
        assert (o[:, t] == 0).all()


def test_latent_attn_row_sliced_score_buffer(G, monkeypatch):
    """STORE keeps fp32 scores in row slices bounded to 512 MB: force several slices through a tiny bound"""
    monkeypatch.setattr(G, "_CFG", (4, 8, 4, 4, 4, 8))
    g = torch.Generator().manual_seed(7)
    H, T, n, D = 4, 9, 13, 16
    q = (torch.randn(H, T, D, generator=g) * 0.4).half()
    pool = (torch.randn(n + T, D, generator=g) * 0.4).half()
    am = mask_case(T, n, 0.5, 2)
    idx, cnt = gather_indices(G, am, n)
    real = G.latent_attn(q, pool, idx, cnt, 0.2)
    import builtins
    orig_min = builtins.min
    calls = {}

    def small_min(*a, **k):                                                    # rs = max(1, min(T, bound)) -> 2 rows per slice
        if len(a) == 2 and a[0] == T and not calls:
            calls["hit"] = True
            return 2
        return orig_min(*a, **k)
    monkeypatch.setattr(G, "min", small_min, raising=False)
    sliced = G.latent_attn(q, pool, idx, cnt, 0.2)
    assert calls.get("hit") and torch.equal(real, sliced)


@pytest.mark.parametrize("P,sink,dt", [(0, False, torch.float16), (8, True, torch.float16), (0, True, torch.float16)])     # bf16: GPU probe (the shim reads bf16 through an fp32 copy, its stores are lost)
def test_masked_prefill_absorbed_mla_vs_fp64(G, monkeypatch, P, sink, dt):
    """GLM form (P 0, no sink) and Hy4 form (rope columns + sinks), fp32 cache cast to the projection dtype"""
    monkeypatch.setattr(G, "_CFG", (4, 8, 4, 4, 4, 8))
    g = torch.Generator().manual_seed(11 + P)
    T, n, H, D_c, nope, vd = 5, 19, 3, 32, 12, 10
    q = (torch.randn(T, H, nope + P, generator=g) * 0.5).half()
    ck = (torch.randn(n + T + 4, D_c + P, generator=g) * 0.4).float()
    k_b = (torch.randn(H, D_c, nope, generator=g) * 0.2).half()
    v_b = (torch.randn(H, vd, D_c, generator=g) * 0.2).half()
    sinks = (torch.randn(H, generator=g) * 2.0) if sink else None
    am = mask_case(T, n, 0.35, 5)
    am[2] = False                                                               # a row with no key: zero output (sink only)
    scale = 1.0 / math.sqrt(nope + P)
    o = masked_prefill(G, monkeypatch, q, ck, k_b, v_b, am, sinks, n, nope, dt)
    q_lat = torch.einsum("hrk,thk->htr", k_b.to(dt).double(), q[..., :nope].to(dt).double())
    q_hm = torch.cat([q_lat, q[..., nope:].to(dt).double().transpose(0, 1)], -1)
    lat = ref_latent(q_hm, ck[:n + T].to(dt).double(), am, n, scale, D_c, sinks)
    ref = torch.einsum("hdr,htr->thd", v_b.to(dt).double(), lat).reshape(T, -1)
    tol = 2e-2
    assert o.shape == (T, H * vd) and o.dtype == q.dtype
    assert torch.allclose(o.double(), ref, atol=tol, rtol=tol), float((o.double() - ref).abs().max())
    assert (o[2] == 0).all()


def test_masked_prefill_switch_and_coverage(G, monkeypatch):
    monkeypatch.setattr(G, "_CFG", (4, 8, 4, 4, 4, 8))
    T, n, H, nope = 2, 3, 2, 4
    q = torch.zeros(T, H, nope).half()
    am = torch.ones(T, n + T, dtype=torch.bool)
    f16 = torch.float16
    args = (torch.zeros(n + T, 32).half(), torch.zeros(H, 32, nope).half(), torch.zeros(H, 4, 32).half(), am, None, n, nope)
    assert masked_prefill(G, monkeypatch, q, *args, f16) is not None
    assert masked_prefill(G, monkeypatch, q, *args, torch.float32) is None                                        # fp32 projections: the exact masked path
    assert masked_prefill(G, monkeypatch, q, torch.zeros(n + T, 24).half(), torch.zeros(H, 24, nope).half(), torch.zeros(H, 4, 24).half(), am, None, n, nope, f16) is None
