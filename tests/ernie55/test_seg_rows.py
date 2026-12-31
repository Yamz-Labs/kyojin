"""Multi-row _seg_rows_kernel (rows of one session share the key tiles) vs the one-row-per-program kernel (SEG_ROWS False) and an fp64 torch reference, CPU via the
numpy Triton shim. Rows of one segment (verify) and rows of different segments (decode batch, own start / len each)."""
import pytest

torch = pytest.importorskip("torch")
from tests.tq import triton_shim

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def ta():
    with triton_shim.shim_rows() as m:                                 # shim seg_prefill bound even where real Triton is importable
        yield m


def ref(q, K, segs, scale, sink, da):
    T, H, _ = q.shape
    out = torch.zeros(T, H, da, dtype=torch.float64)
    for t in range(T):
        sc, vs = [], []
        for lo, hi, _mx in segs:
            Kt = K[int(lo[t]):int(hi[t])].double()
            sc.append(q[t].double() @ Kt.T * scale)
            vs.append(Kt[:, :da])
        s = torch.cat(sc + [sink.double().view(H, 1)], -1)
        out[t] = torch.softmax(s, -1)[:, :-1] @ torch.cat(vs, 0)
    return out


def row_ranges(T, n0, window=0):
    """causal ranges of T consecutive rows after n0 cached keys, cut to `window` when > 0"""
    hi = n0 + 1 + torch.arange(T)
    lo = (hi - window).clamp(min=0) if window else torch.zeros(T, dtype=hi.dtype)
    return lo.int(), hi.int()


@pytest.mark.parametrize("T", [2, 5, 8])
def test_two_segments_one_merge(ta, monkeypatch, T):
    """window + pool segments (two launches, one merge) as _two_buffer builds them"""
    from kyojin_core.backends import attn_kernels
    monkeypatch.setattr(attn_kernels, "triton_attn", ta)
    torch.manual_seed(T)
    H, hd, W, npool = 32, 128, 40, 25
    keys = (torch.randn(W - 1 + T, hd) * 0.3).half()
    pool = (torch.randn(npool, hd) * 0.3).half()
    q = (torch.randn(T, H, hd) * 0.3).half()
    sink = torch.randn(H).half()
    hi = W - 1 + 1 + torch.arange(T)
    lo = (hi - W).clamp(min=0)
    phi = torch.clamp((torch.arange(T) + 5) * 3, max=npool)
    segs = [(lo.int(), hi.int(), W), (torch.zeros(T).int(), phi.int(), npool)]
    scale = hd ** -0.5
    out = attn_kernels._two_buffer(q, keys, pool, segs, scale, sink, hd).double()
    want = torch.zeros(T, H, hd, dtype=torch.float64)
    for t in range(T):
        Kt = torch.cat([keys[int(lo[t]):int(hi[t])], pool[:int(phi[t])]]).double()
        s = torch.cat([q[t].double() @ Kt.T * scale, sink.double().view(H, 1)], -1)
        want[t] = torch.softmax(s, -1)[:, :-1] @ Kt
    assert (out - want).abs().max() < 2e-3


# ---- general op: attn_rows on configurations that are not ERNIE (config values only) -------------------------------------------------------------------------------

CFGS = {   # name: (H, head_dim_v, rope_dim, window, n_pool) -- what a caller reads from its model config
    "window64_hd128": (16, 128, 0, 64, 0),
    "window64_hd128_pool": (16, 128, 0, 64, 12),
    "causal_hd128": (16, 128, 0, 0, 0),
    "mla_lora512_rope64": (16, 512, 64, 0, 0),
}


def _ref_sets(q, sets, scale, sinks, dv):
    T, H, _ = q.shape
    out = torch.zeros(T, H, dv, dtype=torch.float64)
    for t in range(T):
        Kt = torch.cat([K[int(lo[t]):int(hi[t])].double() for K, lo, hi in sets])
        s = q[t].double() @ Kt.T * scale
        if sinks is not None:
            s = torch.cat([s, sinks.double().view(H, 1)], -1)
        p = torch.softmax(s, -1)[:, :Kt.shape[0]]
        out[t] = p @ Kt[:, :dv]
    return out


@pytest.mark.parametrize("T", [1, 3, 8])
@pytest.mark.parametrize("cfg", list(CFGS))
@pytest.mark.parametrize("sink", [True, False])
def test_attn_rows_general(ta, cfg, T, sink):
    H, dv, dr, W, npool = CFGS[cfg]
    torch.manual_seed(T + dv)
    n0 = 100 if W == 0 else W - 1                      # cached keys before the T new rows (a window ring holds W - 1)
    dk = dv + dr
    K = (torch.randn(n0 + T, dk) * 0.3).half()
    q = (torch.randn(T, H, dk) * 0.3).half()
    sinks = torch.randn(H).half() if sink else None
    lo, hi = row_ranges(T, n0, W)
    sets = [(K, lo, hi)]
    if npool:
        pool = (torch.randn(npool, dk) * 0.3).half()
        phi = torch.clamp((torch.arange(T) + 5) * 3, max=npool).int()
        sets.append((pool, torch.zeros(T).int(), phi))
    scale = dk ** -0.5
    got = ta.attn_rows(q, [(a, b, c, max(1, int((c - b).max()))) for a, b, c in sets], scale, sinks, dv, BH=16, BN=32, BD=128 if dv % 128 == 0 else 32).double()
    want = _ref_sets(q.float(), sets, scale, sinks.float() if sink else None, dv)
    assert got.shape == (T, H, dv)
    assert (got - want).abs().max() < 2e-3


def test_attn_rows_max_len_inferred(ta):
    """max_len may be omitted"""
    torch.manual_seed(0)
    H, dv = 16, 128
    K = (torch.randn(80, dv) * 0.3).half()
    q = (torch.randn(4, H, dv) * 0.3).half()
    lo, hi = row_ranges(4, 60, 32)
    got = ta.attn_rows(q, [(K, lo, hi)], dv ** -0.5, None, BD=32).double()
    assert (got - _ref_sets(q.float(), [(K, lo, hi)], dv ** -0.5, None, dv)).abs().max() < 2e-3


def test_fixture_binds_the_shim_seg_prefill(ta):
    """on a real-Triton host the from-import used to bind the REAL seg_prefill (package attribute): the fixture goes through shim_rows"""
    assert triton_shim.is_shim(ta) and triton_shim.is_shim(ta._seg_pf)
