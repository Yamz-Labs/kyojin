"""Gathered absorbed MLA prefill (DSA / k-pool indexer rows): the gfx11 WMMA kernel rocm/kernels/dsa_lat_gather_pf vs an fp64 reference and vs
the Triton two-pass kernel (triton_dsa_gather.latent_attn), the per-row compaction of an allow mask vs a Python
reference. GPU tests need a ROCm device with hipcc (the library is built on demand)."""
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from kyojin_core.backends import triton_dsa_gather as G  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402


def gather_indices(am, n):
    """(ids, cnt) of the allow mask's causal keys, through the kernel object select_prefill uses"""
    k = G.TritonLists(get_ops("torch"), torch.float16)
    return k.lists(k.visible(am, n, am.shape[0], am), n)

from kyojin_core.tune import attn_op_specs as DSO  # noqa: E402

_HIP = torch.cuda.is_available() and bool(getattr(torch.version, "hip", None))


def _hk():
    from kyojin_core.backends.rocm.kernels import dsa_lat_gather_pf as HK
    return HK if HK.covers_shape(16, 512, 512, "cuda") else None


def _ref(q_hm, pool, idx, cnt, scale, d_c, sinks):
    H, T, _ = q_hm.shape
    out = torch.zeros(H, T, d_c, dtype=torch.float64)
    for r in range(T):
        ids = idx[r, :int(cnt[r])].long().cpu()
        k = pool.cpu().double()[ids]
        s = (q_hm[:, r].cpu().double() @ k.T) * scale
        if sinks is not None:
            s = torch.cat([s, sinks.cpu().double()[:, None]], 1)
        if s.shape[1] == 0:
            continue
        p = torch.softmax(s, 1)[:, :ids.numel()]
        out[:, r] = p @ k[:, :d_c]
    return out


def _case(H, P, T, N, counts, sinks, seed, dc=512):
    g = torch.Generator(device="cuda").manual_seed(seed)
    D = dc + P
    q = (torch.randn(H, T, D, device="cuda", generator=g) * 0.5).half()
    pool = (torch.randn(N, D, device="cuda", generator=g) * 0.5).half()
    K = max(max(counts), 1)
    idx = torch.full((T, K), -1, dtype=torch.int32)
    for r, c in enumerate(counts):
        idx[r, :c] = torch.randperm(N, generator=torch.Generator().manual_seed(seed + r))[:c].sort().values.to(torch.int32)
    cnt = torch.tensor(counts, dtype=torch.int32)
    sk = torch.randn(H, device="cuda", generator=g) if sinks else None
    return q, pool, idx.cuda(), cnt.cuda(), sk


def test_gather_indices_cpu():
    g = torch.Generator().manual_seed(0)
    for T, n in ((7, 0), (33, 50)):
        am = torch.rand(T, n + T + 3, generator=g) < 0.3
        idx, cnt = gather_indices(am, n)
        for t in range(T):
            ref = [j for j in range(n + T) if am[t, j] and j < n + 1 + t]
            assert int(cnt[t]) == len(ref) and idx[t, :len(ref)].tolist() == ref and (idx[t, len(ref):] == -1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")
@pytest.mark.parametrize("T,n,bcast", [(7, 0, False), (64, 1500, False), (130, 3000, False), (40, 200, True)])
def test_gather_indices_gpu(T, n, bcast):
    g = torch.Generator().manual_seed(T + n)
    am = torch.rand(1 if bcast else T, n + T + 9, generator=g) < 0.4
    idx, cnt = gather_indices(am.cuda().expand(T, am.shape[1]), n)
    ri, rc = gather_indices(am.expand(T, am.shape[1]).contiguous(), n)
    assert torch.equal(cnt.cpu(), rc) and torch.equal(idx.cpu(), ri)


# (H, P, sinks): GLM-5.3 (64, NoPE), Hy4 (32, rope 64, sinks), and the other head splits (16, 48: NQ 16 and 3 head blocks; 128: 2 head blocks)
SHAPES = [(64, 0, False, 512), (32, 64, True, 512), (16, 0, True, 512), (48, 64, False, 512), (128, 0, True, 512),
          (64, 0, True, 256), (64, 32, False, 384), (32, 64, False, 128), (16, 128, True, 256), (64, 128, False, 512), (64, 64, False, 64),
          (16, 0, True, 256), (32, 0, False, 128)]                   # one key slice a lane: the key rows go straight to registers, 64 ids a half of the ring
# per-row key counts: empty, 1, around the 16-key tile and the 2-tile unroll, around the halves of the id ring, a long row
COUNTS = [0, 1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 127, 128, 129, 191, 193, 300, 1000]


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("H,P,sinks,dc", SHAPES)
def test_hip_vs_fp64(H, P, sinks, dc):
    HK = _hk()
    if HK is None:
        pytest.skip("dsa_lat_gather_pf library not available")
    q, pool, idx, cnt, sk = _case(H, P, len(COUNTS), 1200, COUNTS, sinks, seed=H + P, dc=dc)
    scale = 1.0 / math.sqrt(256)
    ref = _ref(q, pool, idx, cnt, scale, dc, sk)
    o = HK.latent_attn(q, pool, idx, cnt, scale, dc, sk)
    assert o.shape == (H, len(COUNTS), dc) and o.dtype == torch.float16
    err = (o.double().cpu() - ref).abs().max().item()
    tri = (G.latent_attn(q, pool, idx, cnt, scale, dc, sk).double().cpu() - ref).abs().max().item() if DSO.dsa_triton_shape_supported(H, dc + P, dc) else 0.0
    assert err <= max(2.0 * tri, 2e-3), (err, tri)
    if not sinks:
        assert (o[:, 0] == 0).all()                                  # an empty row with no sink: zeros (as the Triton kernel)


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("pick", [None, "hip", "triton"])
def test_hip_lists_ask_the_pick_at_the_lists_width(monkeypatch, pick):
    """HipLists asks the measured pick when the lists exist (their width is in the key) and runs the Triton kernel only on a "triton" pick"""
    from kyojin_core.backends import triton_dsa_ops as ops
    HK = _hk()
    if HK is None:
        pytest.skip("dsa_lat_gather_pf library not available")
    q, pool, idx, cnt, sk = _case(32, 64, 40, 900, [300] * 40, True, seed=5)
    asked, ran = [], []
    real = HK.latent_attn
    monkeypatch.setattr(ops, "dsa_lat_gather_pf_stored", lambda *a: (asked.append(a), pick)[1])
    monkeypatch.setattr(HK, "latent_attn", lambda *a: (ran.append(1), real(*a))[1])
    o = G.HipLists(get_ops("torch"), torch.float16).attend(q, pool, idx, cnt, 1.0 / 16, 512, sk)
    assert asked == [(q.device, 32, 576, 512, 40, torch.float16, True, 300)]
    assert len(ran) == (0 if pick == "triton" else 1)
    assert (o.double().cpu() - _ref(q, pool, idx, cnt, 1.0 / 16, 512, sk)).abs().max().item() < 2e-2
