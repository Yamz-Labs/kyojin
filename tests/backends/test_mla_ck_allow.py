"""MLA prefill rows with a DSA k-pool `allow` mask on HIP: CK fmha + the mask as a bias engages only while the key band is at most
attn_kernels._CK_ATTN_PF_ALLOW_RATIO x the allowed keys per row, and matches an fp64 reference at least as well as the gathered top-k path."""
import math

import pytest

torch = pytest.importorskip("torch")
from tests.tools.fixtures.mla_step import masked_rows  # noqa: E402
HIP = torch.cuda.is_available() and getattr(torch.version, "hip", None)
pytestmark = pytest.mark.skipif(not HIP, reason="HIP GPU (CK fmha)")

R, P, NOPE, H, T = 512, 64, 192, 8, 1024


def _dsa_allow(n, T, kpool, n_top, g):
    N = n + T
    pos = n + torch.arange(T, device="cuda")
    npool = (N + kpool - 1) // kpool
    gend = torch.arange(npool, device="cuda") * kpool + (kpool - 1)
    sc = torch.rand(T, npool, device="cuda", generator=g).masked_fill(gend[None] >= pos[:, None], -1.0)
    top = sc.topk(min(n_top, npool), dim=1)
    sel = torch.zeros(T, npool, dtype=torch.bool, device="cuda").scatter_(1, top.indices, top.values >= 0)
    sel |= torch.arange(npool, device="cuda")[None] == (pos // kpool)[:, None]
    return sel.repeat_interleave(kpool, 1)[:, :N] & (torch.arange(N, device="cuda")[None] <= pos[:, None])


def _ref(q, ck, kb, vb, am, sinks, n):
    """un-absorbed MLA in fp64: K = [latent @ k_b | rope key], V = latent @ v_b^T, causal AND the mask, sink in the denominator"""
    q, ck, kb, vb = (x.double() for x in (q, ck, kb, vb))
    k = torch.cat([torch.einsum("nr,hrk->nhk", ck[:, :R], kb), ck[:, R:][:, None].expand(-1, H, P)], -1)
    v = torch.einsum("nr,hdr->nhd", ck[:, :R], vb)
    s = torch.einsum("thd,nhd->htn", q, k) / math.sqrt(NOPE + P)
    s = s.masked_fill(~am[None], -math.inf)
    m = torch.maximum(s.amax(-1, keepdim=True), sinks.double()[:, None, None])
    e = (s - m).exp()
    den = e.sum(-1, keepdim=True) + (sinks.double()[:, None, None] - m).exp()
    return torch.einsum("htn,nhd->thd", e / den, v).reshape(q.shape[0], -1)


def _case(n, n_top, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    N = n + T
    q = torch.randn(T, H, NOPE + P, device="cuda", generator=g).to(torch.bfloat16)
    ck = torch.randn(N, R + P, device="cuda", generator=g).to(torch.bfloat16)
    kb = (torch.randn(H, R, NOPE, device="cuda", generator=g) * 0.05).half()
    vb = (torch.randn(H, 256, R, device="cuda", generator=g) * 0.05).half()
    sinks = torch.randn(H, device="cuda", generator=g)
    return q, ck, kb, vb, _dsa_allow(n, T, 4, n_top, g), sinks


def _lib():
    from kyojin_core.backends import ck_mla
    if not ck_mla.available():
        pytest.skip("libckmla.so missing")


@pytest.mark.parametrize("n", [0, 1024])
def test_dense_enough_mask_engages_ck_and_matches_fp64(monkeypatch, n):
    _lib()
    from kyojin_core.backends import attn_kernels as AK
    q, ck, kb, vb, am, sinks = _case(n, 255)                     # <= 1024 allowed keys per row, band <= 2048 keys: within 3x
    o = AK._mla_ck_prefill(q, ck, kb, vb, am, sinks, n, R, P, 0)
    assert o is not None, "auto must engage CK on a dense-enough mask"
    ref = _ref(q, ck, kb, vb, am, sinks, n)
    tri = masked_rows(q, ck, kb, vb, am, sinks, n, R, P)
    assert tri is not None
    e_ck = (o.double() - ref).abs().max().item()
    e_tri = (tri.double() - ref).abs().max().item()
    scale = ref.abs().max().item()
    assert e_ck <= scale / 256 and e_ck <= max(e_tri, 1e-4) * 1.5, (e_ck, e_tri, scale)     # bf16 output: ulp/2 = scale / 256


def test_sparse_mask_declines_and_dense_engages():
    _lib()
    from kyojin_core.backends import attn_kernels as AK
    q, ck, kb, vb, am, sinks = _case(3072, 63)                   # <= 256 allowed keys per row vs a 4096-key band: CK would compute 16x the keys
    assert AK._mla_ck_prefill(q, ck, kb, vb, am, sinks, 3072, R, P, 0) is None
    q, ck, kb, vb, am, sinks = _case(0, 255)
    assert AK._mla_ck_prefill(q, ck, kb, vb, am, sinks, 0, R, P, 0) is not None
    assert AK._mla_ck_prefill(q, ck, kb, vb, None, sinks, 0, R, P, 0) is not None     # no mask: always engages


@pytest.mark.parametrize("rows,n,budget", [(64, 1000, 3 << 30), (300, 0, 3 << 30), (512, 1536, 5 * 2048 * 1024)])
def test_causal_slices_from_64_rows_and_head_groups_match_fp64(monkeypatch, rows, n, budget):
    """no mask, no window: CK from 64 rows; the last case holds the keys of 5 of the 8 heads at a time, bit-identical to all at once"""
    _lib()
    from kyojin_core.backends import attn_kernels as AK
    q, ck, kb, vb, _, sinks = _case(n, 1)
    q, ck = q[:rows], ck[:n + rows]
    whole = AK._mla_ck_prefill(q, ck, kb, vb, None, sinks, n, R, P, 0)
    monkeypatch.setattr(AK, "_CK_KV_BYTES", budget)
    o = AK._mla_ck_prefill(q, ck, kb, vb, None, sinks, n, R, P, 0)
    ref = _ref(q, ck, kb, vb, torch.ones(rows, n + rows, dtype=torch.bool, device="cuda").tril(n), sinks, n)
    assert torch.equal(o, whole) and (o.double() - ref).abs().max() <= ref.abs().max() / 128
    assert AK._mla_ck_prefill(q[:63], ck, kb, vb, None, sinks, n, R, P, 0) is None


@pytest.mark.parametrize("t,n", [(256, 0), (256, 2000), (512, 200), (512, 2000)])
def test_windowed_rows_under_1024_take_ck_and_match_fp64(t, n):
    """without a mask the window starts on CK from attn_kernels._HEADS_WINDOW_MIN rows; shorter passes and masked ones under _CK_ATTN_PF_MIN stay off it"""
    _lib()
    from kyojin_core.backends import attn_kernels as AK
    g = torch.Generator(device="cuda").manual_seed(1)
    q = torch.randn(t, H, NOPE + P, device="cuda", generator=g).half()
    ck = torch.randn(n + t, R + P, device="cuda", generator=g).half()
    kb = (torch.randn(H, R, NOPE, device="cuda", generator=g) * 0.05).half()
    vb = (torch.randn(H, 256, R, device="cuda", generator=g) * 0.05).half()
    sinks, window = torch.randn(H, device="cuda", generator=g), 512
    o = AK._mla_ck_prefill(q, ck, kb, vb, None, sinks, n, R, P, window)
    assert o is not None
    pos, keys = n + torch.arange(t, device="cuda")[:, None], torch.arange(n + t, device="cuda")[None]
    seen = (keys <= pos) & (keys > pos - window)
    ref = _ref(q, ck, kb, vb, seen, sinks, n)
    assert (o.double() - ref).abs().max() <= ref.abs().max() / 256
    assert AK._mla_ck_prefill(q, ck, kb, vb, seen, sinks, n, R, P, window) is None
    few = AK._HEADS_WINDOW_MIN - 1
    assert AK._mla_ck_prefill(q[:few], ck[:n + few], kb, vb, None, sinks, n, R, P, window) is None
