"""The GPU short conv (decode: ext.portable_short_conv; prompt rows: the Triton kernel) against one torch reference."""
import math

import pytest

torch = pytest.importorskip("torch")

from kyojin_core import ext

if not (torch.cuda.is_available() and hasattr(ext.load_ext(), "portable_short_conv")):
    pytest.skip("GPU + kyojin_ext with portable_short_conv", allow_module_level=True)

from kyojin_core.backends.rocm.kernels import glue_short_conv as C  # noqa: E402

CH, HEADS = 1024, 8


def _r(*shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).cuda()


def _ref(x, ring, w, pos, dyn=None):
    """x [T, C] from position pos over a position-indexed ring [16, C] -> the conv output [T, C] (fp32)"""
    hist = torch.stack([ring[p % 16] if p >= 0 else torch.zeros_like(x[0]) for p in range(pos - 3, pos)])
    full = torch.cat([hist, x])
    y = x.clone()
    for t in range(x.shape[0]):
        taps = w.t()                                                     # [4, C], oldest first
        if dyn is not None:
            taps = taps + dyn[t].flip(1).t().repeat_interleave(CH // dyn.shape[1], 1)
        y[t] += (full[t:t + 4] * taps).sum(0)
    return y / math.sqrt((2 if dyn is not None else 1) * 4 + 1)


def _epi(y, epi, res):
    if epi == C.EPI_ADD:
        return y + res
    h = y.reshape(y.shape[0], -1, C.HEAD)
    if epi == C.EPI_L2CLIP:
        return (h * (3.0 / (h.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)).reshape(y.shape)
    if epi == C.EPI_RMS:
        return (h * (h.pow(2).mean(-1, keepdim=True) + 1e-5).rsqrt()).reshape(y.shape)
    return y


@pytest.mark.parametrize("epi", [C.EPI_NONE, C.EPI_ADD, C.EPI_L2CLIP, C.EPI_RMS])
@pytest.mark.parametrize("T,pos,dynamic", [(1, 0, False), (1, 37, True), (8, 2, True), (8, 45, False)])
def test_decode_rows(T, pos, dynamic, epi):
    x, w, ring = _r(T, CH, seed=T), _r(CH, 4, seed=2), _r(16, CH, seed=3)
    dyn = _r(T, HEADS, 4, seed=4) if dynamic else None
    res = _r(T, CH, seed=5) if epi == C.EPI_ADD else None
    want = _epi(_ref(x, ring, w, pos, dyn), epi, res)
    out = torch.empty_like(x)
    C.conv_fused(x, ring, w, torch.tensor([pos], device="cuda"), out, dyn=dyn, res=res, epi=epi, thr=3.0, eps=1e-5)
    torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-5)
    assert torch.equal(ring[torch.arange(pos, pos + T, device="cuda") % 16], x)


def test_batched_rows_follow_their_own_ring_and_position():
    x, w, rings = _r(3, CH, seed=1), _r(CH, 4, seed=2), _r(4, 16, CH, seed=3)
    pos, slot = [0, 17, 40], [2, 0, 3]
    want = torch.cat([_ref(x[b:b + 1], rings[s].clone(), w, p) for b, (p, s) in enumerate(zip(pos, slot))])
    dev = lambda v, dt: torch.tensor(v, device="cuda", dtype=dt)
    for kw in (dict(slotv=dev(slot, torch.int32), s_slot=16 * CH), dict(ring_ptrs=None)):
        r = rings.clone()
        if "ring_ptrs" in kw:
            kw = dict(ring_ptrs=dev([r[s].data_ptr() for s in slot], torch.int64))
        out = torch.empty_like(x)
        C.conv_fused(x, r[0], w, dev(pos, torch.int64), out, **kw)
        torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-5)
        assert all(torch.equal(r[s, p % 16], x[b]) for b, (p, s) in enumerate(zip(pos, slot)))


@pytest.mark.parametrize("T,dynamic", [(1, False), (9, True), (40, False)])
def test_prompt_rows(T, dynamic):
    x, w, ring = _r(T, CH, seed=T), _r(CH, 4, seed=2), _r(16, CH, seed=3)
    dyn = _r(T, HEADS, 4, seed=4) if dynamic else None
    want = _ref(x, ring, w, 5, dyn)
    torch.testing.assert_close(C.conv_prefill(x, ring, w, 5, dyn=dyn), want, rtol=1e-5, atol=1e-5)
    n = min(T, 16)
    assert torch.equal(ring[torch.arange(5 + T - n, 5 + T, device="cuda") % 16], x[-n:])
