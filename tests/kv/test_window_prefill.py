"""kv/paged.window_prefill: the staged window through a vendor attention, cut in row slices and kv head groups. Any cut gives the rows of one causal
call; a kernel that declines, several sequences or an unknown past give None (the caller's kernel runs)."""
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.kv import paged as PG

HQ, HK, HD, PAST, T = 6, 2, 16, 37, 50


def _attend(q, k, v, scale, out):
    n, t, r = k.shape[1], q.shape[1], q.shape[2] // k.shape[2]
    k, v = (x[0].repeat_interleave(r, 1) for x in (k, v))
    vis = torch.arange(n)[None] <= torch.arange(n - t, n)[:, None]
    s = torch.einsum("thd,nhd->htn", q[0], k) * scale
    out.copy_(torch.einsum("htn,nhd->thd", s.masked_fill(~vis, float("-inf")).softmax(-1), v)[None])
    return True


def _call(rows=0, split=False, attend=_attend, reads_past=False, max_kv_len=PAST, bsz=1):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    c = NS(q=r(bsz, T, HQ, HD), k_cache=r(3, 32, HK, HD), v_cache=r(3, 32, HK, HD), n_kv_heads=HK, max_kv_len=max_kv_len, scale=HD ** -0.5,
           cache_seqlens=torch.tensor([PAST] * bsz), out=torch.zeros(bsz, T, HQ, HD, dtype=torch.float64))
    kit = NS(window_kernel=lambda hd: NS(attend=attend, rows=rows, per_group=lambda *shape: split, reads_past=reads_past))
    return PG.window_prefill(kit, c)


@pytest.mark.parametrize("rows", [0, 1, 16, 50, 64])
@pytest.mark.parametrize("split", [False, True])
def test_every_cut_gives_the_rows_of_one_call(rows, split):
    torch.testing.assert_close(_call(rows, split), _call(), rtol=0, atol=1e-12)


def test_past_from_the_device_only_when_the_kernel_asks():
    assert _call(max_kv_len=None) is None
    assert torch.equal(_call(max_kv_len=None, reads_past=True), _call())


def test_declined():
    assert _call(bsz=2) is None and _call(attend=lambda *a: False) is None


def test_ends_has_no_reference_cycle_when_gc_is_off():
    """ends() runs inside graph capture with gc disabled: r.ring/r.combine must not close over r and retain call transients"""
    import gc
    import weakref

    class _Box:
        pass

    kit = NS(ring_part=lambda *a: a, combine=lambda *a: a)
    c = _Box()
    c.hd_pad = 128
    ref_c = weakref.ref(c)
    was = gc.isenabled()
    gc.disable()
    try:
        r = PG.ends(kit, c, NS(programs=4, rows=2), 16)
        assert r.ring(1, 2, 3) == (c, 1, 2, 3, 4, 16, 2)
        assert r.combine(1, 2, 3) == (c, 1, 2, 3, 4, 16, 2)
        del r, c
        assert ref_c() is None
    finally:
        if was:
            gc.enable()
