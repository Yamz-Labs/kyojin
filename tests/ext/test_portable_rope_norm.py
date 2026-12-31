"""portable_rope_norm (single-source core, cuda + hip): per (token, head) optional weight-less RMS + interleaved rope, angle from an fp32 hi / lo frequency table."""
import pytest
torch = pytest.importorskip("torch")

from kyojin_core.ext import portable_glue as pg


def _ref(x, pos, f, nh, hd, rope, eps, norm, inv):
    t = x.shape[0]
    xd = x.reshape(t, nh, hd).double()
    if norm:
        xd = xd * torch.rsqrt((xd * xd).mean(-1, keepdim=True) + eps)
    lo = hd - rope
    ang = pos.double()[:, None] * f[None, :]
    c, s = ang.cos()[:, None], ang.sin()[:, None]
    if inv:
        s = -s
    ev, od = xd[..., lo::2], xd[..., lo + 1::2]
    out = xd.clone()
    out[..., lo::2] = ev * c - od * s
    out[..., lo + 1::2] = ev * s + od * c
    return out.reshape(t, -1)


def test_hi_lo_split_reconstructs_fp64():
    f = 160000.0 ** (-2.0 * torch.arange(32, dtype=torch.float64) / 64)
    hi = f.float()
    lo = (f - hi.double()).float()
    assert ((hi.double() + lo.double()) / f - 1).abs().max().item() < 1e-14


def test_widths_the_launch_takes():
    from kyojin_core.backends.torch_fuse import TorchFuse
    from kyojin_core.graph.swa_block import rope_fits
    lim = TorchFuse.swa_kit.rope_limits
    assert rope_fits(lim, 128, 64)
    assert not rope_fits(lim, 6, 2)      # head_dim % 4 != 0 -> array form
    assert not rope_fits(lim, 64, 64)    # nothing to pass through
    assert not rope_fits(lim, 128, 24)   # rope_dim / 2 not a power of two
    assert not rope_fits(None, 128, 64)  # no kernel


needs_gpu = pytest.mark.skipif(not torch.cuda.is_available() or pg._ext_fn("portable_rope_norm") is None, reason="needs a GPU and the built ext")


@needs_gpu
@pytest.mark.parametrize("t,nh,hd,rope,norm,inv,dt,pmax", [
    (1, 8, 128, 64, True, False, torch.float16, 4096),
    (3, 8, 128, 64, False, True, torch.float16, 100000),
    (5, 16, 512, 64, True, False, torch.bfloat16, 1000000),
    (64, 4, 256, 32, True, True, torch.float16, 4096),
    (130, 8, 128, 64, True, False, torch.float32, 1000000),
])
def test_matches_fp64_reference(t, nh, hd, rope, norm, inv, dt, pmax):
    dev = "cuda"
    f = (10000.0 ** (-2.0 * torch.arange(rope // 2, dtype=torch.float64, device=dev) / rope)).contiguous()
    x = torch.randn(t, nh * hd, device=dev, dtype=dt)
    pos = torch.randint(0, pmax, (t,), device=dev)
    ref = _ref(x, pos, f, nh, hd, rope, 1e-6, norm, inv)
    for p in (pos, pos.int()):
        y = pg.rope_head_norm(x, p, f, n_head=nh, rope_dim=rope, eps=1e-6, norm=norm, inverse=inv)
        tol = {torch.float16: 4e-3, torch.bfloat16: 3e-2, torch.float32: 5e-6}[dt] * max(1.0, ref.abs().max().item())
        assert (y.double() - ref).abs().max().item() < tol
