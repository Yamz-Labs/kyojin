"""portable_glue.rope_pos: NeoX rope of the first `dims` features per head, angles gathered by position (one core for cuda + hip)."""
import pytest
torch = pytest.importorskip("torch")

from kyojin_core.ext import portable_glue as pg


def _table(n, dims, base=10000.0, device="cpu"):
    th = torch.arange(n, device=device).double()[:, None] * (base ** (-2.0 * torch.arange(dims // 2, dtype=torch.float64, device=device) / dims))[None, :]
    return torch.cat([th.cos().float(), th.sin().float()], 1).contiguous()


def _ref(x, pos, cs, H, dims):
    T, half = x.shape[0], dims // 2
    xh = x.reshape(T, H, -1)
    c, s = cs[pos.reshape(-1).long(), :half][:, None], cs[pos.reshape(-1).long(), half:][:, None]
    t0, t1 = xh[..., :half], xh[..., half:dims]
    return torch.cat([t0 * c - t1 * s, t0 * s + t1 * c, xh[..., dims:]], -1).reshape(T, -1)


@pytest.mark.parametrize("T,H,HD,dims", [(1, 4, 64, 32), (5, 3, 128, 128), (7, 2, 256, 64)])
@pytest.mark.parametrize("pdt", [torch.int64, torch.int32])
def test_rope_pos_matches_reference(T, H, HD, dims, pdt):
    dev = "cuda" if torch.cuda.is_available() and pg._ext_fn("portable_rope_pos") is not None else "cpu"
    cs = _table(512, dims, device=dev)
    x = torch.randn(T, H * HD, device=dev)
    pos = torch.randint(0, 512, (T,), device=dev).to(pdt)
    y = pg.rope_pos(x, pos, cs, H, dims)
    assert torch.equal(y, _ref(x, pos, cs, H, dims))
    xh, yh = x.reshape(T, H, HD), y.reshape(T, H, HD)
    assert torch.equal(xh[..., dims:], yh[..., dims:])        # the tail of each head passes through
