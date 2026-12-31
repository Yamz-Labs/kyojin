"""graph/sparse_mla.rope_positions (the array RoPE of the torch backends) against the explicit per-channel formula."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402


def _ref(x, pos, dims, base, mode):
    hd, h = x.shape[-1], dims // 2
    prop = mode == "proportional" and dims < hd
    first = mode == "neox" and dims < hd
    if mode == "norm":
        lo = hd - dims
        a = [lo + 2 * j for j in range(h)]
        b = [i + 1 for i in a]
    elif prop:
        a, b = list(range(h)), [hd // 2 + j for j in range(h)]
    else:
        lo = 0 if first else hd - dims
        a, b = [lo + j for j in range(h)], [lo + h + j for j in range(h)]
    span = hd if prop else dims
    freqs = torch.tensor([base ** (-2.0 * j / span) for j in range(h)], dtype=torch.float64)
    pp = pos.double() if pos.dim() == 2 else pos.double()[:, None]
    th = pp * freqs
    c, s = th.cos().float()[:, None, :], th.sin().float()[:, None, :]
    y = x.clone()
    y[..., a] = x[..., a] * c - x[..., b] * s
    y[..., b] = x[..., a] * s + x[..., b] * c
    return y


@pytest.mark.parametrize("mode", ["neox", "norm", "proportional"])
@pytest.mark.parametrize("dims", [8, 16])
@pytest.mark.parametrize("per_freq", [False, True])
def test_rope_positions(mode, dims, per_freq):
    torch.manual_seed(0)
    x = torch.randn(5, 3, 16)
    pos = torch.arange(100, 105)
    if per_freq:
        pos = torch.stack([pos + j for j in range(dims // 2)], 1)
    y = TorchRef("cpu").rope_heads(x, pos, dims=dims, base=10000.0, head_dim=16, mode=mode)
    torch.testing.assert_close(y, _ref(x, pos, dims, 10000.0, mode), atol=1e-5, rtol=1e-5)


def test_frequencies_are_copied_from_the_host_once():
    """a captured decode step may not copy from the host: the second call reads the table the first one made"""
    from kyojin_core.graph import sparse_mla as SM
    from kyojin_core.graph.ops import get_ops
    o, dev = get_ops("torch"), torch.device("cpu")
    a = SM._inv_freqs(o, 10000.0, 16, dev)
    assert SM._inv_freqs(o, 10000.0, 16, dev) is a
    assert SM._inv_freqs(o, 500.0, 16, dev) is not a
    torch.testing.assert_close(a, torch.tensor([10000.0 ** (-j / 8) for j in range(8)], dtype=a.dtype))
