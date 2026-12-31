"""merge_splits (the split-K merge of every attention): its tile shapes against an fp64 reference, with idle splits and sinks.
A row of 512 columns or more (a power of 2) takes 512 columns a program, 16 partials at a time; narrower or odd widths keep 64 columns a program."""
import pytest

torch = pytest.importorskip("torch")


def _gpu_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _gpu_triton(), reason="needs a GPU with Triton")
@pytest.mark.parametrize("H,SP,D", [(32, 2, 512), (32, 16, 512), (32, 17, 512), (32, 80, 512), (8, 140, 1024), (16, 40, 256), (16, 40, 576)])
@pytest.mark.parametrize("sink", [False, True])
def test_merge_against_fp64(H, SP, D, sink):
    from kyojin_core.backends.triton_row_ops import merge_splits
    g = torch.Generator("cuda").manual_seed(SP * D)
    for T in (1, 4, 16):
        pm = torch.randn(T, H, SP, device="cuda", generator=g) * 3
        pl = torch.rand(T, H, SP, device="cuda", generator=g) + .5
        pa = torch.randn(T, H, SP, D, device="cuda", generator=g)
        sinks = torch.randn(H, device="cuda", generator=g) if sink else None
        idle = torch.arange(SP, device="cuda") >= max(1, SP - 3)          # idle splits: m = -inf, l and acc hold anything
        pm[..., idle], pl[..., idle], pa[:, :, idle] = float("-inf"), float("nan"), float("nan")
        top = pm.double().amax(-1) if sinks is None else torch.maximum(pm.double().amax(-1), sinks.double())
        w = torch.where(idle, 0., (pm.double() - top[..., None]).exp())
        low = (w * torch.where(idle, 0., pl.double())).sum(-1) + (0 if sinks is None else (sinks.double() - top).exp())
        ref = (w[..., None] * torch.where(idle[:, None], 0., pa.double())).sum(2) / low[..., None]
        y = merge_splits(pm, pl, pa, sinks, torch.float32)
        assert (y.double() - ref).abs().max() <= 3e-6 * max(1.0, float(ref.abs().max())), T
