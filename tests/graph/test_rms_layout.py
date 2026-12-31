"""rmsnorm layouts (graph/block_math.rms_layout) through the torch backend: split, per-head groups, weight offset and scale, on every device."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _rms(x, w, eps=1e-6):
    y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["plain", "weighted", "split", "grouped", "head_dim", "split_grouped"])
def test_rms_layouts(device, case):
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(3, 24, generator=gen)
    w = torch.rand({"plain": 24, "weighted": 24, "split": 16, "grouped": 8, "head_dim": 8, "split_grouped": 4}[case], generator=gen) + 0.5
    kw = dict(weight=w, weight_offset=0.25, scale=2.0)
    wo = w + 0.25
    if case == "plain":
        kw, ref = {}, _rms(x, None)
    elif case == "weighted":
        ref = _rms(x, wo) * 2.0
    elif case in ("split", "split_grouped"):
        kw["split"] = 16
        head = x[:, :16]
        ref = torch.cat([_rms(head.reshape(3, -1, w.numel()), wo).reshape(3, 16) * 2.0, x[:, 16:]], -1)
    elif case == "grouped":
        ref = _rms(x.reshape(3, 3, 8), wo).reshape(3, 24) * 2.0
    else:
        kw, ref = dict(head_dim=8, scale=2.0), _rms(x.reshape(3, 3, 8), None).reshape(3, 24) * 2.0
    on = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in kw.items()}
    y = TorchRef(device).rmsnorm(x.to(device), eps=1e-6, **on)
    torch.testing.assert_close(y.cpu(), ref, atol=2e-5, rtol=2e-5)
