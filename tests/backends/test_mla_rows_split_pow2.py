"""mla_rows_split_attention (absorbed MLA, few-row spec / prefill rows): every row count T = 1..16 compiles and matches an fp64 reference.
The launch config used BR = T rows per program and the kernel builds tl.arange(0, BR * BH): T = 6, 7, 9..15 failed to compile
('arange's range must be a power of 2', ernie 8K warm-up on rocm-apu). Needs a GPU with Triton (rocm-apu micro lock)."""
import math

import pytest

torch = pytest.importorskip("torch")


def _gpu_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


def _ref(q, K, scale, n0, da):
    T, H, _ = q.shape
    out = torch.empty(T, H, da, dtype=torch.float64)
    for t in range(T):
        k = K[:n0 + t + 1].double()
        p = torch.softmax(q[t].double() @ k.T * scale, -1)
        out[t] = p @ k[:, :da]
    return out


@pytest.mark.skipif(not _gpu_triton(), reason="needs a GPU with Triton")
@pytest.mark.parametrize("T", list(range(1, 17)))
def test_rows_split_every_row_count(T):
    import importlib
    import sys
    import kyojin_core.backends as pkg
    m = getattr(pkg, "triton_attn_rows", None)                        # a numpy triton shim left by another test: load the real module
    if m is not None and getattr(getattr(m, "triton", None), "__file__", None) is None:
        delattr(pkg, "triton_attn_rows")
        sys.modules.pop("kyojin_core.backends.triton_attn_rows", None)
    tar = importlib.import_module("kyojin_core.backends.triton_attn_rows")
    H, da, dr, n0 = 16, 512, 64, 1000
    g = torch.Generator().manual_seed(T)
    q = (torch.randn(T, H, da + dr, generator=g) * 0.5).half().cuda()
    K = (torch.randn(n0 + T, da + dr, generator=g) * 0.5).half().cuda()
    scale = 1.0 / math.sqrt(da + dr)
    out = tar.mla_rows_split_attention(q, K, None, scale, n0, da=da)
    r = _ref(q.cpu(), K.cpu(), scale, n0, da)
    assert out.shape == (T, H, da)
    assert float((out.double().cpu() - r).abs().max() / r.abs().max()) < 3e-3
