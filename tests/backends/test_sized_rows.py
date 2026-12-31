# SPDX-License-Identifier: MIT
"""The gfx11 output head and segmented projection launches at several row widths against fp64, and what the common gate does with a weight bf16 cannot hold."""
import pytest

torch = pytest.importorskip("torch")
rocm = pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip), reason="ROCm GPU")
WIDTHS = (2304, 3072, 1024, 4096)


def rows_of(D):
    return [T for T in (1, 3, 7, 8) if T * D * 2 <= 63 * 1024]


def close(y, ref, tol=2e-3):
    assert float((y.double() - ref).norm() / ref.norm()) < tol


def test_the_row_limits_are_the_lds_and_the_block_pass():
    from kyojin_core.backends.rocm.kernels import fused_proj, lm_head_rows
    assert fused_proj.takes(4096, 8) and not fused_proj.takes(4096 + 256, 8) and not fused_proj.takes(2304 + 128)
    assert lm_head_rows.takes("bf16", 4096, 7) and not lm_head_rows.takes("bf16", 4096, 8)
    assert lm_head_rows.takes("q8_0", 1088, 8) and not lm_head_rows.takes("bf16", 1088, 1)


@rocm
@pytest.mark.parametrize("cap", [0.0, 30.0])
@pytest.mark.parametrize("fmt", ["bf16", "q8_0"])
@pytest.mark.parametrize("D", WIDTHS)
def test_head_matches_fp64(D, fmt, cap):
    from kyojin_core.backends.torch_kernels import ROCM as K
    g = torch.Generator("cuda").manual_seed(D)
    N = 1536
    if fmt == "bf16":
        W = (torch.randn(N, D, generator=g, device="cuda") / D ** 0.5 * 8).to(torch.bfloat16)
        dense = W.double()
    else:
        d = (torch.rand(N, D // 32, 1, generator=g, device="cuda") * 1e-3 + 1e-3).half()
        q = torch.randint(-127, 128, (N, D // 32, 32), generator=g, device="cuda", dtype=torch.int8)
        W = torch.cat([d.contiguous().view(torch.uint8), q.view(torch.uint8)], -1).reshape(N, -1)
        dense = (d.double() * q.double()).reshape(N, D)
    for T in rows_of(D):
        x = torch.randn(T, D, generator=g, device="cuda")
        ref = x.double() @ dense.T
        y = K.lm_head_decode(x, W, fmt, N, cap)
        assert y is not None and tuple(y.shape) == (T, N)
        close(y, torch.tanh(ref / cap) * cap if cap else ref)


@rocm
@pytest.mark.parametrize("D", WIDTHS)
def test_projection_matches_fp64(D):
    from kyojin_core.backends.torch_kernels import ROCM as K
    g = torch.Generator("cuda").manual_seed(D)
    ws = [torch.randn(n, D, generator=g, device="cuda").to(torch.bfloat16) for n in (64, 512, 1152)]
    for T in rows_of(D):
        x = torch.randn(T, D, generator=g, device="cuda")
        for y, w in zip(K.linear_bf16_multi(x, ws, {}), ws):
            close(y, x.double() @ w.double().T)


@rocm
def test_a_weight_bf16_cannot_hold_keeps_its_own_values():
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    from kyojin_core.graph.device_dense import _fused_proj
    be = TorchRocmBackend("cuda")
    w = torch.randn(64, 2304, device="cuda")
    x = torch.randn(1, 2304, device="cuda")
    assert _fused_proj(be, x, w, None, None, None) is None
    assert _fused_proj(be, x, w.to(torch.bfloat16).float(), None, None, None) is not None
