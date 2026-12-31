# SPDX-License-Identifier: MIT
"""Row-strided views (slices of a wider product) read in place by the small decode kernels: the bits of the same call on a packed copy."""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _slice(T, C, dtype, pad=300, at=40):
    torch.manual_seed(T * 1000 + C)
    wide = (torch.randn(T, at + C + pad, device="cuda") * 3).to(dtype)
    return wide[:, at:at + C]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("T,C,D", [(1, 512, 128), (16, 4096, 128), (16, 256, 128), (3, 1024, 1024)])
def test_rmsnorm_strided(T, C, D, dtype):
    from kyojin_core.ext.portable_glue import try_portable_rmsnorm
    x = _slice(T, C, dtype)
    w = torch.rand(D, device="cuda").to(dtype) + 0.5
    want = try_portable_rmsnorm(x.contiguous(), w, 1e-6, C=D)
    if want is None:
        pytest.skip("no kyojin_ext")
    got = try_portable_rmsnorm(x, w, 1e-6, C=D)
    assert not x.is_contiguous() or T == 1
    assert got.shape == x.shape and got.is_contiguous() and torch.equal(got, want)


# one card: Triton kernel of the CUDA backend
@pytest.mark.parametrize("T", [1, 16, 40])
@pytest.mark.parametrize("xs,gs", [(True, False), (False, True), (True, True)])
def test_sigmoid_gate_strided(T, xs, gs):
    if torch.version.cuda is None:
        pytest.skip("CUDA Triton kernel")
    from kyojin_core.backends.cuda import glue_small as G
    x, g = _slice(T, 4096, torch.float32), _slice(T, 4096, torch.float16, pad=100, at=8)
    x, g = x if xs else x.contiguous(), g if gs else g.contiguous()
    got, want = G.sigmoid_gate(x, g), G.sigmoid_gate(x.contiguous(), g.contiguous())
    assert torch.equal(got, want)


# one card: Triton kernel of the CUDA backend
@pytest.mark.parametrize("rows", [2, 16])
def test_kv_write_sessions_strided(rows):
    if torch.version.cuda is None:
        pytest.skip("CUDA Triton kernel")
    from kyojin_core.backends import triton_gqa as G
    N, n_kv, hd, cap = 2, 2, 128, 64
    k, v = _slice(N * rows, n_kv * hd, torch.float16), _slice(N * rows, n_kv * hd, torch.float16, pad=8, at=16)
    pos = torch.arange(rows, device="cuda").repeat(N) + 5
    out = []
    for a, b in ((k, v), (k.contiguous(), v.contiguous())):
        K, V = (torch.zeros(N, n_kv, cap, hd, dtype=torch.float16, device="cuda") for _ in "kv")
        tab = torch.tensor([[s * n_kv * cap * hd, s * n_kv * cap * hd, cap] for s in range(N)], device="cuda")
        G._kv_write_sessions[(N * n_kv, rows)](a, b, pos, K, V, tab, rows, a.stride(0), b.stride(0), D=hd, SESS=n_kv, num_warps=4)
        out.append((K, V))
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])
    assert torch.equal(out[0][0][1, 1, 5:5 + rows], k[rows:, hd:])
