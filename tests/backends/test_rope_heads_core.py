"""portable_rope_heads_core (one source: cuda / hip ext + Metal): equals an fp64 reference in the three modes
(interleaved / neox halves / proportional), the unrotated rest of each head is copied bit-exact, and (when the old Triton kernel is still
in the tree) is not further from the reference than that kernel."""
import math

import numpy as np
import pytest

CASES = [  # T, H, HD, dims, mode, rot_first
    (7, 5, 576, 64, "norm", False),
    (33, 13, 192, 64, "norm", False),
    (19, 8, 256, 64, "neox", True),
    (11, 8, 128, 128, "neox", False),
    (9, 4, 512, 128, "proportional", False),
]


def ref_rope(x, pos, dims, base, mode, rot_first):
    T, H, HD = x.shape
    x = x.astype(np.float64)
    y = x.copy()
    d_base = HD if mode == "proportional" else dims
    half = dims // 2
    inv = np.exp(-2.0 * np.arange(half) / d_base * math.log(base))
    ang = pos.astype(np.float64)[:, None] * inv[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    if mode == "norm":
        off = 0 if rot_first else HD - dims
        a, b = x[..., off:off + dims:2], x[..., off + 1:off + dims:2]
        y[..., off:off + dims:2], y[..., off + 1:off + dims:2] = a * c - b * s, a * s + b * c
    elif mode == "neox":
        off = 0 if rot_first else HD - dims
        a, b = x[..., off:off + half], x[..., off + half:off + dims]
        y[..., off:off + half], y[..., off + half:off + dims] = a * c - b * s, a * s + b * c
    else:
        hh = HD // 2
        a, b = x[..., :half], x[..., hh:hh + half]
        y[..., :half], y[..., hh:hh + half] = a * c - b * s, a * s + b * c
    return y


def rotated_mask(HD, dims, mode, rot_first):
    m = np.zeros(HD, dtype=bool)
    half = dims // 2
    if mode == "proportional":
        m[:half] = True
        m[HD // 2:HD // 2 + half] = True
    else:
        off = 0 if rot_first else HD - dims
        m[off:off + dims] = True
    return m


@pytest.mark.parametrize("T,H,HD,dims,mode,rf", CASES)
def test_metal_matches_fp64_reference(T, H, HD, dims, mode, rf):
    mx = pytest.importorskip("mlx.core")
    if mx.default_device().type != mx.gpu:
        pytest.skip("no Metal GPU")
    from kyojin_core.ext.mlx import gpu_port_glue as gpg

    rng = np.random.default_rng(3)
    x = rng.standard_normal((T, H, HD)).astype(np.float32)
    pos = (np.arange(T) * 37 + 1234).astype(np.int32)
    y = np.array(gpg.rope_heads(mx.array(x), mx.array(pos), dims=dims, base=1e6, mode=mode, rot_first=rf))
    ref = ref_rope(x, pos, dims, 1e6, mode, rf)
    keep = ~rotated_mask(HD, dims, mode, rf)
    assert np.array_equal(y[..., keep], x[..., keep])
    # the angle is an fp32 chain at positions ~1e3: the error is bounded by the fp32 angle, same as the Triton kernel it replaces
    assert np.abs(y - ref).max() < 2e-3


@pytest.mark.parametrize("T,H,HD,dims,mode,rf", CASES)
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_cuda_ext_matches_reference_and_old_triton(T, H, HD, dims, mode, rf, dt):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from kyojin_core.ext import portable_glue as pg

    dtype = getattr(torch, dt)
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(T, H, HD, device="cuda", dtype=dtype, generator=g)
    pos = torch.arange(T, device="cuda") * 37 + 1234
    y = pg.try_portable_rope_heads(x, pos, dims=dims, base=1e6, mode=mode, rot_first=rf)
    if y is None:
        pytest.skip("ext not built")
    ref = ref_rope(x.float().cpu().numpy(), pos.cpu().numpy(), dims, 1e6, mode, rf)
    keep = ~rotated_mask(HD, dims, mode, rf)
    assert torch.equal(y.cpu()[..., torch.from_numpy(keep)], x.cpu()[..., torch.from_numpy(keep)])
    err = np.abs(y.float().cpu().numpy() - ref).max()
    assert err < (2e-3 if dt == "float32" else 8e-3)
    try:
        from kyojin_core.backends import kpool_triton as kp
        old = kp.rope_heads_triton(x, pos, dims=dims, base=1e6, mode=mode, rot_first=rf)
    except (ImportError, AttributeError):
        return
    err_old = np.abs(old.float().cpu().numpy() - ref).max()
    assert err <= err_old * 1.05 + 1e-6, (err, err_old)
