# SPDX-License-Identifier: MIT
"""Verify fused rope_head_norm_fused matches pure-mx MlxSwaPool.rope_head_norm across dtypes, dims, norm, inverse."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if mx.default_device().type != mx.gpu:
    pytest.skip("needs the Metal GPU", allow_module_level=True)

from kyojin_core.backends.mlx_swa_pool import POOL_CAP, _KIT  # noqa: E402
from kyojin_core.graph.swa_block import rope_pairs  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.ext.mlx import rope_head_norm as rhn  # noqa: E402

YARN = dict(factor=16, orig=65536, beta_fast=32, beta_slow=1)


@pytest.fixture(autouse=True)
def _use_gpu():
    mx.set_default_device(mx.gpu)


def _ref(x, pos, n_head, head_dim, rope_dim, base, eps, norm, inverse, yarn):
    T = x.shape[0]
    h = x.reshape(T, n_head, head_dim).astype(mx.float32)
    if norm:
        h = mx.fast.rms_norm(h, None, eps)
    c, s = _KIT.tables(rope_dim, base, yarn)
    p = mx.minimum(pos.astype(mx.int32), POOL_CAP - 1)
    return rope_pairs(get_ops("mlx"), h, c[p], s[p], rope_dim, inverse).reshape(T, -1).astype(x.dtype)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("hd,rd", [(128, 64), (512, 64), (512, 128), (640, 64)])
@pytest.mark.parametrize("norm,inv", [(True, False), (False, False), (False, True), (True, True)])
def test_rope_head_norm_parity(dtype, hd, rd, norm, inv):
    rng = np.random.default_rng(hd * 7 + rd)
    T, H = 9, 4
    x = mx.array(rng.standard_normal((T, H * hd)).astype(np.float32)).astype(dtype)
    pos = mx.array(np.arange(1900, 1900 + T, dtype=np.int32))
    c, s = _KIT.tables(rd, 160000.0, YARN)
    ref = _ref(x, pos, H, hd, rd, 160000.0, 1e-6, norm, inv, YARN)
    got = rhn.rope_head_norm_fused(x, pos, c, s, n_head=H, head_dim=hd, rope_dim=rd, eps=1e-6, norm=norm, inverse=inv)
    mx.eval(ref, got)
    assert got.dtype == dtype and got.shape == ref.shape
    rf = np.array(ref.astype(mx.float32))
    gf = np.array(got.astype(mx.float32))
    tol = 1e-5 if dtype == mx.float32 else (2e-3 if dtype == mx.float16 else 2e-2)
    assert float(np.abs(rf - gf).max()) < tol
