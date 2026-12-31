"""tools/mlx_linear_routes.py: the route tracer names the kernel DevPack.apply picks without running it, and its V1 Pack builder (kyojin-mac 1.9.8
_read_safetensors branch) gives the same Pack as V2's binder for an fp8 per-channel linear."""
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import foreign_linear as FL  # noqa: E402
from tests.mlx.test_foreign_dense_glu import P, _objs, _pack  # noqa: E402
from tools import mlx_linear_routes as T  # noqa: E402


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("KYOJIN_FP8STORED", "1")


def test_route_labels_follow_apply(tmp_path):
    _, (g, u, d) = _objs(_pack(tmp_path), False)
    seen = {R: T.route(FL, g, mx.zeros((R, 512), mx.float16)) for R in (1, 8, 16, 64)}
    assert seen[1] == seen[8] == "gemv8_cf" and seen[64] == "dequant+matmul", seen
    assert T.route(FL, g, mx.zeros((1, 512), mx.float16)) == "gemv8_cf"                     # the tracer restores every kernel it patched
    assert np.asarray(g(mx.ones((1, 512), mx.float16))).shape == (1, 256)


@pytest.mark.skipif(not os.path.isdir(os.path.join(T.os.path.expanduser("~/work/kmlx-public"), "kyojin_mlx")), reason="no kyojin-mac 1.9.8")
def test_v1_pack_equals_v2_pack(tmp_path):
    path = _pack(tmp_path)
    W, _ = _objs(path, False)
    FL1, FP1, VI1 = T.v1_modules(os.path.expanduser("~/work/kmlx-public"))
    p1 = T.v1_pack(FL1, FP1, VI1, VI1.Checkpoint(path), P + "gate_proj")
    _, p2 = W.st_linear_pack(W.ws.get(P + "gate_proj.weight"))
    assert (p1.fmt, p1.n, p1.k) == (p2.fmt, p2.n, p2.k) and np.array_equal(p1.qs, p2.qs)
    assert np.array_equal(np.asarray(p1.gscale, np.float32), np.asarray(p2.gscale, np.float32))
