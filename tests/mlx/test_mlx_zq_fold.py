"""foreign_linear launch folding of the quantized-matmul (zq) linears: the caller's fp16 cast + the input scale (one kernel), and the gate / up output scales +
silu * mul + the down input scale (one kernel) in a stored-format gated MLP. Every output must equal the unfolded sequence bit for bit (folding disabled =
_lazy_get finds nothing, which is exactly the previous code path), at decode / verify / padded row counts, and the folds must really fire."""
import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal GPU needed", allow_module_level=True)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.ext.mlx import foreign_linear as FL  # noqa: E402
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights  # noqa: E402
from tests.weights.synth import write_st  # noqa: E402

H, I = 2048, 4096                                    # >= MQ_SMALL weights per matrix: the zq (MLX quantized matmul on the stored bytes) route


def _nvfp4(rs, t, name, n, k, gs):
    t[name + ".weight"] = ("U8", (n, k // 2), rs.randint(0, 256, (n, k // 2)).astype(np.uint8).tobytes())
    t[name + ".weight_scale"] = ("F8_E4M3", (n, k // 16), rs.randint(0x28, 0x40, (n, k // 16)).astype(np.uint8).tobytes())
    t[name + ".weight_scale_2"] = ("F32", (1,), np.asarray([gs], np.float32).tobytes())


@pytest.fixture(scope="module")
def mlp(tmp_path_factory):
    d = tmp_path_factory.mktemp("zqfold")
    rs, t = np.random.RandomState(5), {}
    _nvfp4(rs, t, "model.layers.0.mlp.gate_proj", I, H, 0.0037)
    _nvfp4(rs, t, "model.layers.0.mlp.up_proj", I, H, 0.0021)
    _nvfp4(rs, t, "model.layers.0.mlp.down_proj", H, I, 0.0029)
    write_st(str(d / "model.safetensors"), t)
    (d / "config.json").write_text(json.dumps({"model_type": "toy"}))
    W = MlxPackWeights(str(d))
    g, u, dn = (W(f"model.layers.0.mlp.{r}_proj.weight") for r in ("gate", "up", "down"))
    assert all(type(o) is FL.ForeignLinear and o.fmt == "nvfp4" for o in (g, u, dn))
    dev = FL.DevPack.grouped([g.dev, u.dev])          # the same-input group of the serve path (gate | up, one product)
    grp = FL._Group(dev, [0, I, 2 * I])
    return FL.GroupMember(grp, 0, g), FL.GroupMember(grp, 1, u), dn, g


def _x(R, k, seed):
    return np.random.RandomState(seed).normal(0, 1.5, (R, k)).astype(np.float32)


@pytest.mark.parametrize("R", [1, 2, 4, 8, 20])
def test_zq_fold_bit_identical(mlp, monkeypatch, R):
    gm, um, dn, g = mlp
    be = MLXBackend()
    hits = {"raw": 0, "pre": 0, "scaled": 0}
    real_get = FL._lazy_get

    def spy(a, kind):
        v = real_get(a, kind)
        hits[kind] += v is not None
        return v

    def run(fold):
        monkeypatch.setattr(FL, "_lazy_get", spy if fold else (lambda a, kind: None))
        outs = []
        for rep in range(2):                           # 2nd pass: the down input scale is known, the activation kernel also writes h * c
            xm, xd = mx.array(_x(R, H, rep)), mx.array(_x(R, I, 10 + rep))
            outs += [be.dense_mlp(xm, act="swiglu", gate=gm, up=um, down=dn), dn(xd), g(xm), be.dense_mlp(xm.astype(mx.float16), act="swiglu", gate=gm, up=um, down=dn)]
            mx.eval(outs)
        return [np.asarray(o.astype(mx.float32)) for o in outs]

    ref = run(False)
    got = run(True)
    for i, (a, b) in enumerate(zip(got, ref)):
        assert a.shape == b.shape and np.array_equal(a, b, equal_nan=True), (R, i)
    assert all(np.isfinite(a).all() for a in got)
    if dn.dev.route(R) == "_zq" and R <= FL.ZQ_LOW:       # decode rows: the zq route is the first that applies (above, wide / few-row MMA may serve)
        assert hits["raw"] > 0 and hits["scaled"] > 0 and hits["pre"] > 0, hits


def test_lazy_registry_is_bounded_and_identity_checked():
    a = mx.zeros((2, 3))
    FL._lazy_put(a, "raw", (a,))
    assert FL._lazy_get(a, "raw") is not None and FL._lazy_get(a, "pre") is None
    assert FL._lazy_get(mx.zeros((2, 3)), "raw") is None
    for _ in range(600):
        FL._lazy_put(mx.zeros((1,)), "raw", (None,))
    assert len(FL._LAZY) <= 600
