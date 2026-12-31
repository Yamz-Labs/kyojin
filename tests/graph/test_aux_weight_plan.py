"""plan_aux_caches: the joined small weights are built before a compiled trace, under the keys the blocks look up (a miss re-joins them every step)"""
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)


@pytest.mark.parametrize("dt", [mx.float16, mx.bfloat16])
def test_kda_and_loop_control_find_the_planned_weight(dt, monkeypatch):
    from kyojin_core.backend import get_backend
    from kyojin_core.backends.mlx_hybrid_ops import plan_aux_caches
    be = get_backend("mlx")
    monkeypatch.setattr(type(be), "stream", property(lambda self: dt))
    W = {k: mx.random.normal((n, 64)) for k, n in (("f_a", 128), ("b", 4), ("g_a", 128), ("gain", 8), ("forget", 8))}
    node = lambda block, *ks: SimpleNamespace(block=block, weights={k: k for k in ks})
    plan_aux_caches(be, SimpleNamespace(nodes=[node("kda", "f_a", "b", "g_a"), node("loop_control", "gain", "forget")]), W.__getitem__)
    cache = be.__dict__["_kda_fbg_cache"]
    assert len(cache) == 1 and len(be.__dict__["_lc_gf"]) == 1
    x = mx.random.normal((2, 64)).astype(dt)
    y = mx.compile(lambda x: be._kda_fbg_proj(x, W["f_a"], W["b"], W["g_a"], dt))(x)
    ref = x @ mx.concatenate([W[k].astype(dt) for k in ("f_a", "b", "g_a")]).T
    assert len(cache) == 1 and y.dtype == dt and mx.array_equal(y, ref)


def test_gdn_joint_weight_takes_the_stream_dtype():
    from kyojin_core.backends.mlx_gdn_v1 import _ba_weight
    f = lambda d: mx.random.normal((4, 16)).astype(d)
    for b, a, want in ((mx.float32, mx.float32, mx.float16), (mx.bfloat16, mx.float16, mx.float16), (mx.bfloat16, mx.bfloat16, mx.bfloat16)):
        assert _ba_weight({}, mx.float16, f(b), f(a)).dtype == want
