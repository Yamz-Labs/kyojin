"""The one kernel cache (kernels._kern): a second call with the same key builds nothing. No Metal compile: mx.fast.metal_kernel is replaced."""
import ast
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import foreign_kqnax as KQN, gpu_port_glue as GP  # noqa: E402
from kyojin_core.ext.mlx import kernels as KN, metal_nax as NX, tile_gemm as TG  # noqa: E402
from kyojin_core.graph.grouped_experts import Tiles  # noqa: E402


@pytest.fixture
def builds(monkeypatch):
    made = []

    def fake(name, **kw):
        made.append(name)
        return lambda **call: [mx.zeros(s, dtype=d) for s, d in zip(call["output_shapes"], call["output_dtypes"])]

    monkeypatch.setattr(mx.fast, "metal_kernel", fake)
    monkeypatch.setattr(KN, "_cache", {})
    return made


def test_trellis_tile_builds_once(builds):
    words = mx.zeros(8 * 2 * NX.tile_words(4), dtype=mx.uint32)
    A = mx.zeros((8, 128), dtype=mx.float16)
    for _ in range(3):
        TG.trellis_product(words, 4, "mul1", A, 32)
    assert len(builds) == 1, builds


def test_lookup_key_is_the_stored_key(builds):
    k = GP.get_kernel("kda_gates")
    assert KN._cache.get(("gp", "kda_gates")) is k and GP.get_kernel("kda_gates") is k and len(builds) == 1


def test_expert_tile_builds_once_per_format_and_activation(builds):
    """rows, tile and the limit of a gated activation are arguments of the launch, not of the kernel text"""
    E, N, K = 4, 64, 128
    u32 = lambda n: mx.zeros((n,), dtype=mx.uint32)
    w = KQN.Operand("mxfp4", mx.zeros((E, 2 * N, K // 8), dtype=mx.uint32), mx.zeros((E, 2 * N, K // 32), dtype=mx.uint8))
    for S, limit, tile in ((32, 1.0, KQN.PLAN), (64, 2.0, KQN.THIN)):
        y = KQN.launch(w, mx.zeros((S, K), dtype=mx.bfloat16), Tiles(u32(S), u32(E + 1), u32(E + 1), tile.bm, 1), S, E=E, n=N, K=K, act="glu", limit=limit, tile=tile)
        assert y.shape == (S, N)
    assert len(builds) == 1, builds
    KQN.launch(w, mx.zeros((32, K), dtype=mx.bfloat16), Tiles(u32(32), u32(E + 1), u32(E + 1), 96, 1), 32, E=E, n=2 * N, K=K)
    assert len(builds) == 2, builds


def test_no_call_site_puts_a_counter_in_an_eager_name():
    """A counter in a plain name is a new cache entry, so a new compile, on every call."""
    bad = []
    for p in Path(KN.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) == "_kern":
                for a in [*node.args[1:2], *(kw.value for kw in node.keywords if kw.arg == "name")]:
                    if not isinstance(a, ast.Lambda) and "next(" in ast.unparse(a):
                        bad.append(f"{p.name}:{node.lineno}")
    assert not bad, bad
