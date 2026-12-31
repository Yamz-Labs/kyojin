# SPDX-License-Identifier: MIT
"""tools/feature_parity.py as a ratchet: a feature present on one engine backend and absent on another needs a written reason
(tests/data/feature_parity_reasons.json), and a reason goes away with its hole."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("mlx.core")

from tools import feature_parity as FP  # noqa: E402


@pytest.fixture(scope="module")
def table():
    return FP.table()


def test_every_hole_has_a_reason_and_every_reason_a_hole(table):
    new, stale = FP.check(FP.holes(table), FP.reasons())
    assert not new, "present on one backend, absent on another: fix it, or write why in tests/data/feature_parity_reasons.json\n" + "\n".join(new)
    assert not stale, "the hole is gone, delete its reason: " + ", ".join(stale)


def test_the_sections_see_the_code(table):
    """an empty section would pass for ever"""
    assert {s: bool(rows) for s, rows in table.items()} == dict.fromkeys(FP.SECTIONS, True)
    assert all(table["ops"]["rmsnorm"].values()) and all(table["op_stack"]["kda_batch"].values())


@pytest.mark.parametrize("name", ["kda_batch", "hyper_head"])
def test_a_hook_the_cuda_backend_stops_passing_on_is_a_hole(monkeypatch, name):
    from kyojin_core.backend import Backend
    from kyojin_core.backends.cuda.backend import CudaBackend
    if hasattr(Backend, name):
        monkeypatch.setattr(CudaBackend, name, getattr(Backend, name))
    else:
        monkeypatch.delattr(CudaBackend, name)
    rows = FP.op_stack(FP.classes(), {})
    assert rows[name] == {"stack": True, "cuda": False}


def test_an_engine_feature_and_a_setting_of_one_backend_are_holes(monkeypatch):
    from kyojin_core import settings
    from kyojin_core.backends import registry
    src = FP.sources()
    monkeypatch.setitem(registry.ENGINE_FEATURES, "cuda", registry.ENGINE_FEATURES["cuda"] - {"draft_conf"})
    name = "KYOJIN_MLX_BATCH"
    monkeypatch.setitem(settings.SETTINGS, name, settings.SETTINGS[name]._replace(on=""))
    assert FP.holes({"f": FP.engine_features({}, src)})["f"]["draft_conf"] == {"mlx": True, "cuda": False, "rocm": True}
    assert FP.holes({"s": FP.settings({}, src)})["s"][name] == {"mlx": True, "torch": False}
    monkeypatch.setitem(settings.SETTINGS, name, settings.SETTINGS[name]._replace(on="torch"))
    assert name in FP.holes({"s": FP.settings({}, src)})["s"]                 # declared on the wrong engine


def test_a_format_dropped_from_a_route_table_is_a_hole(monkeypatch):
    from kyojin_core.backends import linear_route as lr
    monkeypatch.setattr(lr, "FEW_ROWS_RANGE", {k: v for k, v in lr.FEW_ROWS_RANGE.items() if k != (lr.WMMA, "q4_k")})
    assert FP.holes({"f": FP.stored_formats({}, {})})["f"]["few_rows/q4_k"] == {"claimed": True, "mlx": True, "cuda": True, "rocm": False}


def test_a_new_hole_and_a_stale_reason_are_both_reported():
    new, stale = FP.check({"ops": {"a": {"mlx": True, "cuda": False}}}, {"ops": {"b": ("same", "x")}})
    assert len(new) == 1 and new[0].startswith("ops.a") and stale == ["ops.b"]


@pytest.mark.parametrize("kind", ["cuda", "rocm"])
def test_a_refused_block_is_named_at_load(kind):
    """the reason written for ops.engram_qk: the graph does not load, the message names the block"""
    from kyojin_core.backend import BlockUnsupported
    from kyojin_core.backends.registry import backend_class
    from kyojin_core.graph.exec import Executor
    from kyojin_core.graph.spec import Graph, Node
    g = Graph("toy", {}, ("x", "tokens"), ("y",), [Node("e", "engram_qk", ("x", "tokens"), ("y",), {"layer": 0, "eps": 1e-6}, dict.fromkeys(("q", "k", "kv", "table"), "w"), "n")],
              {"n": {"kind": "ngram"}})
    with pytest.raises(BlockUnsupported, match="engram_qk"):
        Executor(g, backend_class(kind)("cpu"), lambda n: None)
