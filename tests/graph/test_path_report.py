"""a known pack description takes the fast paths it should, and each one it does not take is named with its reason (graph/path_report)"""
import json
import os
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("torch")

from kyojin_core.graph import build, from_gguf_meta, path_report  # noqa: E402
from kyojin_core.spec import drafter_error  # noqa: E402

HERE = os.path.dirname(__file__)


def _read(name):
    return open(os.path.join(HERE, name)).read()


def _hybrid():
    return build(json.loads(_read("qwen3_5_config.json")) | {"model_type": "qwen3_5"}, set(_read("qwen3_5_logical.txt").split("\n")))


def _looped():
    return build(from_gguf_meta(json.loads(_read("inkling2_mini_meta.json"))), set(_read("inkling2_mini_tensors.txt").split("\n")))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    monkeypatch.setenv("KYOJIN_SLOT_ARENA", "1")
    drafter_error.clear()
    yield
    drafter_error.clear()


def _device():
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    be = TorchRocmBackend("cpu")
    be.capture_safe = be.capture_safe_multi = lambda: True             # the verdict of a card; the hooks are the class's own
    batch = be.gdn_batch
    be.gdn_batch = lambda *a, **kw: batch(*a, **kw)
    be.gdn_batch.arena = True                                          # as on CUDA: the block reads a slot table
    be.gdn_inplace = True                                              # and its layers run on graph/gdn_serve
    return be


def _report(graph, fmt="f16", be=None, **kw):
    return dict(path_report.not_taken(graph, be or _device(), lambda name: NS(fmt=fmt), **{"head": True, "slots": 4, **kw}))


def test_a_hybrid_pack_with_its_head_takes_every_path():
    assert _report(_hybrid()) == {}


def test_each_path_not_taken_is_named_with_its_reason():
    g = _hybrid()
    r = _report(g, fmt="bf16", head=False)
    assert set(r) == {"fused gdn gate", "draft head"}
    assert r["fused gdn gate"].startswith("48 layers") and "bf16" in r["fused gdn gate"]
    be = _device()
    be.capture_safe, be._graph_why = lambda: False, "node gdn"
    assert _report(g, be=be)["captured step"] == "node gdn"
    be = _device()
    be.gdn_batch = None
    r = _report(g, be=be)
    assert "gdn" in r["one launch for several users"] and "gdn" in r["slot arena"]
    assert "one launch for several users" not in _report(g, be=be, slots=1)
    be = _device()
    be.gdn_batch.arena = False
    assert "no arena hook" in _report(g, be=be)["slot arena"] and "slot arena" not in _report(g, be=be, arenas=False)


def test_a_gate_the_joint_launch_never_serves_is_not_reported():
    g = _hybrid()
    be = _device()
    be.gdn_inplace = False                                             # functional states: graph/rec_rows, any 16-bit format
    assert "fused gdn gate" not in _report(g, fmt="bf16", be=be)
    for n in g.nodes:
        if n.block == "gdn":
            n.params.update(n_hh=3, gate_first=True)                    # the product form: its rule kernel computes the gates
    assert "fused gdn gate" not in _report(g, fmt="bf16")


def test_a_projection_already_loaded_as_a_tensor_is_named_not_an_error():
    import types

    from kyojin_core.graph.gdn_serve import ba_refusal
    f16, loaded = types.SimpleNamespace(fmt="f16"), types.SimpleNamespace(dtype="float32")
    assert ba_refusal(f16, f16) is None
    assert "loaded float32 tensor" in ba_refusal(f16, loaded)


def test_a_head_that_failed_to_bind_gives_its_error(monkeypatch, capsys):
    drafter_error.record("binder.mtp", ValueError("wrong width"))
    assert "wrong width" in _report(_hybrid(), head=False)["draft head"]
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    assert "KYOJIN_SPEC" in _report(_hybrid(), head=False)["draft head"]


def test_a_looped_pack_serves_its_users_in_one_launch_and_names_a_missing_hook():
    r = _report(_looped())
    assert not {"slot arena", "one launch for several users", "captured step", "draft head"} & set(r)
    be = _device()
    be.attn_gqa_bias_sink_batch = None
    r = _report(_looped(), be=be)
    assert "attn_gqa_bias_sink" in r["slot arena"] and "attn_gqa_bias_sink" in r["one launch for several users"]


def test_a_head_only_a_lone_request_drafts_with_leaves_the_pool_arena_on(monkeypatch):
    from kyojin_core.graph import arena
    monkeypatch.setattr(arena, "spec_enabled", lambda: False)          # a drafting pool keeps the per-set graphs on this device
    assert "per-set graphs" in _report(_hybrid())["slot arena"]
    assert "slot arena" not in _report(_hybrid(), pool_head=False)


def test_an_eager_step_and_a_per_user_keyed_attention_are_named():
    g = NS(nodes=[NS(block=b, state=s, params={}, weights={}) for b, s in (("embed", None), ("token_indexer", "i"), ("attn_gqa", "k"), ("hyper_connection", None),
                                                                           ("linear", None), ("lm_head", None))])
    be = NS(seg_compile_blocks=frozenset({"linear"}), gdn_inplace=False, attn_gqa_batch=1, token_indexer_batch=1, kv_static=False)
    got = dict(path_report.not_taken(g, be, None, head=True, slots=4, arenas=False, compiled=False))
    assert got["compiled step"].endswith("outside its compiled segments: hyper_connection")
    assert "user by user" in got["one attention launch for several users"]
    assert "one attention launch for several users" not in dict(path_report.not_taken(g, NS(gdn_inplace=False, kv_static=True), None, head=True, slots=4, arenas=False))
