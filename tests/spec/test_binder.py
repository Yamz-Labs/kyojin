import json
import os

from types import SimpleNamespace

import pytest

from kyojin_core.graph.spec import Graph, Node
from kyojin_core.spec import binder as B

ERNIE = os.path.join(os.path.dirname(__file__), "..", "ernie55", "data", "config.json")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("KYOJIN_SPEC", "KYOJIN_SPEC_HEAD"):
        monkeypatch.delenv(k, raising=False)


class FakeG:
    model_type = "qwen3_5"
    outputs = ("logits", "hn")
    config = {"mtp_num_hidden_layers": 1}


class FakeEx:
    g = FakeG()
    be = None
    dev = None

    def w(self, name):
        return object() if name == "mtp.fc.weight" else None


def test_kind_from_config():
    assert B.head_kind(json.load(open(ERNIE))) == "dspark"
    assert B.head_kind({"text_config": {"mtp_num_hidden_layers": 1}}) == "mtp"
    assert B.head_kind({"num_nextn_predict_layers": 1}) == "mtp"
    assert B.head_kind({"eagle_config": {}}) == "eagle"
    assert B.head_kind({"model_type": "x"}) is None


def test_eagle_file(tmp_path):
    (tmp_path / "eagle_head.safetensors").write_bytes(b"")
    assert B.head_kind({}, str(tmp_path)) == "eagle"
    d = B.bind_drafter({}, str(tmp_path))                  # no eagle head class yet: the headless default (copy-only)
    assert d is not None and d.name == "copy"


def test_env_override_and_kill(monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC_HEAD", "mtp")
    assert B.head_kind({"dspark_block_size": 8}) == "mtp"
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    assert B.bind_drafter({"dspark_block_size": 8}) is None


def test_mtp_binds_through_auto_drafter(monkeypatch):
    pytest.importorskip("torch")                     # runs torch code: skipped in the torch-less (MLX) venv
    seen = {}
    sentinel = type("D", (), {"depth": 3, "tap_names": ["hn"]})()
    monkeypatch.setattr("kyojin_core.spec.heads.mtp_gqa.auto_drafter", lambda ex, depth=None: seen.setdefault("a", (ex, depth)) and sentinel)
    ex = FakeEx()
    assert B.bind_drafter(None, ex=ex, depth=2) is sentinel
    assert seen["a"] == (ex, 2)


def test_mtp_absent_weights_is_none():
    class Ex(FakeEx):
        def w(self, name):
            return None
    assert B.bind_drafter(None, ex=Ex(), kinds=("mtp", "dspark", "eagle")) is None      # no head bound (the headless default is the ngram kind)


def test_ngram_only_when_asked(monkeypatch):
    """no head: the copy-only drafter by default (the measured controller's copies), the every-round lookup only when asked"""
    for k in ("KYOJIN_SPEC", "KYOJIN_SPEC_POLICY"):
        monkeypatch.delenv(k, raising=False)
    ex = FakeEx(); ex.w = lambda n: None                                  # kinds=ngram: greedy_decoder's headless call
    d = B.bind_drafter({}, ex=ex, kinds=("ngram",))
    assert d is not None and d.bound_kind == "ngram" and d.name == "copy" and d.copy_only and d.tap_names == []
    for k, v in (("KYOJIN_SPEC_POLICY", "0"), ("KYOJIN_SPEC", "0")):  # controller off / spec off: plain decode
        monkeypatch.setenv(k, v)
        assert B.bind_drafter({}, ex=ex, kinds=("ngram",)) is None
        monkeypatch.delenv(k)
    monkeypatch.setenv("KYOJIN_SPEC", "ngram")
    d = B.bind_drafter({}, ex=ex, kinds=("ngram",))
    assert d is not None and d.bound_kind == "ngram" and d.name == "lookup" and d.tap_names == []
    monkeypatch.delenv("KYOJIN_SPEC")
    monkeypatch.setenv("KYOJIN_SPEC_HEAD", "ngram")
    assert B.bind_drafter({}, ex=ex, kinds=("ngram",)).bound_kind == "ngram"


def test_dspark_tiny_synthetic(monkeypatch):
    pytest.importorskip("torch")                     # runs torch code: skipped in the torch-less (MLX) venv
    called = {}

    class P:
        backend, weights, new_state = "be", object(), object()
        graph = Graph("toy", {}, ("tokens",), ("logits",), [Node(f"l{i}", "hc_residual", ("tokens",), (f"l{i}.out",)) for i in range(2)])

    cfg = {"dspark_block_size": 4, "dspark_target_layer_ids": [0, 1], "model_type": "ernie5_5_moe"}
    monkeypatch.setattr("kyojin_core.graph.builders.hc_hybrid.build_block_draft", lambda cfg, rope="yarn": ("c", "d"))
    monkeypatch.setattr("kyojin_core.spec.heads.block_head.bind_block_head", lambda cfg, g, be, w, ns, kind: called.setdefault("h", SimpleNamespace(new_state=object, drafter_name="mtp", depth=None, bound_kind=None, taps=(), block=4, window=0)))
    p = P()
    mk, taps = B.bind_pool_head(p, cfg)
    assert taps == ["tap.l0.out", "tap.l1.out"] and p.graph.outputs == ("logits", *taps)
    d = mk()
    assert d.needs_taps and d.head is called["h"]
    d2 = B.bind_drafter(cfg, pack=P())
    assert d2.bound_kind == "dspark" and d2.tap_names == taps


def test_dspark_unbound_when_pack_lacks_head(monkeypatch):
    pytest.importorskip("torch")                     # runs torch code: skipped in the torch-less (MLX) venv
    class P:
        backend = weights = new_state = graph = None
    monkeypatch.setattr("kyojin_core.graph.builders.hc_hybrid.build_block_draft", lambda cfg, rope="yarn": None)
    monkeypatch.setattr("kyojin_core.spec.heads.block_head.bind_block_head", lambda *a, **k: None)
    assert B.bind_pool_head(P(), {"dspark_block_size": 4, "model_type": "ernie5_5_moe"}) is None


def test_registered_head(monkeypatch):
    monkeypatch.setitem(B._EXTRA, "eagle", lambda c: (lambda: type("E", (), {})(), ["t"]))
    d = B.bind_drafter({"eagle_config": {}})
    assert d.tap_names == ["t"] and d.bound_kind == "eagle"


def test_greedy_decoder_uses_binder(monkeypatch):
    pytest.importorskip("torch")                     # runs torch code: skipped in the torch-less (MLX) venv
    from kyojin_core.spec import graph_spec as GS
    calls = []
    monkeypatch.setattr(B, "bind_drafter", lambda *a, **k: calls.append(k["kinds"]) )
    ex = FakeEx()
    try:
        GS.greedy_decoder(ex)
    except Exception:
        pass
    assert calls and "mtp" in calls[0]
