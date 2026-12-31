import json
import os

from kyojin_core.spec import binder as B

ERNIE = os.path.join(os.path.dirname(__file__), "..", "ernie55", "data", "config.json")


def test_head_kind_from_config_not_name():
    cfg = json.load(open(ERNIE))
    assert B.head_kind(cfg) == "dspark"
    cfg2 = {k: v for k, v in cfg.items() if k != "dspark_block_size"}
    assert B.head_kind(cfg2) is None
    assert B.head_kind({"model_type": "anything", "dspark_block_size": 8}) == "dspark"


def test_no_head_means_plain(monkeypatch):
    class P: ...
    assert B.bind_pool_head(P(), {"model_type": "x"}) is None


def test_spec_kill_flag(monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    class P: ...
    assert B.bind_pool_head(P(), json.load(open(ERNIE))) is None


def test_bind_failure_is_visible_and_plain(monkeypatch):
    msgs = []
    class P: ...                                    # no backend/weights -> the bind raises -> logged, plain decode
    assert B.bind_pool_head(P(), json.load(open(ERNIE)), log=msgs.append) is None
    assert msgs and "not bound" in msgs[-1]
