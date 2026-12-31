"""backends/registry.kv_caps: every backend declaring KV store formats names them smallest first, ends with the fp16 store and selects a
packed one through KYOJIN_* env only; a device without a declaration stores fp16 only (engine/ctx_plan reads nothing else)."""
import importlib

from kyojin_core.backends import registry
from kyojin_core.engine import ctx_plan as CP


def test_every_declared_kv_store():
    for kind, name in registry.KV_CAPS.items():
        caps = importlib.import_module(name)
        assert caps.KV_FORMATS[-1] == "fp16", kind
        assert list(caps.KV_FORMATS) == [f for f in CP.ORDER if f in caps.KV_FORMATS], kind     # smallest first
        for f in caps.KV_FORMATS[:-1]:
            env = caps.kv_format_env(CP.FORMATS[f], CP.TQ_SINK, CP.TQ_WINDOW)
            assert env and all(k.startswith("KYOJIN_") and isinstance(v, str) for k, v in env.items()), (kind, f)


def test_undeclared_device_is_fp16_only():
    assert registry.kv_caps("cpu") is None
    assert CP.pick_format(("tq4", "q8"), "cpu") == "fp16"
    assert CP.format_env("q8", "cpu") == {}
    assert registry.kv_caps("cuda:1") is registry.kv_caps("cuda")                              # device strings resolve by kind
