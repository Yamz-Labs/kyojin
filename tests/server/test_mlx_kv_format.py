"""KV-format knobs on --device mlx (server/mlx_engine.kv_format_notes): the MLX graph engine has no packed / window KV pool in its states, so
KYOJIN_KV_BITS and KYOJIN_KVWIN must be reported as ignored (load log + /health), never silently dropped. KYOJIN_TQ is honoured (backends/mlx_tq_kv):
reported as the KV format, and as ignored only for a pack whose attention is not eligible (MLA / compressed / other head_dim). CPU only."""
import pytest

from kyojin_core.server import mlx_engine as ME
from kyojin_core.server import mlx_meta


@pytest.mark.parametrize("env,ign", [
    ({}, []),
    ({"KYOJIN_KV_BITS": "16"}, []),
    ({"KYOJIN_KV_BITS": "off"}, []),
    ({"KYOJIN_KV_BITS": "4,4"}, ["KYOJIN_KV_BITS=4,4"]),
    ({"KYOJIN_KV_BITS": "6,6"}, ["KYOJIN_KV_BITS=6,6"]),
    ({"KYOJIN_TQ": "0", "KYOJIN_KVWIN": "off"}, []),
    ({"KYOJIN_KVWIN": "4:4:64:4:128", "KYOJIN_KV_BITS": "8,8"}, ["KYOJIN_KV_BITS=8,8", "KYOJIN_KVWIN=4:4:64:4:128"]),
])
def test_ignored_kv_knobs_are_reported(env, ign):
    notes = mlx_meta.kv_format_notes(env)
    assert mlx_meta.KV_INFO == {"kv_format": "unquantized", "kv_ignored": ign}
    assert len(notes) == len(ign) and all(i.split("=")[0] in n and "no effect" in n for i, n in zip(ign, notes))


def test_main_flags_reach_the_report(monkeypatch):
    """--k-bits 4 --v-bits 4 (server/__main__ sets KYOJIN_KV_BITS=4,4) and --kv-mode tq (v1_flags sets KYOJIN_TQ) are both caught"""
    from kyojin_core.server import v1_flags
    import argparse
    for k in ("KYOJIN_KV_BITS", "KYOJIN_TQ", "KYOJIN_KVWIN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    assert mlx_meta.kv_format_notes() and mlx_meta.KV_INFO["kv_ignored"] == ["KYOJIN_KV_BITS=4,4"]
    env = {}
    a = argparse.Namespace(k_bits=None, v_bits=None, **{v1_flags.dest("--kv-mode"): "tq", v1_flags.dest("--tq-sink"): None, v1_flags.dest("--tq-window"): None})
    v1_flags._kv_mode(a, env, True, "mlx")
    assert env == {"KYOJIN_TQ": "6:6:4:256"}
    assert mlx_meta.kv_format_notes(env) == [] and mlx_meta.KV_INFO["kv_format"] == "tq k6v6 sink4 window256"
    mla = {"num_hidden_layers": 4, "num_attention_heads": 8, "kv_lora_rank": 512}
    assert mlx_meta.kv_format_notes(env, cfg=mla) and mlx_meta.KV_INFO["kv_ignored"] == ["KYOJIN_TQ=6:6:4:256"]


@pytest.mark.parametrize("cfg,fmt,ign", [
    ({"num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128}, "tq k6v6 sink4 window256", []),
    ({"num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 96}, "unquantized", ["KYOJIN_TQ=6:6:4:256"]),
    ({"num_hidden_layers": 4, "num_attention_heads": 8, "kv_lora_rank": 512}, "unquantized", ["KYOJIN_TQ=6:6:4:256"]),
    ({"num_hidden_layers": 4, "num_attention_heads": 8, "compress_ratios": [4]}, "unquantized", ["KYOJIN_TQ=6:6:4:256"]),
])
def test_tq_is_the_format_on_eligible_packs(cfg, fmt, ign):
    mlx_meta.kv_format_notes({"KYOJIN_TQ": "6:6:4:256"}, cfg=cfg)
    assert mlx_meta.KV_INFO["kv_format"] == fmt and mlx_meta.KV_INFO["kv_ignored"] == ign


def test_status_and_load_wiring():
    import inspect
    assert "out.update(self.meta.KV_INFO)" in inspect.getsource(ME.MlxEngine._status_extra)
    assert "kv_format_notes(cfg=meta.cfg)" in inspect.getsource(ME.MlxEngine.from_pack)
    assert "kv_info_graph(g" in inspect.getsource(ME.MlxEngine._load)


def test_from_pack_logs_the_warning(monkeypatch):
    """the load log says it before the stepper is built (the factory is stopped right after)"""
    import types

    class Stop(Exception):
        pass

    def factory(*a, **k):
        raise Stop
    monkeypatch.setattr(ME, "stepper_builder", lambda mt: (factory, lambda ctx: 64))
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    monkeypatch.delenv("KYOJIN_TQ", raising=False)
    monkeypatch.delenv("KYOJIN_KVWIN", raising=False)
    logs = []
    meta = types.SimpleNamespace(model_type="x", path="/nonexistent", cfg={})
    with pytest.raises(Stop):
        ME.MlxEngine.from_pack(meta, 4096, log=logs.append)
    assert len(logs) == 1 and logs[0].startswith("mlx engine: WARNING KYOJIN_KV_BITS=4,4")
