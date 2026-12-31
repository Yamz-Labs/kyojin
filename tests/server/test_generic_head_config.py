"""D1 HIP: the generic torch load binds a block draft head by CONFIG (rnn_head_cfg.head_config): ink2's mtp_config + mtp.safetensors as
before, and dspark_block_size (DSpark stages inside the pack, ERNIE-5.5), so the ROCm generic path gets the head _load_hc_hybrid_exl3 binds."""
import sys
import types

from kyojin_core.server import graph_engine as GE
from kyojin_core.spec.heads.rnn_head_cfg import head_config


def pack(raw=None, cfg=None, tok_dir=None):
    c = dict(cfg or {})
    if raw is not None:
        c["raw"] = raw
    return types.SimpleNamespace(config=c, tok_dir=tok_dir, spec_head=None)


def test_dspark_block_size_in_the_raw_config_declares_the_head():
    raw = {"model_type": "ernie5_5_moe", "dspark_block_size": 4, "num_nextn_predict_layers": 3}
    assert head_config(pack(raw).config) is raw


def test_ink2_mtp_config_still_wins_and_plain_packs_have_none():
    m = {"mtp_config": {"block_size": 8, "markov_head_type": "rnn_hidden"}}
    assert head_config(pack(cfg=m).config) == m
    assert head_config(pack({"model_type": "qwen3_moe", "num_nextn_predict_layers": 1}).config) == {}   # MTP: bound per session, not here
    assert head_config(pack({"dspark_block_size": 0}).config) == {}
    assert head_config(None) == {}


def test_bind_config_head_calls_the_pack_binder(monkeypatch):
    from kyojin_core.spec import binder
    seen = []
    monkeypatch.setattr(binder, "bind_pool_head", lambda p, hc: seen.append(hc) or ("factory", ["tap0"]))
    raw = {"dspark_block_size": 4}
    p = pack(raw)
    GE._bind_config_head(p)
    assert seen == [raw] and p.spec_head == ("factory", ["tap0"])
    q = pack({"model_type": "llama"})
    GE._bind_config_head(q)
    assert len(seen) == 1 and q.spec_head is None


def test_an_external_drafter_dir_binds_on_a_pack_without_a_declared_head(monkeypatch):
    """KYOJIN_DRAFT_DIR / --dflash-dir (DFlash2 & co): bound at load as the pool head even when the pack declares none (a Qwen MTP pack);
    without the dir nothing changes"""
    from kyojin_core.spec import binder
    seen = []
    monkeypatch.setattr(binder, "bind_pool_head", lambda p, hc: seen.append(hc) or ("block", ["tap"]))
    raw = {"model_type": "qwen4_moe", "num_nextn_predict_layers": 1}
    monkeypatch.delenv("KYOJIN_DRAFT_DIR", raising=False)
    q = pack(raw)
    GE._bind_config_head(q)
    assert seen == [] and q.spec_head is None
    monkeypatch.setenv("KYOJIN_DRAFT_DIR", "/drafters/dflash2")
    p = pack(raw)
    GE._bind_config_head(p)
    assert seen == [raw] and p.spec_head == ("block", ["tap"])


def test_both_engines_find_the_head_declared_next_to_the_tokenizer(monkeypatch, tmp_path):
    import json

    from kyojin_core.server import mlx_meta
    from kyojin_core.spec import binder
    hc = {"model_type": "x", "mtp_config": {"block_size": 8, "markov_head_type": "rnn_hidden"}}
    (tmp_path / "config.json").write_text(json.dumps(hc))
    for k in ("KYOJIN_DRAFT_DIR", "KYOJIN_MAC_SPEC", "KYOJIN_SPEC", "KYOJIN_SPEC_HEAD"):
        monkeypatch.delenv(k, raising=False)
    seen = []
    monkeypatch.setattr(binder, "bind_pool_head", lambda p, c: seen.append(c))
    GE._bind_config_head(pack({"model_type": "x"}, tok_dir=str(tmp_path)))
    monkeypatch.setitem(sys.modules, "kyojin_core.backends.mlx_mla", types.SimpleNamespace(new_state_fixed=lambda cap: None))
    monkeypatch.setattr(binder, "find_head", lambda c, *a, **kw: seen.append(c))
    monkeypatch.setenv("KYOJIN_TOKENIZER_DIR", str(tmp_path))
    mlx_meta._bind_drafter("/absent.gguf", {"model_type": "x"}, None, None, set(), 64, log=lambda m: None)
    assert seen == [hc, hc]
