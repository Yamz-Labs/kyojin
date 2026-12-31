"""Generic drafter pack declaration (pure Python): --draft-pack CLI/env, manifest/config declaration,
KYOJIN_DRAFT_DIR compatibility. No torch needed."""
import argparse
import json
import types

import pytest

from kyojin_core.spec import binder, block_draft as BD


def test_draft_pack_cli_flag_maps_to_env(monkeypatch):
    from kyojin_core.server import v1_flags as V
    ap = argparse.ArgumentParser()
    V.add_args(ap)
    ap.add_argument("--device", default="mlx")
    a = ap.parse_args(["--draft-pack", "/packs/df2.pack"])
    env = {}
    notes = V.apply(a, env)
    assert env["KYOJIN_DRAFT_PACK"] == "/packs/df2.pack"
    assert any("KYOJIN_DRAFT_PACK" in n for n in notes)
    a2 = ap.parse_args(["--no-dflash"])
    env2 = {"KYOJIN_DRAFT_PACK": "/packs/df2.pack", "KYOJIN_DRAFT_DIR": "/packs/dir"}
    notes2 = V.apply(a2, env2)
    assert "KYOJIN_DRAFT_PACK" not in env2 and "KYOJIN_DRAFT_DIR" not in env2
    assert any("--no-dflash" in n for n in notes2)


def test_draft_policy_dflash_accepts_draft_pack(monkeypatch):
    from kyojin_core.server import v1_flags as V
    ap = argparse.ArgumentParser()
    V.add_args(ap)
    ap.add_argument("--device", default="mlx")
    a = ap.parse_args(["--draft-policy", "dflash", "--draft-pack", "/packs/df2.pack"])
    env = {}
    notes = V.apply(a, env)
    assert env["KYOJIN_DRAFT_PACK"] == "/packs/df2.pack"
    assert notes


def test_draft_pack_paths_order_and_dedup(tmp_path):
    env = {"KYOJIN_DRAFT_PACK": "/b.pack, /a.pack", "KYOJIN_DRAFT_DIR": "/dir"}
    (tmp_path / "manifest.json").write_text('{"dflash2": {"path": "c.pack"}}')
    got = BD.draft_pack_paths(env=env, pack_dir=str(tmp_path))
    assert got[:3] == ["/b.pack", "/a.pack", str(tmp_path / "c.pack")]
    assert binder.draft_sources(pack_dir=str(tmp_path), cfg={}, env={})


def test_manifest_and_config_declarations_are_relative_to_the_pack(tmp_path):
    (tmp_path / "manifest.json").write_text('{"dflash_pack": "df2.pack"}')
    assert BD.declared_draft_packs(str(tmp_path)) == [str(tmp_path / "df2.pack")]
    assert BD.declared_draft_packs(str(tmp_path), {"draft_pack": "x.pack"}) == [str(tmp_path / "x.pack"), str(tmp_path / "df2.pack")]
    assert BD.declared_draft_packs(str(tmp_path), {"model_type": "qwen4_moe"}) == [str(tmp_path / "df2.pack")]
    # a plain pack with no declaration requests no external drafter
    other = tmp_path / "plain"
    other.mkdir()
    assert not binder.draft_sources(pack_dir=str(other), cfg={"model_type": "qwen4_moe"}, env={})


def test_draft_dirs_env_compat(monkeypatch):
    monkeypatch.setenv("KYOJIN_DRAFT_DIR", "/x/drafter,/y/drafter")
    assert BD.draft_dirs() == ["/x/drafter", "/y/drafter"]


def test_sibling_drafter_by_content(tmp_path):
    import json
    root = tmp_path / "m"
    for name, cfg in (("target", {"hidden_size": 64, "vocab_size": 100}),
                      ("drafter", {"hidden_size": 64, "vocab_size": 100, "dflash_config": {"block_size": 4}}),
                      ("other_size", {"hidden_size": 32, "vocab_size": 100, "dflash_config": {"block_size": 4}}),
                      ("plain_sibling", {"hidden_size": 64, "vocab_size": 100})):
        (root / name).mkdir(parents=True)
        (root / name / "config.json").write_text(json.dumps(cfg))
    assert BD.sibling_drafters(str(root / "target")) == [str(root / "drafter")]
    assert BD.declared_draft_packs(str(root / "target")) == [str(root / "drafter")]
    (root / "target" / "manifest.json").write_text(json.dumps({"draft_pack": "x.pack"}))
    assert BD.declared_draft_packs(str(root / "target")) == [str(root / "target" / "x.pack")]


def test_sibling_drafter_of_the_packs_own_quantization_first(tmp_path):
    import json
    base = {"hidden_size": 64, "vocab_size": 100}
    for name, q in (("a_draft", "m1"), ("b_draft", "m2"), ("c_draft", None)):
        (tmp_path / name).mkdir()
        cfg = {**base, "dflash_config": {"block_size": 4}, **({"quantization_config": {"quant_method": q}} if q else {})}
        (tmp_path / name / "config.json").write_text(json.dumps(cfg))
    for name, q, first in (("t1", "m1", "a_draft"), ("t2", "m2", "b_draft"), ("t3", None, "c_draft"), ("t4", "m4", "a_draft")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps({**base, **({"quantization_config": {"quant_method": q}} if q else {})}))
        got = BD.sibling_drafters(str(tmp_path / name))
        assert len(got) == 3 and got[0] == str(tmp_path / first)


def test_a_sibling_on_a_dead_disk_does_not_hold_the_start(tmp_path, monkeypatch, capsys):
    """a config.json that never answers (a FIFO without a writer) is left out and named; the drafter beside it is still found"""
    import json
    import os
    import time

    from kyojin_core.spec import block_draft as B
    base = {"hidden_size": 8, "vocab_size": 16}
    for n, c in (("model", base), ("drafter", {**base, "dflash_config": {}})):
        (tmp_path / n).mkdir()
        (tmp_path / n / "config.json").write_text(json.dumps(c))
    (tmp_path / "dead").mkdir()
    os.mkfifo(tmp_path / "dead" / "config.json")
    monkeypatch.setattr(B, "SIBLING_READ_S", 0.3)
    t = time.monotonic()
    assert B.sibling_drafters(str(tmp_path / "model")) == [str(tmp_path / "drafter")]
    assert time.monotonic() - t < 3 and str(tmp_path / "dead") in capsys.readouterr().err
    os.close(os.open(tmp_path / "dead" / "config.json", os.O_RDWR | os.O_NONBLOCK))


def test_gguf_model_finds_the_drafter_file_beside_it(tmp_path):
    """a .gguf model binds the .gguf block drafter of its own sizes, also through a link; not another size, not for a model with its own draft layers"""
    import numpy as np

    from tests.weights.foreign_synth import write_gguf

    def gguf(name, dim, **kv):
        a = "dflash" if "target_layers" in kv else "toy"
        t = "selector_predecessor.weight" if a == "dflash" else "token_embd.weight"
        write_gguf(tmp_path / "m" / name, {"general.architecture": a, "tokenizer.ggml.mask_token_id": 9, f"{a}.embedding_length": dim, f"{a}.block_count": 2,
                                          **{f"{a}.{k}": v for k, v in kv.items()}},
                   [(t, (dim, 10), "F32", np.zeros((10, dim), np.float32)), ("fc.weight", (dim, dim), "F32", np.zeros((dim, dim), np.float32))])
        return str((tmp_path / "m" / name).resolve())
    (tmp_path / "m").mkdir()
    head = {"target_layers": [2, 5], "block_size": 4, "attention.head_count": 2, "attention.layer_norm_rms_epsilon": 1e-5}
    model, own_mtp = gguf("a.gguf", 8), gguf("b.gguf", 8, nextn_predict_layers=1)
    draft = gguf("z.gguf", 8, **head)
    gguf("other_size.gguf", 16, **head)
    assert BD.sibling_drafters(model) == [draft] and BD.sibling_drafters(own_mtp) == []
    (tmp_path / "serve").mkdir()
    (tmp_path / "serve" / "a.gguf").symlink_to(model)
    assert binder.draft_sources(pack_dir=str(tmp_path / "serve" / "a.gguf"), cfg={}, env={}) == [draft]
    assert BD.load_config(draft)["dflash_config"]["target_layer_ids"] == [1, 4]


@pytest.mark.parametrize("sibling", [False, True])
def test_a_drafter_inside_the_model_directory_is_found(tmp_path, sibling):
    """<pack>/drafter, the launcher's download layout: found by content when the model is started by its path, before a neighbour's"""
    base = {"hidden_size": 64, "vocab_size": 100}
    draft = {**base, "dflash_config": {"block_size": 4}}
    pack = tmp_path / "models" / "target"
    dirs = [(pack, base), (pack / "drafter", draft)] + ([(tmp_path / "models" / "beside", draft)] if sibling else [])
    for d, cfg in dirs:
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(cfg))
    want = [str(pack / "drafter")]
    assert binder.draft_sources(pack_dir=str(pack), cfg={}, env={}) == want
    assert binder.draft_sources(pack_dir=str(pack), cfg={}, env={"KYOJIN_DRAFT_DIR": want[0]}) == want           # the launcher's --dflash-dir: once
    (pack / "drafter" / "config.json").write_text(json.dumps({**draft, "hidden_size": 32}))                       # another model's drafter
    assert BD.nested_drafters(str(pack)) == []
    assert BD.declared_draft_packs(str(pack)) == ([str(tmp_path / "models" / "beside")] if sibling else [])


def test_a_gguf_model_directory_finds_the_drafter_file_inside_it(tmp_path):
    """a GGUF download has no config.json: the model's sizes come from its .gguf, by directory or by file path"""
    import numpy as np

    from tests.weights.foreign_synth import write_gguf

    pack = tmp_path / "target"
    (pack / "drafter").mkdir(parents=True)

    def gguf(path, dim, arch, table, **kv):
        write_gguf(path, {"general.architecture": arch, "tokenizer.ggml.mask_token_id": 9, f"{arch}.embedding_length": dim, f"{arch}.block_count": 2,
                          **{f"{arch}.{k}": v for k, v in kv.items()}},
                   [(table, (dim, 10), "F32", np.zeros((10, dim), np.float32)), ("fc.weight", (dim, dim), "F32", np.zeros((dim, dim), np.float32))])
        return str(path)
    head = {"target_layers": [2, 5], "block_size": 4, "attention.head_count": 2, "attention.layer_norm_rms_epsilon": 1e-5}
    model = gguf(pack / "model.gguf", 8, "toy", "token_embd.weight")
    draft = gguf(pack / "drafter" / "dflash.gguf", 8, "dflash", "selector_predecessor.weight", **head)
    gguf(pack / "drafter" / "other_size.gguf", 16, "dflash", "selector_predecessor.weight", **head)
    for path in (str(pack), model):
        assert binder.draft_sources(pack_dir=path, cfg={}, env={}) == [draft]


@pytest.mark.parametrize("bound", [None, ("factory", ["tap"])])
def test_a_load_without_a_draft_head_says_so_once(tmp_path, monkeypatch, capsys, bound):
    pytest.importorskip("torch")
    from kyojin_core.server import graph_engine

    monkeypatch.delenv("KYOJIN_DRAFT_DIR", raising=False)
    monkeypatch.delenv("KYOJIN_DRAFT_PACK", raising=False)
    (tmp_path / "pack").mkdir()
    pack = types.SimpleNamespace(path=str(tmp_path / "pack"), config={}, tok_dir=None, graph=None, spec_head=None)
    if bound:
        monkeypatch.setenv("KYOJIN_DRAFT_DIR", str(tmp_path / "named"))
        monkeypatch.setattr(binder, "bind_pool_head", lambda p, cfg: bound)
    graph_engine._bind_config_head(pack)
    lines = [x for x in capsys.readouterr().err.splitlines() if "no draft head bound" in x]
    assert pack.spec_head == bound and len(lines) == (0 if bound else 1)


@pytest.mark.parametrize("where", ["nested", "beside", "manifest", "config"])
def test_no_dflash_leaves_no_draft_source(tmp_path, monkeypatch, where):
    """--no-dflash: no external drafter, whether it sits in <pack>/drafter or beside the pack, or the manifest or config declares it"""
    from kyojin_core.server import v1_flags as V
    for k in ("KYOJIN_DRAFT_DIR", "KYOJIN_DRAFT_PACK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KYOJIN_NO_DFLASH", "0")                      # apply() writes os.environ: monkeypatch puts it back
    base = {"hidden_size": 64, "vocab_size": 100}
    pack, cfg = tmp_path / "target", {}
    pack.mkdir()
    (pack / "config.json").write_text(json.dumps(base))
    if where in ("nested", "beside"):
        drafter = pack / "drafter" if where == "nested" else tmp_path / "other"
        drafter.mkdir()
        (drafter / "config.json").write_text(json.dumps({**base, "dflash_config": {"block_size": 4}}))
    elif where == "manifest":
        drafter = pack / "df2.pack"
        (pack / "manifest.json").write_text(json.dumps({"draft_pack": "df2.pack"}))
    else:
        drafter, cfg = pack / "df2.pack", {"draft_pack": "df2.pack"}
    assert binder.draft_sources(pack_dir=str(pack), cfg=cfg) == [str(drafter)]
    ap = argparse.ArgumentParser()
    V.add_args(ap)
    ap.add_argument("--device", default="mlx")
    V.apply(ap.parse_args(["--no-dflash"]))
    assert BD.declared_draft_packs(str(pack), cfg) == []
    assert binder.draft_sources(pack_dir=str(pack), cfg=cfg) == []
