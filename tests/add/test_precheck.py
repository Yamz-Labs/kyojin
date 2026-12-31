"""kyojin check (add/precheck.py): the answer from the headers of a repo is the one the whole pack gives, and nothing else is read."""
import json
import os
import struct

import numpy as np
import pytest

from kyojin_core.add import precheck as PC
from kyojin_core.add.errors import AddError
from tests.weights import foreign_synth as SY


class Local:
    """a directory served like a Hugging Face repo, counting what is read"""

    def __init__(self, root, branches=()):
        self.root, self.got, self._b = str(root), {}, list(branches)

    def sizes(self):
        return {os.path.relpath(os.path.join(d, f), self.root): os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(self.root) for f in fs}

    def read(self, name, start, end):
        with open(os.path.join(self.root, name), "rb") as f:
            f.seek(start)
            b = f.read(end - start)
        self.got[name] = self.got.get(name, 0) + len(b)
        return b

    def branches(self):
        return self._b


CFG = {"model_type": "qwen3", "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 96,
       "vocab_size": 48, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 4096, "tie_word_embeddings": False}


def _names():
    s = {"model.embed_tokens.weight": (48, 64), "model.norm.weight": (64,), "lm_head.weight": (48, 64)}
    for i in range(2):
        p = f"model.layers.{i}."
        s.update({p + "input_layernorm.weight": (64,), p + "post_attention_layernorm.weight": (64,), p + "self_attn.q_proj.weight": (64, 64), p + "self_attn.k_proj.weight": (32, 64),
                  p + "self_attn.v_proj.weight": (32, 64), p + "self_attn.o_proj.weight": (64, 64), p + "self_attn.q_norm.weight": (16,), p + "self_attn.k_norm.weight": (16,),
                  p + "mlp.gate_proj.weight": (96, 64), p + "mlp.up_proj.weight": (96, 64), p + "mlp.down_proj.weight": (64, 96)})
    return s


def _repo(d, cfg=CFG, drop=()):
    """two shards and their index"""
    ns = {n: s for n, s in _names().items() if n not in drop}
    files = {"model-00001-of-00002.safetensors": list(ns)[:9], "model-00002-of-00002.safetensors": list(ns)[9:]}
    for f, names in files.items():
        SY.write_safetensors(str(d / f), {n: ("F32", ns[n], np.ones(ns[n], np.float32)) for n in names})
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: f for f, names in files.items() for n in names}}))
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def test_the_headers_give_the_answer_of_the_whole_pack(tmp_path):
    d = _repo(tmp_path)
    whole, r = PC.check_repo(str(d), memory=1 << 20), PC.check_repo("some/repo", files=Local(d), memory=1 << 20)
    size = 4 * sum(int(np.prod(s)) for s in _names().values())
    assert r["ok"] and not r["problems"] and r["weight_bytes"] == size and r["ctx"] == r["declared_ctx"] == 4096
    assert r["user_bytes"] == 2 * 2 * 2 * 16 * 2 * 4096 and r["users"] == ((1 << 20) - size) // r["user_bytes"]     # layers x (k, v) x heads x dim x fp16
    assert {k: v for k, v in r.items() if k not in ("repo", "read_bytes")} == {k: v for k, v in whole.items() if k not in ("repo", "read_bytes")}


def test_only_headers_are_read(tmp_path, monkeypatch):
    monkeypatch.setattr(PC, "FIRST", 64)
    d = _repo(tmp_path)
    f = Local(d)
    assert PC.check_repo("r", files=f)["ok"]
    for n in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        with open(d / n, "rb") as fh:
            assert f.got[n] == 8 + struct.unpack("<Q", fh.read(8))[0] < os.path.getsize(d / n)


def test_a_missing_weight_and_an_unknown_model_are_named(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    r = PC.check_repo("r", files=Local(_repo(tmp_path / "a", drop=("model.layers.1.mlp.down_proj.weight",))))
    assert not r["ok"] and "1 weights" in r["problems"][0] and "layers.1." in r["problems"][0]
    r = PC.check_repo("r", files=Local(_repo(tmp_path / "b", cfg=dict(CFG, model_type="no_such_model"))))
    assert not r["ok"] and "no_such_model" in r["problems"][0]


def test_an_incomplete_repo_is_refused(tmp_path):
    d = _repo(tmp_path)
    os.remove(d / "model-00002-of-00002.safetensors")
    with pytest.raises(AddError, match="incomplete: 1 files .*model-00002-of-00002"):
        PC.check_repo("r", files=Local(d))


def test_a_repo_with_its_versions_in_branches_says_so(tmp_path):
    (tmp_path / "README.md").write_text("x")
    with pytest.raises(AddError, match="no .safetensors or .gguf file in this repo; its other branches, for --revision: 3.0bpw, 4.0bpw"):
        PC.check_repo("r", files=Local(tmp_path, ["3.0bpw", "4.0bpw"]))


def test_one_gguf_of_several_is_chosen_by_name():
    sizes = {"m-Q4.gguf": 5, "m-Q8-00001-of-00002.gguf": 6, "m-Q8-00002-of-00002.gguf": 7, "m-Q2-00001-of-00002.gguf": 3, "mmproj-m.gguf": 1}
    with pytest.raises(AddError, match="(?s)m-Q2 .*incomplete: 1 of 2 files.*m-Q4.*m-Q8"):
        PC.pick(sizes)
    assert PC.pick(sizes, "*Q8*") == ["m-Q8-00001-of-00002.gguf", "m-Q8-00002-of-00002.gguf"] and PC.pick(sizes, "m-Q4.gguf") == ["m-Q4.gguf"]
    with pytest.raises(AddError, match="incomplete"):
        PC.pick(sizes, "*Q2*")


@pytest.mark.parametrize("first", [64, 1 << 20])
def test_a_gguf_header_is_read_to_its_end(tmp_path, monkeypatch, first):
    monkeypatch.setattr(PC, "FIRST", first)
    SY.write_gguf(str(tmp_path / "m.gguf"), {"general.architecture": "no_such_arch", "x.names": [f"token {i}" for i in range(300)]},
                  [("token_embd.weight", (64, 48), "F32", np.ones((48, 64), np.float32))])
    r = PC.check_repo("r", files=Local(tmp_path))
    assert r["model_type"] == "no_such_arch" and not r["ok"]


def test_the_command_prints_the_answer(tmp_path, capsys):
    assert PC.main(["some/repo", "--memory", "1"], files=Local(_repo(tmp_path))) == 0
    out = capsys.readouterr().out
    assert "the engine can load it (qwen3, safetensors)" in out and "users that fit" in out and "not verified" in out


def test_add_stops_before_the_download_of_a_model_it_cannot_load(tmp_path, monkeypatch, capsys):
    from kyojin_core.add import __main__ as M
    (tmp_path / "bad").mkdir(), (tmp_path / "good").mkdir()
    _repo(tmp_path / "bad", cfg=dict(CFG, model_type="no_such_model")), _repo(tmp_path / "good")
    monkeypatch.setattr(PC, "HubFiles", lambda repo, revision=None: Local(tmp_path / repo))
    started = []
    monkeypatch.setattr(M, "run_add", lambda repo, *a, **kw: started.append(repo) or type("R", (), {"ok": True, "to_markdown": lambda s: ""})())
    monkeypatch.chdir(tmp_path / "good")
    assert M.main(["bad", "--out", "o"]) == 1 and started == [] and "no_such_model" in capsys.readouterr().err
    assert M.main(["good", "--out", "o"]) == 0 and M.main(["bad", "--out", "o", "--no-check"]) == 0 and started == ["good", "bad"]


def test_check_is_a_command_of_kyojin(tmp_path, capsys):
    from kyojin_core.cli import main
    assert main(["check", str(_repo(tmp_path)), "--json"]) == 0 and json.loads(capsys.readouterr().out)["ok"]
