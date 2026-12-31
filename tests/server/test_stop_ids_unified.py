"""torch (graph_engine) and MLX (mlx_engine) resolve the same stop ids from the same pack + cfg: both go through pack_config.bind_tokenizer / pack_stop_ids (CPU only)."""
import json

from kyojin_core.chat import registry
from kyojin_core.server import pack_config, tok_dir


class FakeTok:
    def token_to_id(self, t):
        return {"<fam_stop>": 70}.get(t)


def test_pack_stop_ids_all_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "stop_tokens_of", lambda fam: ["<fam_stop>", "<unknown>"])
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [1, 2]}))
    built = tmp_path / "built"
    built.mkdir()
    (built / "generation_config.json").write_text(json.dumps({"eos_token_id": 9}))
    (built / tok_dir.MARK).write_text("")
    raw = {"tokenizer.ggml.eos_token_id": 3, "tokenizer.ggml.eot_token_id": 4, "tokenizer.ggml.additional_eos_token_ids": [5, 6]}
    cfg = {"eos_token_id": 7}
    want = {70, 1, 2, 7, 9, 3, 4, 5, 6}
    got_torch = pack_config.pack_stop_ids(str(tmp_path), cfg, FakeTok(), "fam", str(built), raw)
    assert got_torch == want
    monkeypatch.setattr(pack_config, "load_tokenizer_family", lambda pack, mt, arch=None: (str(built), FakeTok(), "fam"))
    tok = pack_config.bind_tokenizer(str(tmp_path), "mt", cfg, None, raw)
    assert tok[3] == want and tok[1].eos_ids == want


def test_pack_stop_ids_unbuilt_tok_dir_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "stop_tokens_of", lambda fam: [])
    other = tmp_path / "tok"
    other.mkdir()
    (other / "generation_config.json").write_text(json.dumps({"eos_token_id": 9}))
    assert pack_config.pack_stop_ids(str(tmp_path), {"eos_token_id": 7}, FakeTok(), "fam", str(other), None) == {7}
