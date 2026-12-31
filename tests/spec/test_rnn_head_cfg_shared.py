"""The rnn_hidden head config helpers exist once (spec/heads/rnn_head_cfg) and serve the torch and the mlx head."""
import pytest

pytest.importorskip("torch")
from kyojin_core.spec.heads import markov_rnn_head as T
from kyojin_core.spec.heads import rnn_head_cfg as C

CFG = {"mtp_config": {"block_size": 8, "markov_head_type": "rnn_hidden", "target_layer_ids": [0, 2, 5, 8]},
       "text_config": {"num_hidden_layers": 8}}


def test_torch_head_uses_shared_helpers():
    assert T.mtp_cfg is C.mtp_cfg and T.mtp_file is C.mtp_file and T.tap_names is C.tap_names


def test_tap_names():
    assert C.tap_names(CFG) == ("emb", "a1.out", "a4.out", "hidden")
    assert C.tap_names({**CFG, "block_count": 9}) == ("emb", "a1.out", "a4.out", "a7.out")


def test_cfg_and_file(tmp_path):
    assert C.mtp_cfg({"mtp_config": {"block_size": 8}}) is None and C.mtp_cfg(CFG)
    assert C.mtp_file(str(tmp_path)) is None
    (tmp_path / "mtp.safetensors").write_bytes(b"")
    assert C.mtp_file(None, str(tmp_path)) == str(tmp_path / "mtp.safetensors")
