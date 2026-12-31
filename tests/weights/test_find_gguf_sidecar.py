"""find_gguf on a directory: the MTP draft file llama.cpp converters ship next to a model (only the last nextn_predict_layers blocks, plus the
token_embd / output its head reuses) and the mmproj never compete with the model: a split set + an MTP file + an mmproj opens shard 00001
without --model; two real models in one directory still refuse (ambiguous)."""
import numpy as np
import pytest

from kyojin_core.ext.mlx import foreign_gguf as GF
from tests.weights.foreign_synth import write_gguf

ARCH, BLOCKS = "toyarch", 3


def _t(name):
    return (name, (4,), "F32", np.zeros(4, np.float32))


def _model(path, blocks, split=None):
    kv = {"general.architecture": ARCH, "general.type": "model", f"{ARCH}.block_count": BLOCKS, f"{ARCH}.nextn_predict_layers": 1}
    if split:
        kv.update({"split.no": split[0], "split.count": split[1], "split.tensors.count": 2 + 2 * len(blocks)})
    write_gguf(str(path), kv, [_t("token_embd.weight"), _t("output.weight")] + [_t(f"blk.{b}.attn_q.weight") for b in blocks])


def test_split_set_with_mtp_and_mmproj_picks_shard_1(tmp_path):
    _model(tmp_path / "M-UD-Q4-00001-of-00002.gguf", [0, 1], split=(0, 2))
    _model(tmp_path / "M-UD-Q4-00002-of-00002.gguf", [2], split=(1, 2))
    _model(tmp_path / "mtp-M-Q8_0.gguf", [BLOCKS - 1])
    write_gguf(str(tmp_path / "mmproj-F16.gguf"), {"general.architecture": "clip", "general.type": "mmproj"}, [_t("mm.0.weight")])
    assert GF.find_gguf(tmp_path) == str(tmp_path / "M-UD-Q4-00001-of-00002.gguf")


def test_single_model_with_mtp_picks_the_model(tmp_path):
    _model(tmp_path / "M-Q4.gguf", range(BLOCKS))
    _model(tmp_path / "mtp-M.gguf", [BLOCKS - 1])
    assert GF.find_gguf(tmp_path) == str(tmp_path / "M-Q4.gguf")


def test_two_models_still_ambiguous(tmp_path):
    _model(tmp_path / "M-Q4.gguf", range(BLOCKS))
    _model(tmp_path / "M-Q8.gguf", range(BLOCKS))
    with pytest.raises(GF.GgufError, match="point at one file"):
        GF.find_gguf(tmp_path)


def test_nextn_only_needs_the_arch_keys(tmp_path):
    _model(tmp_path / "full.gguf", range(BLOCKS))
    _model(tmp_path / "draft.gguf", [BLOCKS - 1])
    write_gguf(str(tmp_path / "bare.gguf"), {"general.architecture": ARCH}, [_t(f"blk.{BLOCKS - 1}.attn_q.weight")])
    assert not GF._nextn_only(str(tmp_path / "full.gguf"))
    assert GF._nextn_only(str(tmp_path / "draft.gguf"))
    assert not GF._nextn_only(str(tmp_path / "bare.gguf"))          # no nextn_predict_layers: never a sidecar
