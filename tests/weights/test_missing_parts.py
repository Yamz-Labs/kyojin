"""A part of the pack that is not there is an error, never a silently smaller model: a shard an index names but the disk lacks, and a
head tensor absent from a pack whose config says it has its own (tie_word_embeddings false)."""
import json
import os

import numpy as np
import pytest

from kyojin_core.graph.builders import build
from kyojin_core.graph.spec import GraphError
from kyojin_core.weights import safetensors as S
from tests.weights.foreign_synth import write_safetensors

HERE = os.path.dirname(os.path.abspath(__file__))
GRAPH = os.path.join(HERE, "..", "graph")


def shard(path, *names):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_safetensors(path, {n: ("F32", (2,), np.zeros(2, np.float32)) for n in names})


def index(d, weight_map, name="model.safetensors.index.json"):
    (d / name).write_text(json.dumps({"weight_map": weight_map}))


WM = {"a": "model-1.safetensors", "b": "model-2.safetensors", "c": "tensors/more.safetensors"}


def pack(d, skip=()):
    for name, rel in WM.items():
        if rel not in skip:
            shard(str(d / rel), name)
    index(d, WM)
    return str(d)


def test_a_complete_set_opens(tmp_path):
    assert set(S.open_set(pack(tmp_path))[0]) == {"a", "b", "c"}


@pytest.mark.parametrize("gone", ["model-2.safetensors", "tensors/more.safetensors"])
def test_a_shard_the_index_names_and_the_disk_lacks_is_refused(tmp_path, gone):
    with pytest.raises(S.SafetensorsError, match=gone):
        S.open_set(pack(tmp_path, skip=(gone,)))


def test_a_broken_link_is_refused(tmp_path):
    pack(tmp_path, skip=("model-2.safetensors",))
    os.symlink(str(tmp_path / "nowhere"), str(tmp_path / "model-2.safetensors"))
    with pytest.raises(S.SafetensorsError, match="model-2"):
        S.open_set(str(tmp_path))


def test_the_vision_sidecar_may_be_left_out(tmp_path):
    shard(str(tmp_path / "model-1.safetensors"), "a")
    index(tmp_path, {"a": "model-1.safetensors", "visual.x": S.VISION_SIDECAR})
    assert set(S.open_set(str(tmp_path))[0]) == {"a"}


def test_a_second_index_is_checked_once_its_set_is_in_use(tmp_path):
    other = {"x": "consolidated-1.safetensors", "y": "consolidated-2.safetensors"}
    index(tmp_path, other, "consolidated.safetensors.index.json")
    shard(str(tmp_path / "consolidated-1.safetensors"), "x")                  # half of the only set here
    with pytest.raises(S.SafetensorsError, match="consolidated-2"):
        S.open_set(str(tmp_path))
    os.remove(tmp_path / "consolidated-1.safetensors")                        # a repo's other format, not downloaded at all
    shard(str(tmp_path / "model-1.safetensors"), "a")
    index(tmp_path, {"a": "model-1.safetensors"})
    assert set(S.open_set(str(tmp_path))[0]) == {"a"}


# ---------------------------------------------------------------- the head
def qwen(tie):
    with open(os.path.join(GRAPH, "qwen3_5_config.json")) as f:
        cfg = dict(json.load(f), model_type="qwen3_5")
    cfg.pop("tie_word_embeddings", None)
    if tie is not None:
        cfg["tie_word_embeddings"] = tie
    with open(os.path.join(GRAPH, "qwen3_5_logical.txt")) as f:
        return cfg, set(f.read().split("\n"))


def head(g):
    return next(n for n in g.nodes if n.block == "lm_head").weights["weight"]


@pytest.mark.parametrize("tie", [True, False, None])
def test_the_pack_head_is_used_when_it_has_one(tie):
    assert head(build(*qwen(tie))) == "head.weight"


def test_an_untied_pack_without_its_head_is_refused():
    cfg, names = qwen(False)
    with pytest.raises(GraphError, match="head.weight.*tie_word_embeddings"):
        build(cfg, names - {"head.weight"})


@pytest.mark.parametrize("tie", [True, None])
def test_a_tied_or_silent_config_reads_the_embeddings(tie):
    cfg, names = qwen(tie)
    assert head(build(cfg, names - {"head.weight"})) == "embed.weight"
