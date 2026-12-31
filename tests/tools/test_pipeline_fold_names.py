"""tools/conv/pipeline.py fold: the spec's writer names are the graph's canonical weight names; the checkpoint stores them under its own names."""
import importlib.util
import json
import os

import pytest

torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("conv_pipeline", os.path.join(HERE, "..", "..", "tools", "conv", "pipeline.py"))
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)

H = 16


def _spec(tmp_path, writer):
    r = torch.zeros(1, H)
    r[0, 3] = 1.0
    st.save_file({"R": r}, str(tmp_path / "ablit.json.safetensors"))
    json.dump({"hidden": H, "n_layers": 1, "attn_w": [1.0], "mlp_w": [1.0], "r_file": "ablit.json.safetensors",
               "sites": [{"layer": 0, "kind": "attn", "w": 1.0, "writers": [writer]}]}, open(tmp_path / "ablit.json", "w"))
    return str(tmp_path / "ablit.json")


def _pack(tmp_path, name):
    out = tmp_path / "pack"
    out.mkdir()
    st.save_file({name: torch.ones(H, 8)}, str(out / "model.safetensors"))
    json.dump({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}}, open(out / "config.json", "w"))
    return str(out)


def test_canonical_writer_name_is_mapped_to_the_checkpoint_name(tmp_path):
    name = "model.language_model.layers.0.linear_attn.out_proj.weight"
    out = _pack(tmp_path, name)
    rep = pipeline._fold_safetensors_dir(out, _spec(tmp_path, "layers.0.gdn.o.weight"))
    assert rep["n_folded"] == 1 and rep["folded_tensors"] == [name]
    w = st.load_file(os.path.join(out, "model.safetensors"))[name]
    assert float(w[3].abs().max()) == 0.0 and float(w[2].abs().max()) == 1.0     # row 3 (the direction) removed, others untouched


def test_a_fold_that_touches_nothing_is_refused(tmp_path):
    out = _pack(tmp_path, "something.else.weight")
    with pytest.raises(ValueError, match="matched 0"):
        pipeline._fold_safetensors_dir(out, _spec(tmp_path, "layers.0.gdn.o.weight"))
