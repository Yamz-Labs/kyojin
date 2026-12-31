"""What a pack's own files turn on without a flag: int8 prompt read for int8-activation QAT, the recommended sampling of a tekken.json pack."""
import argparse
import json

import pytest

from kyojin_core import settings
from kyojin_core.server import sampling_defaults as SD

INT8 = {"format": "int8", "granularity": "dynamic_per_token", "symmetry": "symmetric"}
# one recipe per module group: attention exact, MLP inputs NVFP4
NVFP4 = {"attention_and_lm_head": "bfloat16 (unquantized)", "mlp": {"format": "nvfp4", "element_format": "fp4_e2m1"}}


@pytest.mark.parametrize("activations,env,want", [(INT8, None, 1), (INT8, "0", 0), (NVFP4, None, 2), (NVFP4, "0", 0), (NVFP4, "1", 1),
                                                  ({**INT8, "symmetry": "asymmetric"}, None, 2), (None, None, 2), (None, "0", 0)])
def test_int8_prompt_read_follows_the_pack_spec(tmp_path, monkeypatch, activations, env, want):
    if activations is not None:
        (tmp_path / "qat_quantization_spec.json").write_text(json.dumps({"activations": activations}))
    pytest.importorskip("torch")
    from kyojin_core.server.graph_engine import pack_defaults
    monkeypatch.setattr(settings, "PACK_DEFAULTS", pack_defaults(str(tmp_path)))
    if env is None:
        monkeypatch.delenv("KYOJIN_PF_INT8", raising=False)
    else:
        monkeypatch.setenv("KYOJIN_PF_INT8", env)
    assert settings.get("KYOJIN_PF_INT8") == want


def test_tekken_pack_without_generation_config_gets_the_recommended_sampling(tmp_path):
    from kyojin_core.weights import tekken
    pack, built = tmp_path / "pack", tmp_path / "tok"
    pack.mkdir()
    specials = [{"rank": i, "token_str": t} for i, t in enumerate(("<unk>", "<s>", "</s>"))]
    (pack / "tekken.json").write_text(json.dumps({"config": {"pattern": ".", "default_num_special_tokens": 3, "num_vocab_tokens": 4},
                                                  "vocab": [{"token_bytes": "YQ==", "rank": 0}], "special_tokens": specials}))
    tekken.write_tokenizer_dir(str(pack / "tekken.json"), str(built))
    ap = argparse.ArgumentParser()
    SD.add_args(ap)
    d, eff = SD.for_pack(ap.parse_args([]), str(pack), str(built), log=lambda m: None)
    assert d == {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005} and eff["min_p"]["source"] == "pack"
    d, eff = SD.for_pack(ap.parse_args(["--default-temperature", "0"]), str(pack), str(built), log=lambda m: None)
    assert d["temperature"] == 0.0 and eff["temperature"]["source"] == "flag"
