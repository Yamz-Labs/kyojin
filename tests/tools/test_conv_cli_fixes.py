from __future__ import annotations

import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.conv import convert, pipeline


def test_convert_detect_subcommand_no_extra_crash(tmp_path, capsys):
    src = tmp_path / "toy_hf"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5",
        "num_hidden_layers": 4,
        "hidden_size": 256,
        "intermediate_size": 512,
        "vocab_size": 1024,
    }))
    rc = convert.main(["detect", str(src)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["model_type"] == "qwen3_5"
    assert out["adapter"] == "qwen3_5"
    assert out["layers"] == 4


def test_convert_parse_bits_scalar_and_keyval():
    scalar = convert.parse_bits("4.0")
    assert scalar == {"k-attn": 4.0, "k-mlp": 4.0, "k-expert": 4.0, "k-shared": 4.0}
    mixed = convert.parse_bits("4.0,head=6,mlp=3.5")
    assert mixed["k-attn"] == 4.0
    assert mixed["k-mlp"] == 3.5
    assert mixed["head-bits"] == 6.0
    with pytest.raises(AssertionError):
        convert.parse_bits("bogus=4.0")


def test_pipeline_exl3_requires_cal_and_forwards_cal_random(tmp_path):
    src = tmp_path / "toy_hf"
    src.mkdir()
    out = tmp_path / "out_exl3"
    info = {"fit": {"rtx": {"recommended_action": "exl3"}}}
    with pytest.raises(ValueError, match="requires --cal"):
        pipeline._stage_convert(
            str(src), str(out), info, "rtx", "exl3", "balanced", "4.0",
            None, None, copy_weights=False, dry_run=False,
        )
    dry = pipeline._stage_convert(
        str(src), str(out), info, "rtx", "exl3", "balanced", "4.0",
        None, None, copy_weights=False, dry_run=True, cal_random="4,128",
    )
    assert dry["format"] == "exl3"
    assert "--cal-random" in dry["cmd"]
    assert "4,128" in dry["cmd"]
