"""F17: MTP tensors from a side directory (V1 --gguf-mtp DIR on CUDA / ROCm, --mtp-head DIR and the <pack>/mtp sidecar on the Mac) overlaid on the body
by open_weights, so the one MTP binder (spec/heads/mtp_gqa.auto_drafter) finds `mtp.*` on any body format."""
import os

import numpy as np
import pytest

from kyojin_core.weights import source as S
from kyojin_core.weights.source import open_weights

from .synth import rnd, write_gguf, write_st

F16 = lambda *shape: ("F16", shape, rnd(2 * int(np.prod(shape)), seed=sum(shape)))


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("KYOJIN_MTP_DIR", raising=False)


def _body(d):
    os.makedirs(d, exist_ok=True)
    write_st(os.path.join(d, "model.safetensors"), {"model.language_model.embed_tokens.weight": F16(8, 4), "mtp.norm.weight": F16(4)})
    return d


def _side(d, extra=()):
    os.makedirs(d, exist_ok=True)
    t = {"mtp.fc.weight": F16(4, 8), "mtp.layers.0.self_attn.q_proj.weight": F16(4, 4), "mtp.norm.weight": F16(6), "lm_head.weight": F16(8, 4)}
    t.update(dict(extra))
    write_st(os.path.join(d, "mtp.safetensors"), t)
    return d


def test_kyojin_mtp_dir_adds_only_missing_mtp_tensors(tmp_path, monkeypatch):
    body, side = _body(str(tmp_path / "pack")), _side(str(tmp_path / "side"))
    assert "mtp.fc.weight" not in open_weights(body, family="qwen3_5")          # the body alone has no MTP head
    monkeypatch.setenv("KYOJIN_MTP_DIR", side)
    ws = open_weights(body, family="qwen3_5")
    assert "mtp.fc.weight" in ws and ws.get("mtp.fc.weight").shape == (4, 8)
    assert "mtp.layers.0.attn.q.weight" in ws                                     # HF name mapped by the body's table (the name PackMTPHead reads)
    assert ws.get("mtp.norm.weight").shape == (4,)                                # the body wins on a clash
    assert "lm_head.weight" not in ws and "head.weight" not in ws                 # only mtp.* tensors come from the side dir
    assert ws.get("mtp.fc.weight").view().nbytes == 64 and getattr(ws, "mtp_side") == side
    ws.close()


def test_pack_mtp_sidecar_is_found_and_can_be_turned_off(tmp_path, monkeypatch):
    body = _body(str(tmp_path / "pack"))
    _side(os.path.join(body, "mtp"))
    assert "mtp.fc.weight" in open_weights(body, family="qwen3_5")
    monkeypatch.setenv("KYOJIN_MTP_DIR", "0")
    assert "mtp.fc.weight" not in open_weights(body, family="qwen3_5")


def test_gguf_body_gets_the_side_head(tmp_path, monkeypatch):
    from tests.weights import test_gguf_qwen35 as Q
    g = str(tmp_path / "m.gguf")
    Q._write(g, Q._hf_qwen35(mtp=False), mtp=False)                             # a qwen35 GGUF without nextn blocks (Q4_K_M files that dropped the head)
    monkeypatch.setenv("KYOJIN_MTP_DIR", _side(str(tmp_path / "side")))
    ws = open_weights(g)
    assert ws.kind == "gguf" and ws.family == "qwen3_5" and "mtp.fc.weight" in ws
    assert "mtp.layers.0.attn.q.weight" in ws                                   # the side's HF names through the body's table (gguf_via foreign)
    assert "mtp.fc.weight" not in open_weights(g, header_only=True)              # a header-only peek never opens the side dir


def test_missing_side_dir_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("KYOJIN_MTP_DIR", str(tmp_path / "nope"))
    with pytest.raises(FileNotFoundError, match="KYOJIN_MTP_DIR"):
        open_weights(_body(str(tmp_path / "pack")), family="qwen3_5")


def test_mtp_side_dir_reads_env_then_sidecar(tmp_path, monkeypatch):
    body = _body(str(tmp_path / "pack"))
    assert S.mtp_side_dir(body) is None
    _side(os.path.join(body, "mtp"))
    assert S.mtp_side_dir(body) == os.path.join(body, "mtp")
    assert S.mtp_side_dir(os.path.join(body, "model.safetensors")) == os.path.join(body, "mtp")
