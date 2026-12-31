# SPDX-License-Identifier: MIT
"""mtp_eh_proj.st, the unquantized input projection a pack may ship: loaded by the common MTP head (MTPHead, which PackMTPHead extends) whatever
built it, logged once; never a failure on weights that are not tensors."""
from __future__ import annotations

import os
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec.heads import mtp_head
from kyojin_core.spec.heads.mtp_head import PackMTPHead
from tests.weights.foreign_synth import write_safetensors

_CFG = {
    "num_hidden_layers": 1,
    "rms_norm_eps": 1e-6,
    "hidden_size": 4,
    "vocab_size": 4,
    "num_attention_heads": 1,
    "kv_lora_rank": 2,
    "qk_nope_head_dim": 2,
    "qk_rope_head_dim": 2,
    "v_head_dim": 2,
    "n_routed_experts": 2,
    "num_experts_per_tok": 1,
}

_REQ_NAMES = (
    "layers.1.mtp.enorm.weight",
    "layers.1.mtp.hnorm.weight",
    "layers.1.mtp.shared_head_norm.weight",
    "embed.weight",
    "head.weight",
    "layers.1.attn_norm.weight",
    "layers.1.ffn_norm.weight",
    "layers.1.attn.q_a.weight",
    "layers.1.attn.q_a_norm.weight",
    "layers.1.attn.q_b.weight",
    "layers.1.attn.kv_a.weight",
    "layers.1.attn.kv_a_norm.weight",
    "layers.1.attn.kv_b.weight",
    "layers.1.attn.o.weight",
    "layers.1.moe.router.weight",
    "layers.1.moe.experts.gate.weight",
    "layers.1.moe.experts.up.weight",
    "layers.1.moe.experts.down.weight",
)


def _make_W(tmp_path, dummy):
    class _LazyW:
        def __init__(self, path):
            self.loc = (str(path),)

    eh = _LazyW(tmp_path / "model-00001.safetensors")

    def W(name: str):
        if name.endswith(".mtp.eh_proj.weight"):
            return eh
        return dummy if name in _REQ_NAMES else None

    return W


def test_eh_sidecar_no_enorm_keyerror_without_torch(tmp_path):
    """Even with a sidecar present and a non-torch weight (no .device), _eh_sidecar must not raise KeyError('e_norm')."""
    (tmp_path / "mtp_eh_proj.st").write_bytes(b"placeholder")
    head = PackMTPHead(be=None, W=_make_W(tmp_path, object()), cfg=_CFG, kind="mla_moe")
    assert head.w["enorm"] is not None


def test_eh_sidecar_loads_fp16_tensor_with_torch(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    safetensors_torch.save_file({"model.layers.1.eh_proj.weight": torch.ones(4, 8, dtype=torch.float16)}, str(tmp_path / "mtp_eh_proj.st"))
    head = PackMTPHead(be=None, W=_make_W(tmp_path, torch.zeros(4, 4, dtype=torch.float16)), cfg=_CFG, kind="mla_moe")
    assert isinstance(head.w["fc"], torch.Tensor)
    assert head.w["fc"].shape == (4, 8)
    assert head.w["fc"].dtype == torch.float16


# ---------------------------------------------------------------- the common head (both backends bind through MTPHead)
def _sidecar(folder, cols=8, value=0.5):
    """a tiny mtp_eh_proj.st with a BF16 [4, cols] projection, written without any framework"""
    half = np.full((4, cols), value, np.float16).astype(np.float32)
    bits = (half.view(np.uint32) >> 16).astype(np.uint16)
    write_safetensors(str(folder / "mtp_eh_proj.st"), {"model.layers.1.eh_proj.weight": ("BF16", (4, cols), bits)})


def _common_head(monkeypatch, tmp_path, **kw):
    """mtp_layer_head of a trunk's registered MTP layer graph; its weights are plain tensors (no file location, as bound arrays)"""
    torch = pytest.importorskip("torch")
    io = {"embed": "embed.weight", "enorm": "e.weight", "hnorm": "h.weight", "fc": "fc.weight", "head": "head.weight",
          "eps": 1e-6, "vocab": 6}
    g = types.SimpleNamespace(weight_names=lambda optional=False: set(), outputs=("hidden",), config={"mtp_input": io})
    monkeypatch.setattr(mtp_head, "mtp_graph", lambda cfg, W: g)
    w = {"embed.weight": torch.zeros(6, 4), "e.weight": torch.zeros(4), "h.weight": torch.zeros(4), "fc.weight": torch.zeros(4, 8),
         "head.weight": torch.zeros(6, 4)}
    return mtp_head.mtp_layer_head("torch", {}, None, w.get, **kw), w, torch


def test_the_common_head_loads_the_sidecar_of_the_pack_folder_and_says_so_once(monkeypatch, tmp_path, capsys):
    _sidecar(tmp_path)
    head, _, torch = _common_head(monkeypatch, tmp_path, dirs=(None, str(tmp_path)))
    assert head.w["fc"].dtype == torch.float16 and torch.equal(head.w["fc"], torch.full((4, 8), 0.5, dtype=torch.float16))
    assert capsys.readouterr().err == "[kyojin] spec: MTP projection loaded from mtp_eh_proj.st (4x8 fp16)\n"
    again, _, _ = _common_head(monkeypatch, tmp_path, dirs=(str(tmp_path),))
    assert again.w["fc"] is head.w["fc"] and capsys.readouterr().err == ""                # one copy for every head of the file
    _sidecar(tmp_path, value=0.25)
    os.utime(tmp_path / "mtp_eh_proj.st", ns=(1, 1))                                       # another version of the file is read again
    new, _, _ = _common_head(monkeypatch, tmp_path, dirs=(str(tmp_path),))
    assert torch.equal(new.w["fc"], torch.full((4, 8), 0.25, dtype=torch.float16)) and torch.equal(head.w["fc"], torch.full((4, 8), 0.5, dtype=torch.float16))


def test_a_pack_without_the_sidecar_keeps_its_projection_silently(monkeypatch, tmp_path, capsys):
    head, w, _ = _common_head(monkeypatch, tmp_path, dirs=(str(tmp_path),))
    assert head.w["fc"] is w["fc.weight"] and capsys.readouterr().err == ""


def test_a_sidecar_of_another_shape_is_named_and_left_out(monkeypatch, tmp_path, capsys):
    _sidecar(tmp_path, cols=6)
    head, w, _ = _common_head(monkeypatch, tmp_path, dirs=(str(tmp_path),))
    assert head.w["fc"] is w["fc.weight"]
    assert "mtp_eh_proj.st (4x6) does not fit this MTP head" in capsys.readouterr().err


def test_the_folder_is_found_through_the_weight_source_when_the_bound_matrix_has_no_location(tmp_path):
    stored = types.SimpleNamespace(loc=None, parts={"trellis": types.SimpleNamespace(loc=(str(tmp_path / "model-00001.safetensors"), 0))})

    class Ws(dict):
        pass
    W = lambda name: object()                                                 # noqa: E731  (a densified handle)
    W.ws = Ws({"fc.weight": stored})
    W.ws.get = lambda name: stored
    assert mtp_head.eh_sidecar_path((), W, "fc.weight") is None
    _sidecar(tmp_path)
    assert mtp_head.eh_sidecar_path((), W, "fc.weight") == str(tmp_path / "mtp_eh_proj.st")
