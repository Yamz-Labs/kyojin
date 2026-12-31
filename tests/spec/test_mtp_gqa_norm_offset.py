"""PackMTPHead norm weight offset (Qwen3.5 zero-centred RMSNorm, x * (1 + w)): the head reads it from the trunk's registered MTP layer graph
(mtp_input.weight_offset) and passes it to every norm, so a backend without a kernel row's implicit norm_bias computes the same head as the row."""
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.graph import builders  # noqa: E402
from kyojin_core.spec.heads.mtp_head import PackMTPHead, mtp_weight_offset  # noqa: E402
from tests.spec.test_mtp_gqa_drafter import CFG, D, hid, weights  # noqa: E402


class RowNormBias(TorchRef):
    """a kernel-row backend's norm rule: an unset weight_offset falls back to the model's norm_bias (blocks_exl3_gdn_kda rmsnorm eff_bias)"""
    norm_bias = 1.0

    _plain = TorchRef()                                            # the per-head recursion of TorchRef.rmsnorm must not add the bias twice

    def rmsnorm(self, x, *, eps, weight=None, weight_offset=0.0, **kw):
        return self._plain.rmsnorm(x, eps=eps, weight=weight, weight_offset=weight_offset if weight_offset else self.norm_bias, **kw)


def _registered(monkeypatch, off):
    mg = types.SimpleNamespace(config={"mtp_input": {"weight_offset": off}})
    monkeypatch.setattr(builders, "build_mtp", lambda cfg, ws: mg)


def _run(be, W):
    m = PackMTPHead(be, W, CFG)
    toks, P = torch.tensor([3, 7, 11, 5]), 4
    H = torch.cat([hid(int(toks[j]), j) for j in range(P)])
    return m.forward(toks, H, torch.arange(P), head="all")


def test_offset_comes_from_the_registered_mtp_graph(monkeypatch):
    _registered(monkeypatch, 1.0)
    assert mtp_weight_offset({"model_type": "x"}, weights(0)) == 1.0
    monkeypatch.setattr(builders, "build_mtp", lambda cfg, ws: None)
    assert mtp_weight_offset({"model_type": "x"}, weights(0)) == 0.0

    def boom(cfg, ws):
        raise KeyError("num_hidden_layers")
    monkeypatch.setattr(builders, "build_mtp", boom)
    assert mtp_weight_offset({}, weights(0)) == 0.0


def test_generic_backend_head_equals_the_row_head(monkeypatch):
    W = weights(0)
    _registered(monkeypatch, 0.0)
    lg_row0, y_row0 = _run(RowNormBias(), W)                     # before: the head passed no offset, only the row added (1 + w)
    lg_gen0, _ = _run(TorchRef(), W)
    assert not torch.allclose(lg_row0, lg_gen0, atol=1e-3)       # the generic backend computed another head
    _registered(monkeypatch, 1.0)
    lg_row, y_row = _run(RowNormBias(), W)
    lg_gen, y_gen = _run(TorchRef(), W)
    assert torch.equal(lg_row, lg_row0) and torch.equal(y_row, y_row0)     # the row head is unchanged
    assert torch.equal(lg_gen, lg_row) and torch.equal(y_gen, y_row)       # the generic head now equals it
    assert y_gen.shape[-1] == D
