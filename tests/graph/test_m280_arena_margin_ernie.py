# SPDX-License-Identifier: MIT
"""Regression tests for m280: bounded arena margin at 32K..400K ctx and safe MTP probing on HcHybridHfWeights."""
import types

import pytest

from kyojin_core.graph.arena import margin_gib
from kyojin_core.spec.heads.mtp_gqa import pack_mtp_kind
from kyojin_core.weights.hc_hybrid_hf import HcHybridWeights


def test_margin_gib_capped_for_chunked_long_context(monkeypatch):
    monkeypatch.delenv("KYOJIN_ARENA_MARGIN_GIB", raising=False)
    assert margin_gib(2048) == pytest.approx(0.5)
    assert margin_gib(4096) == pytest.approx(0.5)
    assert margin_gib(8192) == pytest.approx(1.5)
    assert margin_gib(32768) == pytest.approx(1.5)
    assert margin_gib(65536) == pytest.approx(1.5)
    assert margin_gib(400000) == pytest.approx(1.5)
    monkeypatch.setenv("KYOJIN_ARENA_MARGIN_GIB", "2.25")
    assert margin_gib(400000) == pytest.approx(2.25)


def test_hc_hybrid_hf_and_pack_mtp_kind_probe_without_crashing():
    w = HcHybridWeights.__new__(HcHybridWeights)
    w.cache = {}
    w.ratios = [0, 0]
    w.src = types.SimpleNamespace(map={})
    w.cfg = {}
    w.keep_native = False
    with pytest.raises(KeyError):
        w("mtp.fc.weight")
    with pytest.raises(KeyError):
        w("layers.2.mtp.eh_proj.weight")
    g = types.SimpleNamespace(config={"num_hidden_layers": 2})
    assert pack_mtp_kind(g, w) is None
