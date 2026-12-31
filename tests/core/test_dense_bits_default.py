# SPDX-License-Identifier: MIT
"""graph/block_exp.bits: one default for KYOJIN_DENSE_BITS unset on every card and stream, the override, and no sum with the trained FP8 scales."""
from types import SimpleNamespace

import pytest

from kyojin_core.graph import block_exp as BX

W = SimpleNamespace(dtype="bfloat16")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)
    monkeypatch.delenv("KYOJIN_TRAINED_FP8", raising=False)


@pytest.mark.parametrize("weight", ["bfloat16", "float16"])
@pytest.mark.parametrize("stream", ["bfloat16", "float16", "float32"])
def test_unset_is_8_for_every_weight_and_stream(weight, stream):
    assert BX.bits(SimpleNamespace(dtype=weight), stream) == 8


@pytest.mark.parametrize("bits", [8, 12, 16])
def test_the_knob_wins(bits, monkeypatch):
    monkeypatch.setenv("KYOJIN_DENSE_BITS", str(bits))
    assert BX.bits(W, "float16") == bits and BX.bits(W, "bfloat16") == bits


def test_trained_fp8_does_not_stack_by_default(monkeypatch):
    monkeypatch.setenv("KYOJIN_TRAINED_FP8", "1")
    assert BX.bits(W, "float16") == 12 and BX.bits(W, "bfloat16") == 12
    monkeypatch.setenv("KYOJIN_DENSE_BITS", "8")
    assert BX.bits(W, "float16") == 8


def test_no_card_has_its_own_default():
    pytest.importorskip("torch")
    from dataclasses import fields

    from kyojin_core.backends import torch_tables as T
    assert "dense_bits" not in {f.name for f in fields(T.DeviceTable)}
