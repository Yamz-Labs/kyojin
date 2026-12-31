"""DS4.1 attn.o_a: the pack stores wo_a as G EXL3 slices; the name rule maps each to `layers.{L}.attn.o_a.slice.{E}.weight` (no unmapped tensor), the Binder groups them."""
import numpy as np
from kyojin_core.weights.names import load_table


def test_rule():
    t = load_table("ds41")
    assert t.map("hf", "layers.7.attn.wo_a.slice.3") is None            # the packed linear is named with `.weight` by the exl3 reader
    assert t.map("hf", "layers.7.attn.wo_a.slice.3.weight") == "layers.7.attn.o_a.slice.3.weight"
    assert t.map("hf", "layers.7.attn.wo_a.weight") == "layers.7.attn.o_a.weight"
    assert t.map("hf", "mtp.0.attn.wo_a.slice.5.weight") == "mtp.0.attn.o_a.slice.5.weight"
