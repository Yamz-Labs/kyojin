"""The four-pair trellis decode of the EXL3 decode kernels (ext/csrc/quant/exl3_quad.cuh, quad_decode): its split product is the 32-bit product of the
one-pair form for every 16-bit state and every codebook, whatever the upper half of the window holds (CPU, constants read from the source)."""
import re
from pathlib import Path

import numpy as np
import pytest

QUANT = Path(__file__).resolve().parents[2] / "kyojin_core/ext/csrc/quant"
SRC = (QUANT / "exl3_quad.cuh").read_text()
CONST = SRC[SRC.index("DecConst dec_const()"):SRC.index("void quad_decode(")]
TILES = (QUANT / "exl3_dq.cuh").read_text()              # the prompt tiles: the same constants as plain values


def _smov(field: str) -> list:
    return [int(v, 0) for v in re.findall(r's_mov_b32 %0, (\w+)" : "=s"\(c\.' + field + r"\)", CONST)]


@pytest.mark.parametrize("book, mul, add, hi", [("mul1", 0x83DCD12D, 0, 0x83DC0000), ("3inst", 89226354, 64248484, 0x05510000), ("mcg", 0xCBAC1FED, 0, 0xCBAC0000)])
def test_split_product_is_the_32_bit_product(book, mul, add, hi):
    assert mul in _smov("mul") and hi in _smov("mulhi") and (not add or add in _smov("sadacc"))
    assert hi == mul & 0xFFFF0000
    tiles = [[int(v.strip().rstrip("u"), 0) for v in c.split(",")] for c in re.findall(r"DecConst\{([^}]*)\}", TILES)]
    assert len(tiles) == 3 and [c for c in tiles if c[0] == mul and c[4] == hi and (book == "mul1" or c[1] == add)]
    w = np.arange(1 << 16, dtype=np.uint64)
    for upper in (0, 0xFFFF, 0x5A5A):
        x = (w | upper << 16) & 0xFFFF                                             # both instructions read the low half only
        high = ((x * (hi >> 16) + (add >> 16)) & 0xFFFF) << 16 | (add & 0xFFFF)    # v_pk_mad_u16 (v_pk_mul_lo_u16 when nothing is added)
        assert np.array_equal((x * (mul & 0xFFFF) + high) & 0xFFFFFFFF, (w * mul + add) & 0xFFFFFFFF)


def test_every_state_and_pair_is_decoded_once():
    body = SRC[SRC.index("void quad_decode("):SRC.index("} // namespace exl3dec")]
    mul1, fp16 = body.split("    else\n", 1)
    for block, first in ((mul1, "v_pk_mul_lo_u16"), (fp16, "v_pk_mad_u16")):
        for op in (first, "v_mad_u32_u16"):
            assert re.findall(op + r" %(\d+), %(\d+),", block) == [(str(4 + i), str(12 + i)) for i in range(8)]
    assert re.findall(r"v_sad_hi_u8 %(\d+), %(\d+), 0, %(\d+)", mul1) == [(str(j), str(5 + 2 * j), str(4 + 2 * j)) for j in range(4)]
    assert re.findall(r"v_add_f16_e64 %(\d+)\.(\w), %(\d+)\.l, %(\d+)\.h", fp16) == \
        [(str(j), "l", str(4 + 2 * j), str(4 + 2 * j)) for j in range(4)] + [(str(j), "h", str(5 + 2 * j), str(5 + 2 * j)) for j in range(4)]
