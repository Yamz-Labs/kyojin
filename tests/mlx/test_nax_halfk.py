"""metal_nax (M5 matmul2d MoE GEMM) decode layout for half-integer K, CPU only.

The lane decode that `metal_nax._tile_loads` / `_tile_decode_w` / `b0_line` generate is evaluated in Python for every lane (G, nb) of random tiles and must read
the exact bits of kyojin_core/graph/exl3_layout.py (integer K as the regression control). The full kernel sources of a HalfK stack are built and checked
for stray float literals / balanced braces (no GPU compile here).
"""
import re

import numpy as np
import pytest

pytest.importorskip("mlx")
from kyojin_core.ext.mlx import metal_nax as NX
from kyojin_core.graph import exl3_layout as FR
from kyojin_core.ref.exl3_k import HalfK, k_of_k2

K2S = [4, 6, 8, 3, 5, 7, 9, 11]


def _extract_bits(x, off, n):
    return (x >> off) & ((1 << n) - 1)


def _insert_bits(base, ins, off, n):
    m = ((1 << n) - 1) << off
    return (base & ~m) | ((ins << off) & m)


def _py(e: str) -> str:
    e = re.sub(r"\b(0x[0-9a-fA-F]+|\d+)u\b", r"\1", e)
    return re.sub(r"\(([^()]*(?:\([^()]*\))?[^()]*)\) \? (\S+) : (\S+)", r"(\2 if \1 else \3)", e)


def _run(lines, env):
    """the generated uint statements, one by one, with 32-bit wraparound"""
    text = "\n".join(re.sub(r"//.*", "", ln) for ln in lines).replace("{", ";").replace("}", ";")
    for st in filter(None, (x.strip() for x in text.split(";"))):
        m = re.match(r"if \((.*)\) (\w+) -= (\d+)u?$", st)
        if m:
            if eval(_py(m.group(1)), env):
                env[m.group(2)] -= int(m.group(3))
            continue
        if st.startswith("const device") or re.match(r"uint \w+\[\d+\](, |$)", st):
            continue
        st = re.sub(r"^(?:const )?uint ", "", st)
        for part in re.split(r", (?=\w+ = )", st):
            name, rest = part.split(" = ", 1)
            val = eval(_py(rest).replace("dec_id(", "("), env) & 0xffffffff
            m = re.match(r"(\w+)\[(\d+)\]$", name)
            if m:
                env[m.group(1)][int(m.group(2))] = val
            else:
                env[name] = val


@pytest.mark.parametrize("k2", K2S)
def test_lane_decode_matches_reference_layout(k2):
    K = k_of_k2(k2)
    starts, L, _ = FR.tile_layout(float(K))
    assert L == NX.tile_bits(K) and NX.tile_words(K) == 4 * k2
    rng = np.random.default_rng(k2)
    words = [int(x) for x in rng.integers(-32768, 32768, size=8 * k2, dtype=np.int16).view(np.uint32)]
    bits = "".join(format(w, "032b") for w in words)
    ref = lambda p: int(bits[int(starts[p]) % L:][:16].ljust(16, "0") if int(starts[p]) % L + 16 <= L else bits[int(starts[p]) % L:] + bits[:int(starts[p]) % L + 16 - L], 2)
    b0 = re.sub(r"^uint ", "", NX.b0_line(K).split(";")[0])
    for nb in range(8):
        for G in range(4):
            env = {"G": G, "nb": nb, "tp": words, "dst": [None] * 8, "cw": [0] * 6, "extract_bits": _extract_bits, "insert_bits": _insert_bits}
            env["B0"] = eval(_py(b0.split(" = ", 1)[1]), env)
            env["B0"] -= L if env["B0"] >= L else 0
            _run([*NX._chunk_consts(K), *NX._tile_loads(K, "tp", "cw"), *NX._tile_decode_w(K, "id", "cw", "dst")], env)
            assert env["dst"] == [ref(32 * nb + 8 * G + i) for i in range(8)], (k2, nb, G)


@pytest.mark.parametrize("k2", [3, 5, 7])
def test_halfk_kernel_sources_build(k2):
    K = HalfK(k2 / 2)
    assert isinstance(K, HalfK)
    for kw in (dict(), dict(nproj=2), dict(ws=8, nmb=1)):
        src = NX.coop_source((K,), "mul1r2", 32, **{"nmb": 2, "bns": 32, "bks": 32, **kw})
        assert f"K == {K.code}u" in src and src.count("{") == src.count("}")
        assert not re.search(r"\d\.\d+u\b|\de[+-]?\d+u\b", src), "float literal in an integer index"


def test_a_chunk_of_at_most_64_bits_loads_two_words():
    assert [NX.chunk_words(k) for k in range(1, 9)] == [2, 2, 2, 2, 3, 3, 3, 2]
