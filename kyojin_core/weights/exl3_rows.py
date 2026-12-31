"""EXL3 trellis rows: a token-embedding table stored as rings (exllamav3 `embed_tokens.trellis` [rows, words] int16 + `embed_tokens.signs` [groups, 256]).

A row is zero-padded to `groups * 256` values and split into 256-wide groups, one ring each, back to back. A ring is a tail-biting trellis over the
mul1 codebook plus a fp16 scale: word 0 holds the scale's bits, words 1.. hold the 256 * K bit stream where bits [i*K, (i+1)*K) are the low K bits
of position i's 16-bit state; the state's higher bits are the symbols of the preceding positions (mod 256). A group decodes as

    group = signs[g] * hadamard(mul1(states) * scale)        (orthonormal Walsh-Hadamard, butterfly order)

Rows are decoded only when read (DeviceRows on a device, gguf_common.RowTable from the file): the table is never expanded whole."""
from __future__ import annotations

GROUP = 256


def ring_bits(words_per_ring: int, dim: int = GROUP) -> int:
    """K, the bits per value, of a ring of `words_per_ring` int16 words over `dim` values (1 scale word + dim * K / 16 stream words)."""
    k, r = divmod((words_per_ring - 1) * 16, dim)
    if r or k < 1 or k > 16:
        raise ValueError(f"not a trellis ring: {words_per_ring} words for {dim} values")
    return k
