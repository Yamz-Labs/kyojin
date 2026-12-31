# SPDX-License-Identifier: MIT
"""A dense matrix of bf16 values read as 12.25 or 11.25 bits a weight by the decode rows, once for every card: which matrices, when the copy fits, the code.
At few rows the memory sets the time, and the 8 exponent bits of a bf16 weight hold about 3 bits of information inside 32 neighbours. A unit of 32 weights is
its largest exponent (1 byte) and 32 codes of 12 bits (sign, 4 exponent bits, 7 mantissa bits): the code is the fp16 number s 0eeee mmmmmmm000 in units of the
largest exponent. Exponents down to max - 14 are exact; below, the number is an fp16 subnormal, off by less than 2^-21 of the unit's largest power of two, the
size of the rounding of the fp32 sum. Real packs: 0.005 % of the weights are cut. The sum order is not the 16-bit route's, so greedy text may part at a near
tie: forced decode of a 95B MoE on Metal, KL(16-bit || this) 2.2e-3 nats, 8 of 240 top-1 moved; the 16-bit route with its columns permuted (the same exact
product) 1.9e-3, 7 of 240.
With 3 exponent bits (11 bits a code) the weights down to max - 6 are exact and 2 % are cut, off by less than 2^-13 of that power of two: a product of the same
pack moves by 2e-5 of its size, 80 times less than its own rounding to bf16 (1.7e-3).
With 8 bits a code (8.25 a weight) the code is an integer in -127..127 and the byte of the unit its step: 4 exponent and 4 mantissa bits under the matrix's
largest, rounded up, so no weight is clipped. It is an approximation: a weight of a real pack moves by 0.6 % (the E4M3 bytes some packs were trained with: 2.8 %).
The kernels: ext/mlx/gemv_b8 (Metal, 8.25), gemv_bx (Metal, 11.25), backends/block_exp_triton (CUDA, ROCm, 8.25 and 12.25), rocm/kernels/wd_mm (ROCm, 8.25, the
9 to 64 rows of a batched step)."""
from __future__ import annotations

import os

from kyojin_core.ext.mlx import flags as _flags

UNIT = 32
FILL = 0.6                          # share of the device memory the model and its copies may take: the copy is speed, not needed to serve
HEADROOM = 16 << 30                 # a large memory can be past FILL with room to spare: a caller that passes `keep_free(total)` also takes a copy leaving that much free
SHARE = 6                           # ... at most 1 / SHARE of the memory (96 GiB and more: HEADROOM; a 24 GiB card: 4 GiB)
KV_PLANNED = 0                      # bytes the KV of this server may grow to (server/fit.kv_fits); 0 = no plan made


def bits(w, stream) -> int:
    """8 (integer codes) | 12 (the near lossless floats: 12.25 bits a weight on the torch cards, 11.25 on Metal) | 16 (no copy, the stored bytes) for the product of
    rows of dtype `stream` by w. KYOJIN_DENSE_BITS forces one. Unset: 8, one rule for every card, weight and stream (a card's DeviceTable only says where the copy
    is fast, `takes`); 12 with KYOJIN_TRAINED_FP8=1: two approximations are not added up unasked. A case that needs another default is named here, by the dtypes
    or the structure of the product.
    Against the same sums in another order, every large matrix in 8.25 bits:
      a 95B MoE on a bf16 stream, 64 texts of 512 tokens (prose, code): KL 1.9e-3 for 1.8e-3, text loss +0.0007 +- 0.0004 of 1.94. 7 bits KL 3.0e-3, 6 bits 6.4e-3,
      4 bits 6.9e-2 and perplexity +5.9 %;
      the same MoE on an fp16 stream, 64 texts of 512 tokens: KL 1.6e-3 for 0.6e-3 (2.6 times, 95 % within 2.35 .. 2.9), text loss +0.0012 +- 0.0003;
      served on ROCm (fp16 stream), 24 texts of 128 forced tokens after 512, against exact 16-bit: top token changed 1.53 % (12 bits: 0.94 %), text loss +0.0001 +- 0.0010
      of 1.99;
      a hybrid on an fp16 stream (Metal), 24 texts of 128 forced tokens after 512, against exact 16-bit: top token changed 1.53 % (11.25 bits: 1.27 %), KL 2.6e-3
      (1.4e-3), text loss -0.0001 +- 0.0017 of 1.58"""
    v = os.environ.get("KYOJIN_DENSE_BITS")
    if not v:
        v = "12" if _flags.value("trained_fp8") == "1" else "8"
    if v not in ("8", "12", "16"):
        raise ValueError(f"KYOJIN_DENSE_BITS={v}: 8, 12 or 16")
    return int(v)


def takes(rows: int, limits: tuple, w) -> bool:
    """`rows` decode rows by the 16-bit w [N, K]: whole unit pairs, within the card's measured limits = (most rows, least bytes in 16 bits)"""
    N, K = w.shape
    return 1 <= rows <= limits[0] and K % (2 * UNIT) == 0 and N * K * 2 >= limits[1]


def keep_free(total: int | None = None) -> int | None:
    """the bytes a copy past FILL must leave free of `total` (None / unknown: of a large memory): HEADROOM scaled to the memory, more where the planned KV would
    take over half of it"""
    if HEADROOM is None:
        return None
    room = min(HEADROOM, total // SHARE) if total else HEADROOM
    return max(room, KV_PLANNED + room // 2)


def fits(used: int, total: int, w, exp_bits: int = 4, headroom: int | None = None) -> bool:
    """exp_bits 0: the 8-bit integers. headroom: also true while the copy leaves at least that many bytes of `total` free (what is not allocated yet: the
    growth of the KV stores, the prompt transients; `used` counts every weight of the model, loaded or not)"""
    need = used + w.shape[0] * w.shape[1] * (33 + 4 * exp_bits) // 32
    return need <= FILL * total or headroom is not None and total - need >= headroom


def codes(xp, bits, exp_bits: int = 4):
    """bits: the bf16 patterns [N, K] as int32 -> (codes int32 [N, K]: sign << (7 + exp_bits) | exponent << 7 | mantissa, largest exponents int32 [N, K / 32]).
    The largest exponent of a unit has the largest field value, 2^exp_bits - 1; field 0 holds the numbers below the exact range"""
    N, K = bits.shape
    s, e, m, F = (bits >> 15) & 1, (bits >> 7) & 255, bits & 127, (1 << exp_bits) - 1
    units = e.reshape(N, K // UNIT, UNIT)
    top = xp.clip(xp.amax(units, -1) if hasattr(xp, "amax") else xp.max(units, -1), 16, 255)
    d = (top[..., None] - units).reshape(N, K)
    cut = xp.clip(xp.where(e > 0, 128 + m, 0 * m) >> xp.clip(d - (F - 1), 0, 31), 0, 127)
    return (s << (7 + exp_bits)) | xp.where((d <= F - 1) & (e > 0), ((F - d) << 7) | m, cut), top


def steps(xp, top, most):
    """integer codes: top = the fp32 patterns (int32) of each unit's largest |weight| / 127, most = the largest of them -> (step codes int32 in 0..255, base):
    the step of a unit is the fp32 pattern (code + base) << 19, never under top (a unit under 2^-15 of the largest gets the smallest step, a coarse one for it)"""
    base = ((most + 0x7FFFF) >> 19) - 255
    return xp.clip(((top + 0x7FFFF) >> 19) - base, 0, 255), base
