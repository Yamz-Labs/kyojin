# SPDX-License-Identifier: MIT
"""The vocab head of a draft step in two stages. A draft is a guess the verify pass checks, so the head of a drafter needs the right best token nearly always and a
fair probability, not every logit:

  1. s = scale[v] * sum_i sign(w[v, i]) x[i], scale[v] = mean |w[v]| (glue op `sign_scores`): one bit a weight, 1/16 of a 16-bit head and 1/4.5 of its 4-bit copy;
  2. the exact fp32 product on the stored head of the rows that stand KEEP standard deviations above the mean of s (glue op `head_rescore`), s elsewhere.

On 688 hidden rows of a 95B MoE's drafter (131 072 x 3072 head, code and prose; gfx1151): every best token kept, its probability 0.0025 off, about 2 100 rows
recomputed, 0.445 ms a row. The 4-bit copy: 5.8 % of the best tokens moved, 0.030 off, 1.10 ms."""
from __future__ import annotations

from kyojin_core.graph.ops import get_ops

KEEP = 2.5
MAX_D = 4096                    # portable_sign_scores: its table fills 32 KB of group memory


class SignHead:
    """bits int32 [V / 32 rounded up, D / 32, 32] (word w of row v at [v / 32, w, v % 32]), scale fp32 [V], w = the stored 16-bit head [V, D]"""

    def __init__(self, bits, scale, w, zero):
        self.bits, self.scale, self.w, self.zero = bits, scale, w, zero

    @property
    def shape(self):
        return self.w.shape

    def first(self, n: int) -> "SignHead":
        """the first n vocabulary rows, read in place"""
        return SignHead(self.bits[:-(-n // 32)], self.scale[:n], self.w[:n], self.zero[:n])


def fits(w) -> bool:
    """a dense head the sign launch reads"""
    return len(w.shape) == 2 and w.shape[1] % 256 == 0 and w.shape[1] <= MAX_D


def make(w, chunk: int = 8192) -> SignHead:
    """the sign copy of a dense torch head [V, D]"""
    xp = get_ops("torch").xp
    V, D = w.shape
    bits = xp.zeros((-(-V // 32), D // 32, 32), dtype=xp.int32, device=w.device)
    scale = xp.empty(V, dtype=xp.float32, device=w.device)
    place = xp.ones(32, dtype=xp.int64, device=w.device) << xp.arange(32, device=w.device)
    for a in range(0, V, chunk):                                # chunk: a multiple of 32 rows
        r = w[a:a + chunk].float()
        words = ((r >= 0).reshape(len(r), D // 32, 32) * place).sum(-1)
        words = xp.where(words >= 1 << 31, words - (1 << 32), words).to(xp.int32)
        words = xp.nn.functional.pad(words, (0, 0, 0, -len(r) % 32))
        bits[a // 32:(a + chunk) // 32] = words.reshape(-1, 32, D // 32).transpose(1, 2)
        scale[a:a + chunk] = r.abs().mean(1)
    return SignHead(bits, scale, w, xp.zeros(V, dtype=xp.float32, device=w.device))


def logits(x, h: SignHead):
    """x [T, D] -> fp32 [T, V]"""
    from kyojin_core.ext.portable_glue import head_rescore, sign_scores
    s = sign_scores(h.bits, h.scale, x)
    o = get_ops("torch")
    std, mean = o.xp.std_mean(s, -1)
    return head_rescore(s, x, h.w, h.zero, o.stack([mean + KEEP * std, std], -1), 0.0)
