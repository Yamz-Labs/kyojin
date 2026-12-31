# SPDX-License-Identifier: MIT
"""The output head in two stages, for callers that read only the top of each row (greedy decode, verify rows, drafts, min-p draws), one policy on every backend:

  1. s = x . w4: the whole vocab through the backend's own linear on a 4-bit copy of a 16-bit head, or (torch cards) of a head stored above 4.5 bits;
  2. the exact fp32 product of every vocab row the copy cannot rule out (glue op `head_rescore`; a stored head: fp4_rows.rescore on its rows), s elsewhere.

A row v is ruled out when s + e < max(s - e) - W, e = err[v] |x| + rel |s|, err[v] = SIGMAS * |w[v] - w4[v]| / sqrt(D): a margin of SIGMAS standard deviations of the
copy's logit error, not a proof (the strict Cauchy-Schwarz bound, sqrt(D) deviations, rules nothing out). KYOJIN_HEAD_SCREEN forces it;
unset, the op table of the device decides (HEAD_SCREEN: on where every measured cell kept its tokens and its speed).
W = 0 for a caller that reads the best token. A top-k draw also needs the k best: the floor drops to the k-th best s - e, so the whole law lives on exact
logits (torch cards only). A min-p draw at top_p 1 can only take a token within T ln(1 / min_p) of the best logit: with W at least that, every
such token has its exact logit and every other one stays below the cut, so the law after min-p is the full head's (spec/sampler.pick_window).
There is no fixed row count: a flat distribution recomputes more rows, up to the full head. The full logits (other sampling, logprobs, grammar, penalties) never
come here: a caller asks for the screened row with `head_pick`, everything else gets the full head."""
from __future__ import annotations

import sys

from kyojin_core import device, settings
from kyojin_core.graph.ops import get_ops
from kyojin_core.spec.sampler import _kth
from kyojin_core.spec.state_iface import head_topk, head_window, in_head_pick

SIGMAS = 8.0
ACT_ERR = 0.02            # relative error of the 8-bit activations a 4-bit linear may read, per row norm
REL = 2.0 ** -10          # rounding of the screen's fp16 logits
MIN_VOCAB, GROUP = 32768, 256


def _table():
    """the op table of the device (the torch servers install no device)"""
    dev = device.installed()
    return getattr(dev, "ops", None) if dev is not None else get_ops("torch") if "torch" in sys.modules else None


def max_rows() -> int:
    """the hidden rows of a pass up to which the screen beats the full head, as the op table of the device measured it"""
    return int(getattr(_table(), "HEAD_SCREEN_ROWS", 8))


def wanted() -> bool:
    if not in_head_pick():
        return False
    on = settings.get("KYOJIN_HEAD_SCREEN")
    if on is None:                                        # unset: what the op table of the device measured
        on = getattr(_table(), "HEAD_SCREEN", False)
    if on and head_topk():                                # a top-k need: only where the k-th value costs less than what the screen saves
        return bool(getattr(get_ops("torch") if "torch" in sys.modules else None, "HEAD_SCREEN_TOPK", False))
    return bool(on)


def key() -> tuple:
    """what a program captured now adds to its key: one with a screened head never serves full logits, nor a wider window than its own"""
    if not wanted():
        return ()
    w, k = head_window(), head_topk()
    if k:
        return (("head_pick", w, k),)
    return (("head_pick", w),) if w else (("head_pick",),)


def eligible(c, floats) -> bool:
    """a plain 16-bit [vocab, D] head of a large vocab, 1..max_rows() hidden rows (a packed head may have no dtype, and an mlx Dtype == None raises)"""
    w, x = c.weight, c.x
    dt = getattr(w, "dtype", None)
    if dt is None or dt not in floats or len(w.shape) != 2 or len(x.shape) < 1:
        return False
    rows = 1
    for n in x.shape[:-1]:
        rows *= int(n)
    return int(w.shape[0]) >= c.vocab >= MIN_VOCAB and int(w.shape[1]) == int(x.shape[-1]) and w.shape[1] % GROUP == 0 and 1 <= rows <= max_rows()


def row_err(o, enorm, wnorm, D: int):
    """err [V]: the margin per unit of |x|, from the copy's row errors and the row norms"""
    return o.sqrt(enorm * enorm + (ACT_ERR * wnorm) * (ACT_ERR * wnorm)) * (SIGMAS / float(D) ** 0.5)


def limits(o, s, x, err, ulp: float = 0.0):
    """lim [T, 2] = (floor, |x|). ulp: relative spacing of the logits the full head returns; rows that could round to the same value are kept too"""
    xf = o.cast(x, "float32")
    xn = o.sqrt((xf * xf).sum(-1))
    a = abs(s)
    low = s - err[None] * xn[:, None] - REL * a
    top = getattr(low, "amax", low.max)(-1)
    w = head_window()
    floor = top - w - ulp * (abs(top) + w)
    if head_topk():                     # the k-th best lower bound is at most the k-th best logit: every one of the k best stays
        kth = _kth(o.xp, low, head_topk())[:, 0]
        kth = kth - ulp * abs(kth)
        floor = o.where(kth < floor, kth, floor)
    return o.stack([floor, xn], -1)


def screened(port, c):
    """[..., vocab] fp32 logits whose argmax is the full head's, or None: the full head serves the call"""
    if not wanted():
        return None
    copy = port.screen_copy(c)
    if copy is None:
        return None
    handle, err = copy
    o = get_ops(port.OPS)
    x = port.screen_rows(c).reshape(-1, c.x.shape[-1])
    s = o.cast(port.screen_product(x, handle), "float32")
    y = port.rescore(s, x, port.screen_weight(c)[:c.vocab], err, limits(o, s, x, err, port.SCREEN_ULP), REL)
    return None if y is None else port.screen_round(c, y).reshape(*c.x.shape[:-1], c.vocab)
