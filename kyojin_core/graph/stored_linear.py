# SPDX-License-Identifier: MIT
"""One linear layer on a weight kept as stored, for every format and backend: rows view -> the sibling group's product or its own -> launch on the stored
bytes, or decode by row tiles + matmul -> dtype, bias, the caller's axes. A backend supplies the launches; no array library here."""
from __future__ import annotations

import weakref
from kyojin_core import arrays


class SharedInput:
    """what sibling linears derive from one input (its fp16 cast, a permuted copy): made once, dropped when another input comes. The input is held, so its
    identity (address, storage pointer) cannot be reused while its entries live."""
    __slots__ = ("sig", "x", "made", "on", "__weakref__")
    every = weakref.WeakSet()                              # for drop_all

    def __init__(self):
        self.sig, self.x, self.made, self.on = None, None, {}, False
        self.every.add(self)

    @classmethod
    def drop_all(cls):
        """let every input and what was made from it go: for a pass whose tensors must not outlive it (a captured step in a shared graph pool)"""
        for one in cls.every:
            one.sig, one.x, one.made = None, None, {}

    def open(self, x, sig=None):
        """x is the current input: `sig` (content signature) decides, without one the object itself"""
        if (self.x is not x) if sig is None else (self.sig != sig):
            self.sig, self.x, self.made = sig, x, {}
        return self

    def get(self, key, make):
        v = self.made.get(key)
        if v is None:
            v = self.made[key] = make()
        return v


def decoded_product(m, rows, ranges) -> list:
    """rows @ W.T on transient decoded weights, one matmul per output range: `m.decoder(rows)` -> product(lo, hi); `m.collect` keeps or joins the parts"""
    product = m.decoder(rows)
    if len(ranges) == 1:
        return [product(*ranges[0])]
    return m.collect((product(lo, hi) for lo, hi in ranges), rows, ranges)


def stream_linear(be, y, w, rows):
    """the last product of a block fed `rows`: on the 16-bit residual stream its own store rounds the fp32 sums to it (the cast graph/exec would launch
    after the block, same bits); else linear(). graph/batch launches no such cast: N sessions kept fp32 up to the next add, they now round as one does"""
    if arrays.of(rows).is_fp16(rows) and hasattr(be, "linear_cast"):
        return be.linear_cast(y, weight=w, out_dtype=rows.dtype)
    return be.linear(y, weight=w)


def gated_mlp(x, gate, up, down, linear, act, whole=None, last=None):
    """down(act(gate x, up x)) over `linear(rows, weight)`; gate None = act(None, up x). whole() = the MLP on launches that compute the activation while
    the down product stages its input, or None where they do not serve these rows. last(rows, weight): the down product, default `linear`"""
    y = None if whole is None else whole()
    if y is not None:
        return y
    g = None if gate is None else linear(x, gate)
    return (last or linear)(act(g, linear(x, up)), down)


class StoredLinear:
    """Port: `out_features`, `own(v)` = this weight's product, `cast`, `view_as`; optional `in_view(x)`, `group_of(v)` -> (StackGroup, key) and
    `stack(entry, v)` = the launch of that group."""
    __slots__ = ()

    def in_view(self, x):
        return x

    def group_of(self, v):
        return None

    def forward(self, x, dtype, bias=None):
        """bias: an array, or a function of the output giving one"""
        v = self.in_view(x)
        g = self.group_of(v)
        y = self.own(v) if g is None else g[0].take(g[1], v, self.stack)
        if y.dtype != dtype:
            y = self.cast(y, dtype)
        if bias is not None:
            y = y + (bias(y) if callable(bias) else bias)
        return self.view_as(y, (*x.shape[:-1], self.out_features))
