# SPDX-License-Identifier: MIT
"""The ops that are one product to fp32 logits plus an epilogue (output head, MoE router), written once for every backend: one launch that does it all,
else the logits then the epilogue, else the reference op. A backend supplies the launches and says when each serves a call."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kyojin_core.graph.block_math import head_logits
from kyojin_core.graph.moe_block import is_multi, route
from kyojin_core.graph.ops import get_ops


def behind(be, name: str, fn):
    """the method `name` that `fn` overrides in the class chain of `be` (super() for a method built outside a class body), looked up when called"""
    def call(*a, **k):
        owner = next(t for t in type(be).__mro__ if vars(t).get(name) is fn)
        return getattr(super(owner, be), name)(*a, **k)
    return call


def head_rows(be, x):
    """prefill whose taps need every row: the head sees the last row only (no [T, vocab] buffer)"""
    from kyojin_core.spec.state_iface import in_head_last
    return x[..., -1:, :] if x.ndim >= 2 and x.shape[-2] > 1 and (getattr(be, "head_last", False) or in_head_last()) else x


class LogitsOp:
    """Port of one op on one backend. whole / logits / epilogue return None to decline; a port whose logits can decline has a reference (`ref` = that op)."""
    OPS = ""                                                  # name of the array ops (graph/ops.get_ops)

    def __init__(self, be, ref: Any = None):
        self.be, self.ref = be, ref

    def whole(self, c):
        return None

    def logits(self, c):
        raise NotImplementedError

    def epilogue(self, c, lg):
        return None

    def shared(self, c, lg):
        raise NotImplementedError

    def reference(self, c):
        return self.ref(c.x, **c.kw())

    def run(self, c):
        y = self.whole(c)
        if y is not None:
            return y
        lg = self.logits(c)
        if lg is None:
            return self.reference(c)
        y = self.epilogue(c, lg)
        return self.shared(c, lg) if y is None else y


@dataclass
class HeadCall:
    x: Any
    vocab: int
    softcap: Any
    weight: Any
    mult: float = 1.0

    def kw(self) -> dict:
        return dict(vocab=self.vocab, softcap=self.softcap, weight=self.weight, mult=self.mult)


class HeadOp(LogitsOp):
    """Port: `stored(c)` = the weight is kept as stored and its logits are the backend's own linear on it (`product`), read in fp32 (`wide`);
    any other weight goes to `dense`"""

    def stored(self, c) -> bool:
        return False

    def product(self, c):
        return self.be.linear(c.x, weight=c.weight)

    def wide(self, lg):
        return get_ops(self.OPS).cast(lg, "float32")

    def dense(self, c):
        return None

    def logits(self, c):
        return self.wide(self.product(c))[..., :c.vocab] if self.stored(c) else self.dense(c)

    # the two-stage head (graph/head_screen.py): a port that keeps a 4-bit copy of a dense head returns (its handle, err [V]) and rescores its rows
    SCREEN_ULP = 0.0                                          # relative spacing of the logits its full head returns (0: fp32)

    def screen_weight(self, c):
        """the dense head weight as an array of the device (a port that is handed something else resolves it)"""
        return c.weight

    def screen_copy(self, c):
        return None

    def screen_rows(self, c):
        return c.x

    def screen_round(self, c, lg):
        return lg

    def run(self, c):
        from kyojin_core.graph.head_screen import screened
        lg = screened(self, c)
        return super().run(c) if lg is None else self.shared(c, lg)

    def shared(self, c, lg):
        return head_logits(get_ops(self.OPS), lg, c.softcap, c.mult)


@dataclass
class RouteCall:
    x: Any
    top_k: int
    score: Any
    norm: bool
    scale: Any
    router: Any
    bias: Any = None
    eps: float = 1e-20
    n_routers: int = 1

    @property
    def multi(self) -> bool:
        return is_multi(self.n_routers, self.score, self.scale)

    def kw(self) -> dict:
        return dict(top_k=self.top_k, score=self.score, norm=self.norm, scale=self.scale, router=self.router, bias=self.bias, eps=self.eps,
                    n_routers=self.n_routers)


class RouteOp(LogitsOp):
    def shared(self, c, lg):
        return route(get_ops(self.OPS), lg, top_k=c.top_k, score=c.score, norm=c.norm, scale=c.scale, bias=c.bias, eps=c.eps,
                     n_routers=c.n_routers, multi=c.multi)


def head_entry(port):
    """the `lm_head` block of a backend over its port; the port's reference is the op this one overrides"""
    def lm_head(self, x, *, vocab, softcap, weight, mult=1.0):
        if not get_ops(port.OPS).TRACES:                        # a compiled pass keeps its row count: the flag is not one of its inputs
            x = head_rows(self, x)
        return port(self, behind(self, "lm_head", lm_head)).run(HeadCall(x, vocab, softcap, weight, mult))
    return lm_head


def route_entry(port):
    """the `moe_route` block, as head_entry"""
    def moe_route(self, x, *, top_k, score, norm, scale, router, bias=None, eps=1e-20, n_routers=1):
        return port(self, behind(self, "moe_route", moe_route)).run(RouteCall(x, top_k, score, norm, scale, router, bias, eps, n_routers))
    return moe_route
