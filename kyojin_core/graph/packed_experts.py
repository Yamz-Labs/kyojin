# SPDX-License-Identifier: MIT
"""Routed experts on quantised stacks kept as stored, written once for every backend: the stack object, the checks and the activation of a call,
and the choice few-row kernel -> fused prompt kernel -> per-expert pass (graph/expert_pass).

A stack is one projection of the E experts of a layer:
    mode "nvfp4"   q = e2m1 nibbles [E, N, K/2 bytes], scales uint8 e4m3 [E, N, K/16]
    mode "mxfp8"   q = e4m3 bytes [E, N, K bytes], scales uint8 e8m0 [E, N, K/32]
    mode "mxfp4"   q = e2m1 nibbles [E, N, K/2 bytes], scales uint8 e8m0 [E, N, K/32]
    mode "affine"  q, scales, biases with group_size / bits as quantised
    "mxfp4" with by_input = True: the same bytes per input, q [E, K, N/2 bytes], scales [E, K/32, N], 8 outputs in the order 0 4 1 5 2 6 3 7: a decode row does not
                   read the inputs an activation with exact zeros left at zero (ext/csrc/live_cols.cu); the prompt kernel turns them (prompt_rows.cu)
The element type of q is the backend's (uint8 or uint32 words over the same bytes). factor: fp32 [E] multiplier of the projection output, None = 1.
rows of a fused gate_up stack: "interleaved" (gate = even rows, up = odd rows) | "concat" (gate half, then up half).

A backend supplies a `ExpertKernels`; no array library here."""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import numpy as np

from kyojin_core.graph import expert_offload
from kyojin_core.graph.block_math import glu_act
from kyojin_core.graph.expert_pass import ExpertKernels, climb
from kyojin_core.graph.grouped_experts import Shape
from kyojin_core.graph.moe_block import split_act, split_gate_up

BLOCK = {"nvfp4": (16, 4), "mxfp8": (32, 8), "mxfp4": (32, 4)}          # mode -> (values per scale, bits per value)


class PackedExperts:
    """one stacked projection [E, N, K] in a stored format (module doc)"""
    _census_role = "experts"                                     # tools/census_model.py: the tensors this object holds are expert weights
    fmt = "packed"
    packed = False                                               # not a callable packed-experts object

    def __init__(self, q, scales, mode: str, factor=None, rows: str = "concat", biases=None, group_size: int = 0, bits: int = 0, shape: tuple = ()):
        if rows not in ("concat", "interleaved") or (mode not in BLOCK and mode != "affine"):
            raise ValueError(f"packed experts: unsupported mode {mode!r} / rows layout {rows!r}")
        self.q, self.scales, self.mode, self.factor, self.rows, self.biases = q, scales, mode, factor, rows, biases
        self.group_size, self.bits = (group_size, bits) if group_size and bits else BLOCK.get(mode, (group_size or 64, bits or 4))
        self.tiles = None                                        # a second layout of the same bytes some kernels read (set by the backend)
        self.row_ptrs = None                                     # device address of each expert's rows, for the kernels that take pointers
        self.by_input = False                                    # module doc; only kernels that say so read it
        self.shape = tuple(shape)                                # kept when q is dropped
        if not self.shape and q is not None:
            E, N, W = (int(d) for d in q.shape)
            self.shape = (E, N, W * int(q.itemsize) * 8 // self.bits)
            if mode in BLOCK and tuple(int(d) for d in scales.shape) != (E, N, self.shape[2] // self.group_size):
                raise ValueError(f"packed experts ({mode}): weight {tuple(q.shape)} incompatible with scales {tuple(scales.shape)}")
        if factor is not None and tuple(factor.shape) != (self.shape[0],):
            raise ValueError(f"packed experts: factor {tuple(factor.shape)} for {self.shape[0]} experts")

    n_expert = n_experts = property(lambda self: self.shape[0])
    n_out = property(lambda self: self.shape[1])
    n_in = property(lambda self: self.shape[2])

    @functools.cached_property
    def factor_host(self) -> list:
        """the factor as python floats (one read-back, kept)"""
        return [1.0] * self.n_expert if self.factor is None else [float(v) for v in self.factor.tolist()]

    def parts(self) -> dict:
        return {k: a for k in ("q", "scales", "biases", "factor") if (a := getattr(self, k)) is not None}

    def arrays(self) -> list:
        return [*self.parts().values(), *(self.tiles or ())]

    @property
    def nbytes(self) -> int:
        return sum(int(a.nbytes) for a in self.arrays())

    def like(self, shape=None, **parts) -> "PackedExperts":
        """the same format over other arrays (none: the description alone)"""
        return PackedExperts(parts.get("q"), parts.get("scales"), self.mode, parts.get("factor"), self.rows, parts.get("biases"), self.group_size,
                             self.bits, shape or self.shape)


def is_packed(o) -> bool:
    return isinstance(o, PackedExperts)


E8M0_KERNEL = (99, 128)     # scale bytes the matrix-core kernels turn into an fp16 multiplier 2^(b - 113): 2^-28 .. 2^1 (real weight scales: 2^-8 .. 2^0)


def mxfp4_bytes(weights, scales, joined: bool = False):
    """a layer's per-expert MXFP4 tensors (lazy views of the checkpoint) -> host uint8 (nibbles [E, N, K/2], scales [E, N, K/32], rows | None).
    joined: one buffer of rows [nibbles | scales] (17 K / 32 bytes, dword-aligned for K % 128 == 0) that the first two are views of."""
    raw = lambda t: np.ascontiguousarray(np.asarray(t.view())).view(np.uint8).reshape(int(t.shape[0]), -1)
    q0, s0 = raw(weights[0]), raw(scales[0])
    (N, a), b, E = q0.shape, s0.shape[1], len(weights)
    if joined:
        rows = np.empty((E, N, a + b), np.uint8)
        q, s = rows[:, :, :a], rows[:, :, a:]
    else:
        rows, q, s = None, np.empty((E, N, a), np.uint8), np.empty((E, N, b), np.uint8)
    for e, (w, c) in enumerate(zip(weights, scales)):
        q[e], s[e] = raw(w), raw(c)
    return q, s, rows


def mxfp4_stack(o, weights, scales, device=None, *, word: str = "<u1", addresses=None) -> PackedExperts:
    """per-expert MXFP4 tensors -> one stack on the device, one upload. word: element type the backend's kernels read the nibbles as.
    addresses(rows [E, N, bytes]) = the device address of each expert's rows, for a backend whose matrix-core kernels take pointers: the stack is then
    laid out as joined rows where the width allows it, and gets `row_ptrs` when every scale fits the kernel."""
    joined = addresses is not None and int(np.asarray(weights[0].view()).nbytes) // int(weights[0].shape[0]) % 64 == 0
    q, s, rows = mxfp4_bytes(weights, scales, joined)
    if not joined:
        return PackedExperts(o.put(q.view(word), device), o.put(s, device), "mxfp4")
    np.maximum(s, E8M0_KERNEL[0], out=s)     # blocks below 2^-28 (~4 % of the up blocks, down to 2^-59) are 1e-6 of a typical 2^-8 scale: far under bf16 noise
    fits, a, rows = bool(s.max() <= E8M0_KERNEL[1]), q.shape[2], o.put(rows, device)
    out = PackedExperts(rows[:, :, :a], rows[:, :, a:], "mxfp4")
    if fits:
        out.row_ptrs = addresses(rows)
    return out


@dataclass
class PackedCall:
    """one checked call: `act` without its limit, `relu2` = non-gated clamped ReLU2 (gate_up is then the up stack alone), ff = rows of the hidden layer"""
    x: Any
    sel: Any
    w: Any
    gate_up: PackedExperts
    down: PackedExperts
    act: str
    limit: float
    beta: float
    linear_beta: float
    relu2: bool
    T: int
    k: int
    ff: int

    @property
    def interleaved(self) -> bool:
        return self.gate_up.rows == "interleaved"


def check(x, sel, w, *, act, gate_up, down, beta=0.0, linear_beta=0.0, clamp=0.0, n_expert=None) -> PackedCall:
    kind, limit = split_act(act, clamp)
    relu2 = kind == "relu2_clamp"
    if not relu2 and kind not in ("situ", "swiglu", "silu", "geglu"):
        raise ValueError("moe_experts act " + str(act))
    if kind == "situ" and not beta > 0:
        raise ValueError("moe_experts situ needs beta > 0")
    E, n, _ = gate_up.shape
    if n_expert is not None and E != int(n_expert):
        raise ValueError(f"moe_experts: n_expert {n_expert} != stack {E}")
    ff = n if relu2 else n // 2
    if down.n_in != ff or down.n_expert != E or (n % 2 and not relu2):
        raise ValueError(f"moe_experts: gate_up {gate_up.shape} incompatible with down {down.shape}")
    T, k = sel.shape
    return PackedCall(x, sel, w, gate_up, down, kind, limit, float(beta), float(linear_beta), relu2, int(T), int(k), ff)


def shape(c: PackedCall) -> Shape:
    gu, dn = c.gate_up, c.down
    return Shape(gu.mode, gu.mode, dn.mode, gu.n_expert, gu.n_in, c.ff, dn.n_out, c.T, c.k, "relu2_clamp" if c.relu2 else c.act)


def hidden(o, gu, c: PackedCall):
    """gate_up rows [S, 2 ff], factor applied -> the gated activation in fp32"""
    g, u = split_gate_up(o.cast(gu, "float32"), c.interleaved)
    return glu_act(o, g, u, c.act, c.beta, c.linear_beta, c.limit)


def run(p: ExpertKernels, x, sel, w, **kw):
    """out [T, D] = sum_k w[t, k] * down_e(act(gate_up_e(x[t]))), e = sel[t, k]"""
    if expert_offload.enabled():
        gate_up, down = kw.pop("gate_up"), kw.pop("down")
        return expert_offload.of(p.o, gate_up, down).run(functools.partial(_run, p), x, sel, w, **kw)
    return _run(p, x, sel, w, **kw)


def serve(c):
    """the expert-table row of every backend (graph/moe_block.run_experts): `c.be.packed_kernels(x)` = its port, None where x is not on its device.
    Non-gated stacks come as `up`"""
    gate_up = c.up if c.gate_up is None else c.gate_up
    if not (is_packed(gate_up) and is_packed(c.down)):
        return None
    p = c.be.packed_kernels(c.x)
    return None if p is None else run(p, c.x, c.sel, c.w, act=c.act, gate_up=gate_up, down=c.down, beta=c.beta, linear_beta=c.linear_beta,
                                      clamp=c.clamp, n_expert=c.n_expert)


def _run(p: ExpertKernels, x, sel, w, **kw):
    c = check(x, sel, w, **kw)
    if c.T == 0:
        return p.finish(c, p.o.zeros((0, c.down.n_out), "float32", x))
    return climb(p, c)
