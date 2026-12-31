# SPDX-License-Identifier: MIT
"""Torch primitives of graph/expert_pass (CUDA, ROCm, CPU): reused decode scratch, grouped GEMM, one-launch combine. A format is one
`fill(role, ids, ids_t, out)` that decodes the listed experts into out [n, N, K]."""
from __future__ import annotations

import numpy as np
import torch

from kyojin_core.backends import caps
from kyojin_core.graph.expert_pass import ExpertPass
from kyojin_core.graph.ops import get_ops


def scratch_buf(cache: dict, dev, key: tuple, shape: tuple, dtype) -> torch.Tensor:
    """reusable per-owner buffer; inside a device-graph capture the buffer is not cached (addresses stay owned by the capture)"""
    buf = cache.get(key)
    if buf is not None and buf.shape == shape and buf.device == dev and buf.dtype == dtype:
        return buf
    buf = torch.empty(shape, dtype=dtype, device=dev)
    if not caps.capturing():
        cache[key] = buf
    return buf


_SIDE_STREAMS = {}


def _side_streams(dev) -> list:
    s = _SIDE_STREAMS.get(dev.index)
    if s is None:
        s = _SIDE_STREAMS[dev.index] = [torch.cuda.Stream(device=dev) for _ in range(2)]
    return s


def group_linear(x: torch.Tensor, w: torch.Tensor, counts: list, out: torch.Tensor) -> torch.Tensor:
    """rows of x grouped by counts (group k = the next counts[k] rows) times w[k]^T, one mm per group straight into its rows of out:
    [sum(counts), K] x [n, N, K] -> out [sum(counts), N], the bits of F.linear per group (torch._grouped_mm on sm_86: same bits, same time).
    On a GPU the groups alternate over two side streams forked from and joined back to the caller's stream: one group of a few hundred rows
    fills only part of the SMs (e.g. 36-54 tiles of 256 x 128 for ~512 x 2304), two in flight fill them; every mm is the same call on the
    same operands (same bits). Every operand stays referenced by the caller until the join."""
    if not caps.on_accel(x) or len(counts) < 2:
        a = 0
        for k, c in enumerate(counts):
            torch.mm(x[a:a + c], w[k].t(), out=out[a:a + c])
            a += c
        return out
    cur = torch.cuda.current_stream(x.device)
    side = _side_streams(x.device)
    fork = torch.cuda.Event()
    fork.record(cur)
    for s in side:
        s.wait_event(fork)
    a = 0
    for k, c in enumerate(counts):
        with torch.cuda.stream(side[k & 1]):
            torch.mm(x[a:a + c], w[k].t(), out=out[a:a + c])
        a += c
    for s in side:
        j = torch.cuda.Event()
        j.record(s)
        cur.wait_event(j)
    return out


def _pad_rows(c, dev):
    """row -> flat (expert, slot) index of the padded batch of a chunk of small groups of similar size, False when one mm per group is better"""
    n, most, least = len(c.counts), max(c.counts), min(c.counts)
    if not (n >= 4 and most <= 64 and most <= 2 * least + 4):
        return False
    return torch.from_numpy(np.concatenate([np.arange(m) + j * most for j, m in enumerate(c.counts)])).to(dev)


class TorchExpertPass(ExpertPass):
    """`shapes` role -> (N, K); `fill` = the decode of the format; act(s, c, *inner) -> hidden rows; dtype = the GEMM's. batch_small: groups of a few rows
    run as one padded bmm (fewest rows first); down_scale fp32 [E] | None; scratch = the owner's buffer cache (None: buffers die with the call)."""

    def __init__(self, n_expert, shapes, fill, act, *, dtype, cap=1, batch_small=False, down_scale=None, scratch=None, saturate=False):
        self.o, self.E, self.shapes, self.fill, self._act = get_ops("torch"), int(n_expert), shapes, fill, act
        self.inner = tuple(r for r in shapes if r != "down")
        self.dtype, self.cap, self.by_rows, self.saturate = dtype, max(1, min(cap, self.E)), batch_small, saturate
        self.down_scale, self.sc = down_scale, {} if scratch is None else scratch

    def sort(self, x, sel, w=None):
        s = super().sort(x, sel, w)
        s.run_ids = torch.tensor([r[0] for r in s.runs], dtype=torch.int32, device=x.device)
        s.out = torch.empty((s.T * s.k, self.shapes["down"][0]), dtype=self.dtype, device=x.device)
        return s

    def decode(self, role, s, c):
        shape, n = (self.cap, *self.shapes[role]), len(c.ids)
        buf = scratch_buf(self.sc, s.xs.device, (role, *shape, self.dtype), shape, self.dtype)[:n]
        self.fill(role, c.ids, s.run_ids[c.first:c.first + n], buf)
        return buf

    def mm(self, role, weight, s, c, rows):
        out = s.out[c.lo:c.hi] if role == "down" else torch.empty((c.hi - c.lo, self.shapes[role][0]), dtype=self.dtype, device=rows.device)
        if self.by_rows and c.pad is None:
            c.pad = _pad_rows(c, rows.device)
        if c.pad is None or c.pad is False:
            return group_linear(rows, weight, c.counts, out)
        n, most = len(c.counts), max(c.counts)
        xp = rows.new_zeros((n * most, rows.shape[1])).index_copy_(0, c.pad, rows)
        y = torch.bmm(xp.view(n, most, -1), weight.transpose(1, 2))
        return torch.index_select(y.view(n * most, -1), 0, c.pad, out=out)

    def act(self, s, c, *inner):
        return self._act(s, c, *inner)

    def combine(self, s, ys):
        """one launch where the build takes PTX, the same fp32 operations in the same order elsewhere"""
        if s.T and caps.on_accel(s.out) and caps.of(s.out.device).ptx_asm:
            try:
                from kyojin_core.backends.gguf_nvfp4_moe import down_combine_launch
            except ImportError:                                            # no Triton on this host
                pass
            else:
                return down_combine_launch(s, self.down_scale)
        return super().combine(s, ys)
