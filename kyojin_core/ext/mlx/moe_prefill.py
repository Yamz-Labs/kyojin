# SPDX-License-Identifier: MIT
"""S3: MoE prefill on the stacked (ragged-u32-v1) layout. Many tokens per call (a prompt chunk), not the 1-4 rows of the decode path.

Per layer and chunk of T tokens:
  1. device plan (moe_sort): the T * top-k (token, expert) pairs are sorted by expert; experts with no token are never touched
  2. active experts are cut into groups sized by a byte budget (decoded fp16 weights of gate + up + down of the group). On a GPU with
     neural accelerators (M5, f16) no expert takes the groups: step 3F serves the whole pass
  3. per group: rot_pf (H128 of the token rows with the expert's suh) -> decode_pf (trellis -> fp16 weights, one launch for the whole group)
     -> mx.gather_mm (sorted expert index, fp32 accumulate, fp16 out) for gate and up -> mid_pf (swiglu, routing weight, fp8 fake quant,
     rotation for the down projection) -> decode_pf (down) -> gather_mm; mx.eval at the end of the group frees the decoded weights
  3F. fused (moe_rows): the plan, rot_pf with the k permutation, one launch for gate + up of every expert, each simdgroup decoding the trellis in registers
     straight into the right input of a `matmul2d` (the decoded weights never reach memory), mid_pf, one launch for the down projection. No host sync.
  4. final_pf: unsort, H128, svh, routing weight, sum over the top-k in order (fp32)
Only the matmul differs from the decode path (fp16 inputs / outputs, fp32 accumulate inside the matmul); `prec="f32"` runs the same plan
with fp32 activations and weights (slow, 2x memory): it isolates plan / index bugs from fp16 rounding in the tests.

Peak extra memory = group budget + 3 pair buffers [pairs, hidden] fp16 (a 4096-token chunk with top-6 and hidden 4096: 200 MB each).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import mlx.core as mx

from ...graph.expert_pass import Chunk, ExpertPass, Slots, expert_runs
from . import kernels as KN, metal_nax as NX, metal_pf as PF
from .moe import MoeGather, Stack, bank_args, bank_names

GROUP_GIB = 2.0
PASS_CAP = 8192          # rows of one pass over the expert banks (a call up to this is one pass, so each expert is decoded once per row block): 16384-row passes panicked the Ultra (29/10 00:26)
CAP_STEPS = 4
_kc: dict = {}


def cap_rows(n: int) -> int:
    """Rows to allocate for `n` pair rows (>= n): n rounded up to one of CAP_STEPS sizes per octave; n itself when n < 256."""
    if n < 256:
        return n
    step = max(1, (1 << (n.bit_length() - 1)) // CAP_STEPS)
    return -(-n // step) * step


def fused_default() -> bool:
    """Whether a new `MoePrefill` runs the fused EXL3 + NAX path: on when the GPU has neural accelerators."""
    return NX.site_on("auto")


def _kernel(key, name, **kw):
    if key not in _kc:
        _kc[key] = mx.fast.metal_kernel(header=PF.HEADER_PF, name=f"{name}_{len(_kc)}", **kw)
    return _kc[key]


def decode_group(stacks: tuple[Stack, ...], eids: mx.array, cb: str) -> mx.array:
    """Wr^T fp16 [len(stacks) * G, N, KD] for the experts `eids` (i32 [G]) of every projection in `stacks` (same shape, same codebook)."""
    s0, np_ = stacks[0], len(stacks)
    G = int(eids.shape[0])
    Ks = tuple(sorted(set().union(*[set(s.ks) for s in stacks])))
    key = ("dec", Ks, np_, cb)
    names = ["eids"] + bank_names(np_) + ["params"]
    kern = _kernel(key, f"kyojin_decpf_{cb}_{'_'.join(map(str, Ks))}_p{np_}", input_names=names, output_names=["w"],
                   source=PF.decode_pf_source(Ks, np_, cb))
    ins = [eids] + bank_args(*stacks, words=True) + [mx.array([s0.kt, s0.nt, G], dtype=mx.uint32)]
    return kern(inputs=ins, grid=(s0.kt * s0.nt * 8, np_ * G, 1), threadgroup=(256, 1, 1),
                output_shapes=[(np_ * G, s0.nout, s0.kin)], output_dtypes=[mx.float16])[0]


@dataclass
class _Planned(Slots):
    plan: Any = None                                                       # (unsorted ids, unsorted weights): what the combine kernel reads


class MoePrefill(ExpertPass):
    """Same contract as `MoeGather.__call__` (x [T, hidden] fp16 / fp32, ids [T, topk], wts [T, topk] -> fp32 [T, hidden]) for any T."""
    inner = ("gate_up",)

    def __init__(self, moe: MoeGather, group_gib: float | None = None, prec: str = "f16", fused: bool | None = None):
        assert prec in ("f16", "f32")
        self.m, self.prec = moe, prec
        self.stacks = {"gate_up": (moe.g, moe.u), "down": (moe.d,)}
        if fused is None:
            fused = fused_default()
        self.fused = bool(fused) and prec == "f16" and NX.site_on("1")      # fused=True on a GPU without matmul2d takes the group path
        self.group_bytes = int((GROUP_GIB if group_gib is None else group_gib) * 2 ** 30)
        self.h = prec == "f16"
        self.last: dict = {}

    @property
    def cap(self) -> int:
        """experts decoded at once by the group path (byte budget)"""
        g, d = self.m.g, self.m.d
        per_expert = (2 * g.kin * g.nout + d.kin * d.nout) * (2 if self.h else 4)
        return max(1, self.group_bytes // per_expert)

    def _rot(self, x, tok_s, ids_s, n, ih, oh, perm, cap=None):
        m = self.m
        kr = _kernel(("rot", ih, oh, perm), "kyojin_rotpf", input_names=["x", "tok", "ids", "suh0", "suh1", "params"], output_names=["xh"],
                     source=PF.rot_pf_source(2, ih, oh, perm))
        grid, tgp = _had(m.g.kin // 128, 2 * n)
        return kr(inputs=[x, tok_s, ids_s, m.g.suh, m.u.suh, mx.array([m.g.kin, n], dtype=mx.uint32)], grid=grid, threadgroup=tgp,
                  output_shapes=[(2 * (cap or n), m.g.kin)], output_dtypes=[mx.float16 if oh else mx.float32])[0]

    def _mid(self, inner, ids_s, wts_s, n, oh, perm, cap=None, after=()):
        m = self.m
        km = _kernel(("mid", m.limit, m.wpre, m.fq, m.alpha, m.beta, oh, perm, m.act, len(after)), "kyojin_midpf",
                     input_names=["part", "ids", "wts", "svh0", "svh1", "suhd", "params", *(f"after{i}" for i in range(len(after)))],
                     output_names=["xh2"],
                     source=PF.mid_pf_source(m.limit, m.wpre, m.fq, m.alpha, m.beta, oh, oh, perm, act=m.act))
        grid, tgp = _had(m.g.nout // 128, n)
        return km(inputs=[inner, ids_s, wts_s, m.g.svh, m.u.svh, m.d.suh, mx.array([n, m.g.nout], dtype=mx.uint32), *after], grid=grid, threadgroup=tgp,
                  output_shapes=[(cap or n, m.g.nout)], output_dtypes=[mx.float16 if oh else mx.float32])[0]

    def _final(self, part, inv, ids, wts, T: int, topk: int, after=()):
        """The one combine launch of every plan: unsort, H128, svh, routing weight, sum over the top-k -> [T, hidden] f32.
        after (here and in _mid): tokens of the launches that write `part` in place (metal_nax.expert_gemm `into`)"""
        m, d = self.m, self.m.d
        kf = _kernel(("fin", not m.wpre, self.h, len(after)), "kyojin_finpf", input_names=["part", "inv", "ids", "wts", "svh", "params", *(f"after{i}" for i in range(len(after)))], output_names=["y"],
                     source=PF.final_pf_source(not m.wpre, self.h))
        grid, tgp = _had(d.blocks, T)
        return kf(inputs=[part, inv, ids, wts, d.svh, mx.array([1, d.nout, topk], dtype=mx.uint32), *after],
                  grid=grid, threadgroup=tgp, output_shapes=[(T, d.nout)], output_dtypes=[mx.float32])[0]

    # ---- graph/expert_pass port. Slots: ids / w = the sorted expert and weight rows, xs = the token of each row (the rotation gathers it from `out`,
    # the input), plan = (unsorted ids, unsorted weights)
    def sort(self, x, ids, wts) -> Slots:
        from . import moe_sort as MS
        T, topk = ids.shape
        E = self.m.g.experts
        ids_d, wts_d = ids.reshape(-1).astype(mx.int32), wts.reshape(-1).astype(mx.float32)
        tok_s, ids_s, wts_s, inv, cum = MS.plan_device(ids_d, wts_d, E, topk, KN.const(("moe_rank", E), lambda: mx.arange(E, dtype=mx.uint32)))
        mx.eval(cum)                                                       # one small D2H of cum [E+1]: the groups
        counts = np.diff(np.array(cum, copy=False))
        self.last = dict(active=int((counts > 0).sum()), pairs=T * topk)
        return _Planned(T, topk, None, ids_s, tok_s, wts_s, expert_runs(counts.tolist()), inv, x, cum, plan=(ids_d, wts_d))

    def _tab(self, s: Slots, c: Chunk):
        """device tables of a group: (expert ids, expert index of each row)"""
        if c.tab is None:
            c.tab = mx.array(np.asarray(c.ids, np.int32)), mx.array(np.repeat(np.arange(len(c.ids), dtype=np.uint32), c.counts))
        return c.tab

    def decode(self, role, s: Slots, c: Chunk):
        """fp16 weights of the group's experts"""
        return decode_group(self.stacks[role], self._tab(s, c)[0], self.m.cb)

    def mm(self, role, w, s: Slots, c: Chunk, rows):
        st, n, two, at = self.stacks[role], c.hi - c.lo, role == "gate_up", self._tab(s, c)[1]
        if two:                                                            # gate and up share one rotation launch
            rows = self._rot(s.out, rows, s.ids[c.lo:c.hi], n, s.out.dtype == mx.float16, self.h, False)
        if not self.h:
            w = w.astype(mx.float32)
        # f32 plan check: the sorted fp32 kernel rounds through the M5 tensor units (rel 8e-4 on random data), the unsorted one is exact
        y = mx.gather_mm(rows.reshape(-1, 1, st[0].kin), w.swapaxes(-1, -2), rhs_indices=mx.concatenate([at, at + len(c.ids)]) if two else at,
                         sorted_indices=self.h)
        return y.reshape(-1, st[0].nout)

    def act(self, s: Slots, c: Chunk, inner):
        return self._mid(inner, s.ids[c.lo:c.hi], s.w[c.lo:c.hi], c.hi - c.lo, self.h, False)

    def ffn(self, s: Slots, c: Chunk, rows):
        y = super().ffn(s, c, rows)
        mx.eval(y)                                                         # frees the decoded weights of this group
        return y

    def combine(self, s: Slots, ys: list):
        return self._final(ys[0] if len(ys) == 1 else mx.concatenate(ys, axis=0), s.inv, *s.plan, s.T, s.k)

    def run(self, x, ids, wts):
        if self.fused:
            from . import moe_rows
            return moe_rows.run(self, x, ids, wts)
        return super().run(x, ids, wts)

    def __call__(self, x: mx.array, ids: mx.array, wts: mx.array) -> mx.array:
        T = x.shape[0]
        if T <= PASS_CAP:
            return self.run(x, ids, wts)
        ys = []
        for a in range(0, T, PASS_CAP):
            ys.append(self.run(x[a:a + PASS_CAP], ids[a:a + PASS_CAP], wts[a:a + PASS_CAP]))
            mx.eval(ys[-1])
        return mx.concatenate(ys, axis=0)


def _had(blocks: int, rows: int):
    from . import metal_src as S
    return S.had_grid(blocks, rows)
