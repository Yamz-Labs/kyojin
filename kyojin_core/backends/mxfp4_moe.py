# SPDX-License-Identifier: MIT
"""Portable MXFP4 (OCP e2m1 nibbles + ue8m0 scale per 32) routed experts, non-gated activation (relu2_clamp@C), CUDA & ROCm (Triton).
Device layout = the checkpoint's: weight uint8 [E, N, K/2] (byte j = values 2j low nibble, 2j + 1 high nibble), scale uint8 [E, N, K/32] (2^(b - 127)).
- Decode / verify (T <= PAIR_ROWS, where fp4_rows does not serve): 2 fused GEMV launches (up + act -> down * routing weight), fixed launches, no host sync (graph capturable).
- More rows: the prompt product on a matrix unit (backends/prompt_rows), else an expert-grouped GEMM with in-register decode."""
from __future__ import annotations

from dataclasses import replace

import torch
import triton
import triton.language as tl

from kyojin_core import determinism as _det
from kyojin_core.backends.moe_common import e8m0_to_f32, fp4_to_f32, tanh_f32
from kyojin_core.backends import caps as _caps
from kyojin_core.backends import fp4_rows
from kyojin_core.backends.fp4_rows import _scales_fit, live_experts
from kyojin_core.backends.moe_sort import tile_table
from kyojin_core.backends.prompt_rows import ExpertRows, PromptExperts
from kyojin_core.backends.prompt_rows import lib as prompt_lib
from kyojin_core.graph.grouped_experts import Grouped, Takes
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.packed_experts import PackedExperts, mxfp4_stack


@triton.jit
def _relu2c(u, C):
    r = tl.maximum(C * tanh_f32(u / C), 0.0)
    return r * r


@triton.jit
def _up_gemv2(X_ptr, SEL_ptr, W_ptr, S_ptr, H_ptr, topk, FF, KB, s_xt, s_we, s_wn, s_se, s_sn, s_ht, C, BLOCK_N: tl.constexpr, BK: tl.constexpr, ACT: tl.constexpr):
    """BK weight bytes (2 BK values) per row per step: wide coalesced loads; KB = K / 2 / BK steps"""
    ts = tl.program_id(0)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = rn < FF
    t = ts // topk
    e = tl.load(SEL_ptr + ts).to(tl.int64)
    w_base = e * s_we + rn[:, None].to(tl.int64) * s_wn
    s_base = e * s_se + rn[:, None].to(tl.int64) * s_sn
    x_base = t.to(tl.int64) * s_xt
    kk = tl.arange(0, BK)[None, :]
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for i in range(0, KB):
        k0 = i * BK
        xe = tl.load(X_ptr + x_base + 2 * (k0 + kk)).to(tl.float32)
        xo = tl.load(X_ptr + x_base + 2 * (k0 + kk) + 1).to(tl.float32)
        sc = e8m0_to_f32(tl.load(S_ptr + s_base + (k0 + kk) // 16, mask=rm[:, None], other=0).to(tl.int32))
        wq = tl.load(W_ptr + w_base + k0 + kk, mask=rm[:, None], other=0).to(tl.int32)
        acc += tl.sum((fp4_to_f32(wq & 0xF) * xe + fp4_to_f32((wq >> 4) & 0xF) * xo) * sc, axis=1)
    if ACT == 1:
        acc = _relu2c(acc, C)
    tl.store(H_ptr + ts.to(tl.int64) * s_ht + rn, acc, mask=rm)


@triton.jit
def _dn_gemv2(H_ptr, SEL_ptr, WT_ptr, W_ptr, S_ptr, Y_ptr, D, KB, s_ht, s_we, s_wn, s_se, s_sn, s_yt, BLOCK_N: tl.constexpr, BK: tl.constexpr):
    ts = tl.program_id(0)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = rn < D
    e = tl.load(SEL_ptr + ts).to(tl.int64)
    wt = tl.load(WT_ptr + ts).to(tl.float32)
    w_base = e * s_we + rn[:, None].to(tl.int64) * s_wn
    s_base = e * s_se + rn[:, None].to(tl.int64) * s_sn
    h_base = ts.to(tl.int64) * s_ht
    kk = tl.arange(0, BK)[None, :]
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for i in range(0, KB):
        k0 = i * BK
        he = tl.load(H_ptr + h_base + 2 * (k0 + kk))
        ho = tl.load(H_ptr + h_base + 2 * (k0 + kk) + 1)
        sc = e8m0_to_f32(tl.load(S_ptr + s_base + (k0 + kk) // 16, mask=rm[:, None], other=0).to(tl.int32))
        wq = tl.load(W_ptr + w_base + k0 + kk, mask=rm[:, None], other=0).to(tl.int32)
        acc += tl.sum((fp4_to_f32(wq & 0xF) * he + fp4_to_f32((wq >> 4) & 0xF) * ho) * sc, axis=1)
    tl.store(Y_ptr + ts.to(tl.int64) * s_yt + rn, acc * wt, mask=rm)



def _bk(nbytes: int, want: int) -> int:
    return next(b for b in (want, 256, 128, 64, 32, 16) if b <= want and nbytes % b == 0)


@triton.jit
def _gmm_k(X_ptr, TOK_ptr, BE_ptr, BR_ptr, BN_ptr, W_ptr, S_ptr, O_ptr, N, KB, s_x, s_we, s_wn, s_se, s_sn, s_o, C, MODE: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, BKB: tl.constexpr):
    """grouped MXFP4 GEMM over expert-sorted rows: one program = BM rows of ONE expert x BN outputs; the e2m1 x e8m0 tile is dequantised in registers (never in memory)
    and fed to tl.dot as two dots (low / high nibbles = even / odd k). MODE 0: X rows gathered by TOK, relu2 clamp, bf16 out; MODE 1: X row == sorted row, fp32 out."""
    b = tl.program_id(0)
    nr = tl.load(BN_ptr + b)
    if nr == 0:
        return
    e = tl.load(BE_ptr + b).to(tl.int64)
    r0 = tl.load(BR_ptr + b)
    rr = tl.arange(0, BM)
    rv = rr < nr
    if MODE == 0:
        xrow = tl.load(TOK_ptr + r0 + rr, mask=rv, other=0).to(tl.int64)
    else:
        xrow = (r0 + rr).to(tl.int64)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nm = rn < N
    kk = tl.arange(0, BKB)
    w_base = e * s_we + rn[:, None].to(tl.int64) * s_wn
    s_base = e * s_se + rn[:, None].to(tl.int64) * s_sn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for i in range(0, KB):
        k0 = i * BKB
        xe = tl.load(X_ptr + xrow[:, None] * s_x + 2 * (k0 + kk)[None, :], mask=rv[:, None], other=0.0).to(tl.bfloat16)
        xo = tl.load(X_ptr + xrow[:, None] * s_x + 2 * (k0 + kk)[None, :] + 1, mask=rv[:, None], other=0.0).to(tl.bfloat16)
        sc = e8m0_to_f32(tl.load(S_ptr + s_base + ((k0 + kk) // 16)[None, :], mask=nm[:, None], other=0).to(tl.int32))
        wq = tl.load(W_ptr + w_base + (k0 + kk)[None, :], mask=nm[:, None], other=0).to(tl.int32)
        lo = (fp4_to_f32(wq & 0xF) * sc).to(tl.bfloat16)
        hi = (fp4_to_f32((wq >> 4) & 0xF) * sc).to(tl.bfloat16)
        acc = tl.dot(xe, tl.trans(lo), acc)
        acc = tl.dot(xo, tl.trans(hi), acc)
    acc = acc.to(tl.bfloat16).to(tl.float32)                                       # the bf16 GEMM output of the reference path
    orow = (r0 + rr).to(tl.int64)
    if MODE == 0:
        tl.store(O_ptr + orow[:, None] * s_o + rn[None, :], _relu2c(acc, C).to(tl.bfloat16), mask=rv[:, None] & nm[None, :])
    else:
        tl.store(O_ptr + orow[:, None] * s_o + rn[None, :], acc, mask=rv[:, None] & nm[None, :])


class GmmGrouped(Grouped):
    """the Triton grouped GEMM on MXFP4 stacks: fp32 accumulation of bf16 products, the weight tile dequantised in registers"""
    takes = Takes(("mxfp4",), ("mxfp4",), acts=("relu2_clamp",))
    tile = 64                                                            # tools/bench_mxfp4_gmm.py (gfx1151, T=2048): up 17.7 -> 16.6 ms, down 24.3 -> 18.1 ms per layer

    def __init__(self, c):
        self.o, self.E = get_ops("torch"), c.gate_up.n_expert

    def rows(self, c, t):
        self.tab = (torch.div(t.order, c.k, rounding_mode="floor").to(torch.int32), *tile_table(t))
        return c.x.to(torch.bfloat16).contiguous()

    def _launch(self, c, t, s, x, mode: int, bn: int):
        n, kb = s.n_out, s.n_in // 2
        bk = _bk(kb, 32)                                                 # weight bytes per step: 32, 16 for widths that are not multiples of 64
        out = torch.empty((c.T * c.k, n), dtype=torch.float32 if mode else torch.bfloat16, device=x.device)
        _gmm_k[(t.n, triton.cdiv(n, bn))](x, *self.tab, s.q, s.scales, out, n, kb // bk, x.stride(0), *s.q.stride()[:2], *s.scales.stride()[:2], out.stride(0),
                                          c.limit, MODE=mode, BM=self.tile, BN=bn, BKB=bk, num_warps=4)
        return out

    def gate_up(self, c, t, x):
        return self._launch(c, t, c.gate_up, x, 0, 64)

    def down(self, c, t, h):
        return self._launch(c, t, c.down, h, 1, 128)

    def slots(self, c, t, y):
        return _det.combine_sorted(y * c.w.reshape(-1).float()[t.order][:, None], t.order, c.T, c.k)


def row_up(c, x, ids, h):
    """up + clamped ReLU2 of every pair"""
    up = c.gate_up
    bk = _bk(up.n_in // 2, 128)                                          # tools/bench_mxfp4_gemv.py (gfx1151, cold experts): up 79 us / down 90 us per layer (was 299 us both)
    _up_gemv2[(c.T * c.k, triton.cdiv(c.ff, 8))](x, ids, up.q, up.scales, h, c.k, c.ff, (up.n_in // 2) // bk, x.stride(0), *up.q.stride()[:2],
                                                 *up.scales.stride()[:2], h.stride(0), c.limit, BLOCK_N=8, BK=bk, ACT=1, num_warps=1)


def row_down(c, h, ids, wt, y):
    """down * routing weight of every pair"""
    down, D = c.down, c.down.n_out
    bk = _bk(c.ff // 2, 128)                                             # 8 x 128 and not 4 x 512: a program reads its whole hidden row (twice the bytes of 4 weight rows); gfx1151, us at 1 / 2 / 3 / 4 / 8 rows: 81 / 128 / 173 / 194 / 348, was 82 / 154 / 251 / 332 / 528
    _dn_gemv2[(c.T * c.k, triton.cdiv(D, 8))](h, ids, wt, down.q, down.scales, y, D, (c.ff // 2) // bk, h.stride(0), *down.q.stride()[:2],
                                              *down.scales.stride()[:2], y.stride(0), BLOCK_N=8, BK=bk, num_warps=2)


PAIR_ROWS = 16      # rows whose pairs each read their own expert where fp4_rows.ExpertRows does not take the stack: 512 experts top 10, routed text on gfx1151,
#                     whole step ExpertRows / GEMV / matrix-core / tile 64: 16 rows 121 / 144 / 145 / 222 ms, 24 rows 153 / 190 / 182 / 287, 64 rows 237 / 358 / 274 / 460
PROMPT = Takes(("mxfp4",), ("mxfp4",), acts=("relu2_clamp",), min_rows=PAIR_ROWS + 1)
PROMPT_BY_INPUT = replace(PROMPT, mult=(1, 1, 256), min_rows=1)      # by_input: no other prompt kernel reads the stack


def kernels(c) -> list:
    """the grouped prompt kernels of non-gated MXFP4 stacks, best first: the prompt product with a matrix unit (E 64-128, top 8-10, 32 to 8192 rows: 1.0-4.1 x
    faster than the Triton GEMM on sm_86, 4-5 x on gfx1151), the Triton GEMM"""
    up, down = c.gate_up, c.down
    out = [] if down.by_input else [GmmGrouped(c)]
    if _scales_fit(up) and _scales_fit(down):
        prompt = PromptExperts.of(up.n_expert, ExpertRows.packed(up, c.ff), ExpertRows.packed(down, down.n_out), "relu2_clamp", c.x.device, limit=c.limit, out_dtype=c.x.dtype)
        if prompt is not None:
            prompt.takes = PROMPT_BY_INPUT if down.by_input else PROMPT
            out.insert(0, prompt)
    return out


def _reads_by_input(dev) -> bool:
    """the prompt product of `dev` takes a stack stored by input"""
    if not _caps.of(dev).experts_by_input:
        return False
    so = prompt_lib("mxfp4", dev)
    return so is not None and bool(so.prompt_experts_by_input())


def _addresses(rows):
    return torch.arange(rows.shape[0], dtype=torch.int64, device=rows.device) * (rows.shape[1] * rows.shape[2]) + rows.data_ptr()


def from_stack(st, device) -> PackedExperts:
    """a weights.params_json.MxStack (per-expert mmap tensors) -> one device-resident stack"""
    return mxfp4_stack(get_ops("torch"), *st.tensors(), device, addresses=_addresses if _reads_by_input(device) else None)


def by_input(st, k: int) -> PackedExperts:
    """the last stack of ReLU2 experts stored by input (graph/packed_experts, module doc) where this card reads it so for every row count, else `st` itself.
    k: experts a row. The memory is that of `st`, which the caller drops. gfx1151, 512 experts of 4096 -> 768, top 10, us a layer, 15 % of the inputs live (the ReLU2 of a
    95B MoE on text), by output -> by input: 1 row 90 -> 23, 4 rows 228 -> 85, 8 rows 360 -> 138, 16 rows 667 -> 244; every input live 90 -> 99, 362 -> 397 at 8 rows.
    Prompts, up + down, ms: 512 rows 2.95 -> 3.03, 2048 rows 9.07 -> 9.34, 8192 rows 32.4 -> 33.5, the same bits"""
    E, N, K = st.shape
    few = lambda T: fp4_rows.takes(("mxfp4", "mxfp4"), (N, K), E, T, k, "relu2_clamp", st.q.device)
    if st.row_ptrs is None or N % 256 or K % 256 or live_experts(st.q.device) is None or not all(few(T) for T in range(1, PAIR_ROWS + 1)):
        return st
    order = (torch.arange(0, N, 8, device=st.q.device)[:, None] + torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=st.q.device)).reshape(-1)
    codes = K * (N // 2)
    rows = torch.empty((E, codes + K // 32 * N), dtype=torch.uint8, device=st.q.device)
    for e in range(0, E, 16):
        q = st.q[e:e + 16, order]
        q = torch.stack((q & 15, q >> 4), -1).reshape(-1, N, K).transpose(1, 2)
        rows[e:e + 16, :codes] = (q[:, :, ::2] | q[:, :, 1::2] << 4).reshape(-1, codes)
        rows[e:e + 16, codes:] = st.scales[e:e + 16, order].transpose(1, 2).reshape(-1, K // 32 * N)
    out = PackedExperts(rows[:, :codes].view(E, K, N // 2), rows[:, codes:].view(E, K // 32, N), "mxfp4", shape=(E, N, K))
    out.row_ptrs, out.by_input = _addresses(rows[:, None]), True
    return out
