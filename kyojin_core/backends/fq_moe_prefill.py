"""Grouped K-quant routed-MoE prefill on the packed expert slabs (kyojin_ext.fq_moe_prefill_kq, ext/csrc/foreign_quant/fq_moe_prefill_kq.cu).

The former prefill path (foreign_quant_kernels.moe_experts_kq, rows > 16) dequantises every active expert to an fp16 slab and
runs fp16 GEMMs per expert (a host sync for the counts, ~3 launches + 3 dequants per expert): at ~16 rows per expert (Hy4-Flash, E 512 top 16,
T 512) that is launch and slab-write bound. Here the kernel reads each active expert's packed bytes in place (once per 32-column tile and
16-row chunk) for all its routed rows, accumulates fp32 (weights dequantised in fp32 like gguf_common.dequant), SwiGLU act stored fp16 (the down
input), down fp32, then a fixed-order weighted combine (deterministic). Three launches per layer, no host sync, no fp16 weight slab.

With a matrix unit (tensor cores, gfx11 WMMA) every K-quant and IQ format runs prompt_rows.PromptExperts (gate and up in one format). One exception, measured:
a few rows per expert keep fq_moe_prefill_kq (VALU_ROWS), the portable fp32-VALU kernel (exact fp32 weights, every arch) that also serves cards without a matrix unit, up to 64 rows per expert."""
from __future__ import annotations

from dataclasses import replace

import torch

from kyojin_core.graph.grouped_experts import Grouped, Takes
from kyojin_core.graph.ops import get_ops

FMT_ID = {"q4_k": 0, "q5_k": 1, "q3_k": 4}                          # fq_moe_prefill_kq format ids
# rows per expert up to which the VALU kernel beats prompt_rows.PromptExperts, per matrix unit: VALU / prompt time, E 64-128, top 4-8, H 1024-2048, I 768-2816:
# gfx1151 (Q3_K gate and up) 1 row 0.87-0.99, 2 rows 0.94-1.06, 4 rows 1.08-1.30, 32 rows 4.1-4.7. sm_86: never, 2.2-2.6 at 2-6 rows (32-row tile)
VALU_ROWS = {"wmma": 2.5}


class ValuGrouped(Grouped):
    """fq_moe_prefill_kq: both products and the slot sum in one entry, exact fp32 weights, every arch. `m` = foreign_quant_kernels._upload_moe_kq entry"""
    takes = Takes(tuple(FMT_ID), tuple(FMT_ID), (256, 256, 256), max_per_expert=64.0)

    def __init__(self, ext, m, limit: float):
        self.o, self.ext, self.m, self.E, self.limit = get_ops("torch"), ext, m, m["E"], float(limit)

    def rows(self, c, t):
        return c.x.to(torch.float16)[t.order // c.k].contiguous()

    def products(self, c, t, x):
        m, A, dev = self.m, c.T * c.k, x.device
        inv = torch.empty_like(t.order)
        inv[t.order] = torch.arange(A, device=dev)
        act = torch.empty((A, m["I"]), dtype=torch.float16, device=dev)
        ys = torch.empty((A, m["H"]), dtype=torch.float32, device=dev)
        out = torch.empty((c.T, m["H"]), dtype=torch.float32, device=dev)
        self.ext.fq_moe_prefill_kq(x, t.off, inv, c.w.reshape(-1).to(torch.float32).contiguous(), m["g_ptrs"], m["u_ptrs"], m["d_ptrs"], m["g_stride"], m["u_stride"],
                                   m["d_stride"], FMT_ID[m["g_fmt"]], FMT_ID[m["d_fmt"]], m["I"], act, ys, out, self.limit)
        return out

    def slots(self, c, t, y):
        return y


def kq_kernels(ext, m, limit: float, out_dtype=torch.float32) -> list:
    """the grouped kernels of a K-quant layer on this device, best first"""
    from kyojin_core.backends.caps import of
    from kyojin_core.backends.prompt_rows import ExpertRows, PromptExperts
    prompt = None
    if m["g_fmt"] == m["u_fmt"]:
        up = ExpertRows.table(m["g_fmt"], m["I"], m["H"], m["g_stride"], m["gu_at"], m["g_ptrs"], m["u_ptrs"])
        prompt = PromptExperts.of(m["E"], up, ExpertRows.table(m["d_fmt"], m["H"], m["I"], m["d_stride"], m["d_at"], m["d_ptrs"]), "swiglu", m["g_ptrs"].device, limit=limit, out_dtype=out_dtype)
    valu = [ValuGrouped(ext, m, limit)] if hasattr(ext, "fq_moe_prefill_kq") else []
    if prompt is None:
        return valu
    few = VALU_ROWS.get(of(m["g_ptrs"].device).matrix_unit)
    if few is None:
        return [prompt, *valu]
    for v in valu:
        v.takes = replace(v.takes, max_per_expert=few)
    return [*valu, prompt]
