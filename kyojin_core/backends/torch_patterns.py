# SPDX-License-Identifier: MIT
"""The fused spans of a torch device (CUDA or ROCm) for the step compiler (graph/program.py). Match, guards and plan: graph/pattern_plan.py and
graph/span_walk.py; what a device has is read from its DeviceTable (backends/torch_tables). This file binds them to the kernels, and holds the
stored-format view of the attention input projections that the segmented launch (fused_proj.FusedProj) reads."""
from __future__ import annotations

import torch

from kyojin_core.backends import fp4_rows
from kyojin_core.backends.linear_route import STORED_SEGMENT_K
from kyojin_core.graph import moe_shared, span_fns
from kyojin_core.graph.pattern_plan import MIX_PAIR, MOE_SHARED, MOE_SHARED_GATED
from kyojin_core.graph.device_dense import _w12
from kyojin_core.graph.span_walk import SpanWalker
from kyojin_core.graph.stored_matrix import StoredMatrix
from kyojin_core.graph.weight_cache import raw_bytes, w16_exact
from kyojin_core.weights.formats import Q8_0_FMT, Q8_BF16_FORMATS


def tau_launch(dev):
    """the position temperature in one launch where the device table lists it, else None (SpanWalker: the array library's ops)"""
    def tau(pos, **k):
        from kyojin_core.backends.cuda.glue_small import pos_tau       # Triton: asked at the first launch, not where a program is only planned
        return pos_tau(pos, **k)
    return tau if "pos_tau" in dev.row_ops else None


def collect(be):
    """[(name, block sequence, fn)] of the backend `be`. One walker per call (it owns the launch buffers of one program), kept as be.span_walker for
    its launch counts; the derived weights are shared by all walkers of the backend."""
    dev = be.DEVICE
    ctrl = None
    if dev.ctrl_dtype:
        dt = getattr(torch, dev.ctrl_dtype)
        ctrl = lambda w: w.to(dt).contiguous()                           # noqa: E731
    w = be.span_walker = SpanWalker(torch, be.K._kern, ctrl=ctrl, weights=be.__dict__.setdefault("_span_weights", {}),
                                     tau=tau_launch(dev))

    def segments(be, span, vals, weight, state):
        return w.run_segments(be, span, vals, weight, state, be.K._kern("fused_proj"), planes, launch)

    shared = moe_shared.span_fn(dev.moe_shared)
    # after the shared table: its longer sequences (mix_ctl_norm, moe_ffn) match first
    return w.table({**span_fns.FNS, "attn_in_proj": segments if dev.segmented_proj else w.run_proj}) + [
        (*MIX_PAIR, w.run_mix_pair), (*MOE_SHARED_GATED, shared), (*MOE_SHARED, shared)]


def split_q8(raw):
    """GGUF Q8_0 bytes uint8 [N, nb*34] -> (int8 [N, K], fp16 scales [N, nb]); a pure byte shuffle"""
    b = raw.reshape(raw.shape[0], -1, 34)
    scale, q = b[..., :2].contiguous().view(torch.float16), b[..., 2:].contiguous().view(torch.int8)
    return q.reshape(raw.shape[0], -1).contiguous(), scale.reshape(raw.shape[0], -1).contiguous()


def planes(be, name, w, device):
    """(w plane, scale plane | None, fmt id, gs, N, K) as the segmented kernel reads it, cached per weight name; None when the weight is neither stored
    Q8_0 / BF16 nor a dense float matrix that bf16 holds exactly, or its width is not one the kernel takes. A wide Q8_0 matrix (linear_route.STORED_SEGMENT_K):
    its stored bytes under the format's name, for the few-row kernel"""
    cache = be.__dict__.setdefault("_ap_planes", {})
    hit = cache.get(name)
    if hit is not None and hit[0] is w:
        return hit[1]
    kern = be.K._kern("fused_proj")
    K = int(w.shape[1]) if getattr(w, "fmt", None) == Q8_0_FMT and len(getattr(w, "shape", ())) == 2 else 0
    if K >= STORED_SEGMENT_K and fp4_rows.serves_from_one(Q8_0_FMT, K, device):
        from kyojin_core.backends.foreign_quant_kernels import _upload_dense
        m = _upload_dense(be, w, torch.device(device))                   # the copy that more rows and prompts read
        cache[name] = (w, (m.qs, None, Q8_0_FMT, 1.0, m.n, m.k))
        return cache[name][1]
    src = getattr(be, "raw_source", None)
    stored = raw_bytes((src(name) if src else None) or w, device, {}, torch, Q8_BF16_FORMATS)
    q = scale = None
    if stored is not None:
        data, fmt = stored
        q, scale = split_q8(data) if fmt == Q8_0_FMT else (data.contiguous().view(torch.bfloat16), None)
    elif torch.is_tensor(w) and w.dim() == 2 and w.is_floating_point() and w.device == torch.device(device):
        q = w16_exact(be.__dict__.setdefault("_w16", {}), w, torch.bfloat16)
        q = None if q is None else q.contiguous()
    pl = None
    if q is not None and be.K.segmented(q.shape[1], 8) is not None:      # every decode row count, as graph/device_dense._segmented_width
        pl = (q, scale, kern.F_BF if scale is None else kern.F_Q8, 1.0, *q.shape)
    cache[name] = (w, pl)
    return pl


def launch(be, segs, xs, T):
    """a large matrix of bf16 values reads its copy of fewer bits (graph/block_exp): row-major 8.25-bit joins fused_proj as F_B8 when supported,
    12.25-bit / column-major by_input run via block_exp_triton; a wide Q8_0 one reads its stored bytes, the others share one"""
    rest = []
    kern = None
    for s in segs:
        if s.fmt == Q8_0_FMT:
            fp4_rows.product(StoredMatrix.of(Q8_0_FMT, s.rows, s.K, qs=s.w, gs=s.gs), xs[s.xi], torch.float32, out=s.rows_out(T))
            continue
        p = _w12(be, xs[s.xi], s.w) if s.sc is None and "block_exp" in be.DEVICE.linear_steps else None
        if p is None:
            rest.append(s)
        else:
            if kern is None:
                kern = be.K._kern("fused_proj")
            if (hasattr(kern, "F_B8") and hasattr(kern, "f_b8_planes") and xs[s.xi].dtype in (torch.float16, torch.bfloat16)
                    and kern.f_b8_planes(p) and be.K.segmented(s.K, 8) is not None):
                b8 = kern.Seg(p[0], p[1], s.rows, s.K, s.xi, kern.F_B8, 1.0, s.name, base=p[2])
                b8.out = s.rows_out(T)
                rest.append(b8)
            else:
                from kyojin_core.backends.block_exp_triton import gemv
                gemv(xs[s.xi], p, out=s.rows_out(T))
    if rest:
        be.K.segmented(rest[0].K, T).run(rest, xs, T)
