# SPDX-License-Identifier: MIT
"""Row ops with fused-kernel fast paths (sigmoid gate, RMSNorm, residual add + norm, gate split, partial rope), written once over a backend
`be` (glue kernels, fused_ok / fused_build predicates); outside a kernel's contract: the shared bodies."""
from __future__ import annotations

import torch

from kyojin_core.backends import caps
from kyojin_core.graph import block_math as _BM
from kyojin_core.graph.device_dense import fastops
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.shared_blocks import NormBlocks
from kyojin_core.graph.weight_cache import norm_weight

RMS_ROWS = 65536  # largest row count the fused rmsnorm / residual-add+rmsnorm kernels take (above it: the torch chain); one program per row,
# so a batched verify round (users x draft rows) and a prefill chunk take them too (q27 RTX 4096-row chunk: -79 ms of 2425)

_FLOATS = (torch.float32, torch.float16, torch.bfloat16)


def sigmoid_gate(be, x, g, *, round_sigmoid=False):
    def fast(x, g):
        import weakref
        y, y16 = be.glue.sigmoid_gate(x, g)
        if y16 is not None:
            be._hm = (weakref.ref(y), y._version, y16)            # the o_proj reads the fp16 copy
        return y
    return _BM.dispatch_sigmoid_gate(x, g, round_sigmoid, fast=fast, fast_rounded=True,
                                     ok=lambda a, b: be.fused_ok(a) and a.shape == b.shape and (a.dtype == torch.float32 or a.dtype == b.dtype) and b.dtype in _FLOATS,
                                     fallback=lambda a, b, r: _BM.sigmoid_gate(get_ops("torch"), a, b, r))


def rmsnorm(be, x, *, eps, weight=None, split=None, weight_offset=0.0, head_dim=None, scale=1.0):
    """weight narrower than x: each consecutive group of len(weight) features is normed (per-head q / k norm); head_dim norms unweighted per-head groups."""
    w = None if weight is None else (be.W(weight) if hasattr(weight, "fmt") else weight)
    eff_bias = weight_offset if weight_offset else be.norm_bias
    if w is not None:                                             # zero-centred norm: x * (1 + w)
        w = norm_weight(get_ops("torch"), be.__dict__.setdefault("_rmsw", {}), w, eff_bias)
    if w is None and head_dim is not None and x.shape[-1] != head_dim:
        sh = x.shape
        return NormBlocks.rmsnorm(be, x.reshape(*sh[:-1], -1, int(head_dim)), eps=eps, weight=None, scale=scale).reshape(sh)
    if w is not None and x.shape[-1] != w.shape[-1]:
        hd = w.shape[-1]
        if be.fused_ok(x) and x.dtype in (torch.float32, torch.float16, torch.bfloat16) and hd & (hd - 1) == 0 and x.shape[-1] % hd == 0:
            y = be.glue.head_rmsnorm(x, w.float().contiguous(), eps)
            return y if scale == 1.0 else y * float(scale)
        sh = x.shape
        return NormBlocks.rmsnorm(be, x.reshape(*sh[:-1], -1, w.shape[-1]), eps=eps, weight=w, scale=scale).reshape(sh)
    if (scale == 1.0 and w is not None and x.dim() == 2 and 8 < x.shape[0] <= RMS_ROWS and be.fused_ok(x)
            and w.dtype == torch.float32 and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and x.shape[-1] == w.shape[-1] and be.fused_build()):
        import weakref
        y, y16 = be.glue.rmsw2(x.contiguous(), w.contiguous(), eps)
        be._hm = (weakref.ref(y), y._version, y16)
        return y
    if scale == 1.0 and w is not None and x.dtype == torch.float32 and x.dim() == 2 and x.shape[0] <= RMS_ROWS and be.fused_ok(x) and w.dtype == torch.float32:
        import weakref
        nm = getattr(weight, "name", None)
        if nm is not None:
            be.__dict__.setdefault("_normw", {})[nm] = (w.contiguous(), eps)  # what the preceding residual add fuses (resolved weight, bias folded)
            hit, be._anm = getattr(be, "_anm", None), None
            if hit is not None and hit[0] == nm and hit[1]() is x and hit[2] == x._version and hit[3] == eps:
                be._hm = (weakref.ref(hit[4]), hit[4]._version, hit[5])
                be._addn_hits = getattr(be, "_addn_hits", 0) + 1
                return hit[4]
        y, y16 = be.glue.rmsw2(x, w.contiguous(), eps)
        be._hm = (weakref.ref(y), y._version, y16)            # the fp16 copy the next linear / gdn / mlp cast would make
        return y
    return NormBlocks.rmsnorm(be, x, eps=eps, weight=w, scale=scale)


def add(be, a, b, *, scale=None):
    if scale is not None:
        s = be.T(scale) if hasattr(scale, "fmt") else scale
        y = a + b
        return y * (s.to(device=y.device, dtype=y.dtype) if torch.is_tensor(s) else float(s))
    if be.fused_ok(a) and a.shape == b.shape and a.dim() == 2 and a.shape[0] <= RMS_ROWS and a.dtype == torch.float32 \
            and b.dtype in (torch.float16, torch.bfloat16, torch.float32):
        n = getattr(be, "_cur", None)
        nm = getattr(be, "_addn_plan", {}).get(getattr(n, "id", None)) if n is not None and n.block == "add" else None
        hw = getattr(be, "_normw", {}).get(nm) if nm is not None else None
        if hw is not None and hw[0].shape[-1] == a.shape[-1]:
            import weakref
            r, y, y16 = be.glue.add_rmsw2(a, b, hw[0], hw[1])
            be._anm = (nm, weakref.ref(r), r._version, hw[1], y, y16)        # taken by the next rmsnorm on the same unmodified r only
            return r
    if a.dtype != b.dtype and a.shape == b.shape and a.dim() > 0 and caps.on_accel(a) and caps.on_accel(b) and fastops() is not None \
            and torch.result_type(a, b) == torch.float32:
        # gfx1151 / RTX 3090, us, torch mixed add -> this: 1024 columns 1 row 24 / 2.8 -> 1.2 / 1.5, 8 rows 19 / 2.8 -> 1.1 / 1.5, 64 rows 1.5 / 2.9 -> 1.2 / 1.6
        from kyojin_core.backends.fuse_triton import add_f32
        return add_f32(a, b)
    return a + b


def split_gate(be, x, *, n_head, head_dim):
    if be.fused_ok(x) and x.dim() == 2 and head_dim & (head_dim - 1) == 0:
        return be.glue.split_halves(x, n_head, head_dim)
    xh = x.reshape(x.shape[0], n_head, 2 * head_dim)
    return xh[..., :head_dim].reshape(x.shape[0], -1), xh[..., head_dim:].reshape(x.shape[0], -1)


def qk_norm_rope(be, q, k, pos, *, weights, eps, weight_offset, dims, base, head_dim, norm16=False):
    """the per-head norms of q and k and their rope (rmsnorm, rmsnorm, rope_heads, rope_heads) in one launch (norm16: the norms rounded to fp16); None outside the kernel's contract"""
    if not (torch.is_tensor(pos) and pos.dim() == 1 and pos.device == q.device and pos.numel() == q.shape[0] and dims == head_dim
            and head_dim & (head_dim - 1) == 0 and q.dim() == k.dim() == 2 and q.shape[0] == k.shape[0] and q.shape[1] % head_dim == 0
            and k.shape[1] % head_dim == 0 and q.dtype == k.dtype and q.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and be.fused_ok(q) and be.fused_ok(k)):
        return None
    ws = [norm_weight(get_ops("torch"), be.__dict__.setdefault("_rmsw", {}), be.W(w) if hasattr(w, "fmt") else w, weight_offset or be.norm_bias) for w in weights]
    if any(w.shape != (head_dim,) for w in ws) or q.shape[1] == head_dim or k.shape[1] == head_dim:       # one head: rmsnorm's whole-row kernel
        return None
    return be.glue.qk_norm_rope(q, k, *(w.float().contiguous() for w in ws), pos.contiguous(), eps, base, head_dim, norm16)


def rope_heads(be, x, pos, *, dims, base, head_dim=None, mode="neox"):
    x = x.float()
    if mode == "neox" and head_dim and dims <= head_dim and dims % 2 == 0 and head_dim & (head_dim - 1) == 0 and be.fused_ok(x) and \
            torch.is_tensor(pos) and pos.dim() == 1:
        return be.glue.rope_neox_first(x, pos.to(x.device), dims, base, head_dim)
    if mode == "neox" and head_dim and dims < head_dim:        # HF partial rotary (Qwen3.5): the FIRST `dims` features of each head rotate
        sh = x.shape
        xh = x.reshape(x.shape[0], -1, head_dim)
        r = be._tref().rope_heads(xh[..., :dims].reshape(x.shape[0], -1), pos, dims=dims, base=base, head_dim=dims, mode="neox").reshape(x.shape[0], -1, dims)
        return torch.cat([r, xh[..., dims:]], -1).reshape(sh)
    return be._tref().rope_heads(x, pos, dims=dims, base=base, head_dim=head_dim, mode=mode)
