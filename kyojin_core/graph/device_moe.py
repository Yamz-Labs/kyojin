# SPDX-License-Identifier: MIT
"""Routed-expert kernels of the GPU device backends, once: one kernel per stored expert layout, `(MoeCall) -> result | None` (None = decline).

Each backend lists the kernels it serves in its table (graph/moe_block.run_experts). `c.be` supplies `xp` (array library), `K` (its kernel namespace:
moe_experts_decode / moe_experts_prefill) and, its row limits."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from kyojin_core.backends import caps
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.graph import expert_offload
from kyojin_core.graph import packed_experts as PX
from kyojin_core.graph.expert_pass import ExpertKernels, climb
from kyojin_core.graph.moe_block import in_slices, relu2_limit, split_act
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.weight_cache import Raw, raw_bytes
from kyojin_core.weights.formats import EXL3_FMT, Q8_0_FMT


def relu2_stacks(act, up, down) -> bool:
    """clamped ReLU2 experts on lazy MXFP4 stacks (up / down, no gate): what mxfp4_stacks serves, up to its 8-row launches with fixed shapes and no host read"""
    return (getattr(up, "fmt", None) == "stack" and getattr(down, "fmt", None) == "stack" and hasattr(up, "_name") and isinstance(act, str)
            and act.startswith("relu2_clamp@"))


def down_by_input_allowed(up) -> bool:
    """the down stack may be stored by input only beside an up stack (packed) that the same kernels read: with row addresses (else a prompt has none to give
    and a decode row falls back to GEMVs that read any down stack by output), an input width of whole 128, and no offload (its copies of a stack are by output)"""
    return up.row_ptrs is not None and up.n_in % 128 == 0 and not expert_offload.enabled()


def mxfp4_stacks(c):
    """MXFP4 safetensors experts (stacked, relu2 clamp): packed once on the device, then the GEMV decode"""
    be = c.be
    up, down = c.up, c.down
    if not (c.gate_up is None and c.gate is None and caps.on_accel(c.x) and relu2_stacks(c.act, up, down)):
        return None
    from kyojin_core.backends import mxfp4_moe as mx4
    packed = be.__dict__.setdefault("_mx_packed", {})
    u, d = (packed.get(id(s)) for s in (up, down))
    if u is None:
        u = packed[id(up)] = (up, mx4.from_stack(up, c.x.device))
    if d is None:
        st = mx4.from_stack(down, c.x.device)
        d = packed[id(down)] = (down, mx4.by_input(st, int(c.sel.shape[-1])) if down_by_input_allowed(u[1]) else st)
    return PX.run(be.packed_kernels(c.x), c.x, c.sel, c.w, act=c.act, gate_up=u[1], down=d[1])


NVFP4_HEADROOM = 4 << 30     # device bytes left for the KV, the graphs and the passes after a layer's stacks


def _nvfp4_stack(be, stacks: tuple, device):
    """one PackedExperts [E, len(stacks) * N, K] (rows of the first stack, then the next) with its per-expert factor, from per-expert stored NVFP4
    matrices (weights/gguf_common.PerExpertStack), uploaded as stored. None: another format, two global scales inside one expert, or no room."""
    from kyojin_core.weights.nvfp4 import stored_parts
    E = int(stacks[0].shape[0])
    mats = [[s.bind(s.pattern.format(E=e)) for s in stacks] for e in range(E)]
    N, K = (int(v) for v in mats[0][0].shape)                           # the composite's logical shape (the stack's own shape counts stored bytes)
    if any(getattr(t, "fmt", None) != "nvfp4" or tuple(t.shape) != (N, K) for row in mats for t in row):
        return None
    xp, rows = be.xp, N * len(stacks)
    if E * rows * (K // 2 + K // 16) > get_runtime("torch").mem_info(device)[0] - NVFP4_HEADROOM:
        return None
    q = xp.empty((E, rows, K // 2), dtype=xp.uint8, device=device)
    sc = xp.empty((E, rows, K // 16), dtype=xp.uint8, device=device)

    def read(row):
        parts = [stored_parts(t) for t in row]
        return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])), {p[2] for p in parts}

    factors = []
    with ThreadPoolExecutor(8) as pool:
        for at in range(0, E, 64):                                    # 64 experts in host memory at a time
            got = list(pool.map(read, mats[at:at + 64]))
            if any(len(g) != 1 for _, g in got):
                return None
            factors += [g.pop() for _, g in got]
            for dst, i in ((q, 0), (sc, 1)):
                dst[at:at + len(got)].copy_(xp.from_numpy(np.stack([a[i] for a, _ in got])))
    return PX.PackedExperts(q, sc, "nvfp4", xp.tensor(factors, dtype=xp.float32, device=device))


def nvfp4_stacks(c):
    """gated NVFP4 experts stored one tensor each (gate / up / down): stacked once on the device as stored, then the packed kernels (few rows:
    fixed launches, no host read, capturable; prompts: the matrix-unit rows)"""
    be, three = c.be, (c.gate, c.up, c.down)
    if not (c.gate_up is None and all(getattr(t, "fmt", None) == "stack" and hasattr(t, "bind") for t in three) and caps.on_accel(c.x)
            and c.x.dim() == 2 and c.sel.dim() == 2 and split_act(c.act, c.clamp)[0] in ("situ", "swiglu", "silu", "geglu")):
        return None
    held = be.__dict__.setdefault("_nvfp4_packed", {})
    key = (*(id(t) for t in three), str(c.x.device))
    if key not in held:
        if caps.capturing():                                          # built by the eager steps before a capture, never inside one
            return None
        if getattr(c.gate.bind(c.gate.pattern.format(E=0)), "fmt", None) != "nvfp4":     # another format: not this kernel's, nothing to say
            held[key] = (three, None)
            return None
        down = _nvfp4_stack(be, (c.down,), c.x.device)
        gate_up = None if down is None else _nvfp4_stack(be, (c.gate, c.up), c.x.device)
        held[key] = (three, None if gate_up is None else (gate_up, down))
        if gate_up is None:                                           # said once per layer: what follows is the reference loop (no capture)
            print(f"[kyojin] experts {c.gate.pattern}: not stacked (format, two scales in one expert, or device room)", flush=True)
    pair = held[key][1]                                               # (gate_up, down), None = not stackable here
    p = None if pair is None else be.packed_kernels(c.x)
    return None if p is None else PX.run(p, c.x, c.sel, c.w, act=c.act, gate_up=pair[0], down=pair[1], beta=c.beta, linear_beta=c.linear_beta,
                                         clamp=c.clamp, n_expert=c.n_expert)


BLOCK_BYTES = {"nvfp4": (64, 36), Q8_0_FMT: (32, 34)}        # stored expert bytes: values per block, bytes per block


def _stored(be, t, dev):
    """(device uint8 [E, rows, row_bytes], format, the holder's own scales | None) of stacked expert bytes: a holder (.raw / .scale / .q8), a Raw wrapper,
    or a stored tensor of logical [E, rows, cols] copied to the device once; None for anything else"""
    if hasattr(t, "raw"):
        return t.raw, Q8_0_FMT if t.q8 else "nvfp4", t.scale
    shape = tuple(getattr(t, "shape", ()))
    if not isinstance(t, Raw) and len(shape) != 3:
        return None
    b = raw_bytes(t, dev, be.__dict__.setdefault("_raw", {}), be.xp)
    if b is None:
        return None
    data = b[0] if isinstance(t, Raw) else b[0].reshape(int(shape[0]), int(shape[1]), -1)
    return (data, b[1], None) if data.dim() == 3 else None


def geometry(g, d):
    """(D, FF) of the stored stacks gate_up [E, 2 FF, D] and down [E, D, FF], read from their bytes; None when the two do not belong together"""
    (n, up, gb), (m, D, db) = g[0].shape, d[0].shape
    if g[1] != d[1] or n != m or up % 2:
        return None
    vals, size = BLOCK_BYTES[g[1]]
    return (int(D), int(up) // 2) if gb * vals == D * size and db * vals == (up // 2) * size else None


def stored_bytes(c):
    """NVFP4 / Q8_0 experts as stored, SiTU: the decode kernel (graph capturable, no host sync) for few rows, as slices of its row count up to
    K.slice_rows (batched spec verify, users x depth + 1), beyond the grouped prefill kernel"""
    be, x, K = c.be, c.x, c.be.K
    if not (c.act == "situ" and c.beta > 0.0 and caps.on_accel(x) and x.dim() == 2 and x.shape[0] >= 1 and c.gate_up is not None and c.down is not None
            and K.available()):
        return None
    g, d = _stored(be, c.gate_up, x.device), _stored(be, c.down, x.device)
    size = None if g is None or d is None else geometry(g, d)
    if size is None or size[0] != x.shape[1]:
        return None
    k, q8 = int(c.sel.shape[-1]), g[1] == Q8_0_FMT
    rows = K.expert_rows(*size, k, q8)
    if not rows or not K.prefill_takes(*size, k):
        return None
    s_gu, s_dn = (own if s is None else s.float().reshape(-1).contiguous() for s, own in ((c.gate_up_scale, g[2]), (c.down_scale, d[2])))
    if K.slice_rows <= 8:
        be.decode_rows_fast = 8                                         # above 8 rows every block takes its prefill path: ~2x the step
    return climb(RawKernels(be, (g[0], d[0], s_gu, s_dn, c.beta, c.linear_beta, q8), rows), c)


class RawKernels(ExpertKernels):
    """the decode and prompt launches of `be.K` on raw stored bytes; `stacks` = their arguments after the routed rows, `rows` = the rows of one
    decode launch. One of the two takes every call"""

    def __init__(self, be, stacks: tuple, rows: int):
        self.be, self.stacks, self.rows = be, stacks, rows

    def few_rows(self, c):
        K, T = self.be.K, c.x.shape[0]
        if T > max(8, K.slice_rows):
            return None
        return in_slices(get_ops("torch"), self.rows, lambda x, sel, w: K.moe_experts_decode(x, sel, w, *self.stacks), c.x, c.sel, c.w)

    def fused(self, c):
        be = self.be
        return be.K.moe_experts_prefill(c.x, c.sel.to(be.xp.int32).contiguous(), c.w, *self.stacks,
                                        so=getattr(be, "so", None), scratch=be.__dict__.setdefault("_moe_pf_sc", {}))


def _handles_kq(c) -> bool:
    from kyojin_core.backends.foreign_quant_kernels import can_handle_moe_kq
    return can_handle_moe_kq(c.x, c.act, c.gate, c.up, c.down, beta=c.beta, linear_beta=c.linear_beta)


def kq_stacks(c):
    """separate gate / up / down K-quant stacks: the grouped K-quant kernels"""
    be = c.be
    if not _handles_kq(c):
        return None
    from kyojin_core.backends.foreign_quant_kernels import moe_experts_kq
    return moe_experts_kq(be, c.x, c.sel, c.w, gate=c.gate, up=c.up, down=c.down, clamp_lim=split_act(c.act, 0.0)[1])


def exl3_stacks(c):
    """EXL3 experts: the trellis kernels of the Exl3 mixin"""
    be = c.be
    from kyojin_core.backends import exl3_kernels as EK
    two = c.gate is None and relu2_limit(c.act) is not None and EK._all_stack(c.gate_up if c.up is None else c.up, c.down)      # 2-matrix
    if not (two or (EK._is_exl3(c.gate_up) and EK._is_exl3(c.down)) or EK._all_stack(c.gate, c.up, c.down)):
        return None
    from kyojin_core.backends.exl3_kernels import Exl3Mixin
    return Exl3Mixin.moe_experts(be, c.x, c.sel, c.w, **c.kw())


def lazy_stacks(c, parent):
    """host-viewed stored stacks `parent` (the next class in line) cannot multiply: wrapped once per (name, device) into a LazyStack. K-quant stacks go on as they are"""
    raw = c.be.__dict__.setdefault("_raw", {})
    if _handles_kq(c):
        return parent(c.x, c.sel, c.w, **c.kw())
    from kyojin_core.backends.torch_weights_backend import LazyStack

    def stack(t):
        if (t is not None and hasattr(t, "view") and hasattr(t, "fmt") and not hasattr(t, "mm") and t.fmt != EXL3_FMT and not getattr(t, "parts", None)):
            key = ("_lazy", t.name, str(c.x.device))
            if key not in raw:
                raw[key] = LazyStack(t, c.x.device)
            return raw[key]
        return t

    kw = c.kw()
    kw.update(down=stack(c.down), gate_up=stack(c.gate_up), gate=stack(c.gate), up=stack(c.up))
    return parent(c.x, c.sel, c.w, **kw)
