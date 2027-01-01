# SPDX-License-Identifier: MIT
"""PyTorch implementations for kyojin_core.graph (OpTable, batched-row helpers, mrope helpers)."""
from __future__ import annotations

import numpy as np
import torch

from kyojin_core import determinism as _det
from kyojin_core.graph import ops as _ops
from kyojin_core.backends import host_copy
from kyojin_core.backends.common import make_project_out
from kyojin_core.backends.registry import FRAMEWORKS
from kyojin_core.backends.torch_sdpa_prefill import gqa_sdpa
from kyojin_core.graph.grouped_experts import first_tiles
from kyojin_core.graph.ops import _Shared


def _portable_project(y, Rd, w):
    from kyojin_core.ext.portable_glue import try_portable_project_out
    return try_portable_project_out(y, Rd, w)


class TorchOps(_Shared):
    kind = "torch"
    INDEX = "int64"
    absorb_each_tile = True
    xp = torch
    array = staticmethod(torch.as_tensor)
    FP16_STREAM = True              # graph/exec: the 16-bit residual stream contract
    HC_OUT16 = "float16"            # hc_input_norm: the 16-bit stream it hands a non-fp32 reference
    POS_CONTIGUOUS = False          # rope takes one position per row: stacked sessions share one call

    @property
    def HEAD_SCREEN(self) -> bool:
        """graph/head_screen, on with ROCm: 122 850 greedy tokens over 3 models with a 16-bit head, 0 different; step of a 95B MoE on gfx1151 at 1 / 4 / 8 rows
        43.2 / 72.5 / 95.7 -> 38.2 / 68.9 / 91.5 ms. CUDA: no served gain was measured.
        A Q6_K head (248 320 x 2048), 1 row: 1.99 ms -> 1.34 + 0.05 rescore; 4 862 greedy rows, 0 off the exact argmax (the int8 full head: 13)"""
        return bool(getattr(torch.version, "hip", None))

    # graph/draft_screen: a draft's head, ms for 131 072 x 3072. gfx1151, 1 row: 1.10 (4-bit copy) -> 0.445. RTX 3090, 1 / 4 rows: full 16-bit 0.92 / 0.93,
    # int8 copy 0.49 / 1.85, signs 0.14 / 0.37. Without a GPU the launch is missing and device_dense.draft_head_signs keeps the other copies
    DRAFT_SIGNS = True

    @property
    def HEAD_SCREEN_ROWS(self) -> int:
        """rows one launch of the Q4_K product reads the copy for: 2 to 16 on the integer matrix unit of gfx11 (foreign_quant_kernels._kq_wmma)"""
        return 16 if self.HEAD_SCREEN else 8

    # a top-k draw screens too (the k-th value is one topk). MLX keeps the full head: M5 Ultra, 262 144 x 3072, a top-64 step full -> screened, 1 row
    # 10.1 -> 10.6 / 12.3 ms, 4 rows 13.4 -> 12.9 (every one of the top 64 kept): no gain
    HEAD_SCREEN_TOPK = True

    def as_long(self, values, dev):
        host = isinstance(values, (range, np.ndarray)) or isinstance(values, (list, tuple)) and all(isinstance(v, (int, np.integer)) for v in values)
        if dev is None or not host:                                             # a tensor, a scalar, nested or device values: as torch takes them
            return torch.as_tensor(values, dtype=torch.long, device=dev)
        a = np.asarray(values, np.int64)
        return self._known(self.send(a, dev), a.reshape(-1).tolist())           # queued: a blocking copy here waits for every launch before it

    def positions(self, pos, ref):
        if self.is_tensor(pos):
            return pos
        return self._known(self.arange(pos[0], pos[-1] + 1, self.device_of(ref)), list(range(pos[0], pos[-1] + 1)))

    def _known(self, t, rows):
        """graph/poshint reads these values instead of the card's: they hold until the tensor is written again (its version). Card tensors only"""
        if t.is_cuda and not t.is_inference():
            t.host_rows = (t._version, rows)
        return t

    def send(self, a, dev):
        t = torch.from_numpy(np.ascontiguousarray(a))
        if not torch.cuda.is_available() or torch.device(dev).type != "cuda" or torch.cuda.is_current_stream_capturing():
            return t.to(dev)
        return t.pin_memory().to(dev, non_blocking=True)                         # the host allocator keeps the rows until they are read
    def send_long(self, values, dev): return self.send(np.asarray(values, np.int64), dev)
    def own_copy(self, x): return x.detach().clone()
    def input_sig(self, x): return x.data_ptr(), tuple(x.shape), tuple(x.stride()), x.dtype, x.device, x._version     # a view of the same rows is the same input
    def held_input(self, x): return x                                            # its address cannot be reused

    def can_pin(self): return torch.cuda.is_available()                          # CUDA and HIP builds
    def accelerator(self): return torch.accelerator.current_accelerator()        # the active device, None without one
    def host_bytes(self, n, pin=False): return torch.empty(n, dtype=torch.uint8, pin_memory=pin and torch.cuda.is_available())

    def rmsnorm(self, x, w, eps):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)

    def rms32(self, x, w, eps):
        """fp32 RMSNorm over the last dim times w (w: [D], or [.., D] per head). F.rms_norm where torch has it: one fused kernel on
        CUDA / ROCm (torch >= 2.8) instead of ~7 elementwise launches. w None: unweighted."""
        x = x.float()
        fused = hasattr(torch.nn.functional, "rms_norm") if _ops._FUSED_RMS is None else _ops._FUSED_RMS
        if fused:
            D = x.shape[-1]
            if w is not None and w.dim() == 1:
                return torch.nn.functional.rms_norm(x, (D,), w, eps)
            y = torch.nn.functional.rms_norm(x, (D,), None, eps)
            return y if w is None else y * w
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        return y if w is None else y * w

    def linear(self, x, w, bias=None): return torch.nn.functional.linear(x, w, bias)

    def sdpa(self, q, k, v, mask=None, scale=1.0):
        g = q.shape[1] // k.shape[1]
        if g > 1:
            k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
        if isinstance(mask, str):                       # "causal": the queries are the last rows of the keys (torch's is_causal aligns them with the first)
            T, n = q.shape[2], k.shape[2]
            mask = torch.arange(n, device=q.device)[None, :] <= torch.arange(n - T, n, device=q.device)[:, None]
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)

    def key_rows(self, q, k, v, idx, valid, scale, sinks, pos_q, pos_k, window):
        """a few rows: torch_key_attn_rows, each key read once for the heads that share it. More: the portable core (one block per (t, head)); D 512 takes key_attend"""
        from kyojin_core.backends import torch_key_attn_rows as KR
        if sinks is None and not window and q.shape[0] <= KR.ONE_SESSION and KR.attends(q, [k], [v], idx.shape[1]):
            ids = torch.where(valid, idx, -1).int()
            return KR.attend(q, ids, [(k, v, k.stride(0), k.stride(1))] * q.shape[0], scale, n_kv=k.shape[1]).to(q.dtype)
        if q.shape[0] < 4 or q.shape[2] > 256:
            return None
        from kyojin_core.ext import portable_glue as _pg
        return _pg.try_portable_sparse_gqa(q.contiguous(), k, v, idx, valid, scale, sinks, pos_q, pos_k, window)

    def softmax(self, x, axis=-1): return torch.softmax(x if x.dtype == torch.float64 else x.float(), axis)

    def top_sorted(self, x, k):
        from kyojin_core.backends.torch_topk import top_sorted
        return top_sorted(x, k)

    def argsort(self, x, axis=-1): return torch.argsort(x, dim=axis, stable=True)
    def exp2(self, x): return torch.exp2(x)
    def logaddexp2(self, a, b): return torch.logaddexp2(a, b)
    PAIR_ID_DTYPE = "int32"         # expert ids of the grouped pairs, as the decode kernels read them
    def pair_groups(self, flat, k, n_expert): return None                       # no one-launch grouping: graph/expert_pass sorts
    def expert_order(self, flat, n_expert): return torch.sort(flat.to(torch.int16) if n_expert <= 32767 else flat, stable=True)[1]     # 16-bit keys: 2 radix passes
    def sorted_counts(self, ids, n): return torch.searchsorted(ids, torch.arange(n + 1, dtype=ids.dtype, device=ids.device)).diff().tolist()   # counted on the device
    def unsort(self, y, order, inv=None): return _det.unsort(y, order)           # one scatter to unique rows
    def expert_tiles(self, flat, n_expert, tile):
        """(order, first row of every expert, first tile of every expert) of the flat expert ids: graph/grouped_experts.Tiles"""
        from kyojin_core.backends.moe_sort import sort_offsets
        order, off = sort_offsets(flat, n_expert, self._SORT_BOUNDS)
        return order, off, first_tiles(self, off, tile)
    _SORT_BOUNDS: dict = {}         # sort_offsets' bounds per device and expert count: no allocation inside a graph capture
    def gather(self, x, idx, axis=0): return torch.index_select(x, axis, idx)

    def cast(self, x, dtype):
        return x.to(getattr(torch, dtype) if isinstance(dtype, str) else dtype)

    def put(self, a, device=None, non_blocking=False):
        t = torch.from_numpy(np.ascontiguousarray(a))
        return t if device is None else host_copy.move(t, device, non_blocking)

    def host(self, x): return host_copy.move(x.detach(), "cpu").numpy()
    def to(self, x, device, non_blocking=False): return host_copy.move(x, device, non_blocking)
    def device_of(self, x): return x.device
    def contiguous(self, x): return x.contiguous()
    def owned(self, x): return x.detach() if x._base is not None else x
    def amax(self, x, axis): return x.amax(axis)
    def eval(self, *xs): pass

    TRACES = FRAMEWORKS["torch"]["traces"]                  # eager: no whole-function compile, buffers written in place
    def nograd(self): return torch.no_grad()
    def overwrite(self, bufs, rows):
        """the buffers filled with rows[0], rows[1], ... in place (a captured graph holds their addresses)"""
        if len(bufs) == 1:
            bufs[0].copy_(rows[0])
        else:
            torch._foreach_copy_(bufs, list(rows.unbind(0)))
        return bufs
    def set_rows(self, buf, start, rows):
        buf[start:start + rows.shape[0]] = rows
        return buf
    def slice_update(self, a, b, start, axis):
        """b written into a at `start` along `axis`, in place"""
        a.narrow(axis, start, b.shape[axis]).copy_(b)
        return a
    def compile(self, fn): return fn
    def fq8(self, x):
        from kyojin_core.weights.fake_quant import fp8_ue8m0
        return fp8_ue8m0(self, x)
    def fq8_linear(self, x, w, be):
        x = self.fq8(x)
        if torch.is_tensor(w) and w.is_floating_point():
            rt = torch.promote_types(x.dtype, w.dtype)
            return torch.nn.functional.linear(x.to(rt), w.to(rt))
        return be.linear(x, weight=w)
    def norm_kernel(self, x, w, eps, be): return be.rmsnorm(x, eps=eps, weight=w).to(x.dtype)
    def arange(self, a, b, device, dtype=None): return torch.arange(a, b, dtype=dtype, device=device)
    def cat_into(self, parts, out):
        if parts[0].dtype == out.dtype:
            torch.cat(parts, out=out)
        else:
            out.copy_(torch.cat(parts))
    def host_zeros(self, shape, dtype, pin): return torch.zeros(shape, dtype=getattr(torch, dtype), pin_memory=pin)
    def pinned_ok(self, device):
        from kyojin_core.backends import caps
        return torch.cuda.is_available() and caps.on_accel(device)
    def capture_pool(self, device, graphs: dict, pool):
        """the memory pool the captured graphs of one drafter share: a new one when none of them is live"""
        from kyojin_core.backends import caps
        if not caps.current(torch).accel or not caps.on_accel(device):
            return None
        if pool is None or not any(o[0].live() for o in graphs.values()):
            return torch.cuda.graph_pool_handle()
        return pool
    def graph_fn(self, fn, caps, states, **kw):
        """a captured CUDA graph around fn (backends/cuda/graph_decode.GraphFn)"""
        from kyojin_core.backends.cuda.graph_decode import GraphFn
        return GraphFn(fn, caps, states=states, **kw)
    def state_caps(self, state):
        from kyojin_core.backends.cuda.graph_decode import _state_caps
        return _state_caps(state)
    def slot_attend(self, q, k, v, mask):
        """q [B, R, NH, HD] over per-slot fp16 caches k / v [B, NKV, S, HD] (GQA), boolean mask [B, 1, R, S] -> [B, NH, R, HD]"""
        return gqa_sdpa(q.half().transpose(1, 2), k, v, mask)
    def draft_device(self, table, dev):
        if dev is None:
            dev = table.device if torch.is_tensor(table) else ("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(dev)
    def draft_packed(self, dev) -> bool:
        from kyojin_core.backends import foreign_quant_kernels as FQ
        return FQ.packed_pack_served(dev)
    DRAFT_F32 = True            # block drafters: norms, codebooks and rows in fp32, the products in the weight's dtype
    def stored_weight(self, w, dtype): return w            # the kernels read the handle
    def packed_linear(self, x, w, owner):
        """x @ a packed NVFP4 composite"""
        from types import SimpleNamespace
        from kyojin_core.backends import foreign_quant_kernels as FQ
        if not hasattr(owner, "_fq_owner"):
            owner._fq_owner = SimpleNamespace()
        return FQ.linear(owner._fq_owner, x if x.dtype in (torch.float16, torch.float32) else x.float(), w)
    def draft_glu(self, g, u):
        from kyojin_core.ext.portable_glue import swiglu
        return swiglu(g, u)
    def draft_launches(self) -> bool:
        from kyojin_core.backends import caps
        return caps.current().draft_launch and torch.cuda.is_available()
    def draft_attend_sessions(self, q, k, v, rings, anchors, window: int, ctx_window: int, causal: bool):
        if not (q.is_cuda and self.draft_launches()):
            return None
        from kyojin_core.backends import draft_triton
        return draft_triton.attend(q, k, v, rings, anchors, window=window, ctx_window=ctx_window, causal=causal)
    def draft_ring_write(self, k, v, pos, who, rings) -> bool:
        if not (k.is_cuda and self.draft_launches()):
            return False
        from kyojin_core.backends import draft_triton
        return draft_triton.ring_write(k, v, pos, who, rings)
    def draft_tree(self, table, root, k, kids, rows):
        from kyojin_core.ext.portable_glue import LAUNCH
        from kyojin_core.graph import glue_ops as GO
        return GO.draft_tree(LAUNCH, table, root, k, kids, rows)
    def group_conv(self, x, base, dyn, gs, nb, side):
        from kyojin_core.ext.portable_glue import LAUNCH
        from kyojin_core.graph import glue_ops as GO
        return GO.group_conv(LAUNCH, x, base, dyn, gs, nb, side)
    def rope_tnh(self, x, theta, offset):
        """one launch on a card (glue_ops.rope_heads); offset: the first position (host or device), or one position per row"""
        if x.is_cuda and theta > 0:
            from kyojin_core.ext.portable_glue import try_portable_rope_heads
            T = x.shape[0]
            if torch.is_tensor(offset):
                pos = offset if offset.numel() == T and offset.dim() else torch.arange(T, device=x.device) + offset
            else:
                pos = torch.arange(offset, offset + T, device=x.device)
            y = try_portable_rope_heads(x.contiguous(), pos.long(), dims=x.shape[-1], base=theta, mode="neox", rot_first=True)
            if y is not None:
                return y
        return super().rope_tnh(x, theta, offset)
    def top_any(self, x, k):
        """the k largest of the last axis, ties to the lower id, in no useful order"""
        from kyojin_core.backends.torch_topk import top_ids
        return top_ids(x, k)

    def mask_fill(self, x, mask, value): return x.masked_fill(mask, value)
    def drop_from(self, p, c, empty): return p.masked_fill_(p >= c, empty)
    def markov(self, w1, w2, prev):
        v = (torch.index_select(w1, 1, prev.reshape(1))[:, 0] if torch.is_tensor(prev) else w1[:, prev]).float()
        try:
            from kyojin_core.backends import gemv_triton as _gt
            if _gt.gemv_ok(v.unsqueeze(0), w2, 1):
                return _gt.gemv(v.unsqueeze(0), w2, groups=1, out_dtype=torch.float32)[0]
        except Exception:                                              # noqa: BLE001
            pass
        return w2.float() @ v
    def same_device(self, have, want) -> bool: return have == torch.empty(0, device=want).device      # "cpu" == "cpu:0", "cuda" == "cuda:0"
    def set_index_window(self, state, need):
        """the draft chain scores the live blocks (bucketed), not the served-ctx buffer"""
        from kyojin_core.backends.cuda.graph_decode import set_index_window
        set_index_window(state, need)
    def release_cache(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    def load_file(self, path, device):
        from safetensors.torch import load_file
        return load_file(path, device=str(device))
    def zeros(self, shape, dtype, ref=None):
        """dtype = name or array dtype; ref = an array (its device) or a device"""
        return torch.zeros(shape, dtype=getattr(torch, dtype) if isinstance(dtype, str) else dtype, device=getattr(ref, "device", ref))
    def empty(self, shape, dtype, ref=None):
        """zeros() without the fill: for buffers a kernel writes entirely"""
        return torch.empty(shape, dtype=getattr(torch, dtype) if isinstance(dtype, str) else dtype, device=getattr(ref, "device", ref))
    def static_copy(self, bufs: dict, key, src, device):
        """src copied into the buffer bufs[key] a captured graph reads (its address holds while shape, dtype and device do)"""
        buf = bufs.get(key)
        if buf is None or buf.shape != src.shape or buf.dtype != src.dtype or not self.same_device(buf.device, device):
            buf = bufs[key] = torch.empty(src.shape, dtype=src.dtype, device=device)
        return buf.copy_(host_copy.pinned(src, buf.device), non_blocking=True)
    def host_ints(self, values, dtype): return torch.tensor(values, dtype=getattr(torch, dtype))
    def start_of(self, x): return x.data_ptr()
    def same_start(self, view, buf): return view.data_ptr() == buf.data_ptr()
    def new_rows(self, like, cap): return like.new_empty((cap, *like.shape[1:]))
    def put_rows(self, buf, rows, at, axis):
        """buf with `rows` (cast to its dtype) at the positions `at` along axis: written IN PLACE (capture-safe: device positions, no host read)"""
        return buf.index_copy_(axis, at.reshape(-1).to(device=buf.device, dtype=torch.long), rows.to(buf.dtype))
    def weighted_slots(self, y, w, dtype):
        """graph/moe_block.combine in one launch on a card, None elsewhere"""
        if not (torch.is_tensor(y) and y.is_cuda and torch.is_tensor(w)):
            return None
        from kyojin_core.backends import fastops_triton
        return fastops_triton.weighted_slots(y, w, torch.float32 if dtype is None else self.dtype_of(dtype) if isinstance(dtype, str) else dtype)
    def softplus(self, x): return torch.nn.functional.softplus(x)
    def where(self, c, a, b): return torch.where(c, a, a.new_full((), b) if torch.is_tensor(a) and not torch.is_tensor(b) else b)
    def clamp_min(self, x, v): return x.clamp(min=v)
    def top_idx(self, x, k): return torch.sort(x, dim=-1, descending=True, stable=True).indices[..., :k]   # stable: ties -> lowest index first
    def cast_like(self, x, ref): return x.to(device=ref.device, dtype=ref.dtype)
    def silu(self, x): return torch.nn.functional.silu(x)

    def silu_mul(self, g, u):
        """silu(g) * u in one launch on an accelerator, None = the two ops (where they are faster: caps.silu_mul_elems, 3 << 16 for bf16)"""
        if not g.is_cuda or g.dtype == torch.float32:
            return None
        from kyojin_core.backends import caps
        if g.numel() > (3 << 16 if g.dtype == torch.bfloat16 else caps.build().silu_mul_elems):
            return None
        from kyojin_core.ext import portable_glue
        return portable_glue.try_portable_swiglu(g, u)

    def sort(self, x, axis): return torch.sort(x, dim=axis).values
    def repeat_heads(self, x, rep, axis): return x.repeat_interleave(rep, axis)

    def take_along(self, x, idx, axis=-1): return torch.take_along_dim(x, idx.long(), axis)       # idx broadcasts against x off `axis`
    def permute(self, x, *axes): return x.permute(*axes)
    def absorb(self, x, w): return x @ w.to(x.dtype).swapaxes(-1, -2)                  # MLA absorb product (graph/mla_forward)
    def dense_tile(self, T, H, K): return max(1, min(T, (32 << 20) // (H * K * 4)))   # query rows per [H, rows, K] fp32 score tile (32 MiB)
    def tile_eval(self, x): pass
    def relu(self, x): return torch.relu(x)
    def gelu_tanh(self, x): return torch.nn.functional.gelu(x, approximate="tanh")
    def fused(self, key, fn): return fn
    def fp8_round(self, x): return x.to(torch.float8_e4m3fn).float()
    def pool_key_lists(self, sel, n_tot):
        """two Triton launches (triton_kpool_ids), None off the GPU or outside their contract"""
        if not sel.pos.is_cuda or sel.select_tail is None:
            return None
        try:
            from kyojin_core.backends import triton_kpool_ids as tk
        except ImportError:
            return None
        return tk.direct_indices(sel.top_p, sel.valid_p, sel.pos, sel.k, sel.select_tail, n_tot)

    def falses(self, shape, like): return torch.zeros(shape, dtype=torch.bool, device=like.device)
    def put_along(self, x, idx, src, axis): return x.scatter(axis, idx, src)
    def eye(self, n, ref): return torch.eye(n, dtype=ref.dtype, device=ref.device)
    def addmm(self, base, a, b): return torch.addmm(base, a, b)
    def layer_norm(self, x, w, bias, eps): return torch.nn.functional.layer_norm(x, (x.shape[-1],), w, bias, eps)

    def pow2_ceil(self, x):
        m, e = torch.frexp(x)
        return torch.ldexp(torch.ones_like(m), e - (m == 0.5).to(e.dtype))

    def draw(self, p, gen): return torch.multinomial(p, 1, generator=gen)          # one token per probability row
    def uniform(self, shape, gen, ref): return torch.rand(shape, generator=gen, device=ref.device, dtype=torch.float32)
    def cumprod(self, x, axis): return x.cumprod(axis)
    def cummax(self, x, axis): return torch.cummax(x, axis).values
    ANGLE = "float64"                # dtype of the rotary angles
    def rows_repeated(self, x) -> bool: return x.stride(0) == 0
    def same(self, a, b) -> bool: return torch.equal(a, b)
    def capturing(self, x) -> bool: return x.is_cuda and torch.cuda.is_current_stream_capturing()
    def hip_build(self) -> bool: return bool(getattr(torch.version, "hip", None))

    def stream_capturing(self) -> bool: return torch.cuda.is_current_stream_capturing()

    def resolved_device(self, dev):
        d = torch.device(dev)                                        # "cuda" != "cuda:0" for torch.device: compare resolved devices
        return torch.device("cuda", torch.cuda.current_device()) if d.type == "cuda" and d.index is None else d

    def stack_rows(self, rows):
        """[V] rows as [N, V]: a view when they are the consecutive rows of one tensor (the logits of a batched step), else a copy"""
        a, b = rows[0], rows[0]._base
        n, at = a.numel(), a.storage_offset()
        if b is not None and n and all(r._base is b and r.dtype == a.dtype and r.shape == (n,) and r.stride() == (1,) and r.storage_offset() == at + i * n for i, r in enumerate(rows)):
            return a.as_strided((len(rows), n), (n, 1))
        return torch.stack(list(rows))

    def is_tensor(self, x) -> bool: return torch.is_tensor(x)
    def owns_data(self, x) -> bool: return x._base is None                # a view may alias the block's state: copied

    def as_index(self, a, like): return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.long, device=like.device)
    project_out = staticmethod(make_project_out(
        key_fn=lambda y: y.device, convert_r=lambda R, y: R.to(y.device), fused_fn=_portable_project,
        to_f32=lambda y: y.float(), cast_to=lambda z, dt: z.to(dt)))

    def sync_device(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
