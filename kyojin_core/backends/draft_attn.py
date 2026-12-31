# SPDX-License-Identifier: MIT
"""Torch / Triton attention of the draft heads: split-K over the slot arena of heads that keep their own K/V (spec/heads/mtp_gqa.HeadArena), and over
the target's latent K/V for the block drafter that reads it (spec/heads/shared_kv). torch and triton are imported where a launch needs them."""
from __future__ import annotations

import math

from kyojin_core.backends import caps

_MERGE_WITH_OWN = []


def _merge_block_size(sp: int) -> int:
    """Power-of-two tile width for _merge_own_k, capped at 64 so large SP values tile."""
    return min(64, max(16, 1 << max(0, int(sp) - 1).bit_length()))


def _get_merge_with_own():
    """Lazily compile the Triton split-K + own-block + sink merge kernel (keeps CPU/no-triton imports clean)."""
    if not _MERGE_WITH_OWN:
        import triton
        import triton.language as tl

        @triton.jit
        def _merge_own_k(PM, PL, PA, OM, OL, OA, SINK, OUT, SP, H, T, HAS_SINK: tl.constexpr, DA: tl.constexpr, BS: tl.constexpr,
                         BDM: tl.constexpr, END: tl.constexpr):
            t = tl.program_id(0)
            h = tl.program_id(1)
            dd = tl.program_id(2) * BDM + tl.arange(0, BDM)
            th = t * H + h
            base = th * SP
            om = tl.load(OM + th).to(tl.float32)
            M = om
            for s0 in range(0, END if END else SP, BS):
                idx = s0 + tl.arange(0, BS)
                M = tl.maximum(M, tl.max(tl.load(PM + base + idx, mask=idx < SP, other=float("-inf")), 0))
            if HAS_SINK:
                snk = tl.load(SINK + h).to(tl.float32)
                M = tl.maximum(M, snk)
            ow = tl.exp(om - M)
            L = ow * tl.load(OL + th).to(tl.float32)
            acc = ow * tl.load(OA + th * DA + dd).to(tl.float32)
            for s0 in range(0, END if END else SP, BS):
                idx = s0 + tl.arange(0, BS)
                pm = tl.load(PM + base + idx, mask=idx < SP, other=float("-inf"))
                mk = pm > float("-inf")
                w = tl.where(mk, tl.exp(pm - M), 0.0)
                L += tl.sum(w * tl.load(PL + base + idx, mask=mk, other=0.0), 0)
                a = tl.load(PA + (base + idx)[:, None] * DA + dd[None, :], mask=mk[:, None], other=0.0)
                acc += tl.sum(w[:, None] * a, 0)
            if HAS_SINK:
                L += tl.exp(snk - M)
            tl.store(OUT + th * DA + dd, (acc / L).to(OUT.dtype.element_ty))

        def merge_with_own(pm, pl, pa, om, ol, oa, sinks, out_dtype):
            import torch
            T, H, SP = pm.shape
            D = pa.shape[-1]
            out = torch.empty((T, H, D), dtype=out_dtype, device=pm.device)
            # a wide row as merge_splits reads it (512 columns a program, 16 partials at a time): 64-column programs read it scattered
            bs, bdm = (16, 512) if D >= 512 and not D & (D - 1) else (_merge_block_size(SP), min(64, D))
            _merge_own_k[(T, H, D // bdm)](
                pm, pl, pa, om.contiguous(), ol.contiguous(), oa.contiguous(),
                sinks if sinks is not None else pm, out, SP, H, T,
                HAS_SINK=sinks is not None, DA=D, BS=bs, BDM=bdm, END=bs if SP <= bs else 0, num_warps=4,
            )
            return out

        _MERGE_WITH_OWN.append(merge_with_own)
    return _MERGE_WITH_OWN[0]


def _triton_ok() -> bool:
    try:
        import triton  # noqa: F401
        return True
    except ImportError:
        return False


def row_positions(rows: int, end: int, device):
    """the last committed position of a view of `end` rows, one per block row"""
    import torch
    return torch.full((rows,), int(end) - 1, dtype=torch.int64, device=device)


def latent_row_ok(n_heads: int, rank: int, rope: int, dtype: str, k_buf, ks) -> bool:
    """do the split-K kernels read this stored latent key row (16-bit, or int8 with fp16 scales `ks`) for a head that computes in `dtype`? A 16-bit
    store of the other type is read too: latent_partials casts the queries to it, as the target's own decode does (kpool_triton._full_q)"""
    import torch
    from kyojin_core.backends.kpool_mla_op import triton_shape_supported
    if ks is None:
        if k_buf.dtype not in (torch.float16, torch.bfloat16):
            return False
        dtype = "float16" if k_buf.dtype == torch.float16 else "bfloat16"
    else:
        if k_buf.dtype != torch.int8 or ks.dtype != torch.float16 or ks.ndim != 2 or int(ks.stride(1)) != 1:
            return False
    return triton_shape_supported(n_heads, rank, rope, "q8" if ks is not None else dtype)


def latent_partials(q_j, k_buf, ks, kv_pos, scale: float, R: int, key_window: int):
    """split-K partials (pm, pl, pa) of queries q_j over the committed rows [0, kv_pos + 1), or the last `key_window` of them"""
    import torch
    from kyojin_core.backends.triton_row_ops import alloc_splits
    if ks is None and q_j.dtype != k_buf.dtype:
        if k_buf.dtype == torch.float16:
            from kyojin_core.backends.gemv_triton import half_sat
            q_j = half_sat(q_j)
        else:
            q_j = q_j.to(k_buf.dtype)
    T, H, D = q_j.shape
    cap = int(k_buf.shape[0])
    if key_window > 0:
        from kyojin_core.backends import kpool_triton as KP
        CH = 64
        SP = max(1, (int(key_window) + CH - 1) // CH)
        pm, pl, pa = alloc_splits(T, H, SP, R, q_j.device)
        KP._mla_window_dec_kernel[(H // 16, SP, T)](
            q_j, k_buf, kv_pos, pm, pl, pa, q_j.stride(0), q_j.stride(1), k_buf.stride(0), float(scale), SP, H,
            int(key_window), BH=16, CH=CH, DA=R, DR=D - R, BD=64, BV=64, SPLIT=k_buf.dtype == torch.bfloat16, num_warps=4,
        )
        return pm, pl, pa
    from kyojin_core.backends import kpool_triton as KP
    from kyojin_core.backends.kpool_mla_op import mla_full_decode_stored
    kv_fmt = "q8" if ks is not None else str(k_buf.dtype).replace("torch.", "")
    wm = KP._wmma(q_j) if mla_full_decode_stored(q_j.device, T, H, R, D - R, q_j.dtype, kv_fmt) != "triton" else None
    if wm is not None and wm.supported(q_j, k_buf, kv_pos, R, ks) and wm._lib() is not None:
        from kyojin_core.backends.rocm.kernels import launch
        sp = 16 if cap <= 2048 else 32 if cap <= 65536 else 64
        pm, pl, pa = alloc_splits(T, H, sp, R, q_j.device)
        ksp, sks = wm._ks(ks)
        launch(wm._lib().mla_dec_launch, q_j, k_buf, kv_pos, pm, pl, pa, wm._KIND[q_j.dtype], R, D - R, H, T, sp,
               q_j.stride(0), q_j.stride(1), k_buf.stride(0), float(scale) * math.log2(math.e), wm.MIN_CHUNK, ksp, sks)
        return pm, pl, pa
    from kyojin_core.backends.triton_attn_rows import _latent_dec_kernel, latent_tiles
    SP, CH, BH, warps = latent_tiles(cap, ks is not None)
    while H % BH:
        BH //= 2
    pm, pl, pa = alloc_splits(T, H, SP, R, q_j.device)
    _latent_dec_kernel[(H // BH, SP, T)](
        q_j, k_buf, k_buf if ks is None else ks, kv_pos, pm, pl, pa, q_j.stride(0), q_j.stride(1), k_buf.stride(0),
        0 if ks is None else ks.stride(0), float(scale), 0.5, SP, H, BH=BH, CH=CH, DA=R, DR=D - R, BD=R // 4,
        Q8=ks is not None, SPLIT=q_j.dtype == torch.bfloat16, num_warps=warps, num_stages=1,
    )
    return pm, pl, pa


def merge_own_block(merge, q_j, partials, own_lat, own_kpe, own_val, hidden, sinks, scale: float):
    """the block's own causal rows (keys = own_lat [+ own_kpe], values own_val, rows under `hidden` masked) merged with the committed partials and the sinks"""
    import torch
    own_k = own_lat if own_kpe is None else torch.cat((own_lat, own_kpe), -1)
    own_sc = torch.matmul(q_j.float(), own_k.float().transpose(0, 1)) * scale
    own_sc = own_sc.masked_fill(hidden[:, None, :], float("-inf"))
    own_m = own_sc.amax(-1)
    own_p = torch.exp(own_sc - own_m[..., None])
    own_l = own_p.sum(-1)
    own_a = torch.matmul(own_p, own_val)
    return merge(*partials, own_m, own_l, own_a, sinks, q_j.dtype)


def slot_arena_refusal(n_head: int, n_kv: int, head_dim: int) -> str | None:
    """why the split-K kernels do not take a draft-head arena of this shape, None = they do. Asked before a round is captured
    (server/batch_engine.arena_draft_refusal): HeadArena's eager loop indexes each store, a captured graph would keep their old addresses"""
    if n_head <= 0 or n_kv <= 0 or n_head % n_kv or not caps.tile_width(head_dim):
        return f"no split-K attention for a head of {n_head} x {head_dim} over {n_kv} kv heads"
    from kyojin_core.attn_dispatch import forced_impl
    if forced_impl() == "torch":
        return "head attention forced to torch"
    try:
        from kyojin_core.backends import triton_gqa  # noqa: F401
    except ImportError:
        return "no triton for the head arena's attention"
    return None


def slot_arena_splitk(A, q, k, v, pos, *, n_head, n_kv, head_dim, B, R):
    """append and attend in place over every slot's own store of a head arena (its address row, no gather / mask); None where the kernel does not take it"""
    import torch
    ts = (q, k, v, pos, A.slots, A.t["pad"], A.t["tab"])
    if not all(torch.is_tensor(t) for t in ts):
        return None
    dev = q.device
    if not (all(caps.on_accel(t) for t in ts) and all(t.device == dev for t in ts)):
        return None
    dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if not (q.dtype in dtypes and k.dtype in dtypes and v.dtype in dtypes
            and q.dim() == k.dim() == v.dim() == 2
            and q.shape == (B * R, n_head * head_dim) and k.shape == (B * R, n_kv * head_dim) and v.shape == (B * R, n_kv * head_dim)
            and A.slots.numel() == B and A.slots.dtype in (torch.int32, torch.int64)
            and pos.numel() == B * R and pos.dtype in (torch.int32, torch.int64)):
        return None
    if A.ctx_b <= 0 or slot_arena_refusal(n_head, n_kv, head_dim) is not None:
        return None
    from kyojin_core.backends import triton_gqa
    from kyojin_core.backends.torch_static_store import arena_table
    stores, tab, slots = arena_table(A)
    p = pos.reshape(-1)
    if p.dtype != torch.int64:
        p = p.long()
    return triton_gqa.attn_decode_sessions(q, k, v, p, stores, tab, int(A.ctx_b), n_head, n_kv, head_dim, window=0, rows=R, slots=slots)
