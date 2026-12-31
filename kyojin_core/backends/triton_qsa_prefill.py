"""Gathered block-sparse GQA prefill for a block-top-k indexer selection (QSA-style: query row t sees the r-token blocks the indexer picked among its
completed blocks, plus its own unfinished tail [cc*r, t]; rows with few completed blocks see everything before them). One Triton flash pass per
(group of R consecutive query rows, kv head): the kernel walks the UNION of the group's selected blocks (sorted, built by torch on the device, no host
sync) and a per-row membership byte keeps every (row, key) pair counted once, so a chunk costs ~rows x budget keys instead of rows x context, read
once per group instead of once per row. CUDA & ROCm Triton (fp16 tensor-core dots, fp32 softmax / accumulation, base-2 logits).

graph/qsa_allow.BlockRows carries the selection (top_b [T, k] block ids, q_ends [T] = position + 1) from the indexer to attn_gqa; any consumer without the
kernel reads the same set through to_dense_mask."""
from __future__ import annotations


import torch
import triton
import triton.language as tl

from kyojin_core.backends import caps
from kyojin_core.backends.triton_row_ops import fold
from kyojin_core.graph.qsa_allow import BlockRows


@triton.jit
def _compact_union_kernel(PACKED, U, M, NU, W, P, sp_g, su_g, BLOCK: tl.constexpr):
    grp = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    v = idx < W
    p = tl.load(PACKED + grp * sp_g + idx, mask=v, other=(P << 5))
    b = p >> 5
    lr = p & 31
    valid = v & (b < P)
    p_prev = tl.load(PACKED + grp * sp_g + idx - 1, mask=v & (idx > 0), other=-32)
    b_prev = p_prev >> 5
    is_first = valid & ((idx == 0) | (b != b_prev))
    out_idx = tl.cumsum(is_first.to(tl.int32), axis=0) - 1
    tl.store(U + grp * su_g + out_idx, b, mask=is_first)
    tl.atomic_or(M + grp * su_g + out_idx, (1 << lr).to(tl.int32), mask=valid)
    cnt = tl.sum(is_first.to(tl.int32), axis=0)
    tl.store(NU + grp, cnt)


@triton.jit
def _qsa_pf_kernel(Q, K, V, U, M, NU, CC, QE, OUT, T, sq_t, sk_h, sk_n, so_t, su_g, scale,
                   G: tl.constexpr, R: tl.constexpr, MP: tl.constexpr, HD: tl.constexpr, RB: tl.constexpr, NBK: tl.constexpr, BT: tl.constexpr):
    grp = tl.program_id(0)
    kvh = tl.program_id(1)
    mi = tl.arange(0, MP)
    local_r = mi // G
    srow = grp * R + local_r                                         # (query row, q head) per M lane: R rows x G heads of this kv head
    head = kvh * G + mi % G
    rv = (mi < R * G) & (srow < T)
    if R > 32:
        local_r_bit = (tl.full([MP], 1, dtype=tl.int64) << local_r.to(tl.int64))
    else:
        local_r_bit = (tl.full([MP], 1, dtype=tl.int32) << local_r)
    d = tl.arange(0, HD)
    q = tl.load(Q + srow[:, None] * sq_t + head[:, None] * HD + d[None, :], mask=rv[:, None], other=0.0)
    cc = tl.load(CC + srow, mask=rv, other=0)                        # completed blocks before the row
    qe = tl.load(QE + srow, mask=rv, other=0)                        # row position + 1
    LOG2E: tl.constexpr = 1.4426950408889634
    sc = scale * LOG2E
    m_i = tl.full([MP], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([MP], dtype=tl.float32)
    acc = tl.zeros([MP, HD], dtype=tl.float32)
    kb = K + kvh * sk_h
    vb = V + kvh * sk_h
    BN: tl.constexpr = NBK * RB
    jn = tl.arange(0, BN)
    n_u = tl.load(NU + grp)
    for j0 in range(0, n_u, NBK):                                    # the union of the group's selected blocks, NBK blocks (BN keys) per tile
        jj = j0 + jn // RB
        jv = jj < n_u
        b = tl.load(U + grp * su_g + jj, mask=jv, other=0)
        bm = tl.load(M + grp * su_g + jj, mask=jv, other=0)
        ok = (bm[None, :] & local_r_bit[:, None]) != 0
        key = b * RB + jn % RB
        k = tl.load(kb + key[:, None] * sk_n + d[None, :], mask=jv[:, None], other=0.0, eviction_policy="evict_first")
        s = tl.dot(q, tl.trans(k)) * sc
        v = tl.load(vb + key[:, None] * sk_n + d[None, :], mask=jv[:, None], other=0.0, eviction_policy="evict_first")
        m_i, l_i, acc = fold(m_i, l_i, acc, tl.where(ok, s, float("-inf")), v, True, False)
    # the rows' unfinished tails [cc*r, qe): a few keys around the group's positions, one tile
    lo = tl.min(tl.where(rv, cc * RB, 2147483647), 0)
    key = lo + tl.arange(0, BT)
    tv = key < tl.max(tl.where(rv, qe, 0), 0)
    ok = rv[:, None] & tv[None, :] & (key[None, :] >= cc[:, None] * RB) & (key[None, :] < qe[:, None])
    k = tl.load(kb + key[:, None] * sk_n + d[None, :], mask=tv[:, None], other=0.0)
    s = tl.where(ok, tl.dot(q, tl.trans(k)) * sc, float("-inf"))
    v = tl.load(vb + key[:, None] * sk_n + d[None, :], mask=tv[:, None], other=0.0)
    m_i, l_i, acc = fold(m_i, l_i, acc, s, v, True, False)
    o = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    tl.store(OUT + srow[:, None] * so_t + head[:, None] * HD + d[None, :], o.to(OUT.dtype.element_ty), mask=rv[:, None])


def covers(q_shape, n_head: int, n_kv: int, head_dim: int, K, V, allow) -> bool:
    """CUDA / ROCm, a BlockRows selection over consecutive query rows (a prefill chunk), power-of-two head dim <= 256, fp16 static K / V
    [n_kv, cap, head_dim] (same strides) holding every key the rows see"""
    return (isinstance(allow, BlockRows) and K.is_cuda and K.dtype == V.dtype == torch.float16
            and K.dim() == 3 and K.shape[0] == n_kv and K.shape[2] == head_dim and K.stride(2) == 1 and K.stride() == V.stride()
            and caps.tile_width(head_dim) and n_head % n_kv == 0 and allow.top_b.shape[0] == q_shape[0] and 1 <= allow.r <= 64)


def _visible_blocks(allow: BlockRows, rows: int, dtype):
    """(tb [Tp, k] block ids, Tp = T rounded up to whole groups, ids a row cannot see and padding rows = P; cc [T] completed blocks; qe [T])"""
    tb = allow.top_b.to(dtype)
    T, kk = tb.shape
    dev = tb.device
    P, r = allow.P, allow.r
    qe = allow.q_ends.reshape(-1).to(dtype)
    cc = (qe - 1) // r
    dense = cc <= allow.block_topk                                   # these rows see every block before them
    ar = torch.arange(kk, device=dev, dtype=dtype)[None, :].expand(T, kk)
    tb = torch.where(dense[:, None], ar, tb)
    tb = torch.where(tb < cc[:, None], tb, torch.full_like(tb, P))   # blocks the row cannot see leave the union
    Tp = -(-T // rows) * rows
    if Tp != T:
        tb = torch.cat([tb, tb.new_full((Tp - T, kk), P)], 0)
    return tb, cc, qe


def union_blocks(allow: BlockRows, rows: int):
    """(U [groups, R*k] int32 sorted union of each group's visible block ids (padded with P), NU [groups] int32, SEL [T, P+1] uint8 row x block
    membership, CC [T] int32, QE [T] int32): device ops only"""
    tb, cc, qe = _visible_blocks(allow, rows, torch.int64)
    T, kk = allow.top_b.shape
    dev, P, Tp = tb.device, allow.P, tb.shape[0]
    sel = torch.zeros(T, P + 1, dtype=torch.uint8, device=dev)
    sel.scatter_(1, tb[:T], 1)
    ids = tb.reshape(Tp // rows, rows * kk).sort(1).values
    dup = torch.zeros_like(ids, dtype=torch.bool)
    dup[:, 1:] = ids[:, 1:] == ids[:, :-1]
    ids = torch.where(dup, torch.full_like(ids, P), ids).sort(1).values
    nu = (ids < P).sum(1).to(torch.int32)
    return ids.to(torch.int32).contiguous(), nu, sel, cc.to(torch.int32).contiguous(), qe.to(torch.int32).contiguous()


def union_blocks_masked(allow: BlockRows, rows: int):
    """(U [groups, W] int32 sorted unique block ids per group, M [groups, W] int32 row bitmask per block, NU [groups] int32, CC [T] int32, QE [T] int32):
    single-sort union + row-membership bitmask without materialising the [T, P+1] dense byte table."""
    tb, cc, qe = _visible_blocks(allow, rows, torch.int32)
    T, kk = allow.top_b.shape
    dev, P, Tp = tb.device, allow.P, tb.shape[0]
    G_grp = Tp // rows
    W = rows * kk
    if W == 0:
        z = torch.zeros((G_grp, 1), dtype=torch.int32, device=dev)
        return z, z, torch.zeros((G_grp,), dtype=torch.int32, device=dev), cc.contiguous(), qe.contiguous()
    if rows <= 32 and P < (1 << 26) and W <= 8192:
        lr = torch.arange(rows, device=dev, dtype=torch.int32)[None, :, None]
        packed = ((tb.reshape(G_grp, rows, kk) << 5) | lr).reshape(G_grp, W).sort(1).values.contiguous()
        U = torch.empty((G_grp, W), dtype=torch.int32, device=dev)
        M = torch.zeros((G_grp, W), dtype=torch.int32, device=dev)
        NU = torch.empty((G_grp,), dtype=torch.int32, device=dev)
        BLOCK = max(64, triton.next_power_of_2(W))
        _compact_union_kernel[(G_grp,)](packed, U, M, NU, W, P, packed.stride(0), U.stride(0), BLOCK=BLOCK, num_warps=4 if BLOCK <= 2048 else 8)
        return U, M, NU, cc.contiguous(), qe.contiguous()
    # Fallback for huge W or rows > 32: derive M from the general union_blocks path
    U, NU, SEL, cc32, qe32 = union_blocks(allow, rows)
    mdtype = torch.int64 if rows > 32 else torch.int32
    M = torch.zeros_like(U, dtype=mdtype)
    for lr_i in range(rows):
        r_idx = (torch.arange(G_grp, device=dev) * rows + lr_i).clamp(max=T - 1)
        valid_r = (torch.arange(G_grp, device=dev) * rows + lr_i) < T
        has = SEL[r_idx[:, None], U.long()].to(mdtype) & valid_r[:, None].to(mdtype)
        M |= (has << lr_i)
    return U, M, NU, cc32, qe32


def _cfg(head_dim: int, G: int, r: int):
    """(rows per group, blocks per key tile, warps, stages): on CUDA hd>=256 target 16 query lanes (smallest full tensor-core M tile, minimizing
    inter-row union growth) with 32-key tiles / 3 stages / 4 warps; on ROCm hd>=256 keep 32-key tiles / 1 stage (64 KB LDS budget)."""
    is_hip = bool(getattr(torch.version, "hip", None))
    if not is_hip and head_dim >= 256:
        rows = max(1, 16 // G)
        keys = 32
        nw, st = 4, 3
    else:
        rows = max(1, (32 if head_dim >= 256 else 64) // G)
        keys = 32 if (is_hip and head_dim >= 256) else 64
        nw, st = 4, 1 if is_hip else 2
    return rows, max(1, max(keys, 16) // r) if r < 16 else 1, nw, st


def prefill(q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, allow: BlockRows, scale: float, *, cfg=None) -> torch.Tensor:
    """q [T, H, hd] (any float dtype; fp16 inside), K / V [n_kv, cap, hd] fp16 with every visible key written at its position -> [T, H, hd] fp16"""
    T, H, hd = q.shape
    n_kv = K.shape[0]
    G = H // n_kv
    out = torch.empty((T, H, hd), dtype=torch.float16, device=q.device)
    if T == 0:
        return out
    dflt = _cfg(hd, G, allow.r)
    rows, nbk, nw, st = (tuple(cfg) + dflt[3:])[:4] if cfg else dflt      # stages left out: the backend's own (ROCm: 1, 64 KB LDS)
    U, M, NU, CC, QE = union_blocks_masked(allow, rows)
    q16 = q.to(torch.float16).contiguous()
    MP = triton.next_power_of_2(rows * G)
    BT = max(16, triton.next_power_of_2(allow.r + rows))
    _qsa_pf_kernel[(U.shape[0], n_kv)](q16, K, V, U, M, NU, CC, QE, out, T, q16.stride(0), K.stride(0), K.stride(1), out.stride(0),
                                       U.stride(0), float(scale), G=G, R=rows, MP=MP, HD=hd, RB=allow.r, NBK=nbk, BT=BT, num_warps=nw, num_stages=st)
    return out
