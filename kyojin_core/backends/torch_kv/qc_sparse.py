# SPDX-License-Identifier: MIT
"""Triton kernels of a QSA / kpool selection over the packed static KV store (lazy-reexported by kyojin_core.kv.qc_sparse)."""
from __future__ import annotations

import torch

from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.qsa_allow import KEY_ROWS, key_parts, sparse_parts
from kyojin_core.kv.qc_sparse import CH, DQ_ROWS, shape_ok

try:
    import triton
    import triton.language as tl
    from kyojin_core.ext.attn_fn.triton_paged import _get_h32, _qc_load, _rot_h32
    HAVE = True
except Exception:                                                     # noqa: BLE001  (no triton: kv/qc_rows keeps its torch path)
    HAVE = False


def covers(state: dict, n_head: int, n_kv: int, head_dim: int, kpool: int, device) -> bool:
    """the packed state and shapes these kernels take, on an accelerator with triton (kv/qc_sparse.shape_ok)"""
    from kyojin_core.backends import caps
    return HAVE and caps.on_accel(device) and shape_ok(state, n_head, n_kv, head_dim, kpool)


def sel_args(allow, T: int):
    """(top_p, valid_p, pos, k, select_tail) of the sparse decode kernel: graph/qsa_allow.sparse_parts on torch tensors; a key-id selection of
    decode / verify rows is the same thing with blocks of one row and no tail block"""
    o = get_ops("torch")
    if (got := sparse_parts(o, allow, T)) is not None or T > KEY_ROWS or (keys := key_parts(o, allow, T)) is None:
        return got
    idx, ok = keys
    return idx, ok, idx.new_zeros(T), 1, False


if HAVE:
    @triton.jit
    def _qc_sparse_dec_kernel(
        Q, KW, KS, VW, VS, H32, TOP_P, VALID_P, POS, PM, PL, PA,
        sq_t, sq_h, scale, H, SP, N_TOP, N_POOL_CHUNKS,
        GRP: tl.constexpr, BG: tl.constexpr, KPOOL: tl.constexpr, PPC: tl.constexpr, CHN: tl.constexpr, D: tl.constexpr,
        NKV: tl.constexpr, KB: tl.constexpr, VB: tl.constexpr, SELECT_TAIL: tl.constexpr,
    ):
        """grid (n_kv, SP, T): chunks 0..N_POOL_CHUNKS-1 score the selected blocks, the last one the row's tail block"""
        kvh = tl.program_id(0)
        c = tl.program_id(1)
        t = tl.program_id(2)
        gl = tl.arange(0, BG)
        gm = gl < GRP
        hh = kvh * GRP + gl
        jj = tl.arange(0, CHN)
        if c < N_POOL_CHUNKS:
            p_loc = jj // KPOOL
            p_off = jj % KPOOL
            slot = c * PPC + p_loc
            in_r = slot < N_TOP
            pid = tl.load(TOP_P + t * N_TOP + slot, mask=in_r, other=0).to(tl.int64)
            vld = tl.load(VALID_P + t * N_TOP + slot, mask=in_r, other=0) != 0
            km = in_r & vld
            kk = tl.where(km, pid * KPOOL + p_off, 0)
        else:
            posv = tl.load(POS + t).to(tl.int64)
            if SELECT_TAIL:
                t0 = posv - (posv % KPOOL)
            else:
                rem = (posv + 1) % KPOOL
                t0 = (posv + 1) - rem
                t0 = tl.where(rem == 0, posv + 1, t0)
            kk_raw = t0 + jj
            km = kk_raw <= posv
            kk = tl.where(km, kk_raw, 0)
        rd = tl.arange(0, D)
        qd = tl.load(Q + t * sq_t + hh[:, None] * sq_h + rd[None, :], mask=gm[:, None], other=0.0)
        qd = _rot_h32(qd, H32, BG, D)                                  # q . (H v / sqrt 32) = (H q / sqrt 32) . v
        kd = _qc_load(KW, KS, kk, kvh, km, KB, NKV, D, D, True)       # [D, CHN] rotated domain
        sc = tl.dot(qd, kd)
        sc = tl.where(km[None, :], sc * scale, float("-inf"))
        m = tl.max(sc, 1)
        ms = tl.where(m == float("-inf"), 0.0, m)
        p = tl.exp(sc - ms[:, None])
        o = (t * H + hh) * SP + c
        tl.store(PM + o, m, mask=gm)
        tl.store(PL + o, tl.sum(p, 1), mask=gm)
        vd = _qc_load(VW, VS, kk, kvh, km, VB, NKV, D, D, False)        # [CHN, D] rotated domain
        a = tl.dot(p.to(tl.float16), vd)
        a = _rot_h32(a, H32, BG, D)                                    # back to the model domain (linear: the merge is unchanged)
        tl.store(PA + o[:, None] * D + rd[None, :], a.to(tl.float32), mask=gm[:, None])

    @triton.jit
    def _qc_dequant_kernel(W, S, H32, OUT, n_rows, s_oh, s_or, NKV: tl.constexpr, D: tl.constexpr, BITS: tl.constexpr, BN: tl.constexpr):
        """grid (cdiv(n_rows, BN), n_kv): rows of one kv head -> fp16 model domain"""
        rb = tl.program_id(0)
        kvh = tl.program_id(1)
        rows = rb * BN + tl.arange(0, BN)
        mk = rows < n_rows
        rd = tl.arange(0, D)
        v = _qc_load(W, S, rows, kvh, mk, BITS, NKV, D, D, False)
        x = _rot_h32(v, H32, BN, D)
        tl.store(OUT + kvh * s_oh + rows[:, None] * s_or + rd[None, :], x, mask=mk[:, None])


def sparse_decode(state: dict, q, tp, vp, pa, kpool: int, select_tail: bool, scale: float, *, n_kv: int, head_dim: int):
    """q [T, H, D] -> [T, H, D] fp16: attention of each row over its selected blocks + tail block of the packed state (rows written)"""
    from kyojin_core.backends.triton_row_ops import alloc_splits, merge_splits
    T, H, D = q.shape
    grp = H // n_kv
    kb, vb = state["_kvfmt"]
    BG = max(16, triton.next_power_of_2(grp))
    PPC = CH // kpool
    tp = tp.reshape(T, -1).contiguous()
    vp = vp.reshape(T, -1)
    vp = (vp.view(torch.int8) if vp.dtype == torch.bool else vp.to(torch.int8)).contiguous()
    n_top = int(tp.shape[1])
    n_pool_chunks = max(1, (n_top + PPC - 1) // PPC) if n_top > 0 else 0
    SP = n_pool_chunks + 1
    dev = q.device
    qc = q.to(torch.float16).contiguous()
    pm, pl, pa_ = alloc_splits(T, H, SP, D, dev)
    _qc_sparse_dec_kernel[(n_kv, SP, T)](
        qc, state["kk"], state["sk"], state["vv"], state["sv"], _get_h32(dev), tp, vp, pa.reshape(-1), pm, pl, pa_,
        qc.stride(0), qc.stride(1), float(scale), H, SP, n_top, n_pool_chunks,
        GRP=grp, BG=BG, KPOOL=kpool, PPC=PPC, CHN=CH, D=D, NKV=n_kv, KB=kb, VB=vb, SELECT_TAIL=select_tail, num_warps=4)
    return merge_splits(pm, pl, pa_, None, torch.float16)


def dequant(state: dict, n: int, *, n_kv: int, head_dim: int):
    """rows [0, n) of the packed state -> (K, V) fp16 [n_kv, n, head_dim] contiguous, model domain"""
    kb, vb = state["_kvfmt"]
    dev = state["kk"].device
    h = _get_h32(dev)
    out = []
    for w, s, bits in ((state["kk"], state["sk"], kb), (state["vv"], state["sv"], vb)):
        o = torch.empty((n_kv, n, head_dim), dtype=torch.float16, device=dev)
        if n > 0:
            _qc_dequant_kernel[(triton.cdiv(n, DQ_ROWS), n_kv)](w, s, h, o, n, o.stride(0), o.stride(1), NKV=n_kv, D=head_dim, BITS=bits,
                                                              BN=DQ_ROWS, num_warps=4)
        out.append(o)
    return out[0], out[1]
