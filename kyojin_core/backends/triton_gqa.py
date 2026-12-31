# SPDX-License-Identifier: MIT
"""Device-neutral Triton split-K GQA attention kernels over static fp16 KV caches [n_kv, cap, head_dim].

Shared by ROCm (TorchRocmBackend via AttnKernels) and CUDA (CudaGlmQwen via glue_triton re-exports):
  - `attn_decode_static`: T == 1 split-K flash decoding + live-only combine (capture-safe, optional folded KV write).
  - `attn_static_splitk`: T >= 1 (decode / verify / prefill / cap > 64K) causal split-K flash attention + live-only combine.
  - `attn_split_for`: split size helper bounding fan-in scratch regardless of capacity.
"""
from __future__ import annotations


import torch
import triton
import triton.language as tl

from kyojin_core.backends import caps as _caps
from kyojin_core.backends.triton_row_ops import kv_write, softmax_step
from kyojin_core.graph.exl3_block import with_twin


@triton.jit
def _live_chunk(p, lim, CH: tl.constexpr, TOP: tl.constexpr):
    """keys per chunk for a prefix that ends at position p: CH up to `lim` keys, doubled each time the prefix doubles past it, at most TOP (live_chunks).
    Six doublings: a store past 512K rows asks for TOP = 32 x CH, and a chunk that stops short of TOP leaves the last keys in no chunk at all"""
    ch = CH
    for i in tl.static_range(0, 6):                                        # constants only: a chunk computed from the last one cost long prefixes 5 %
        ch = tl.where(p >= lim * 2**i, tl.minimum(CH * 2 * 2**i, TOP), ch)
    return ch


@triton.jit
def _gqa_chunk(q, kn, vn, q_ptr, kn_ptr, vn_ptr, k_ptr, v_ptr, pos_ptr, o_ptr, m_ptr, l_ptr, tree_ptr, h, ci, rows, rm, rp, kbase, vbase, ch, che, chr, R, cap, grp, sm_scale,
               D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BASE2: tl.constexpr, FOLD: tl.constexpr, TREE: tl.constexpr, WIN: tl.constexpr, TOP: tl.constexpr, LOAD: tl.constexpr, PAIRS: tl.constexpr = False):
    """the partial (o, m, l) of key chunk ci of one _gqa_split_kernel program: q its query rows, kn / vn the new key and value (FOLD).
    LOAD: read here, not taken from the caller: on RTX 3090 a query tile read before the call cost 256-feature heads 35-50 % (4 sessions, 4000 keys: 53 -> 80 us)"""
    if TREE:
        n0 = tl.load(pos_ptr).to(tl.int32)
        word = tl.load(tree_ptr + rows // grp, mask=rm, other=0)
        if WIN > 0:
            deep = tl.load(tree_ptr + (R + rows) // grp, mask=rm, other=0)
    d = tl.arange(0, D)
    if FOLD:
        p_new = tl.max(rp)
        if WIN > 0:
            p_new = p_new % cap
        if LOAD:
            kn = tl.load(kn_ptr + h * D + d).to(k_ptr.dtype.element_ty)
            vn = tl.load(vn_ptr + h * D + d).to(v_ptr.dtype.element_ty)
        own = (p_new >= ci * ch) & (p_new < (ci + 1) * ch)
        tl.store(k_ptr + kbase + p_new.to(tl.int64) * D + d, kn, mask=(d < D) & own)
        tl.store(v_ptr + vbase + p_new.to(tl.int64) * D + d, vn, mask=(d < D) & own)
    hi = tl.minimum(tl.max(rp) + 1, (ci + 1) * che)
    if WIN > 0:                               # positions run past the ring, its rows do not
        hi = tl.minimum(hi, cap)
    lo = ci * ch
    if LOAD:
        q = tl.load(q_ptr + (h.to(tl.int64) * R + rows[:, None]) * D + d[None, :], mask=rm[:, None], other=0.0).to(k_ptr.dtype.element_ty)
    m = tl.full([BM], float("-inf"), tl.float32)
    l = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    skip = 0
    if WIN > 0 and not TREE and not FOLD:     # several rows: the ring rows [d0, d1) no row of the program sees are left out of the loop, the others in
        p_hi = tl.max(rp)                     # the same order (the ring is longer than the window). One-row steps keep the whole loop: gfx1151 lost 18 %
        d0 = p_hi % cap + 1
        d1 = d0 + tl.maximum(cap - tl.minimum(WIN + p_hi - tl.min(tl.where(rp >= 0, rp, p_hi)), p_hi + 1), 0)      # rp < 0: a row nobody reads
        g0 = tl.minimum(tl.maximum((d0 + BN - 1) // BN * BN, lo), hi)
        g1 = tl.where(d1 >= hi, hi, tl.maximum(d1 // BN * BN, g0))
        skip = tl.where(d1 > cap, 0, g1 - g0)
        lo = tl.where(d1 > cap, tl.maximum(lo, (d1 - cap) // BN * BN), lo)
        hi = tl.where(d1 > cap, tl.minimum(hi, d0), hi)
    for s in range(lo, hi - skip, BN):
        if WIN > 0 and not TREE and not FOLD:
            s = tl.where(s >= g0, s + skip, s)
        kk = s + tl.arange(0, BN)
        km = kk < hi
        at = kk.to(tl.int64)[:, None] * D + d[None, :]
        k = tl.load(k_ptr + kbase + at, mask=km[:, None], other=0.0)
        if FOLD:
            k = tl.where((kk == p_new)[:, None], kn[None, :], k)
        sc = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        if TREE and WIN > 0:
            rel = kk - n0 % cap                   # slots after the pass's first row, round the ring: its own rows first, then the oldest key
            rel = tl.where(rel < 0, rel + cap, rel)
            back = cap - rel
            bit = ((word[:, None] >> tl.minimum(rel, 31)[None, :]) & 1) == 1
            old = (deep[:, None] + back[None, :] < WIN) & (back <= n0)[None, :]
            ok = km[None, :] & tl.where((rel < R // grp)[None, :], bit, old)
        elif WIN > 0:
            age = (rp % cap)[:, None] - kk[None, :]
            age = tl.where(age < 0, age + cap, age)
            ok = km[None, :] & (age < WIN) & (age <= rp[:, None])
        else:
            ok = km[None, :] & (kk[None, :] <= rp[:, None])
        if TREE and WIN == 0:
            rel = kk - n0
            ok = ok & ((rel < 0)[None, :] | (((word[:, None] >> tl.minimum(tl.maximum(rel, 0), 31)[None, :]) & 1) == 1))
        if TOP > 0 and not FOLD:
            ok = ok & (kk[None, :] >= (ci * chr)[:, None]) & (kk[None, :] < ((ci + 1) * chr)[:, None])
        sc = tl.where(ok, sc, float("-inf"))
        m, l, a, p = softmax_step(m, l, sc, BASE2, PAIRS)
        vm = km
        if WIN > 0:                           # a slot no row of the tile sees reads as 0: on gfx1151 its value moved P.V by an ulp at weight 0, and rows written ahead change it
            vm = tl.max(ok.to(tl.int32), 0) > 0
        v = tl.load(v_ptr + vbase + at, mask=vm[:, None], other=0.0)
        if FOLD:
            v = tl.where((kk == p_new)[:, None], vn[None, :], v)
        acc = acc * a[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
    o = ((ci * tl.num_programs(1) + h) * R + rows)
    tl.store(o_ptr + o[:, None].to(tl.int64) * D + d[None, :], acc, mask=rm[:, None])
    tl.store(m_ptr + o, m, mask=rm)
    tl.store(l_ptr + o, l, mask=rm)


@triton.jit
def _table_row(sess, slot_ptr):
    """where session `sess` starts in the address table [.., 3]: its own row, or the row slot_ptr gives it"""
    if slot_ptr is not None:
        sess = tl.load(slot_ptr + sess)
    return sess * 3


@triton.jit
def _session_store(sess_ptr, slot_ptr, h, D: tl.constexpr, SESS: tl.constexpr):
    """(cap, the elements from K, from V) of the store of kv head h = session * SESS + kv head"""
    at = _table_row(h // SESS, slot_ptr)
    cap = tl.load(sess_ptr + at + 2).to(tl.int32)
    # a loaded number has no known divisor, and AMD reads an address without one fp16 by fp16: session_table only gives bases on whole 16 bytes
    k0 = tl.multiple_of(tl.load(sess_ptr + at), 8)
    v0 = tl.multiple_of(tl.load(sess_ptr + at + 1), 8)
    head = (h % SESS).to(tl.int64) * cap * D
    return cap, k0 + head, v0 + head


@triton.jit
def _gqa_split_kernel(q_ptr, k_ptr, v_ptr, pos_ptr, o_ptr, m_ptr, l_ptr, kn_ptr, vn_ptr, tree_ptr, sess_ptr, R, cap, grp, sm_scale,
                      D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, CH: tl.constexpr, BASE2: tl.constexpr, FOLD: tl.constexpr,
                      TREE: tl.constexpr = False, WIN: tl.constexpr = 0, SESS: tl.constexpr = 0, TOP: tl.constexpr = 0, lim=0, ROOM: tl.constexpr = 0, slot_ptr=None):
    """grid (row block, kv head, key chunk of CH; TOP > 0: of _live_chunk(the row's position)): causal attention of R query rows per kv head (row r = t * grp + g, key limit pos[t]) over
    the LIVE prefix of the static KV [n_kv, cap, D]. FOLD (one token): write kn / vn at pos here and read
    them back from the arguments. BASE2: sm_scale carries log2(e) and the partial (m, l) live in the log2 domain.
    TREE: the rows are a draft tree written at pos[0] + t; of those keys row t sees the ones whose bit is set in tree[t] (its ancestors and itself).
    WIN > 0: K / V are a ring (position p in row p % cap) and a query sees its last WIN positions. A row's age is its distance back round the ring, so
    rows written ahead of the query (later rows of the pass, rejected drafts) read as older than WIN as long as cap - WIN covers them.
    TREE and WIN: tree[T + t] = the depth of row t; a key from before the pass is as old as it lies behind the row's text position, not its slot.
    SESS = kv heads per session: T = R / grp rows of each of N sessions, h = session * SESS + kv head, pos [N * T]; sess [N, 3] = the elements from K / V to that
    session's own store, and its cap (a store that never wraps and a ring share the launch: before the wrap both are row = position).
    slot_ptr [N]: session n's row of sess (a slot arena holds more stores than the launch has sessions).
    ROOM > 0: programs the card has work for; a launch with more live tiles gives each program several chunks in a row (same partials, same bits)."""
    rb, h, ci = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = rb * BM + tl.arange(0, BM)
    rm = rows < R
    if SESS > 0:
        sess = h // SESS
        rp = tl.load(pos_ptr + (sess * R + rows) // grp, mask=rm, other=-1).to(tl.int32)
        cap, kbase, vbase = _session_store(sess_ptr, slot_ptr, h, D, SESS)
    else:
        rp = tl.load(pos_ptr + rows // grp, mask=rm, other=-1).to(tl.int32)
        kbase = h.to(tl.int64) * cap * D
        vbase = kbase
    ch, che, chr = CH, CH, CH
    if TOP > 0 and FOLD:
        ch = _live_chunk(tl.max(rp), lim, CH, TOP)
        che = ch
    elif TOP > 0:                             # each row has the chunk of its own position: the tile reads from the smallest to the largest, masked per row
        chr = _live_chunk(tl.where(rm & (rp >= 0), rp, tl.max(rp)), lim, CH, TOP)
        ch, che = tl.min(chr), tl.max(chr)
    seq = 1
    if ROOM > 0:
        nl = tl.minimum((tl.max(rp) + ch) // ch, tl.num_programs(2))
        seq = tl.maximum((tl.num_programs(0) * tl.num_programs(1) * nl + ROOM // 2) // ROOM, 1)
        seq = tl.where(ch < TOP, seq, 1)      # chunks of TOP in a row leave the last programs short: 4 sessions of 30000 keys +5 %
    if ci * seq * ch > tl.max(rp):            # dead chunk (grid sized for the buffer): _gqa_comb_kernel reads each row's live chunks only
        return
    d = tl.arange(0, D)
    q, kn, vn = d, d, d
    if ROOM > 0:
        q = tl.load(q_ptr + (h.to(tl.int64) * R + rows[:, None]) * D + d[None, :], mask=rm[:, None], other=0.0).to(k_ptr.dtype.element_ty)
        if FOLD:
            kn = tl.load(kn_ptr + h * D + d).to(k_ptr.dtype.element_ty)
            vn = tl.load(vn_ptr + h * D + d).to(v_ptr.dtype.element_ty)
        for c in range(ci * seq, tl.minimum((ci + 1) * seq, nl)):
            _gqa_chunk(q, kn, vn, q_ptr, kn_ptr, vn_ptr, k_ptr, v_ptr, pos_ptr, o_ptr, m_ptr, l_ptr, tree_ptr, h, c, rows, rm, rp, kbase, vbase, ch, che, chr, R, cap, grp, sm_scale,
                       D, BM, BN, BASE2, FOLD, TREE, WIN, TOP, ROOM == 0)
    else:
        _gqa_chunk(q, kn, vn, q_ptr, kn_ptr, vn_ptr, k_ptr, v_ptr, pos_ptr, o_ptr, m_ptr, l_ptr, tree_ptr, h, ci, rows, rm, rp, kbase, vbase, ch, che, chr, R, cap, grp, sm_scale,
                   D, BM, BN, BASE2, FOLD, TREE, WIN, TOP, ROOM == 0)


@triton.jit
def _sees_whole(rp, ch, ci, cap, WIN: tl.constexpr):
    """whether more than half of the rows at positions rp (-1 = no row) exist and all of those see every key of chunk ci"""
    p = tl.where(rp >= 0, rp, tl.max(rp))
    last = ch - 1                             # the chunk's last key, from its first
    age = p - ci * ch
    if WIN > 0:
        last = tl.minimum(last, cap - 1 - ci * ch)
        age = p % cap - ci * ch
        age = tl.where(age < 0, age + cap, age)
    seen = (age >= last) & (last >= 0)
    if WIN > 0:
        seen = seen & (age < WIN) & (age <= p)
    return (tl.min(seen.to(tl.int32)) == 1) & (2 * tl.sum((rp >= 0).to(tl.int32)) > rp.shape[0])


@triton.jit
def _gqa_wide_kernel(q_ptr, k_ptr, v_ptr, pos_ptr, o_ptr, m_ptr, l_ptr, sess_ptr, R, grp, sm_scale, lim, slot_ptr, D: tl.constexpr, WIDE: tl.constexpr, BM: tl.constexpr,
                     BN: tl.constexpr, CH: tl.constexpr, TOP: tl.constexpr, WIN: tl.constexpr, SESS: tl.constexpr, ROOM: tl.constexpr, PAIRS: tl.constexpr):
    """_gqa_split_kernel (its grid, its partials) for many query rows of N sessions. Every tile of query rows reads the keys again, so a chunk that WIDE rows see
    whole is one tile, taken by the first of their programs. The others (the last keys, the edges of a window, a block with few live rows) go in tiles of BM rows."""
    rb, h, ci = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    sess, first = h // SESS, rb * BM // WIDE * WIDE
    rows = first + tl.arange(0, WIDE)
    rm = rows < R
    rp = tl.load(pos_ptr + (sess * R + rows) // grp, mask=rm, other=-1).to(tl.int32)
    p = tl.max(rp)
    ch, che = CH, CH
    if TOP > 0:
        chr = _live_chunk(tl.where(rp >= 0, rp, p), lim, CH, TOP)
        ch, che = tl.min(chr), tl.max(chr)
    nl, seq = tl.minimum((p + ch) // ch, tl.num_programs(2)), 1
    if ROOM > 0:
        seq = tl.maximum((tl.num_programs(0) * tl.num_programs(1) * nl + ROOM // 2) // ROOM, 1)
        seq = tl.where(ch < TOP, seq, 1)
    if ci * seq >= nl:
        return
    cap, kbase, vbase = _session_store(sess_ptr, slot_ptr, h, D, SESS)
    few = rb * BM + tl.arange(0, BM)
    fm = few < R
    fp = tl.load(pos_ptr + (sess * R + few) // grp, mask=fm, other=-1).to(tl.int32)
    fc = CH + 0 * few
    if TOP > 0:
        fc = _live_chunk(tl.where(fp >= 0, fp, tl.max(fp)), lim, CH, TOP)
    d = tl.arange(0, D)
    for c in range(ci * seq, tl.minimum((ci + 1) * seq, nl)):
        if (ch == che) & (seq == 1) & _sees_whole(rp, ch, c, cap, WIN):
            if rb * BM == first:
                _gqa_chunk(d, d, d, q_ptr, None, None, k_ptr, v_ptr, pos_ptr, o_ptr, m_ptr, l_ptr, None, h, c, rows, rm, rp, kbase, vbase, ch, ch, ch, R, cap, grp, sm_scale,
                           D, WIDE, BN, True, False, False, WIN, 0, True, PAIRS)
        elif c * tl.min(fc) <= tl.max(fp):
            _gqa_chunk(d, d, d, q_ptr, None, None, k_ptr, v_ptr, pos_ptr, o_ptr, m_ptr, l_ptr, None, h, c, few, fm, fp, kbase, vbase, tl.min(fc), tl.max(fc), fc, R, cap, grp,
                       sm_scale, D, BM, BN, True, False, False, WIN, TOP, True)


@triton.jit
def _gqa_comb_kernel(o_ptr, m_ptr, l_ptr, pos_ptr, y_ptr, R, NKV, grp, S,
                     D: tl.constexpr, CH: tl.constexpr, NC: tl.constexpr, BASE2: tl.constexpr, SESS: tl.constexpr = 0, y16_ptr=None, TOP: tl.constexpr = 0, lim=0):
    """Combine the _gqa_split_kernel partials of one (kv head, row) over its LIVE chunks only (cdiv(pos + 1, chunk)), NC chunks per
    tile. The row is rounded to fp16 (also when y is fp32; y16: the same row stored as fp16)."""
    h, r = tl.program_id(0), tl.program_id(1)
    p = tl.load(pos_ptr + ((h // SESS) * R + r if SESS > 0 else r) // grp).to(tl.int32)
    ch = CH
    if TOP > 0:
        ch = _live_chunk(p, lim, CH, TOP)
    nl = tl.minimum((p + ch) // ch, S)
    d = tl.arange(0, D)
    M = float("-inf")
    for x0 in range(0, nl, NC):
        c = x0 + tl.arange(0, NC)
        cm = c < nl
        o = (c * NKV + h) * R + r
        M = tl.maximum(M, tl.max(tl.load(m_ptr + o, mask=cm, other=float("-inf")), 0))
    Ms = tl.where(M == float("-inf"), 0.0, M)
    num = tl.zeros([D], tl.float32)
    den = tl.zeros([NC], tl.float32)
    for x0 in range(0, nl, NC):
        c = x0 + tl.arange(0, NC)
        cm = c < nl
        o = (c * NKV + h) * R + r
        mc = tl.load(m_ptr + o, mask=cm, other=float("-inf"))
        if BASE2:
            w = tl.where(mc == float("-inf"), 0.0, tl.exp2(mc - Ms))
        else:
            w = tl.where(mc == float("-inf"), 0.0, tl.exp(mc - Ms))
        a = tl.load(o_ptr + o.to(tl.int64)[:, None] * D + d[None, :], mask=cm[:, None], other=0.0)
        num += tl.sum(w[:, None] * a, 0)
        den += w * tl.load(l_ptr + o, mask=cm, other=0.0)
    y = (num / tl.where(p < 0, 1.0, tl.sum(den, 0))).to(tl.float16)        # p < 0: a row nobody reads, no partial of it was written: 0
    tl.store(y_ptr + (h.to(tl.int64) * R + r) * D + d, y.to(y_ptr.dtype.element_ty))
    if y16_ptr is not None:
        tl.store(y16_ptr + (h.to(tl.int64) * R + r) * D + d, y)


_SCRATCH = {}
_MAX_NS = 512


def _attn_scratch(dev, n_kv, grp, hd):
    key = (str(dev), n_kv, grp, hd)
    b = _SCRATCH.get(key)
    if b is None:
        rows = n_kv * _MAX_NS * grp
        b = _SCRATCH[key] = (torch.empty(rows, hd, dtype=torch.float32, device=dev),
                             torch.empty(rows, dtype=torch.float32, device=dev), torch.empty(rows, dtype=torch.float32, device=dev))
    return b


def attn_split_for(cap, split=128, max_ns=_MAX_NS):
    """Keys per split: `split` until cap needs > max_ns splits, then next power of two."""
    split = min(split, cap)
    while triton.cdiv(cap, split) > max_ns:
        split *= 2
    return split


def live_chunks(dev, cap, n_kv, top, head_dim, spread=1):
    """The key chunks of the decode launches -> (dict(CH, TOP, lim) of both kernels, chunks per kv head). A prefix is cut in at most
    caps.attn_tiles tiles per four units over the kv heads of ONE session: fewer leave units idle, more only add combine work. The rule reads the live
    length and n_kv, never the store's cap or the rows and sessions of the launch: N sessions and verify rows keep the bits of single steps.
    spread: that many times more tiles, for a launch whose programs each take many query rows (attn_static_splitk).
    us a launch pair, 1 session, 32 x 128 heads, 4 kv, chunk 512 -> rule: RTX 3090 29.2 -> 10.7 (1000 keys), gfx1151 50.7 -> 24.4 (1000), 57.5 -> 41.9 (2000);
    from about 3000-4000 keys on the rule is back at 512 on both."""
    c = _caps.build()
    first = min(c.attn_chunk if head_dim < 256 else c.attn_chunk_big, top)
    tiles = max(1, c.attn_tiles * _caps.units(dev) // (4 * n_kv)) * spread
    last = first
    while last * 2 <= top:
        last *= 2
    return dict(CH=first, TOP=top if first < top else 0, lim=tiles * first), min(triton.cdiv(cap, first), max(tiles + 1, triton.cdiv(cap, last)))


def attn_decode_static(q, k_new, v_new, pos, K, V, n_head, n_kv, head_dim, scale=None, split=None, bn=None, fold=False, num_warps=None):
    """One decode row: write k_new/v_new at pos into static fp16 K/V [n_kv, cap, hd], then split-K flash decode over 0..pos.
    q [1, H*hd] fp32/fp16 -> [1, H*hd] fp32 (fp16-rounded like SDPA). No host sync: graph-capture safe."""
    cap = K.shape[1]
    grp = n_head // n_kv
    p = pos.reshape(1)
    # tile defaults by head_dim (measured on gfx1151, kv 2..8 heads, hd 64..256, ctx 2K and 32K): the [GRP_P, hd] fp32 accumulator spills at 4 warps once hd >= 256
    big = head_dim >= 256
    split = split or (256 if big else 512)
    bn = bn or (16 if big else 32)
    num_warps = num_warps or (8 if big else 4)
    k_new, v_new = k_new.contiguous(), v_new.contiguous()
    if not fold:
        kv_write(k_new, v_new, p, K, V)
    chunk, ns = live_chunks(q.device, cap, n_kv, attn_split_for(cap, split), head_dim)
    gp = max(16, triton.next_power_of_2(grp))
    o, m, l = _attn_scratch(q.device, n_kv, grp, head_dim)
    sc = (scale if scale is not None else head_dim ** -0.5) * 1.4426950408889634
    _gqa_split_kernel[(1, n_kv, ns)](
        q.contiguous(), K, V, p, o, m, l, k_new, v_new, None, None, grp, cap, grp, sc,
        D=head_dim, BM=gp, BN=bn, BASE2=True, FOLD=fold, ROOM=_caps.build().attn_room * _caps.units(q.device) if chunk["TOP"] else 0, num_warps=num_warps, **chunk,
    )
    y, y16 = (torch.empty(1, n_head * head_dim, dtype=t, device=q.device) for t in (torch.float32, torch.float16))
    _gqa_comb_kernel[(n_kv, grp)](o, m, l, p, y, grp, n_kv, grp, ns, D=head_dim, NC=16, BASE2=True, y16_ptr=y16, num_warps=4, **chunk)
    return with_twin(y, y16)


@triton.jit
def _kv_write_sessions(kn_ptr, vn_ptr, pos_ptr, k_ptr, v_ptr, sess_ptr, T, KS, VS, D: tl.constexpr, SESS: tl.constexpr, slot_ptr=None):
    """K / V rows [N * T, SESS * D] (KS / VS elements apart: slices of a wider product are read in place) into each session's own store (sess, slot_ptr: _gqa_split_kernel's), grid (session * SESS + kv head, row)"""
    h, t = tl.program_id(0), tl.program_id(1)
    sess, d = h // SESS, tl.arange(0, D)
    row = _table_row(sess, slot_ptr)
    cap = tl.load(sess_ptr + row + 2)
    at = ((h % SESS).to(tl.int64) * cap + tl.load(pos_ptr + sess * T + t) % cap) * D
    r, c = (sess * T + t).to(tl.int64), (h % SESS) * D + d
    tl.store(k_ptr + tl.multiple_of(tl.load(sess_ptr + row), 8) + at + d, tl.load(kn_ptr + r * KS + c).to(k_ptr.dtype.element_ty))
    tl.store(v_ptr + tl.multiple_of(tl.load(sess_ptr + row + 1), 8) + at + d, tl.load(vn_ptr + r * VS + c).to(v_ptr.dtype.element_ty))


def attn_decode_sessions(q, k_new, v_new, pos, stores, sess, cap, n_head, n_kv, head_dim, window=0, rows=1, slots=None, query_pos=None):
    """attn_decode_static for `rows` rows of each of N sessions, each over its own store: q [N * rows, H * hd], k_new / v_new [N * rows, n_kv * hd], pos int64
    [N * rows]. One row is folded into the launch; more are written first (a row reads the ones before it), with the tiles of the one-row step.
    stores = (K, V), the bases of torch_static_store.session_table the addresses of `sess` [N, 3] are relative to, cap = the largest store. window > 0: some stores are rings.
    slots int32 [N]: the row of `sess` of each session (None: the N rows in order). query_pos int64 [N * rows] (rows > 1): pos with -1 on the rows
    that are written but not attended (graph/flat_rows.query_positions): their output is 0. -> [N * rows, H * hd] fp32"""
    N, grp, big = q.shape[0] // rows, n_head // n_kv, head_dim >= 256
    R = rows * grp
    heads, (chunk, ns) = N * n_kv, live_chunks(q.device, cap, n_kv, attn_split_for(cap, 256 if big else 512), head_dim)
    o = torch.empty(ns * heads * R, head_dim, dtype=torch.float32, device=q.device)
    m, l = (torch.empty(ns * heads * R, dtype=torch.float32, device=q.device) for _ in "ml")
    # tiles of query rows: 32 from 64 rows where the build's tiles give the same bits (caps.attn_many_rows_block; fewer rows lose with 8 kv heads, up to +19 % on
    # sm_86), and caps.attn_wide_rows for the chunks a whole tile sees. 256-feature heads lose too (+11 %): they stay at 16
    c, units = _caps.build(), _caps.units(q.device)
    wide, chunks = c.attn_wide_rows, min(cap, window or cap) // max(chunk["CH"], chunk["TOP"])      # (cap: of the longest store, a ring may be far shorter)
    if big or chunks < 8 or 2 * (R // wide * heads * chunks) < 3 * units:      # few chunks: most of them have an edge, or units stay idle
        wide = 0
    pos, BM = pos.contiguous(), max(c.attn_many_rows_block if R >= 64 and not big else 16, triton.next_power_of_2(grp))
    # one row: the attention launch reads k / v itself, packed. More rows: only the write below reads them, by row stride
    k_new, v_new = (t if rows > 1 and t.dim() == 2 and t.stride(1) == 1 else t.contiguous() for t in (k_new, v_new))
    if rows > 1:
        ks, vs = (t.stride(0) if t.dim() == 2 else n_kv * head_dim for t in (k_new, v_new))
        _kv_write_sessions[(heads, rows)](k_new, v_new, pos, *stores, sess, rows, ks, vs, D=head_dim, SESS=n_kv, slot_ptr=slots, num_warps=4)
        q = q.reshape(N, rows, n_kv, R // rows * head_dim).transpose(1, 2)
        if query_pos is not None:
            pos = query_pos.contiguous()
    scale, room = head_dim ** -0.5 * 1.4426950408889634, c.attn_room * units if chunk["TOP"] else 0
    if wide > BM:
        _gqa_wide_kernel[(triton.cdiv(R, BM), heads, ns)](
            q.contiguous(), *stores, pos, o, m, l, sess, R, grp, scale, chunk["lim"], slots, D=head_dim, WIDE=wide, BM=BM, BN=32, CH=chunk["CH"], TOP=chunk["TOP"],
            WIN=int(window), SESS=n_kv, ROOM=room, PAIRS=c.matrix_unit == "tensor_core", num_warps=4, num_stages=2)
    else:
        _gqa_split_kernel[(triton.cdiv(R, BM), heads, ns)](
            q.contiguous(), *stores, pos, o, m, l, k_new, v_new, None, sess, R, cap, grp, scale, slot_ptr=slots,
            D=head_dim, BM=BM, BN=16 if big else 32, BASE2=True, FOLD=rows == 1, WIN=int(window), SESS=n_kv, num_warps=8 if big else 4, ROOM=room, **chunk)
    y, y16 = (torch.empty(N * rows, n_head * head_dim, dtype=t, device=q.device) for t in (torch.float32, torch.float16))
    _gqa_comb_kernel[(heads, R)](o, m, l, pos, y, R, heads, grp, ns, D=head_dim, NC=16, BASE2=True, SESS=n_kv, y16_ptr=y16, num_warps=4, **chunk)
    return with_twin(y, y16) if rows == 1 else y.reshape(N, n_kv, rows, -1).transpose(1, 2).reshape(N * rows, -1)


def attn_static_splitk(q, K, V, pos, grp, CH=512, tree=None, window=0, new_rows=False):
    """q [n_kv, R, D] (R = T * grp, row t * grp + g), K/V [n_kv, cap, D], pos int64 [T]. Returns [n_kv, R, D] (fp16).
    tree int32 [T]: the ancestor words of a draft tree's rows (graph/tree_rows.TreeRows.words), None = causal rows; with a window [2 T], the depths
    after them (words(depths=True)).
    window > 0: K / V are a ring of cap rows (row = position % cap), each query sees its last `window` positions.
    new_rows: decode / verify rows at the end of the store. Where the build says so (caps.verify_block) and without a window, a program takes up to that
    many query rows, so a long store is read that many times less, and the chunks are those of the decode launches (CH is not used)."""
    n_kv, R, D = q.shape
    cap = K.shape[1]
    S = triton.cdiv(cap, CH)
    BM, stages, chunk = 16, 1, dict(CH=CH)
    block = _caps.build().verify_block
    if new_rows and block and not window and D <= 128:
        chunk, S = live_chunks(q.device, cap, n_kv, attn_split_for(cap, 512), D, spread=2)    # wide tiles are fewer programs: shorter chunks
        BM, stages = block if R > block // 2 else min(32, max(16, triton.next_power_of_2(R))), 2
    o = torch.empty(S, n_kv, R, D, dtype=torch.float32, device=q.device)
    m = torch.empty(S, n_kv, R, dtype=torch.float32, device=q.device)
    l = torch.empty_like(m)
    pos = pos.contiguous()
    _gqa_split_kernel[(triton.cdiv(R, BM), n_kv, S)](
        q.contiguous(), K, V, pos, o, m, l, None, None, tree, None, R, cap, grp, D ** -0.5,
        D=D, BM=BM, BN=32, BASE2=False, FOLD=False, TREE=tree is not None, WIN=int(window), num_stages=stages, num_warps=4, **chunk,
    )
    y = torch.empty(n_kv, R, D, dtype=torch.float16, device=q.device)
    _gqa_comb_kernel[(n_kv, R)](o, m, l, pos, y, R, n_kv, grp, S, D=D, NC=16, BASE2=False, num_warps=4, **chunk)
    return y
