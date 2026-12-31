"""Relative-bias + sink GQA prefill attention (any T rows, local window or global), Triton flash-style, gfx1151.
Semantics = Inkling2Forward._attend_core: scores = q.k / sqrt(hd) + bias_tab[t, h, dist] (0 <= dist < extent), mask dist < 0 (and dist >= window on local layers), one extra
sink logit per row / head (unscaled, zero value). Output o [T, nh, hd] fp32 BEFORE the sigmoid output gate. q [T, nh, hd], k / v [nkv, N, hd] (N keys at absolute positions
kstart .. kstart + N - 1), the T query rows at pos0 .. pos0 + T - 1, tab [T, nh, extent] fp32 (or None), sinks [T, nh]."""

import ctypes

import torch
import triton
import triton.language as tl

from kyojin_core.backends.fuse_triton import _sig_gate_k
from kyojin_core.backends.rocm.kernels import bind, cached_lib, launch
from kyojin_core.backends.triton_gqa import _kv_write_sessions, _table_row
from kyojin_core.backends.triton_row_ops import softmax_step
from kyojin_core.kv import dense_plan as DP

from kyojin_core.ext.attn_fn.triton_paged import _get_h32, _qc_load, _rot_h32   # the packed KV store's tiles (attn_static_qc)


@triton.jit
def _sm_far(s, mi, li):
    """softmax_step of a fully visible tile, without its -inf select (every row has a finite max): (new max, p, rescale, running sum)"""
    mn = tl.maximum(mi, tl.max(s, 1))
    p = tl.exp2(s - mn[:, None])
    al = tl.exp2(mi - mn)
    return mn, p, al, li * al + tl.sum(p, 1)


@triton.jit
def _sink_fin(sink_ptrs, rv, mi, li, acc):
    """fold the per-row sink logit (zero value) into the softmax and normalise acc"""
    sk = tl.load(sink_ptrs, mask=rv, other=0.0) * 1.4426950408889634
    M = tl.maximum(mi, sk)
    w = tl.exp2(mi - M)
    den = li * w + tl.exp2(sk - M)
    return acc * (w / den)[:, None]


@triton.jit
def _flash_body(q, kb, vb, TAB, SINK, OUT, head, tq, i, rv, p0, hi, jend, CAP, scale,
                NH: tl.constexpr, HD: tl.constexpr, BQ: tl.constexpr, BN: tl.constexpr, WIN: tl.constexpr, EXT: tl.constexpr, SWA: tl.constexpr,
                RING: tl.constexpr, RR, SCR, LR: tl.constexpr, RK: tl.constexpr, BW: tl.constexpr):
    """the BQ query rows `i` of one head over keys [0, hi) of its kv head (kb / vb, loadable up to jend): key index j sits at dist p0 + i - j of row i (p0 = position
    of query row 0 counted from key 0). RING: the key rows are a ring of CAP rows. LR: the bias is R @ TAB (R [T, NH, RK], TAB [RK, EXT]), built
    per key tile in SCR instead of read from a [T, NH, EXT] table"""
    d = tl.arange(0, HD)
    acc = tl.zeros([BQ, HD], dtype=tl.float32)
    mi = tl.full([BQ], float("-inf"), dtype=tl.float32)
    li = tl.zeros([BQ], dtype=tl.float32)
    lo = 0
    if SWA:
        lo = tl.maximum(p0 + tq * BQ - (WIN - 1), 0)
        lo = (lo // BN) * BN
    jn = tl.arange(0, BN)
    LOG2E: tl.constexpr = 1.4426950408889634
    sc = scale * LOG2E
    if LR:
        rk = tl.arange(0, RK)
        rt = tl.load(RR + i[:, None] * (NH * RK) + head * RK + rk[None, :], mask=rv[:, None], other=0.0)       # [BQ, RK]
        mw = tl.arange(0, BW)
        il = tl.arange(0, BQ)
        scr = SCR + (head * tl.num_programs(1) + tq).to(tl.int64) * (BQ * BW)
        skew = il[:, None] - jn[None, :] + (BN - 1)                                                       # [BQ, BN] in 0 .. BQ + BN - 2
    # far keys (Loom flash2_far idea): every key of the tile is at least EXT behind the first query of the block -> no mask, no bias, no dist
    nfar = 0
    if not SWA:
        nfar = tl.maximum(p0 + tq * BQ - EXT + 1, 0)
        nfar = tl.minimum((nfar // BN) * BN, hi)
    for j0 in range(0, nfar, BN):
        j = j0 + jn
        k = tl.load(kb + j[:, None].to(tl.int64) * HD + d[None, :])
        s = tl.dot(q, tl.trans(k)) * sc
        mn, p, al, li = _sm_far(s, mi, li)
        v = tl.load(vb + j[:, None].to(tl.int64) * HD + d[None, :])
        acc = acc * al[:, None] + tl.dot(p.to(v.dtype), v)
        mi = mn
    if SWA:
        nfar = lo
    for j0 in range(nfar, hi, BN):
        j = j0 + jn
        jv = j < jend
        jr = j % CAP if RING else j
        k = tl.load(kb + jr[:, None].to(tl.int64) * HD + d[None, :], mask=jv[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * sc
        dist = (p0 + i)[:, None] - j[None, :]
        ok = rv[:, None] & jv[None, :] & (dist >= 0)
        if SWA:
            ok = ok & (dist < WIN)
        if EXT > 0:
            if LR:
                d0 = p0 + tq * BQ - j0 - (BN - 1)                                                          # dist of (row 0, col BN - 1)
                dm = d0 + mw
                tb = tl.load(TAB + rk[:, None] * EXT + dm[None, :], mask=(dm[None, :] >= 0) & (dm[None, :] < EXT), other=0.0)   # [RK, BW]
                band = tl.dot(rt, tb, input_precision="ieee")                                            # fp32: the materialized table's numbers (|diff| ~1e-7)
                tl.debug_barrier()
                tl.store(scr + il[:, None] * BW + mw[None, :], band)
                tl.debug_barrier()
                b = tl.load(scr + il[:, None] * BW + skew)
                s = s + tl.where(dist < EXT, b, 0.0) * LOG2E
            else:
                s = s + tl.load(TAB + i[:, None] * (NH * EXT) + head * EXT + dist, mask=ok & (dist < EXT), other=0.0) * LOG2E
        s = tl.where(ok, s, float("-inf"))
        mn, li, al, p = softmax_step(mi, li, s, True)
        v = tl.load(vb + jr[:, None].to(tl.int64) * HD + d[None, :], mask=jv[:, None], other=0.0)
        acc = acc * al[:, None] + tl.dot(p.to(v.dtype), v)
        mi = mn
    o = _sink_fin(SINK + i * NH + head, rv, mi, li, acc)
    tl.store(OUT + i[:, None] * (NH * HD) + head * HD + d[None, :], o, mask=rv[:, None])


@triton.jit
def _attn_pf(Q, K, V, TAB, SINK, OUT, T, N, pos0, kstart, scale,
             NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, BQ: tl.constexpr, BN: tl.constexpr, WIN: tl.constexpr, EXT: tl.constexpr, SWA: tl.constexpr,
             RR=None, SCR=None, LR: tl.constexpr = False, RK: tl.constexpr = 16, BW: tl.constexpr = 64):
    """prompt rows: N keys at absolute positions kstart .. kstart + N - 1 (K / V [NKV, N, HD])"""
    head = tl.program_id(0)
    tq = tl.program_id(1)
    G: tl.constexpr = NH // NKV
    kvh = head // G
    i = tq * BQ + tl.arange(0, BQ)
    rv = i < T
    d = tl.arange(0, HD)
    q = tl.load(Q + i[:, None] * (NH * HD) + head * HD + d[None, :], mask=rv[:, None], other=0.0)
    p0 = pos0 - kstart
    hi = tl.minimum(p0 + tl.minimum(tq * BQ + BQ - 1, T - 1) + 1, N)          # exclusive key index bound
    kb = K + kvh.to(tl.int64) * N * HD
    vb = V + kvh.to(tl.int64) * N * HD
    _flash_body(q, kb, vb, TAB, SINK, OUT, head, tq, i, rv, p0, hi, N, N, scale, NH, HD, BQ, BN, WIN, EXT, SWA, False, RR, SCR, LR, RK, BW)


def attn_prefill(q, k, v, tab, sinks, pos0, kstart, swa, window, extent, bq=32, bn=32, num_warps=4, R=None):
    """prompt / verify rows over keys at absolute positions kstart ..; bias = tab [T, nh, extent], or with R [T, nh, RK] the low-rank R @ tab
    (tab [RK, extent]), built per tile inside the kernel"""
    T, nh, hd = q.shape
    nkv, N, _ = k.shape
    nq = triton.cdiv(T, bq)
    out = torch.empty(T, nh, hd, dtype=torch.float32, device=q.device)
    q16, k16, v16 = q.half().contiguous(), k.half().contiguous(), v.half().contiguous()
    lr = {}
    if R is not None:
        tab = tab.float().contiguous()
        bw, rk = triton.next_power_of_2(bq + bn - 1), R.shape[-1]
        lr = dict(RR=R.float().contiguous(), SCR=torch.empty(nh * nq * bq * bw, dtype=torch.float32, device=q.device), LR=True, RK=rk, BW=bw)
    _attn_pf[(nh, nq)](q16, k16, v16, tab if tab is not None else q16, sinks.float().contiguous(), out, T, N, int(pos0), int(kstart), hd ** -0.5,
                       NH=nh, NKV=nkv, HD=hd, BQ=bq, BN=bn, WIN=window, EXT=extent if tab is not None else 0, SWA=bool(swa), num_warps=num_warps, **lr)
    return out


@triton.jit
def _kv_write_static(K_NEW, V_NEW, KK, VV, POS, CAP, NKV: tl.constexpr, HD: tl.constexpr, RING: tl.constexpr = False):
    h = tl.program_id(0)
    t = tl.program_id(1)
    p = tl.load(POS + t).to(tl.int64)
    d = tl.arange(0, HD)
    k = tl.load(K_NEW + t * (NKV * HD) + h * HD + d).to(KK.dtype.element_ty)
    v = tl.load(V_NEW + t * (NKV * HD) + h * HD + d).to(VV.dtype.element_ty)
    if RING:
        p = p % CAP
    dst = h.to(tl.int64) * CAP * HD + p * HD + d
    tl.store(KK + dst, k)
    tl.store(VV + dst, v)


@triton.jit
def _attn_static_k(Q, K, V, TAB, SINK, OUT, POS, T, CAP, scale,
                   NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, BQ: tl.constexpr, BN: tl.constexpr, WIN: tl.constexpr, EXT: tl.constexpr, SWA: tl.constexpr, RING: tl.constexpr = False):
    """the static-KV store (K / V [NKV, CAP, HD], rows at their absolute positions), pos0 read on the device"""
    head = tl.program_id(0)
    tq = tl.program_id(1)
    G: tl.constexpr = NH // NKV
    kvh = head // G
    pos0 = tl.load(POS).to(tl.int32)
    i = tq * BQ + tl.arange(0, BQ)
    rv = i < T
    d = tl.arange(0, HD)
    q = tl.load(Q + i[:, None] * (NH * HD) + head * HD + d[None, :], mask=rv[:, None], other=0.0).to(K.dtype.element_ty)
    qlast = pos0 + tl.minimum(tq * BQ + BQ - 1, T - 1) + 1
    hi = tl.minimum(qlast, CAP)
    if RING:
        hi = qlast
    kb = K + kvh.to(tl.int64) * CAP * HD
    vb = V + kvh.to(tl.int64) * CAP * HD
    _flash_body(q, kb, vb, TAB, SINK, OUT, head, tq, i, rv, pos0, hi, hi, CAP, scale, NH, HD, BQ, BN, WIN, EXT, SWA, RING, None, None, False, 16, 64)


@triton.jit
def _split_body(Q, K, V, TAB, MP, LP, AP, POS, T, CAP, scale, KS, VS, H32,
                NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, BR: tl.constexpr, BN: tl.constexpr, NS: tl.constexpr,
                WIN: tl.constexpr, EXT: tl.constexpr, SWA: tl.constexpr, RING: tl.constexpr, QC: tl.constexpr, KB: tl.constexpr, VB: tl.constexpr, SESS_PTR=None, SESS: tl.constexpr = False, SLOTS=None):
    """QC: K / V are the packed static store (kv/qc_static, scales KS / VS): q rotated once (H32), tiles read packed in the rotated domain
    (triton_paged._qc_load), the split's normalised partial rotated back before the store (AP = rot(acc / l) * l, so the combine
    is the same). Else K / V are [NKV, CAP, HD] fp16.
    SESS: T rows of each of N sessions, grid (session * NKV + kv head, split), each over its own store: SESS_PTR int64 [N, 3] = its K and V in elements from
    K / V and its CAP (torch_static_store.session_table, the arena's address rows); SLOTS [N]: session n's row of it (None: n).
    rows r = t * G + g (query t, q head kvh * G + g) of one GQA group over key split `sp`: partial max / sum / acc (base-2 logits)"""
    group = tl.program_id(0)
    sp = tl.program_id(1)
    G: tl.constexpr = NH // NKV
    kvh, row0 = group, 0
    if SESS:
        kvh = group % NKV
        sess = group // NKV
        row0 = sess * T
        at = _table_row(sess, SLOTS)
        CAP = tl.load(SESS_PTR + at + 2).to(tl.int32)
    pos0 = tl.load(POS + row0).to(tl.int32)
    r = tl.arange(0, BR)
    rv = r < T * G
    t = r // G
    head = kvh * G + r % G
    d = tl.arange(0, HD)
    q = tl.load(Q + (row0 + t[:, None]) * (NH * HD) + head[:, None] * HD + d[None, :], mask=rv[:, None], other=0.0)
    if QC:
        q = _rot_h32(q, H32, BR, HD)
    else:
        q = q.to(K.dtype.element_ty)
    hi = tl.minimum(pos0 + T, CAP)
    if RING:
        hi = pos0 + T
    lo = 0
    if SWA:
        lo = tl.maximum(pos0 - (WIN - 1), 0)
    chunk = tl.cdiv(tl.cdiv(hi - lo, NS), BN) * BN
    a = lo + sp * chunk
    b = tl.minimum(a + chunk, hi)
    acc = tl.zeros([BR, HD], dtype=tl.float32)
    mi = tl.full([BR], float("-inf"), dtype=tl.float32)
    li = tl.zeros([BR], dtype=tl.float32)
    jn = tl.arange(0, BN)
    if not QC:
        kb = K + kvh.to(tl.int64) * CAP * HD
        vb = V + kvh.to(tl.int64) * CAP * HD
        if SESS:
            kb += tl.multiple_of(tl.load(SESS_PTR + at), 8)
            vb += tl.multiple_of(tl.load(SESS_PTR + at + 1), 8)
    LOG2E: tl.constexpr = 1.4426950408889634
    sc = scale * LOG2E
    qp = pos0 + t
    for j0 in range(a, b, BN):
        j = j0 + jn
        jv = j < b
        if QC:
            jr = tl.where(jv, j, 0)
            s = tl.dot(q, _qc_load(K, KS, jr, kvh, jv, KB, NKV, HD, HD, True)) * sc
        else:
            jr = j % CAP if RING else j
            k = tl.load(kb + jr[:, None].to(tl.int64) * HD + d[None, :], mask=jv[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * sc
        dist = qp[:, None] - j[None, :]
        ok = rv[:, None] & jv[None, :] & (dist >= 0)
        if SWA:
            ok = ok & (dist < WIN)
        if EXT > 0:
            bb = tl.load(TAB + (row0 + t[:, None]) * (NH * EXT) + head[:, None] * EXT + dist, mask=ok & (dist < EXT), other=0.0)
            s = s + bb * LOG2E
        s = tl.where(ok, s, float("-inf"))
        mn, li, al, p = softmax_step(mi, li, s, True)
        if QC:
            v = _qc_load(V, VS, jr, kvh, jv, VB, NKV, HD, HD, False)
            acc = acc * al[:, None] + tl.dot(p.to(tl.float16), v)
        else:
            v = tl.load(vb + jr[:, None].to(tl.int64) * HD + d[None, :], mask=jv[:, None], other=0.0)
            acc = acc * al[:, None] + tl.dot(p.to(v.dtype), v)
        mi = mn
    o = (group * NS + sp) * BR + r
    tl.store(MP + o, mi)
    tl.store(LP + o, li)
    if QC:
        lz = tl.where(li > 0.0, li, 1.0)
        acc = _rot_h32(acc / lz[:, None], H32, BR, HD).to(tl.float32) * lz[:, None]
    tl.store(AP + o[:, None] * HD + d[None, :], acc)


@triton.jit
def _attn_split_k(Q, K, V, TAB, MP, LP, AP, POS, T, CAP, scale,
                  NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, BR: tl.constexpr, BN: tl.constexpr, NS: tl.constexpr,
                  WIN: tl.constexpr, EXT: tl.constexpr, SWA: tl.constexpr, RING: tl.constexpr = False):
    _split_body(Q, K, V, TAB, MP, LP, AP, POS, T, CAP, scale, None, None, None, NH, NKV, HD, BR, BN, NS, WIN, EXT, SWA, RING, False, 4, 4)


@triton.jit
def _attn_split_sessions(Q, K, V, SESS_PTR, SLOTS, TAB, MP, LP, AP, POS, T, scale,
                         NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, BR: tl.constexpr, BN: tl.constexpr, NS: tl.constexpr,
                         WIN: tl.constexpr, EXT: tl.constexpr, SWA: tl.constexpr, RING: tl.constexpr):
    _split_body(Q, K, V, TAB, MP, LP, AP, POS, T, 0, scale, None, None, None, NH, NKV, HD, BR, BN, NS, WIN, EXT, SWA, RING, False, 4, 4, SESS_PTR, True, SLOTS)


@triton.jit
def _attn_split_qc(Q, K, KS, V, VS, H32, TAB, MP, LP, AP, POS, T, CAP, scale,
                   NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, BR: tl.constexpr, BN: tl.constexpr, NS: tl.constexpr,
                   EXT: tl.constexpr, KB: tl.constexpr, VB: tl.constexpr):
    _split_body(Q, K, V, TAB, MP, LP, AP, POS, T, CAP, scale, KS, VS, H32, NH, NKV, HD, BR, BN, NS, 0, EXT, False, False, True, KB, VB)


@triton.jit
def _attn_split_combine(MP, LP, AP, SINK, GATE, OUT, T, NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, BR: tl.constexpr, NS: tl.constexpr,
                        HAS_GATE: tl.constexpr = False):
    """one program per (session * NKV + kv head, row of the session's T): merge the NS partials and the sink logit; OUT [N * T, NH, HD] fp32; HAS_GATE: OUT *= sigmoid(GATE
    [N * T, NH*HD] fp32)"""
    group = tl.program_id(0)
    r = tl.program_id(1)
    G: tl.constexpr = NH // NKV
    if r < T * G:
        t = (group // NKV) * T + r // G
        head = (group % NKV) * G + r % G
        sp = tl.arange(0, NS)
        o = (group * NS + sp) * BR + r
        m = tl.load(MP + o)
        l = tl.load(LP + o)
        LOG2E: tl.constexpr = 1.4426950408889634
        sk = tl.load(SINK + t * NH + head) * LOG2E
        M = tl.maximum(tl.max(m, 0), sk)
        w = tl.where(m == float("-inf"), 0.0, tl.exp2(m - M))
        d = tl.arange(0, HD)
        acc = tl.sum(tl.load(AP + o[:, None] * HD + d[None, :]) * w[:, None], 0)
        den = tl.sum(l * w, 0) + tl.exp2(sk - M)
        o = acc / den
        if HAS_GATE:
            g = tl.load(GATE + t * (NH * HD) + head * HD + d)
            o = o * (1.0 / (1.0 + tl.exp(-g)))                       # the sigmoid_gate kernel's arithmetic (fuse_triton._sig_gate_k)
        tl.store(OUT + t * (NH * HD) + head * HD + d, o)


FORCE_SPLITS: int | None = None        # tests only: a fixed key-split count (0 = the per-head kernel); None = chosen from the GQA group count and the cache length


def _splits(nkv: int, cap: int) -> int:
    """key splits per GQA group: enough programs to fill the GPU (>= ~4 x 40 CUs), fewer on a short cache"""
    if FORCE_SPLITS is not None:
        return int(FORCE_SPLITS)
    return DP.pow2_splits(cap, min_keys=64, top=32, programs=nkv, fill=160)


def _split_decode(launch, out, sinks, gate, T, nkv, hd, ns):
    """grouped split-K: launch(mp, lp, apart, br) writes the ns partials of every (kv head, row), then the one combine launch -> out [N * T, nh, hd] (N sessions)"""
    nh, groups = out.shape[1], out.shape[0] // T * nkv
    br = max(16, triton.next_power_of_2(T * (nh // nkv)))
    mp = torch.empty(groups * ns * br, dtype=torch.float32, device=out.device)
    lp = torch.empty_like(mp)
    apart = torch.empty(groups * ns * br, hd, dtype=torch.float32, device=out.device)
    launch(mp, lp, apart, br)
    _attn_split_combine[(groups, T * (nh // nkv))](mp, lp, apart, sinks.float().contiguous(), out if gate is None else gate, out, T, NH=nh, NKV=nkv, HD=hd,
                                                BR=br, NS=ns, HAS_GATE=gate is not None, num_warps=1)
    return out


def attn_static(q, k_new, v_new, kk, vv, tab, sinks, pos, swa, window, extent, bq=16, bn=32, num_warps=4, ring=False, gate=None):
    """Capture-safe static-KV relbias+sink+window attention: writes k_new/v_new at device `pos` and attends over [0, pos0+T) with ZERO host sync.
    gate (fp32 contiguous [T, nh*hd]): the output is multiplied by sigmoid(gate) (gated attention), in the split-K combine launch on the decode path."""
    T, nh, hd = q.shape
    nkv, cap, _ = kk.shape
    pos_c = pos.contiguous()
    f16 = lambda t: t.contiguous() if t.dtype in (torch.float16, torch.float32) else t.half().contiguous()   # fp32 rows: cast in the kernels' loads
    k16, v16 = f16(k_new), f16(v_new)
    _kv_write_static[(nkv, T)](k16, v16, kk, vv, pos_c, cap, NKV=nkv, HD=hd, RING=bool(ring), num_warps=1)
    out = torch.empty(T, nh, hd, dtype=torch.float32, device=q.device)
    q16 = f16(q)
    tab_t = tab.float().contiguous() if tab is not None else q16
    ns = _splits(nkv, cap)
    G = nh // nkv
    if ns > 1 and T * G <= 32:                                        # decode / verify rows: grouped split-K (K / V read once per group)
        return _split_decode(lambda mp, lp, apart, br: _attn_split_k[(nkv, ns)](
            q16, kk, vv, tab_t, mp, lp, apart, pos_c, T, cap, hd ** -0.5, NH=nh, NKV=nkv, HD=hd, BR=br, BN=32, NS=ns,
            WIN=window, EXT=extent if tab is not None else 0, SWA=bool(swa), RING=bool(ring), num_warps=4), out, sinks, gate, T, nkv, hd, ns)
    _attn_static_k[(nh, triton.cdiv(T, bq))](
        q16, kk, vv, tab_t, sinks.float().contiguous(), out, pos_c, T, cap, hd ** -0.5,
        NH=nh, NKV=nkv, HD=hd, BQ=bq, BN=bn, WIN=window, EXT=extent if tab is not None else 0, SWA=bool(swa), RING=bool(ring), num_warps=num_warps,
    )
    if gate is not None:
        _sig_gate_k[(triton.cdiv(out.numel(), 1024),)](out, gate, out, out.numel(), BLOCK=1024, num_warps=4)
    return out


def attn_sessions(q, k_new, v_new, stores, sess, cap, tab, sinks, pos, window, extent, *, n_kv, rows=1, ring=False, slots=None, gate=None):
    """attn_static for `rows` rows of each of N sessions, each over its own store: q [N * rows, nh, hd], k_new / v_new [N * rows, n_kv, hd], pos [N * rows]; stores = (K, V),
    the bases the addresses of `sess` int64 [.., 3] are relative to; slots int32 [N]: each session's row of it (None: in order); cap = the longest store (or a bound on the rows read), it sizes the key splits. window 0 = global;
    ring: some stores are rings (a store read below its cap is one too). One write, one split, one combine; no host sync, capture-safe. -> [N * rows, nh, hd] fp32"""
    B, nh, hd = q.shape
    T, groups = int(rows), B // int(rows) * n_kv
    f16 = lambda t: t.contiguous() if t.dtype in (torch.float16, torch.float32) else t.half().contiguous()
    pos_c, q16 = pos.reshape(-1).long().contiguous(), f16(q)
    _kv_write_sessions[(groups, T)](f16(k_new), f16(v_new), pos_c, *stores, sess, T, n_kv * hd, n_kv * hd, D=hd, SESS=n_kv, slot_ptr=slots, num_warps=4)
    out = torch.empty(B, nh, hd, dtype=torch.float32, device=q.device)
    tab_t, ns = tab.float().contiguous() if tab is not None else q16, _splits(groups, cap)
    return _split_decode(lambda mp, lp, apart, br: _attn_split_sessions[(groups, ns)](
        q16, *stores, sess, slots, tab_t, mp, lp, apart, pos_c, T, hd ** -0.5, NH=nh, NKV=n_kv, HD=hd, BR=br, BN=32, NS=ns,
        WIN=int(window), EXT=extent if tab is not None else 0, SWA=bool(window), RING=bool(ring), num_warps=4), out, sinks, gate, T, n_kv, hd, ns)


def attn_static_qc(q, state, tab, sinks, pos, extent, gate=None):
    """decode / verify rows (T * group <= 32) of a global (no window) relbias + sink layer over the packed static store (rows already
    written at device `pos`, kv/qc_static.write): grouped split-K like attn_static, ZERO host sync, capture-safe. -> [T, nh, hd] fp32"""
    T, nh, hd = q.shape
    kb, vb = state["_kvfmt"]
    cap = state["kk"].shape[1]
    nkv = state["sk"].shape[-1] * 32 // hd
    pos_c = pos.contiguous()
    out = torch.empty(T, nh, hd, dtype=torch.float32, device=q.device)
    q16 = q.half().contiguous()
    tab_t = tab.float().contiguous() if tab is not None else q16
    ns = max(2, _splits(nkv, cap))
    return _split_decode(lambda mp, lp, apart, br: _attn_split_qc[(nkv, ns)](
        q16, state["kk"], state["sk"], state["vv"], state["sv"], _get_h32(q.device), tab_t, mp, lp, apart, pos_c, T, cap, hd ** -0.5,
        NH=nh, NKV=nkv, HD=hd, BR=br, BN=32, NS=ns, EXT=extent if tab is not None else 0, KB=kb, VB=vb, num_warps=4), out, sinks, gate, T, nkv, hd, ns)


_HIP_LR = []


def _bind_lr(lib):
    bind(lib, attn_pf_lr_launch="PPPPPPPIIIIFIIIIIP")


def _hip_lr_lib():
    """the hand-written WMMA kernel (attn_relbias_sink_pf_lr.hip)"""
    return cached_lib(_HIP_LR, "libattn_relbias_sink_pf_lr.so", _bind_lr, "INK2_ATTN_PF_LR_SO")


def hip_lr_ok(q, R, k) -> bool:
    """The HIP WMMA kernel when it covers the shapes (head dim 128, bias rank 16, GQA) and loads"""
    if not q.is_cuda:
        return False
    _, nh, hd = q.shape
    nkv = k.shape[0]
    return hd == 128 and R.shape[-1] == 16 and nkv > 0 and nh % nkv == 0 and _hip_lr_lib() is not None


def attn_prefill_lr_hip(q, k, v, R, tbl, sinks, pos0, kstart, swa, window, extent, bq=32, bn=32, num_warps=4):
    """Explicit gfx11 WMMA `.hip` variant of low-rank relative-bias + sink prefill attention."""
    T, nh, hd = q.shape
    nkv, N, _ = k.shape
    lib = _hip_lr_lib()
    if lib is None:
        raise RuntimeError("attn_relbias_sink_pf_lr.hip library is not available on this device")
    out = torch.empty(T, nh, hd, dtype=torch.float32, device=q.device)
    q16, k16, v16 = q.half().contiguous(), k.half().contiguous(), v.half().contiguous()
    Rf, sk = R.float().contiguous(), sinks.float().contiguous()
    tbt = tbl.float().t().contiguous()
    hi16 = tbt.half()
    tblT = torch.stack([hi16, (tbt - hi16.float()).half()]).contiguous()         # [2, extent, 16] fp16: hi, lo
    launch(lib.attn_pf_lr_launch, q16, k16, v16, Rf, tblT, sk, out, T, N, int(pos0), int(kstart), hd ** -0.5, nh, nkv, int(window), int(extent),
           int(bool(swa)))
    return out


def attn_prefill_lr_triton(q, k, v, R, tbl, sinks, pos0, kstart, swa, window, extent, bq=32, bn=32, num_warps=4):
    """the Triton variant of attn_prefill_lr"""
    return attn_prefill(q, k, v, tbl, sinks, pos0, kstart, swa, window, extent, bq=bq, bn=bn, num_warps=num_warps, R=R)


def attn_prefill_lr(q, k, v, R, tbl, sinks, pos0, kstart, swa, window, extent, bq=32, bn=32, num_warps=4):
    """Low-rank relative-bias + sink GQA prefill: the gfx11 WMMA kernel where hip_lr_ok (1.03 to 3.3x the Triton variant on every measured shape),
    else Triton."""
    fn = attn_prefill_lr_hip if hip_lr_ok(q, R, k) else attn_prefill_lr_triton
    return fn(q, k, v, R, tbl, sinks, pos0, kstart, swa, window, extent, bq=bq, bn=bn, num_warps=num_warps)
