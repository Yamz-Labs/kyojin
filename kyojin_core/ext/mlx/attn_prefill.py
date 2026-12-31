# SPDX-License-Identifier: MIT
"""Prefill attention over gathered keys (DS4.1 sparse pooled attention: sliding window + top-k compressed positions, one shared K = V stream).

The stock `_sparse_pooled_attention` gathers [T, topk, D] pooled rows per chunk and scores the window against all T keys with a dense fp32 mask:
O(T^2) memory and flops (T = 2048: 10 GiB peak, ~500 ms per layer on the Air). Here every query has one key list of `W + topk` rows of a
table (window kv rows then pool rows, -1 = masked, the two kept as separate inputs) and two kernels run per chunk of queries:
  K1 scores + softmax  P[t, h, j] = exp(S - m_tile) fp16 with S = scale * q[h, t] . row(ids[t, j]) (q read in place, keys into a cooperative tensor,
                       NAX matmul2d, fp32 accumulate), plus the max m and the sum of every 128-key tile
  K3 values            O[h, t, :] = sum_j P[t, h, j] exp(m_tile - M) / Z row(ids[t, j]), M and Z over the tiles of the row and the sink
The result matches the stock function up to the fp16 rounding of P and the order of the fp32 accumulation (rel 5e-4 on DS4.1 data)."""
from __future__ import annotations

import functools

import mlx.core as mx

from . import metal_nax as NX
from . import pfnomirror as PNF
from . import kernels as KN

_SITE = "auto"           # on when the GPU has neural accelerators
MIN_ROWS = 64     # queries in one call from which the kernels run (fewer: the stock code)
CHUNK = 2048         # queries per kernel launch group (measured -6% on DS4.1 pool shapes at 4096 rows; total P bytes unchanged)
# A packed pool is decoded to fp16 once a call (not in every gather) when its rows are read POOL_REUSE times or more on average and the transient
# copy is at most POOL_DENSE_BYTES; a long context with a short piece keeps the decode in the copy.
POOL_DENSE_BYTES = 256 << 20
POOL_REUSE = 8
# The softmax is folded into K1. K1 keeps the scores of its 128-key tile in threadgroup memory, takes the per-head
# max over those keys, writes P = exp(S - m_tile) fp16 (the S fp32 buffer and K2's read of it disappear) plus the per-tile m and
# l = sum exp(S - m_tile). K3 reads P and rescales each block by exp(m_tile - M) / Z, M = max(max_tile m, sink) and
# Z = sum_tile l exp(m_tile - M) + exp(sink - M), both computed from the small arrays at the top of the launch group. 

# the row of a key id: ids < Tw are window rows, the rest pool rows (two inputs, no concat([window, pool]) table per layer per chunk)
_ROWEXPR = "(id < 0 ? win : (id < int(TWEXP) ? win + ulong(id) * DD : pl + ulong(id - int(TWEXP)) * DD))"

_K1 = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y;
    const uint nbase = threadgroup_position_in_grid.x * 128 + sg * 32;
    const int qrow = int(params[1]) * DD;                       // elements between two heads of q [H, T, D]
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA((device half*)(Q + ulong(params[0] + t) * DD), dextents<int32_t, 2>(DD, HH), array<int32_t, 2>{1, qrow});
    auto tA0 = tA.slice(0, 0);
    auto rB = op.get_right_input_cooperative_tensor<half, half, float>();
    using RA = mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>;
    using RB = mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(rB)>;
DECL
    // keys go straight from the table into the right-input cooperative tensor (no threadgroup staging, no barrier): the lane holds k' = 4 * G + c
    // of every 16-block for the key rows nb + 16 * tile + 8 * hi (element 4 * g + c, g = 4 * block + 2 * tile + hi; layout as in metal_nax.coop_source)
    const auto ix0 = rB.get_multidimensional_index(ushort(0));
    const uint G = uint(ix0[0]) >> 2, nb = uint(ix0[1]);
    int kid[4];
    for (uint s = 0; s < 4; ++s) { const uint n = nbase + nb + 16 * (s >> 1) + 8 * (s & 1); kid[s] = n < NK ? ids[ulong(t) * NK + n] : -1; }
    for (uint kt = 0; kt < DD; kt += 64) {
        for (uint g = 0; g < 16; ++g) {
            const int id = kid[g & 3];
            const device half* rp = ROWEXPR;
            const uint2 v = id >= 0 ? *((const device uint2*)(rp + kt + 16 * (g >> 2) + 4 * G)) : uint2(0);
            rB[4 * g + 0] = as_type<half2>(v.x).x; rB[4 * g + 1] = as_type<half2>(v.x).y; rB[4 * g + 2] = as_type<half2>(v.y).x; rB[4 * g + 3] = as_type<half2>(v.y).y;
        }
RUN
    }
STORE
"""


# pfnomirror: the row read of K1 / K3 (`_ROWEXPR`) with the pool rows decoded from their fp4 codes in the same copy (pfnomirror.HEAD). The window
# rows stay dense (the ring is not packed); the pool row is `id - Tw` of the codes, guarded by the valid count `params[3]`. K1 holds four key ids per lane
# (`kid[0..3]`, one per 16-block), so the four block scales of each are read once per 64-dim step instead of once per read.
_LOAD4 = ("    for (uint kt = 0; kt < DD; kt += 64) {\n"
          "        for (uint g = 0; g < 16; ++g) {\n"
          "            const int id = kid[g & 3];\n"
          "            const device half* rp = " + _ROWEXPR + ";\n"
          "            const uint2 v = id >= 0 ? *((const device uint2*)(rp + kt + 16 * (g >> 2) + 4 * G)) : uint2(0);")
_CODE4 = r"""    uint prow[4];
    bool pok[4];
    for (uint s = 0; s < 4; ++s) { const int id = kid[s]; pok[s] = id >= int(TWEXP) && ulong(id - int(TWEXP)) < ulong(@PN@); prow[s] = pok[s] ? uint(id - int(TWEXP)) : 0u; }
    for (uint kt = 0; kt < DD; kt += 64) {
        float psc[4][4];
        for (uint s = 0; s < 4; ++s) if (pok[s]) { const ulong sb = ulong(prow[s]) * (DD / 16) + (kt >> 4); for (uint b = 0; b < 4; ++b) psc[s][b] = pnm_e4m3(uint(poolsc[sb + b])); }
        for (uint g = 0; g < 16; ++g) {
            const int id = kid[g & 3];
            uint2 v = uint2(0);
            if (id >= 0) {
                const uint off = kt + 16 * (g >> 2) + 4 * G;
                if (id < int(TWEXP)) v = *((const device uint2*)(win + ulong(id) * DD + off));
                else if (pok[g & 3]) v = pnm_row4s(poolc, prow[g & 3], off, DD, psc[g & 3][g >> 2]);
            }"""
_LOAD8 = ("            const device half* rp = " + _ROWEXPR + ";\n"
          "            *((threadgroup uint4*)(stage + r * 128 + o)) = id >= 0 ? *((const device uint4*)(rp + dbase + o)) : uint4(0);")
_CODE8 = r"""            if (id < 0) *((threadgroup uint4*)(stage + r * 128 + o)) = uint4(0);
            else if (id < int(TWEXP)) *((threadgroup uint4*)(stage + r * 128 + o)) = *((const device uint4*)(win + ulong(id) * DD + dbase + o));
            else { const ulong pr = ulong(id - int(TWEXP)); *((threadgroup uint4*)(stage + r * 128 + o)) = pr < ulong(@PN@) ? pnm_row8(poolc, poolsc, pr, dbase + o, DD) : uint4(0); }"""


def _codes(src: str, d: int) -> str:
    """`src` with its dense key-row read (K1's 4 halves or K3's 8 dims) replaced by the packed decode of the pool rows. The window row `Tw` is `params[2]`,
    the valid pool count `params[3]`. Raises when the template moved."""
    for dpl, cpl in ((_LOAD4, _CODE4), (_LOAD8, _CODE8)):
        dpl = dpl.replace("DD", str(d)).replace("TWEXP", "params[2]")
        if dpl in src:
            return src.replace(dpl, cpl.replace("DD", str(d)).replace("TWEXP", "params[2]").replace("@PN@", "params[3]"))
    raise AssertionError("attn_prefill: the row read of _K1 / _K3 changed, update pfnomirror's snippets")


# The K1 epilogue: softmax inside the score kernel. One 16.5 KB threadgroup buffer (padded +1 float a row: a head's 128 keys
# then sit in different banks) holds the 128-key tile of one 32-head group; the four simdgroups of the threadgroup wrote their 32-key
# slices of it straight from the cooperative tensors, so the per-head max over the tile is a plain threadgroup reduction (4 threads a
# head, 32 keys each) with no second score pass and no S buffer. P is written coalesced (a thread owns 32 consecutive keys of one head).
_K1O_HEAD = r"""
    const uint tid = thread_index_in_threadgroup;
    threadgroup float sc[32 * 129];
    threadgroup float pmax[32 * 4];
    threadgroup float psum[32 * 4];
    const uint hh = tid & 31u, qq = tid >> 5;
    const uint k0 = threadgroup_position_in_grid.x * 128u + qq * 32u;
"""

_K1O_EPI = r"""
    {
        for (uint16_t i = 0; i < cT@M@.get_capacity(); ++i) if (cT@M@.is_valid_element(i)) {
            const auto ix = cT@M@.get_multidimensional_index(i);
            sc[uint(ix[1]) * 129u + simdgroup_index_in_threadgroup * 32u + uint(ix[0])] = cT@M@[i] * SCALE;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mm = -INFINITY;
        for (uint i = 0; i < 32u; ++i) {
            const uint kk = k0 + i;
            const int id = kk < @NK@u ? ids[ulong(t) * @NK@u + kk] : -1;
            if (id >= 0) mm = max(mm, sc[hh * 129u + qq * 32u + i]);
        }
        pmax[hh * 4u + qq] = mm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm = max(max(pmax[hh * 4u], pmax[hh * 4u + 1u]), max(pmax[hh * 4u + 2u], pmax[hh * 4u + 3u]));
        float ss = 0.0f;
        device half* pp = P + ulong(t) * @H@u * @NK@u + ulong(@OFF@u + hh) * @NK@u + k0;
        for (uint i = 0; i < 32u; ++i) {
            const uint kk = k0 + i;
            const int id = kk < @NK@u ? ids[ulong(t) * @NK@u + kk] : -1;
            const float e = id >= 0 ? metal::precise::exp(sc[hh * 129u + qq * 32u + i] - mm) : 0.0f;
            if (kk < @NK@u) pp[i] = half(e);
            ss += e;
        }
        psum[hh * 4u + qq] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qq == 0u) {
            const ulong row = ulong(t) * @H@u + @OFF@u + hh;
            MX[row * @NTL@u + threadgroup_position_in_grid.x] = mm;
            LX[row * @NTL@u + threadgroup_position_in_grid.x] = psum[hh * 4u] + psum[hh * 4u + 1u] + psum[hh * 4u + 2u] + psum[hh * 4u + 3u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def _sub(src: str, H: int, D: int, NK: int, scale: float) -> str:
    return (src.replace("ROWEXPR", _ROWEXPR).replace("TWEXP", "params[2]").replace("@NTL@", str(-(-NK // 128)))
            .replace("HH", str(H)).replace("DD", str(D)).replace("NK", str(NK)).replace("SCALE", repr(float(scale)) + "f"))


def _k1_source(H: int, D: int, NK: int, scale: float) -> str:
    nmb = H // 32
    ntl = -(-NK // 128)
    decl = "\n".join(f"    auto cT{m} = op.get_destination_cooperative_tensor<RA, RB, float>();\n"
                     f"    for (uint16_t i = 0; i < cT{m}.get_capacity(); ++i) if (cT{m}.is_valid_element(i)) cT{m}[i] = 0.0f;" for m in range(nmb))
    run = "\n".join(f"        {{ auto sA = tA.slice(int(kt), {32 * m}); op.run(sA, rB, cT{m}); }}" for m in range(nmb))
    store = _K1O_HEAD + "".join(_K1O_EPI.replace("@M@", str(m)).replace("@OFF@", str(32 * m)).replace("@NTL@", str(ntl)).replace("@NK@", str(NK))
                                .replace("@H@", str(H)) for m in range(nmb))
    return _sub(_K1.replace("DECL", decl).replace("RUN", run).replace("STORE", store), H, D, NK, scale)


_QK_TENSORS = r"""    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tBa((threadgroup half*)stage, dextents<int32_t, 2>(128, 32));
    auto sB0 = tBa.slice(sg * 32, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kt = 0; kt < NK; kt += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 4; ++i) {
            const uint c = tid + 128 * i, r = c >> 4, o = (c & 15u) * 8u;
            const int id = sid[kt + r];
            const device half* rp = ROWEXPR;
            *((threadgroup uint4*)(stage + r * 128 + o)) = id >= 0 ? *((const device uint4*)(rp + dbase + o)) : uint4(0);
        }"""


# K3 over the P written by K1. The scores of a tile are already exp(S - m_tile), so a block's contribution is
# exp(m_tile - M) / Z times P @ V with M and Z over the tiles of the row (plus the sink). P is staged into threadgroup memory
# (32 keys x H heads) with that factor applied; matmul2d takes its left input from threadgroup memory (same tile, same k order).
_K3 = r"""
    const uint sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y, TC = params[0], NTL = @NTL@u;
    const uint dbase = threadgroup_position_in_grid.x * 128;
    threadgroup half stage[32 * 128];
    threadgroup half astage[32 * HH];
    threadgroup int sid[NK];
    threadgroup float fac[HH * @NTL@];
    for (uint j = tid; j < NK; j += 128) sid[j] = ids[ulong(t) * NK + j];
    if (tid < HH) {
        float M = sinks[tid];
        for (uint j = 0; j < NTL; ++j) M = max(M, MX[(ulong(t) * HH + tid) * NTL + j]);
        float Z = metal::precise::exp(sinks[tid] - M);
        for (uint j = 0; j < NTL; ++j) Z += LX[(ulong(t) * HH + tid) * NTL + j] * metal::precise::exp(MX[(ulong(t) * HH + tid) * NTL + j] - M);
        for (uint j = 0; j < NTL; ++j) fac[tid * NTL + j] = metal::precise::exp(MX[(ulong(t) * HH + tid) * NTL + j] - M) / Z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc = matmul2d_descriptor(HH, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tAa((threadgroup half*)astage, dextents<int32_t, 2>(32, HH));
    auto sA0 = tAa.slice(0, 0);
""" + _QK_TENSORS + r"""
        const uint jt = kt >> 7;
        const uint hd = tid >> 2u, q8 = tid & 3u;
        for (uint r = 0; r < HH / 32u; ++r) {
            const uint h2 = hd + 32u * r;
            const uint4 v = *((const device uint4*)(P + (ulong(t) * HH + h2) * NK + kt + q8 * 8u));
            const float f = fac[h2 * NTL + jt];
            const half2* s2 = (const half2*)&v;
            threadgroup half2* d2 = (threadgroup half2*)(astage + h2 * 32u + q8 * 8u);
            for (uint j = 0; j < 4; ++j) d2[j] = half2(float(s2[j].x) * f, float(s2[j].y) * f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(sA0, sB0, cT);
    }
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
        const auto ix = cT.get_multidimensional_index(i);
        O[(ulong(uint(ix[1])) * TC + t) * DD + dbase + sg * 32 + uint(ix[0])] = half(cT[i]);
    }
"""


@functools.lru_cache(maxsize=None)
def _kernels(H: int, D: int, NK: int, scale: float, packed: bool = False):
    """(K1: P and the per-tile max / sum, K3: rescale and P @ V); packed: the pool rows are read from their fp4 codes."""
    uid = f"{H}_{D}_{NK}" + ("_pc" if packed else "")
    head = NX.HEADER_NAX + PNF.HEAD if packed else NX.HEADER_NAX
    tail = ["win"] + (["poolc", "poolsc"] if packed else ["pl"]) + ["ids", "params"]
    k1, k3 = _k1_source(H, D, NK, scale), _sub(_K3, H, D, NK, scale)
    k1 = KN._kern(None, f"kyojin_ap_s_{uid}_on", ["Q"] + tail, "P MX LX", _codes(k1, D) if packed else k1, head)
    k3 = KN._kern(None, f"kyojin_ap_o_{uid}_on", ["P", "MX", "LX", "sinks"] + tail, "O", _codes(k3, D) if packed else k3, head)
    return k1, k3


def available() -> bool:
    return NX.site_on(_SITE)


def supported(q: mx.array, window: mx.array, pool: mx.array) -> bool:
    B, H, T, D = q.shape
    return (B == 1 and q.dtype == mx.float16 and window.dtype == mx.float16 and pool.dtype == mx.float16 and H in (32, 64) and D % 128 == 0
            and T >= MIN_ROWS and window.shape[0] == 1 and available())


def key_ids(T: int, Tw: int, idxs: mx.array, W: int) -> mx.array:
    """int32 [T, NK] rows of the table [window kv (Tw rows, the last T are this chunk's); pool]: the W window keys of every query, then its top-k pooled
    keys; -1 = no key. NK is padded to a multiple of 32."""
    hist = Tw - T
    r = hist + mx.arange(T)[:, None] - (W - 1) + mx.arange(W)[None, :]
    loc = mx.where(r >= 0, r, -1)
    pl = mx.where(idxs[0] >= 0, idxs[0] + Tw, -1)
    ids = mx.concatenate([loc, pl], axis=-1).astype(mx.int32)
    pad = -ids.shape[-1] % 32
    return mx.concatenate([ids, mx.full((T, pad), -1, dtype=mx.int32)], axis=-1) if pad else ids


_ids_memo: list = []          # (idxs, T, Tw, W, ids) of the last calls: layers that reuse the top-k of a source layer share its key table
_dense_memo: list = []        # (codes_ref, scales_ref, n, gen, dense) active only inside prefill_cache_scope (refs pin ids)


def clear_dense_memo() -> None:
    """Drop transient memoized decoded pool tables at chunk boundaries."""
    _dense_memo.clear()


def _dense_cached(pool, pc) -> mx.array:
    from kyojin_core.kv import packed_slots as _PS
    gen = int(getattr(pool, "gen", 0))
    if not _PS.dense_memo_active() or gen <= 0:
        return PNF.dense_rows(*pc)
    codes_ref, scales_ref, n = pool.codes, pool.scales, int(pc[2])
    for e in _dense_memo:
        if e[0] is codes_ref and e[1] is scales_ref and e[2] == n and e[3] == gen:
            return e[4]
    dense = PNF.dense_rows(*pc)
    _dense_memo[:] = [e for e in _dense_memo if not (e[0] is codes_ref and e[1] is scales_ref)]
    _dense_memo.append((codes_ref, scales_ref, n, gen, dense))
    del _dense_memo[:-1]
    return dense


def sparse_attention(q: mx.array, window: mx.array, pool: mx.array, idxs: mx.array, scale: float, sinks: mx.array, W: int, chunks: bool = False):
    """q [1, H, T, D] fp16, window [1, Tw, D], pool [1, Np, D] (fp16), idxs [1, T, topk] (-1 = none), sinks [H] -> [1, H, T, D] fp16.
    chunks: with more than one launch group return the list of the groups' outputs ([H, rows, D] each, at most 8) instead of their concatenation (a 268 MB copy at T = 4096);
    the consumer (pf_glue.wo_a_prompt) reads them in place."""
    _, H, T, D = q.shape
    Tw = window.shape[1]
    ids = None
    for e in _ids_memo:
        if e[0] is idxs and e[1:4] == (T, Tw, W):
            ids = e[4]
    if ids is None:
        ids = key_ids(T, Tw, idxs, W)
        _ids_memo.append((idxs, T, Tw, W, ids))
        del _ids_memo[:-2]
    NK = ids.shape[-1]
    q0 = mx.contiguous(q.squeeze(0))                                          # [H, T, D]
    tw = window.shape[1]
    pc = PNF.pool_codes(pool)                     # pfnomirror: the pool rows of its codes, no dense table
    if pc is not None:
        PNF.HITS["attention"] += 1
    if pc is not None and 0 < pc[2] * D * 2 <= POOL_DENSE_BYTES and pc[2] * POOL_REUSE <= idxs.size:
        tab = [window.squeeze(0), _dense_cached(pool, pc)]          # every pool row is gathered many times: decoded once per pool per chunk
        pc = None
    elif pc is not None:
        tab = [window.squeeze(0), pc[0], pc[1]]
    else:
        tab = [window.squeeze(0), pool.squeeze(0)]
    sk = sinks.astype(mx.float32)
    outs = []
    cs = max(CHUNK, -(-T // 8)) if chunks else CHUNK
    ntl = -(-NK // 128)
    k1, k3 = _kernels(H, D, NK, scale, pc is not None)
    for a in range(0, T, cs):
        tc = min(cs, T - a)
        ic = ids[a:a + tc]
        prm = mx.array([a, T, tw] + ([pc[2]] if pc is not None else []), dtype=mx.uint32)
        P, MX, LX = k1(inputs=[q0] + tab + [ic, prm], grid=(ntl * 128, tc, 1), threadgroup=(128, 1, 1),
                       output_shapes=[(tc * H, NK), (tc * H, ntl), (tc * H, ntl)], output_dtypes=[mx.float16, mx.float32, mx.float32])
        prm3 = mx.array([tc, ntl, tw] + ([pc[2]] if pc is not None else []), dtype=mx.uint32)
        outs.append(k3(inputs=[P, MX, LX, sk] + tab + [ic, prm3], grid=(D // 128 * 128, tc, 1), threadgroup=(128, 1, 1),
                       output_shapes=[(H, tc, D)], output_dtypes=[mx.float16])[0])
    if len(outs) > 1 and chunks:
        return outs
    return (outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1))[None]

