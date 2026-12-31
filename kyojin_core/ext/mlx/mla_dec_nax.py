# SPDX-License-Identifier: MIT
"""Split-K flash decode of the ABSORBED MLA core (one shared latent kv head, K row = [latent | rope], V = the latent columns of the same row) on the Neural Accelerator tiles
(M5 / A19 and newer): T = 1 .. 8 query rows, all heads folded into the row dim of ONE kv head (R = heads * T rows, blocks of 64 rows = one threadgroup column), the key range split over
threadgroups (flash-decoding) and merged by a second launch (with the attention sink). The body is `sdpa_dec`'s (MLX attention_nax_dsplit), with the query / key dim (DQ = latent + rope) and the
value / output dim (DV = latent) decoupled, the head dim split over WN simdgroups, the key count read from a runtime offset (the fixed-state buffer capacity is static, the visible keys are not).
Why: mla_decode_vec (fp32 FMA per key, one threadgroup per head) is ALU bound at 2-6 % of the byte floor from 8K on; the shared latent makes this a [heads x DQ] @ [DQ x keys] product, i.e. matrix-unit work.
Contract: fp16 / bf16 buffer and queries, causal rows (row t sees slots <= off + t) and an optional trailing window (0 = all), optional sinks. Anything else -> mla_decode_vec / stock."""
from __future__ import annotations


import mlx.core as mx

from kyojin_core.kv import dense_plan as DP
from . import sdpa_dec as S
from . import kernels as KN
from . import msl as MSL

ENABLE = True
MIN_C = 1024      # smaller buffers: mla_decode_vec
BK = 32
WN = 4
LONE_KEYS = 65536
BLOCKS = True     # the block kernel (_BLK) for the shapes it wins


def _src() -> str:
    s = S._NAX_SRC

    def rep(a, b):
        nonlocal s
        s = MSL.derive(s, (a, b))
    rep("    const uint hk = threadgroup_position_in_grid.y;\n", "    const uint rb = threadgroup_position_in_grid.y;\n")
    rep("    const int Hk = (int)threadgroups_per_grid.y;\n", "")
    rep("    const int N = info[0], T = info[1], G = info[2], R = info[3], C = info[4], NS = info[5];\n",
        "    const int T = info[1], G = info[2], R = info[3], NS = info[4], WIN = info[5];\n    const int N = info[0] + T;\n"
        "    const int klo = (WIN > 0) ? max(0, N - T - WIN + 1) : 0;\n    const int C = ((((N - klo) + NS - 1) / NS) + BK - 1) / BK * BK;\n")
    rep("    constexpr int TD = D / kU, TK = BK / kU, TDh = TD / WN, BDh = D / WN, RP = WM * TQ * kU;\n",
        "    constexpr int TK = BK / kU, TDh = DQ / kU / WN, BDh = DQ / WN, TDo = DV / kU / WN, BDo = DV / WN, RP = WM * TQ * kU;\n")
    rep("    const device T_* Q = q + (ulong(b) * Hk + hk) * ulong(R) * D + tm * D + d_group * BDh;\n",
        "    const device T_* Q = q + ulong(rb) * 64 * DQ + tm * DQ + d_group * BDh;\n")
    rep("    const device T_* K = k + b * k_strides[0] + hk * k_strides[1] + d_group * BDh;\n", "    const device T_* K = k + d_group * BDh;\n")
    rep("    const device T_* V = v + b * v_strides[0] + hk * v_strides[1] + d_group * BDh;\n", "    const device T_* V = v + d_group * BDo;\n")
    rep("    const int k0 = split * C, k1 = (int(split) == NS - 1) ? N : min(k0 + C, N);\n    const short lim_rows_q = R - tm;\n",
        "    const int k0 = klo + int(split) * C, k1 = min(k0 + C, N);\n    const short lim_rows_q = (short)max(0, min(64, R - int(rb) * 64) - tm);\n")
    rep("using otile_t = NAXTile<float, TQ, TDh>;", "using otile_t = NAXTile<float, TQ, TDo>;")
    rep("Qtiles[id].load_rows(Q + id * kU, D, lim_rows_q)", "Qtiles[id].load_rows(Q + id * kU, DQ, lim_rows_q)")
    rep("Qtiles[id].load(Q + id * kU, D)", "Qtiles[id].load(Q + id * kU, DQ)")
    rep("        STEEL_PRAGMA_UNROLL for (short id = 0; id < TDh; id += 2) {\n            STEEL_PRAGMA_UNROLL for (short ik = 0; ik < TK; ik++) {",
        "        STEEL_PRAGMA_UNROLL for (short id = 0; id < TDo; id += 2) {\n            STEEL_PRAGMA_UNROLL for (short ik = 0; ik < TK; ik++) {")
    rep("    const ulong prow = (ulong(b * Hk + hk) * NS + split) * RP;\n    Otile.store(po + (prow + tm) * D + d_group * BDh, D);\n",
        "    const ulong prow = (ulong(rb) * NS + split) * RP;\n    Otile.store(po + (prow + tm) * DV + d_group * BDo, DV);\n")
    rep("        if (kb + BK > vis0) {                   // key tail of the range and causal tail of the verify rows", "        if (kb + BK > vis0 || WIN > 0) {        // key tail of the range, causal tail of the rows, window, validity mask")
    rep("                    const int r = tm + iq * kU + ii * stile_t::kFragRowsJump + sm;\n                    const int lim = min(k1 - 1, vis0 + r % T);\n",
        "                    const int r = int(rb) * 64 + tm + iq * kU + ii * stile_t::kFragRowsJump + sm;\n                    const int lim = min(k1 - 1, vis0 + r % T);\n"
        "                    const int lo = (WIN > 0) ? vis0 + r % T - WIN : -1;\n")
    rep("fg[loc] = (c > lim) ? -1e30f : fg[loc];", "fg[loc] = (c > lim || c <= lo) ? -1e30f : fg[loc];")
    return s


MS_SLOTS = 16     # sessions of one launch: their key buffers + 5 other bindings


def _sessions_src() -> str:
    """row blocks of several sessions (NRB each, R rows of T query rows per head): block rb reads session rb / NRB: buffer buf<se>, positions info[se * T ..]"""
    return MSL.derive(_src(), ("    const int T = info[1], G = info[2], R = info[3], NS = info[4], WIN = info[5];\n    const int N = info[0] + T;\n",
                               "    const uint se = rb / NRB, rl = rb % NRB;\n    const int N = info[se * T] + T;\n"
                               f"    const device T_* ky = {MSL.pick('buf', MS_SLOTS, cond='se == {}')};\n"),
                      ("q + ulong(rb) * 64 * DQ", "q + (ulong(se) * R + rl * 64) * DQ"), ("R - int(rb) * 64", "R - int(rl) * 64"),
                      ("const int r = int(rb) * 64 + tm", "const int r = int(rl) * 64 + tm"),
                      ("K = k + d_group * BDh;", "K = ky + d_group * BDh;"), ("V = v + d_group * BDo;", "V = ky + d_group * BDo;"),
                      ("const int ks = k_strides[2], vs = v_strides[2];", "constexpr int ks = DSTR, vs = DSTR;"))


_MRG_MS = S.merge_src("""    const uint d = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const int rl = int(row) % R, rb = int(row) / R * NRB + rl / 64, r = rl % 64;
""", "rb", "row", "DV", "    if (HASSINK) { const float sk = sinks[rl / T]; M = max(M, sk); L = exp(sk - M); }\n")
_MRG = S.merge_src("""    const uint d = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const int T = info[1], R = info[3], NS = info[4];
    const int rb = int(row) / 64, r = int(row) % 64;
""", "rb", "row", "DV", "    if (HASSINK) { const float sk = sinks[int(row) / T]; M = max(M, sk); L = exp(sk - M); }\n")


def nax_ok() -> bool:
    return ENABLE and S.nax_ok()


def supported(qa, q_pe, buf) -> bool:
    """qa [1, nh, L, V], q_pe [1, nh, L, P], buf [1, 1, C, D >= V + P]: whole pairs of 16-column value tiles and whole key tiles for each of the WN simdgroups"""
    d = DP.bind("1HLV 1HLP 11CD", qa, q_pe, buf)
    return d is not None and nax_ok() and d["V"] % (32 * WN) == 0 and (d["V"] + d["P"]) % (16 * WN) == 0 and d["D"] >= d["V"] + d["P"] and 1 <= d["L"] <= 8 and d["C"] >= 256 and DP.floats(qa, q_pe, buf, of=DP.HALF)


def _splits(C: int, R: int) -> int:
    """key splits of the head-split body, 256 keys each at least: one or two groups of 64 rows take half the threadgroups per core of a GQA decode (each has WN x
    more simdgroups), except at most 32 rows over a long buffer: too few simdgroups to fill the memory bus."""
    groups = DP.cdiv(R, 64)
    half = groups <= 2 and (R > 32 or C <= LONE_KEYS)
    return max(1, min(S.nsplit(C, groups, S._chip()["tpc"] * (0.5 if half else 1.0)), C // 256))


# The same step in BLOCKS of keys: a simdgroup scores PB x 32 keys for 32 query rows (a key row is loaded once for both row tiles of the matrix units), parks the
# probabilities in device memory, then takes the values of the same keys, still in the cache, 64 columns at a time: the accumulators of all value columns never
# have to be in registers together, which is what held the head-split body above. A threadgroup joins its simdgroups in place; the merge reads the accumulators where they lie.
BLK_ROWS, BLK_NSG, BLK_KEYS = 32, 2, 8          # rows of a group, simdgroups of a key split, 32-key tiles of a block
BLK_MIN = 8192                                  # keys from which it is used
_BLK = r"""
    using namespace mlx::steel;
    constexpr int TK = DQ / 16, TV = DV / 16, CF = 4, RS = 32, TQ = 2;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int split = threadgroup_position_in_grid.x, rc = threadgroup_position_in_grid.y, se = rc / NRB, rl = (rc % NRB) * RS;
    const int vis0 = pos[se * T];                                   // the last key of a session's first row
    using stile_t = NAXTile<float, 1, 2>;
    using frag = typename stile_t::NAXFrag_t;
    using f8 = vec<float, 8>;
    using h8 = vec<half, 8>;
    // the visible keys in NS * NSG ranges of whole 32-key tiles, one per simdgroup
    const int t0 = (WIN > 0 ? max(0, vis0 - WIN + 1) : 0) / 32, t1 = (vis0 + T + 31) / 32, per = (t1 - t0 + NS * NSG - 1) / (NS * NSG);
    const int b0 = t0 + (split * NSG + (int)sg) * per, b1 = min(t1, b0 + per);
    const ulong me = ((ulong(rc) * NS + split) * NSG + sg) * 32 + lane;
    device h8* ps = (device h8*)pacc + (me - lane) * (PB * TQ * 2) + lane;     // vector first, lane last: the 32 lanes touch one run of bytes
    device f8* os = (device f8*)oacc + (me - lane) * (TV * TQ) + lane;
    device float4* ml = (device float4*)pml;
    const short2 c0 = frag::get_coord();
    const short sm = c0.y, sn = c0.x;
    const float qs = scale[0] * 1.44269504089f;
    const device T_* Q = q + ulong(rc) * RS * DQ;
    const device T_* kv = KV_OF_SESSION;
    const ulong st = buf0_strides[2];
    float2 m[TQ], l[TQ];
    STEEL_PRAGMA_UNROLL for (short t = 0; t < TQ; t++) { m[t] = -1e30f; l[t] = 0.0f; }
    for (int bs = b0; bs < b1; bs += PB) {
        const int be = min(b1, bs + PB);
        float2 ma[TQ], mb[PB][TQ];
        STEEL_PRAGMA_UNROLL for (short t = 0; t < TQ; t++) ma[t] = m[t];
        for (int b = bs; b < be; b++) {
            stile_t P[TQ];
            STEEL_PRAGMA_UNROLL for (short t = 0; t < TQ; t++) P[t].clear();
            const device T_* kp = kv + ulong(b * 32) * st;
            _Pragma("clang loop unroll_count(4)") for (short id = 0; id < TK; id++) {
                NAXTile<T_, 2, 1> kt;
                kt.load(kp + id * 16, st);
                STEEL_PRAGMA_UNROLL for (short t = 0; t < TQ; t++) {
                    vec<T_, 8> qf;
                    frag::load(qf, Q + t * 16 * DQ + id * 16, DQ, Int<1>{});
                    frag::mma(P[t].frag_at(0, 0), P[t].frag_at(0, 1), qf, metal::false_type{}, kt.frag_at(0, 0), kt.frag_at(1, 0), metal::true_type{});
                }
            }
            STEEL_PRAGMA_UNROLL for (short t = 0; t < TQ; t++) {
                STEEL_PRAGMA_UNROLL for (short e = 0; e < 16; e++) P[t].elems()[e] *= qs;
                if (WIN > 0 || b * 32 + 32 > vis0 + 1) STEEL_PRAGMA_UNROLL for (short i = 0; i < 2; i++) STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
                    const int c = b * 32 + i * 16 + sn + (e & 3), last = vis0 + (rl + t * 16 + sm + (e >> 2) * 8) % T;
                    if (c > last || (WIN > 0 && c <= last - WIN)) P[t].frag_at(0, i)[e] = -1e30f;
                }
                float2 mn = m[t];
                P[t].template row_reduce<KMaxOp>(mn);
                P[t].template row_bin_op<KExpSubOp>(mn);
                l[t] *= fast::exp2(m[t] - mn);
                m[t] = mn;
                P[t].template row_reduce<KSumOp>(l[t]);
                mb[b - bs][t] = mn;
                ps[((b - bs) * TQ + t) * 64] = h8(P[t].frag_at(0, 0));
                ps[((b - bs) * TQ + t) * 64 + 32] = h8(P[t].frag_at(0, 1));
            }
        }
        simdgroup_barrier(mem_flags::mem_none);
        STEEL_PRAGMA_UNROLL for (short t = 0; t < TQ; t++) {
            ma[t] = fast::exp2(ma[t] - m[t]);
            for (int b = 0; b < be - bs; b++) mb[b][t] = fast::exp2(mb[b][t] - m[t]);
        }
        for (int c = 0; c < TV; c += CF) {
            f8 O[TQ][CF];
            STEEL_PRAGMA_UNROLL for (short t = 0; t < TQ; t++) STEEL_PRAGMA_UNROLL for (short i = 0; i < CF; i++) {
                const f8 o = bs > b0 ? os[((c + i) * TQ + t) * 32] : f8(0.0f);
                O[t][i] = f8(o.lo * ma[t].x, o.hi * ma[t].y);
            }
            for (int b = bs; b < be; b++) {
                const device T_* vp = kv + ulong(b * 32) * st + c * 16;
                STEEL_PRAGMA_UNROLL for (short i = 0; i < 2; i++) {
                    f8 p[TQ];
                    STEEL_PRAGMA_UNROLL for (short t = 0; t < TQ; t++) {
                        p[t] = f8(ps[(((b - bs) * TQ + t) * 2 + i) * 32]);
                        p[t] = f8(p[t].lo * mb[b - bs][t].x, p[t].hi * mb[b - bs][t].y);
                    }
                    STEEL_PRAGMA_UNROLL for (short id = 0; id < CF; id += 2) {
                        NAXTile<T_, 1, 2> vt;
                        vt.load(vp + i * 16 * st + id * 16, st);
                        STEEL_PRAGMA_UNROLL for (short t = 0; t < TQ; t++)
                            frag::mma(O[t][id], O[t][id + 1], p[t], metal::false_type{}, vt.frag_at(0, 0), vt.frag_at(0, 1), metal::false_type{});
                    }
                }
            }
            STEEL_PRAGMA_UNROLL for (short t = 0; t < TQ; t++) STEEL_PRAGMA_UNROLL for (short i = 0; i < CF; i++) os[((c + i) * TQ + t) * 32] = O[t][i];
            simdgroup_barrier(mem_flags::mem_none);
        }
    }
    // join of the simdgroups while their accumulators are in the cache, in the place of the first one: a lane owns the same elements in each
    threadgroup float4 xl[NSG * 32 * TQ];
    STEEL_PRAGMA_UNROLL for (short t = 0; t < TQ; t++) xl[(sg * 32 + lane) * TQ + t] = float4(m[t], l[t]);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    device f8* o0 = os - ulong(sg) * 32 * (TV * TQ);
    STEEL_PRAGMA_UNROLL for (short t = 0; t < TQ; t++) {
        float2 mt = -1e30f, lt = 0.0f, w[NSG];
        STEEL_PRAGMA_UNROLL for (short s = 0; s < NSG; s++) mt = max(mt, xl[(s * 32 + lane) * TQ + t].xy);
        STEEL_PRAGMA_UNROLL for (short s = 0; s < NSG; s++) {
            const float4 x = xl[(s * 32 + lane) * TQ + t];
            w[s] = select(float2(0.0f), fast::exp2(x.xy - mt), x.zw > 0.0f);             // 0: no key, its accumulators were never written
            lt += x.zw * w[s];
        }
        if (sg == 0) ml[((ulong(rc) * NS + split) * 32 + lane) * TQ + t] = float4(mt, lt);
        for (short i = sg; i < TV; i += NSG) {
            f8 y = f8(0.0f);
            STEEL_PRAGMA_UNROLL for (short s = 0; s < NSG; s++) if (any(w[s] > 0.0f)) {
                const f8 o = o0[((s * TV + i) * TQ + t) * 32];
                y += f8(o.lo * w[s].x, o.hi * w[s].y);
            }
            o0[(i * TQ + t) * 32] = y;
        }
    }
"""
# join of the NS key splits of a row group, and of the sink: one thread per vector of 8 accumulators (2 rows x 4 columns), as its lane left it
_BLK_MRG = """
    const int lane = thread_position_in_grid.x, c = thread_position_in_grid.y, rc = thread_position_in_grid.z;
    const int t = c % 2, i = c / 2, sm = ((lane >> 2) & 4) | ((lane >> 1) & 3), sn = (((lane >> 2) & 2) | (lane & 1)) * 4;     // BaseNAXFrag::get_coord
    const int2 rl = (rc % NRB) * 32 + t * 16 + sm + int2(0, 8);
    const device float4* ml = (const device float4*)pml + (ulong(rc) * NS * 32 + lane) * 2 + t;
    const device vec<float, 8>* o = (const device vec<float, 8>*)oacc + (ulong(rc) * NS * NSG * (DV / 8) + c) * 32 + lane;
    float2 M = -1e30f, L = 0.0f, sk = 0.0f;
    if (HASSINK) { sk = float2(sinks[min(rl.x, R - 1) / T], sinks[min(rl.y, R - 1) / T]) * M_LOG2E_F; M = sk; }
    for (int s = 0; s < NS; s++) M = max(M, ml[s * 64].xy);
    if (HASSINK) L = fast::exp2(sk - M);
    float4 y0 = 0.0f, y1 = 0.0f;
    for (int s = 0; s < NS; s++) {
        const float4 x = ml[s * 64];
        const float2 w = select(float2(0.0f), fast::exp2(x.xy - M), x.zw > 0.0f);      // 0: no key, its accumulators were never written
        L += w * x.zw;
        if (any(w > 0.0f)) {
            const vec<float, 8> v = o[ulong(s) * NSG * 32 * (DV / 8)];
            y0 += v.lo * w.x;
            y1 += v.hi * w.y;
        }
    }
    device T_* to = out + ulong(rc / NRB) * R * DV + i * 16 + sn;
    for (short e = 0; e < 4; e++) {
        if (rl.x < R) to[ulong(rl.x) * DV + e] = (T_)(y0[e] / L.x);
        if (rl.y < R) to[ulong(rl.y) * DV + e] = (T_)(y1[e] / L.y);
    }
"""


def _blk_splits(C: int, nrb: int) -> int:
    """key splits of the block kernel, from ONE session's shape (a row has the same bits alone and among sessions): 256 keys each, 32 splits at least"""
    return max(1, min(max(4 * S._chip()["cores"] // nrb, 32), max(min(32, C // 64), C // 256), 128))


def _blk_takes(R: int, C: int) -> bool:
    """more than 4 groups of 64 rows, or 3 over twice the keys (by turns, up to 128K keys: x0.5 to x0.9); 1, 2 and 4 groups are level or slower"""
    groups = DP.cdiv(R, 64)
    return BLOCKS and (groups > 4 and C >= BLK_MIN or groups == 3 and C >= 2 * BLK_MIN)


def _blocks(qa, q_pe, bufs, pos, sinks, scale: float, window: int):
    """The block kernel over N = len(bufs) sessions of L rows: arguments and result as in attend_sessions. The split count depends on one session's shape only."""
    _, nh, M, DV = qa.shape
    N, slots, hs = len(bufs), 1 if len(bufs) == 1 else MS_SLOTS, sinks is not None
    L, DQ = M // N, DV + q_pe.shape[-1]
    R, C = nh * L, max(b.shape[2] for b in bufs)
    nrb = -(-R // BLK_ROWS)
    by_session = lambda x: x.reshape(nh, N, L, x.shape[-1]).swapaxes(0, 1).reshape(N, R, x.shape[-1])   # noqa: E731
    q = mx.concatenate([by_session(qa), by_session(q_pe)], axis=-1) if DQ > DV else by_session(qa)
    q = mx.pad(q, [(0, 0), (0, nrb * BLK_ROWS - R), (0, 0)]) if R % BLK_ROWS else mx.contiguous(q)
    ns = _blk_splits(C, nrb)
    nr = ns * BLK_NSG
    pb, n = min(BLK_KEYS, DP.cdiv(DP.cdiv(C, 32), nr)), N * nrb * nr
    geo = [("T", L), ("NRB", nrb), ("DV", DV), ("NS", ns), ("NSG", BLK_NSG)]
    names = ["q", "scale", "pos"] + [f"buf{i}" for i in range(slots)]
    part = KN._kern(None, f"kyojin_mla_blk{slots}", names, "pml pacc oacc", _BLK.replace("KV_OF_SESSION", MSL.pick("buf", slots, cond="se == {}")), S._nax_header, ensure_row_contiguous=False)
    merge = KN._kern(None, "kyojin_mla_blk_mrg", "oacc pml sinks", "out", _BLK_MRG, "")
    pml, _, oacc = part(inputs=[q, mx.array([scale], dtype=mx.float32), pos.astype(mx.int32), *bufs, *[bufs[0]] * (slots - N)],
                        template=[("DQ", DQ), ("PB", pb), ("WIN", int(window)), ("T_", qa.dtype), *geo],
                        grid=(nr * 32, N * nrb, 1), threadgroup=(BLK_NSG * 32, 1, 1),
                        output_shapes=[(N * nrb * ns * 32, 2, 4), (n * BLK_ROWS, pb * 32), (n * BLK_ROWS, DV)], output_dtypes=[mx.float32, mx.float16, mx.float32])
    out = merge(inputs=[oacc, pml, sinks.astype(mx.float32) if hs else mx.zeros((1,), mx.float32)], template=[("R", R), ("HASSINK", hs), ("T_", qa.dtype), *geo],
                grid=(32, DV // 8, N * nrb), threadgroup=(32, min(DV // 8, 4), 1), output_shapes=[(N * R, DV)], output_dtypes=[qa.dtype])[0]
    return out.reshape(N, nh, L, DV).swapaxes(0, 1).reshape(1, nh, M, DV)


def attend_sessions(qa, q_pe, bufs, pos, sinks, scale: float, window: int = 0):
    """`attend` for N = len(bufs) <= MS_SLOTS sessions of L rows each in one launch pair: qa / q_pe [1, nh, N * L, .] and pos int32 [N * L] session-major, bufs[i]
    [1, 1, C_i, D] -> [1, nh, N * L, V]. A row's result is attend()'s when the buffers have one capacity (it sets the key split)."""
    _, nh, M, DV = qa.shape
    DQ = DV + q_pe.shape[-1]
    N, hs = len(bufs), sinks is not None
    L = M // N
    if _blk_takes(nh * L, max(b.shape[2] for b in bufs)):
        return _blocks(qa, q_pe, bufs, pos, sinks, scale, window)
    R, nrb, D = nh * L, -(-nh * L // 64), bufs[0].shape[-1]
    by_session = lambda x: x.reshape(nh, N, L, x.shape[-1]).swapaxes(0, 1)                        # noqa: E731
    q = mx.concatenate([by_session(qa), by_session(q_pe)], axis=-1) if DQ > DV else mx.contiguous(by_session(qa))
    ns = _splits(max(b.shape[2] for b in bufs), R)
    geo = [("T", L), ("R", R), ("NS", ns), ("NRB", nrb)]
    part = KN._kern(None, "kyojin_mla_nax_ms", ["q", "scale", "buf0", "info"] + [f"buf{i}" for i in range(1, MS_SLOTS)], "po pml", _sessions_src, S._nax_header, ensure_row_contiguous=False)
    merge = KN._kern(None, "kyojin_mla_nax_ms_mrg" + str(int(hs)), "po pml info sinks", "out", _MRG_MS, "")
    sk = sinks.astype(mx.float32) if hs else mx.zeros((1,), mx.float32)
    out = S.split_run(part, merge, [q, mx.array([scale], dtype=mx.float32), bufs[0], pos.astype(mx.int32), *bufs[1:], *[bufs[0]] * (MS_SLOTS - N)], [sk],
                      [("DQ", DQ), ("DV", DV), ("BK", BK), ("TQ", 1), ("DSTR", D), ("WIN", int(window)), *geo], [("DV", DV), ("HASSINK", hs), *geo],
                      ns=ns, WM=-(-min(R, 64) // 16), WN=WN, groups=(N * nrb, 1), D=DV, rows=(N * R, 1), dtype=qa.dtype)
    return out.reshape(N, nh, L, DV).swapaxes(0, 1).reshape(1, nh, M, DV)


def attend(qa, q_pe, buf, off, sinks, scale: float, window: int = 0):
    """-> o [1, nh, L, V] in qa's dtype. buf [1, 1, C, D]: slot j holds a key, rows sit at slots off .. off + L - 1 (off: int32 [1], the write offset BEFORE the new rows), visible slots of row t:
    (off + t - window, off + t] (window 0: all <= off + t)."""
    _, nh, L, DV = qa.shape
    DQ = DV + q_pe.shape[-1]
    C, R, hs = buf.shape[2], nh * L, sinks is not None
    if _blk_takes(R, C):
        return _blocks(qa, q_pe, [buf], off.reshape(1), sinks, scale, window)
    q = (mx.concatenate([qa, q_pe], axis=-1) if DQ > DV else qa).reshape(R, DQ)
    nrb = -(-R // 64)
    ns = _splits(C, R)
    info = mx.concatenate([off.astype(mx.int32).reshape(1), mx.array([L, nh, R, ns, int(window)], dtype=mx.int32)])
    part = KN._kern(None, "kyojin_mla_nax", ["q", "k", "v", "info", "scale"], "po pml", _src, S._nax_header, ensure_row_contiguous=False)
    merge = KN._kern(None, "kyojin_mla_nax_mrg" + str(int(hs)), "po pml info sinks", "out", _MRG, "")
    out = S.split_run(part, merge, [q, buf[..., :DQ], buf[..., :DV], info, mx.array([scale], dtype=mx.float32)],
                      [sinks.astype(mx.float32) if hs else mx.zeros((1,), mx.float32)], [("DQ", DQ), ("DV", DV), ("BK", BK), ("TQ", 1)], [("DV", DV), ("HASSINK", hs)],
                      ns=ns, WM=-(-min(R, 64) // 16), WN=WN, groups=(nrb, 1), D=DV, rows=(R, 1), dtype=qa.dtype)
    return out.reshape(1, nh, L, DV)
