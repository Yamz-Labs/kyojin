# SPDX-License-Identifier: MIT
"""TurboQuant KV cache (tq6w / tq5w) on MLX, the port of the HIP / CUDA design (exllamav3 cache/tq.py, doc/kv_tq.md).

Per KV head vector (head_dim D, a power of two <= 256): y = R x (R = Hadamard x random signs / sqrt(D), orthonormal), n = ||y||, code = nearest
Lloyd-Max centroid (5 / 6 bit, tq_codebooks.py) of y / n, one fp16 scale per head vector s = n / ||centroid vector|| (norm correction), so a
b-bit pool costs b + 16 / D bits per value. The pool, the fp16 sink / window overlay and the attention all live in the ROTATED domain
(q . k = Rq . Rk, o = R^T sum p Rv): q is rotated on the way in, the output on the way out.

Pool layout = the engine's: per 32-value group the codes are stored as power-of-two bit planes (6 bit: a 4-bit plane of 4 words, then a 2-bit
plane of 2 words; 5 bit: 4 + 1), words uint32, [B, H, cap, D / 32 * bits]; scales fp16 [B, H, cap]. The sink (first tokens) and the window
(last tokens) are kept fp16 (cache body: engine/kv_window.TieredCache).

    KYOJIN_TQ=kbits:vbits:sink:window       e.g. 6:6:4:256 (tq6w) or 5:5:4:256 (tq5w); unset / "0" / "off": no TurboQuant
    KYOJIN_TQ_DECODE=0                      decode through the generic dequantize path instead of the fused Metal kernel (A/B, debugging)

Metal kernels: tq_write (rotated fp32 vectors -> words + scale, one simdgroup per vector), tq_dequant (pool rows -> fp16, bit-exact with the numpy
reference), tq_decode (T = 1, B = 1 flash-decode over pool + sink + ring, split-K, partials combined with a few MLX ops), verify rows (T 2..8) in
fused kernels. Prefill chunks (T >= PF_MIN) dequantize the pool once per layer and run ONE stock fused SDPA call over sink | pool | fp16
ring + chunk (TQKVCache._prefill)."""
from __future__ import annotations

import math
import os
import re
from functools import lru_cache

import mlx.core as mx
try:
    from mlx_lm.models.cache import _BaseCache
except ImportError:
    class _BaseCache: pass

from . import kernels as KN

from .tuning import gpu_cores
from kyojin_core.engine import tq_cache as TC
from kyojin_core.engine.tq_store import fmt_table
from kyojin_core.graph.ops import get_ops
from kyojin_core.kv import packed_plan as PP
from kyojin_core.kv import tq_format as F
from kyojin_core.kv.tq_codebooks import SIGNS

NSPLIT = int(os.environ.get("KYOJIN_TQ_NSPLIT", "0"))                # 0 = adaptive (_nsplit)
SPLIT_TGS_PER_CORE = 12.8                                           # threadgroups per GPU core that saturate the decode kernel (Air M5: 128 TGs on 10 cores)
VU = 2                      # keys per step of the pool V loop (loads of all issued before the FMAs; 4+ spills registers on the Air)
OVU = 4                     # keys per step of the fp16-part V loop of the decode
NAX_PAD = 8             # fp16 row padding of the decoded K / V block of the matrix-unit verify kernel
MARGIN = 80                  # spare fp16 ring rows past the window: speculative rollback stays exact
ROWS_MIN = 2048        # pool keys below which the plain kernel stays (barriers of the one-pass kernel do not pay on short contexts)
PF_MIN = 16              # chunk rows from which _prefill (one fused SDPA call) is used; shorter chunks keep the score path
DIRECT_TGS_PER_CORE = 2.0    # the same for the register decode: its threadgroups keep a core busy alone, more of them only add partials to merge
DIRECT_MIN = 6144       # pool keys from which one row takes the register decode (8 sessions: +9 % at 4K, -7 % at 8K, -23 % at 32K)
SPLIT_MIN_KEYS = 512                                               # fewer keys than this per split costs more in prologue + merge than it saves


# ---------------------------------------------------------------------------------------------- constants (numpy = the reference)
codebook, midpoints = F.codebook, F.midpoints          # one format module (kv/tq_format.py) for every backend


# ---------------------------------------------------------------------------------------------- Metal kernels
_HEADER = """
// N codes of dims [d0, d0 + N) of one row (N | 32, d0 a multiple of N); STR = word stride (1 = row layout, 32 = the tiled K layout, where the 32 keys of a
// tile interleave word by word)
template <int BITS, int N, int STR>
inline void tq_codes(const device uint* w, int d0, thread uint* c) {
    const device uint* p = w + (d0 >> 5) * BITS * STR;
    int dd = d0 & 31;
    for (int j = 0; j < N; j++) c[j] = 0;
    int rem = BITS, wo = 0;
    for (int W = 4; W >= 1; W >>= 1) {
        if (!(BITS & W)) continue;
        rem -= W;
        int vpw = 32 / W;
        uint word = p[(wo + dd / vpw) * STR];
        uint off = (dd % vpw) * W;
        for (int j = 0; j < N; j++) c[j] |= extract_bits(word, off + j * W, W) << rem;
        wo += W;
    }
}
"""

_QUANT = """\
    float nrm = max(sqrt(simd_sum(ss)), 1e-12f);
    uint code[G];
    float cn = 0.0f;
    for (int g = 0; g < G; g++) {
        float t = metal::precise::divide(v[g], nrm);
        int lo = 0, hi = NM;
        while (lo < hi) { int m = (lo + hi) >> 1; if (mid[m] < t) lo = m + 1; else hi = m; }
        code[g] = (uint)lo;
        float c = cb[lo];
        cn += c * c;
    }
    cn = max(sqrt(simd_sum(cn)), 1e-12f);
"""

_PACK = """\
    int rem = BITS, wo = 0;
    for (int W = 4; W >= 1; W >>= 1) {
        if (!(BITS & W)) continue;
        rem -= W;
        int vpw = 32 / W;
        for (int g = 0; g < G; g++) {
            uint field = (code[g] >> rem) & ((1u << W) - 1u);
            uint word = 0;
            for (int j = 0; j < vpw; j++) word |= simd_shuffle(field, (lane * vpw + j) & 31) << (j * W);
            if ((int)lane < W) @DST@ = word;
        }
        wo += W;
    }
"""

_WRITE_SRC = """
    uint gid = thread_position_in_grid.x;
    uint n = gid / 32;
    uint lane = thread_index_in_simdgroup;
    constexpr int G = D / 32;
    constexpr int NM = (1 << BITS) - 1;
    float v[G];
    float ss = 0.0f;
    for (int g = 0; g < G; g++) { v[g] = y[n * D + g * 32 + lane]; ss += v[g] * v[g]; }
""" + _QUANT + """\
    if (lane == 0) scale[n] = (half)metal::precise::divide(nrm, cn);
""" + _PACK.replace("@DST@", "words[n * NW + g * BITS + wo + lane]")

# One decode / verify step's KV row write in ONE dispatch (engine/tq_store.row_program): simdgroups [0, 2 H TR) take one raw k or v row each (rotation by a
# fast Walsh-Hadamard over lanes and registers, quantize + pack as _WRITE_SRC, the fp16 rotated row into ring slot p % R and, at a position < NS, the sink); the
# other threads copy the ring and sink rows this step does not write. Outputs = the row words / scales (the caller slice_updates them into the pool in place) and
# the new fp16 ring / sink.
_ROWW_SRC = """
    uint gid = thread_position_in_grid.x;
    constexpr int G = D / 32;
    constexpr int NQ = 2 * H * TR * 32;
    int p0 = pos[0];
    if ((int)gid < NQ) {
        uint lane = thread_index_in_simdgroup;
        int sid = (int)gid / 32;
        bool isv = sid >= H * TR;
        int r = isv ? sid - H * TR : sid;                      // row r = h * TR + t (kn / vn [H, TR, D])
        int h = r / TR, t = r % TR;
        const device TI* x = isv ? vn : kn;
        float v[G];
        for (int g = 0; g < G; g++) v[g] = (float)x[r * D + g * 32 + lane] * sgn[g * 32 + lane];
        for (int hh = 1; hh < G; hh <<= 1)
            for (int g = 0; g < G; g++)
                if (!(g & hh)) { float a = v[g], b = v[g + hh]; v[g] = a + b; v[g + hh] = a - b; }
        for (ushort m = 1; m < 32; m <<= 1)
            for (int g = 0; g < G; g++) { float o = simd_shuffle_xor(v[g], m); v[g] = (lane & m) ? (o - v[g]) : (v[g] + o); }
        float rs = rsqrt((float)D);
        float ss = 0.0f;
        for (int g = 0; g < G; g++) { v[g] *= rs; ss += v[g] * v[g]; }
        device T* rd = isv ? rv2 : rk2;
        for (int g = 0; g < G; g++) rd[(h * R + (p0 + t) % R) * D + g * 32 + lane] = (T)v[g];
        if (p0 + t < NS) {
            device T* sd = isv ? sv2 : sk2;
            for (int g = 0; g < G; g++) sd[(h * NS + p0 + t) * D + g * 32 + lane] = (T)v[g];
        }
        const int BITS = isv ? VB : KB;
        const int NM = (1 << BITS) - 1;
        const device float* mid = isv ? midv : midk;
        const device float* cb = isv ? cbv : cbk;
""" + _QUANT + """\
        half scl = (half)metal::precise::divide(nrm, cn);
        if (lane == 0) { if (isv) scv[r] = scl; else sck[r] = scl; }
        device uint* wd = isv ? wv + r * (G * VB) : wk + r * (G * KB);
""" + _PACK.replace("@DST@", "wd[g * BITS + wo + lane]") + """\
        return;
    }
    int e = (int)gid - NQ;
    constexpr int RING = H * R * D, SNK = H * NS * D;
    if (e < 2 * RING) {
        bool isv = e >= RING;
        int ee = isv ? e - RING : e;
        if (((ee / D) % R - p0 % R + R) % R >= TR) { if (isv) rv2[ee] = rv[ee]; else rk2[ee] = rk[ee]; }
        return;
    }
    e -= 2 * RING;
    if (e < 2 * SNK) {
        bool isv = e >= SNK;
        int ee = isv ? e - SNK : e;
        int j = (ee / D) % NS;
        if (j < p0 || j >= p0 + TR) { if (isv) sv2[ee] = sv[ee]; else sk2[ee] = sk[ee]; }
    }
"""


def tq_row_write(kn, vn, rk, rv, sk, sv, p0, kbits, vbits):
    """one step's rows: kn / vn raw [H, TR, D] (any float dtype), rk / rv circular fp16 ring [1, H, R, D], sk / sv sink [1, H, NS, D], p0 int32 [1] = the first
    row's position -> (k words [H, TR, D / 32 * kbits], k scales [H, TR], v words, v scales, new ring k / v, new sink k / v)"""
    H, TR, D = kn.shape
    R, NS = rk.shape[2], sk.shape[2]
    dt = rk.dtype
    cbk, midk = _cb_mx(D, kbits)
    cbv, midv = _cb_mx(D, vbits)
    n = 2 * H * TR * 32 + 2 * H * R * D + 2 * H * NS * D
    out = _kernel("roww")(inputs=[kn, vn, rk, rv, sk, sv, p0, midk, cbk, midv, cbv, fmt_table("mlx", "signs", D)],
                          template=[("D", D), ("H", H), ("TR", TR), ("R", R), ("NS", NS), ("KB", kbits), ("VB", vbits), ("T", dt), ("TI", kn.dtype)],
                          grid=((n + 255) // 256 * 256, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(H, TR, D // 32 * kbits), (H, TR), (H, TR, D // 32 * vbits), (H, TR), rk.shape, rv.shape, sk.shape, sv.shape],
                          output_dtypes=[mx.uint32, mx.float16, mx.uint32, mx.float16, dt, dt, dt, dt])
    return tuple(out)


_DEQ_SRC = """
    uint gid = thread_position_in_grid.x;
    uint n = gid / 32;
    uint lane = thread_index_in_simdgroup;
    constexpr int G = D / 32;
    float s = (float)scale[n];
    for (int g = 0; g < G; g++) {
        uint code; tq_codes<BITS, 1, 1>(words + n * NW + g * BITS, lane, &code);
        out[n * D + g * 32 + lane] = (T)(cb[code] * s);
    }
"""

# K pool dequant from the tiled layout: grid (32 * n, B * H); info = [row0, n, tiles per head, cap]
_DEQT_SRC = """
    uint i = thread_position_in_grid.x / 32;
    uint bh = thread_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    constexpr int G = D / 32;
    int r0 = info[0], n = info[1], NT = info[2], cap = info[3];
    int j = r0 + (int)i;
    const device uint* wp = words + ((size_t)bh * NT + (j >> 5)) * (G * BITS * 32) + (j & 31);
    float s = (float)scale[(size_t)bh * cap + j];
    for (int g = 0; g < G; g++) {
        uint code; tq_codes<BITS, 1, 32>(wp + g * BITS * 32, lane, &code);
        out[((size_t)bh * n + i) * D + g * 32 + lane] = (T)(cb[code] * s);
    }
"""

# threadgroup helpers of the decode, verify and merge kernels
_TG_HDR = """
// Walsh-Hadamard over the rows of D values of x: thread tid of nth walks the butterflies [tid, n) (n = rows * D / 2)
inline void tq_fwht(threadgroup float* x, int n, int D, int tid, int nth) {
    for (int len = 1; len < D; len <<= 1) {
        for (int idx = tid; idx < n; idx += nth) {
            int rr = idx / (D / 2), k = idx % (D / 2);
            int a = rr * D + (k / len) * 2 * len + (k % len);
            float x0 = x[a], x1 = x[a + len];
            x[a] = x0 + x1; x[a + len] = x0 - x1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// pool keys [j0, j1) of split `split`: NSPLIT slices of whole 32-key tiles over [S rounded down to a tile, T0)
inline int tq_slot(int p, int base, int n) { return p < base ? p - base + n : p - base; }          // ring slot of position p; slot 0 holds position `base`

inline int2 tq_split(int S, int T0, int split, int nsplit) {
    int base = S & ~31;
    int per = ((T0 - base + nsplit - 1) / nsplit + 31) / 32 * 32;
    int j0 = base + split * per;
    return int2(j0, min(T0, j0 + per));
}
"""

# T = 1 flash-decode, B = 1. Grid (256 * (NSPLIT + 1), Hk * REP / RC): threadgroup (split, hk, query-head chunk), 8 simdgroups. The pool is cut into NSPLIT slices of
# whole 32-key tiles; split NSPLIT is the fp16 part (sink + ring). K: lane = key of the tile (the tiled K layout makes every word load a 128 B line and the q.k
# dot needs no cross-lane reduce); V: lane = G = D / 32 dims of every key (plane layout, one word per plane). q is the raw query [Hq, D]; it is rotated and
# scaled in the threadgroup. info = [L, S, T0, NR, cap, NS, window, position of ring slot 0 (-1: circular, p % NR)]. Partials: po [Hk, NSPLIT + 1, REP, D], pml [.., 2].
_KDOT = '''            for (int g = 0; g < G; g++) {
                uint wk[KB];
                for (int i = 0; i < KB; i++) wk[i] = @KP[(g * KB + i) * 32];
                for (int q4 = 0; q4 < 8; q4++) {
                    float4 kv;
                    for (int e = 0; e < 4; e++) {
                        constexpr int WL = KB > 4 ? KB - 4 : 0, VPL = WL > 0 ? 32 / WL : 32;   // planes: 4 bits (KB - 4 <= 2 for 4..6 bits), then the KB - 4 low bits
                        int i = q4 * 4 + e;
                        uint code = KB < 4 ? (wk[i >> 4] >> ((i & 15) * 2)) & 3u : (wk[i >> 3] >> ((i & 7) * 4)) & 15u;
                        if (KB == 3) code = (code << 1) | ((wk[KB - 1] >> i) & 1u);             // 2 / 3 bits: a 2-bit plane (two words), then the low bit
                        if (WL > 0) code = (code << WL) | ((wk[4 + i / VPL] >> ((i % VPL) * WL)) & ((1u << WL) - 1u));
                        kv[e] = cbk_s[code];
                    }
                    for (int r = 0; r < RC; r++) @S[r] += QDOT(qsh + r * D + g * 32 + q4 * 4, kv);
                }
            }
'''

def _kdot(src: str) -> str:
    """`src` with every `@KDOT(key words, scores)` line expanded."""
    return re.sub(r"@KDOT\((\w+), (\w+)\)\n", lambda m: _KDOT.replace("@KP", m.group(1)).replace("@S", m.group(2)), src)


# (split, kv head, chunk of RC virtual query heads) of a decode / verify threadgroup, 8 simdgroups
_TG_IDS = """\
    constexpr int NCH = REP / RC;
    uint split = threadgroup_position_in_grid.x;
    uint hk = threadgroup_position_in_grid.y / NCH;
    int r0 = (int)(threadgroup_position_in_grid.y % NCH) * RC;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint tid = sg * 32 + lane;
"""

_DEC_SRC = """
    constexpr int G = D / 32;
""" + _TG_IDS + """    int L = info[0], S = info[1], T0 = info[2], NR = info[3], cap = info[4], NS = info[5], WIN = info[6], RB = info[7] < 0 ? (max(L, 1) - 1) / NR * NR : info[7];
    int NT = cap / 32;
    threadgroup float cbk_s[1 << KB];
    threadgroup float cbv_s[1 << VB];
    threadgroup float sh[8 * D];
    threadgroup float sml[16];
    if (tid < (1u << KB)) cbk_s[tid] = cbk[tid];
    if (tid < (1u << VB)) cbv_s[tid] = cbv[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float qsh[RC * D];                                  // q -> H diag(s) q * scale / sqrt(D) (fast Walsh-Hadamard in the threadgroup)
    for (int i = (int)tid; i < RC * D; i += 256) qsh[i] = (float)q[((int)hk * REP + r0) * D + i] * sgn[i % D];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tq_fwht(qsh, RC * D / 2, D, tid, 256);
    float qscl = scl[0];
    for (int i = (int)tid; i < RC * D; i += 256) qsh[i] *= qscl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if NEWROW
    // decode (T = 1) with the new row as an input: the fp16 split rotates the raw k / v row of this step here (R = H diag(s) / sqrt(D), rounded to T as the ring
    // stores it) and attends it as key L (info carries L - 1 = the rows before this step, sink / ring = the buffers before this step's write), so the kernel does not
    // wait for the write program (rotation, quantize, pool / ring / sink updates), which runs beside it.
    threadgroup float nsh[2 * D];
    if ((int)split == NSPLIT) {
        for (int i = (int)tid; i < 2 * D; i += 256) nsh[i] = (float)(i < D ? kn[(int)hk * D + i] : vn[(int)hk * D + i - D]) * sgn[i % D];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tq_fwht(nsh, D, D, tid, 256);
        float rs = rsqrt((float)D);
        for (int i = (int)tid; i < 2 * D; i += 256) nsh[i] = (float)(T)(nsh[i] * rs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
    float acc[RC][G];
    for (int r = 0; r < RC; r++) for (int g = 0; g < G; g++) acc[r][g] = 0.0f;
    float m_l[RC], l_l[RC];
    for (int r = 0; r < RC; r++) { m_l[r] = -INFINITY; l_l[r] = 0.0f; }
    bool ov = (int)split == NSPLIT;
    int Pa = S, Pb = T0;                                            // pool keys [S, T0); sink [0, S) and ring [T0, L) are fp16
    int j0, j1, ja;
    if (ov) { j0 = 0; j1 = S + (L - T0); ja = 0; }
    else {
        int2 jr = tq_split(Pa, Pb, (int)split, NSPLIT);
        j0 = jr.x; j1 = jr.y; ja = Pa;
    }
    for (int tb = j0 + (int)sg * 32; tb < j1; tb += 256) {
        int j = tb + (int)lane;
        bool ok = j >= ja && j < j1;
        int jc = min(max(j, ja), j1 - 1);
        float s[RC];
        for (int r = 0; r < RC; r++) s[r] = 0.0f;
        float kscl = 1.0f, vscl = 1.0f;
        int jabs = 0; bool isring = false;
        if (!ov) {
            const device uint* kp = kw + ((size_t)((int)hk * NT + (tb >> 5)) * (G * KB)) * 32 + lane;
@KDOT(kp, s)
            int bb = (int)hk * cap + jc; kscl = (float)ks[bb]; vscl = (float)vs[bb];
        } else {
            isring = jc >= S;
            jabs = isring ? T0 + (jc - S) : jc;                     // absolute position of this lane's key
            const device T* kp = isring ? rk + ((int)hk * NR + tq_slot(jabs, RB, NR)) * D : sk + ((int)hk * NS + jc) * D;
            for (int d4 = 0; d4 < D / 4; d4++) {
                float4 kv = float4(*(const device vec<T, 4>*)(kp + d4 * 4));
                for (int r = 0; r < RC; r++) s[r] += dot(*(threadgroup float4*)(qsh + r * D + d4 * 4), kv);
            }
            if (isring && jabs <= L - 1 - WIN && jabs >= S) {         // verify chunks: rows whose window no longer reaches this key read its pool version
                float sp[RC];
                for (int r = 0; r < RC; r++) sp[r] = 0.0f;
                const device uint* kq = kw + ((size_t)((int)hk * NT + (jabs >> 5)) * (G * KB)) * 32 + (jabs & 31);
@KDOT(kq, sp)
                int bb = (int)hk * cap + jabs; kscl = (float)ks[bb]; vscl = (float)vs[bb];
                for (int r = 0; r < RC; r++) { int pr = L - QT + ((r0 + r) % QT); if (jabs <= pr - WIN) s[r] = sp[r] * kscl; }
            }
        }
        float p[RC];
        for (int r = 0; r < RC; r++) {
            bool vis = true;
            if (ov) { int pr = L - QT + ((r0 + r) % QT); vis = jabs <= pr; }                  // row position pr sees keys <= pr
            float sc = (!ok || !vis) ? -INFINITY : (ov ? s[r] : s[r] * kscl);
            float mn = max(m_l[r], simd_max(sc));
            float al = (mn == -INFINITY) ? 1.0f : exp(m_l[r] - mn);
            p[r] = (sc == -INFINITY) ? 0.0f : exp(sc - mn);
            l_l[r] = l_l[r] * al + p[r];
            m_l[r] = mn;
            for (int g = 0; g < G; g++) acc[r][g] *= al;
            if (!ov) p[r] *= vscl;
        }
        if (!ov) {
            for (int kk0 = 0; kk0 < 32; kk0 += VU) {
                uint c[VU][G];
                if (VB == 6 && G == 8) {                               // 6 bits, 8 dims per lane: one 4-bit-plane word and one 2-bit-plane word per key, scalar loads and constant-shift extracts
                    uint wa[VU], wb[VU];
                    uint qq = lane % 4, o2 = (qq & 1u) * 16u;
                    _Pragma("unroll")
                    for (int u = 0; u < VU; u++) {
                        int jk = min(max(tb + kk0 + u, ja), j1 - 1);
                        const device uint* pv = vw + ((size_t)((int)hk * cap + jk)) * (G * VB) + (lane / 4) * VB;
                        wa[u] = pv[qq]; wb[u] = pv[4 + (qq >> 1)];
                    }
                    _Pragma("unroll")
                    for (int u = 0; u < VU; u++)
                        for (int g = 0; g < G; g++) c[u][g] = (extract_bits(wa[u], g * 4, 4) << 2) | extract_bits(wb[u], o2 + g * 2, 2);
                } else {
                    _Pragma("unroll")
                    for (int u = 0; u < VU; u++) {
                        int jk = min(max(tb + kk0 + u, ja), j1 - 1);
                        tq_codes<VB, G, 1>(vw + ((size_t)((int)hk * cap + jk)) * (G * VB), G * lane, c[u]);
                    }
                }
                _Pragma("unroll")
                for (int u = 0; u < VU; u++) {
                    float vf[G];
                    for (int g = 0; g < G; g++) vf[g] = cbv_s[c[u][g]];
                    for (int r = 0; r < RC; r++) {
                        float pk = simd_shuffle(p[r], (ushort)(kk0 + u));
                        for (int g = 0; g < G; g++) acc[r][g] += pk * vf[g];
                    }
                }
            }
        } else if (QT == 1) {                                  // decode fp16 part (sink + ring): OVU keys per step, all loads issued before the FMAs (latency chain of the critical threadgroup)
            for (int kk0 = 0; kk0 < 32; kk0 += OVU) {
                float vf[OVU][G];
                _Pragma("unroll")
                for (int u = 0; u < OVU; u++) {
                    int jk = min(max(tb + kk0 + u, ja), j1 - 1);
                    const device T* vp = (jk < S) ? sv + ((int)hk * NS + jk) * D : rv + ((int)hk * NR + tq_slot(jk - S + T0, RB, NR)) * D;
                    vp += lane * G;
                    if (G % 4 == 0) {
                        for (int g4 = 0; g4 < G / 4; g4++) {
                            float4 x = float4(*(const device vec<T, 4>*)(vp + g4 * 4));
                            for (int e = 0; e < 4; e++) vf[u][g4 * 4 + e] = x[e];
                        }
                    } else {
                        for (int g = 0; g < G; g++) vf[u][g] = (float)vp[g];
                    }
                }
                _Pragma("unroll")
                for (int u = 0; u < OVU; u++)
                    for (int r = 0; r < RC; r++) {
                        float pk = simd_shuffle(p[r], (ushort)(kk0 + u));
                        for (int g = 0; g < G; g++) acc[r][g] += pk * vf[u][g];
                    }
            }
        } else
        for (int kk = 0; kk < 32; kk++) {
            int jk = min(max(tb + kk, ja), j1 - 1);
            float vf[G];
            const device T* vp;
            if (jk < S) vp = sv + ((int)hk * NS + jk) * D; else vp = rv + ((int)hk * NR + tq_slot(jk - S + T0, RB, NR)) * D;
            for (int g = 0; g < G; g++) vf[g] = (float)vp[lane * G + g];
            {
                int jka = jk < S ? jk : T0 + (jk - S);
                bool needpool = jk >= S && jka <= L - 1 - WIN && jka >= S;                  // boundary key of a verify chunk: pool version for the rows whose window no longer reaches it
                float vsk = needpool ? simd_shuffle(vscl, (ushort)kk) : 1.0f;
                float vq[G];
                if (needpool) {
                    uint c[G]; tq_codes<VB, G, 1>(vw + ((size_t)((int)hk * cap + jka)) * (G * VB), G * lane, c);
                    for (int g = 0; g < G; g++) vq[g] = cbv_s[c[g]];
                }
                for (int r = 0; r < RC; r++) {
                    float pk = simd_shuffle(p[r], (ushort)kk);
                    if (needpool && jka <= L - QT + ((r0 + r) % QT) - WIN) { pk *= vsk; for (int g = 0; g < G; g++) acc[r][g] += pk * vq[g]; }
                    else for (int g = 0; g < G; g++) acc[r][g] += pk * vf[g];
                }
            }
        }
    }
#if NEWROW
    if (ov && sg == 0) {                                            // key L (this step's row): one more online-softmax step, dims on the lanes
        for (int r = 0; r < RC; r++) {
            float d = 0.0f;
            for (int g = 0; g < G; g++) d += qsh[r * D + lane * G + g] * nsh[lane * G + g];
            float sc = simd_sum(d);
            float mn = max(m_l[r], sc);
            float al = (m_l[r] == -INFINITY) ? 0.0f : exp(m_l[r] - mn);
            float pp = exp(sc - mn);
            l_l[r] = l_l[r] * al + (lane == 0 ? pp : 0.0f);
            m_l[r] = mn;
            for (int g = 0; g < G; g++) acc[r][g] = acc[r][g] * al + pp * nsh[D + lane * G + g];
        }
    }
#endif
    for (int r = 0; r < RC; r++) {
        float lsum = simd_sum(l_l[r]);
        if (lane == 0) { sml[sg] = m_l[r]; sml[8 + sg] = lsum; }
        for (int g = 0; g < G; g++) sh[sg * D + lane * G + g] = acc[r][g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mt = -INFINITY;
        for (int s = 0; s < 8; s++) mt = max(mt, sml[s]);
        float lt = 0.0f, o = 0.0f;
        for (int s = 0; s < 8; s++) {
            float w = (sml[s] == -INFINITY) ? 0.0f : exp(sml[s] - mt);
            lt += w * sml[8 + s];
            if (tid < (uint)D) o += w * sh[s * D + tid];
        }
        int row = ((int)hk * (NSPLIT + 1) + (int)split) * REP + r0 + r;
        if (tid < (uint)D) po[row * D + tid] = o;
        if (tid == 0) { pml[row * 2] = mt; pml[row * 2 + 1] = lt; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""
_DEC_SRC = _kdot(_DEC_SRC)

# Verify rows, pool part. One threadgroup = (split, kv head, chunk of RC virtual query heads): K and V are dequantized ONCE per key for all RC rows. Per round of 256 keys: every simdgroup
# scores its tile of 32 keys (lane = key, as above) -> scores to threadgroup memory -> online softmax over the 256 keys (one running max per row for the whole threadgroup, rows spread
# over the simdgroups) -> P.V of the 256 keys, the lanes holding GA contiguous dims of the V row each (D / GA lanes per key, the other simdgroups take the other keys; KS partial sums
# merged at the end). Partials like the plain kernel (po [Hk, NSPLIT + 1, REP, D], pml); the fp16 part (sink + ring) stays in the plain kernel.
_DEC2_SRC = """
    constexpr int G = D / 32;
    constexpr int NLN = D / GA;                                     // lanes per V row: NLN / 32 simdgroups cover a key, KS key subsets run side by side
    constexpr int KS = 8 * 32 / NLN;
    constexpr int RQ = (RC + 3) / 4;                                // score block layout: [row quad][key][4 rows] (float4 reads in the P.V loop, float4 writes by consecutive lanes)
""" + _TG_IDS + """    int S = info[1], T0 = info[2], cap = info[4];
    int NT = cap / 32;
    threadgroup float cbk_s[1 << KB];
    threadgroup float cbv_s[1 << VB];
    threadgroup QT_ qsh[RC * D];
    threadgroup float xs[(1024 * RQ > KS * D) ? 1024 * RQ : KS * D];
    threadgroup float vsx[256];
    threadgroup float mrun[RC], lrun[RC], alr[RC];
    if (tid < (1u << KB)) cbk_s[tid] = cbk[tid];
    if (tid < (1u << VB)) cbv_s[tid] = cbv[tid];
    if (tid < RC) { mrun[tid] = -INFINITY; lrun[tid] = 0.0f; }
    threadgroup float* qf = xs;                                     // q -> H diag(s) q * scale / sqrt(D) in the (still idle) score block, then to qsh
    for (int i = (int)tid; i < RC * D; i += 256) qf[i] = (float)q[((int)hk * REP + r0) * D + i] * sgn[i % D];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tq_fwht(qf, RC * D / 2, D, tid, 256);
    float qscl = scl[0];
    for (int i = (int)tid; i < RC * D; i += 256) qsh[i] = (QT_)(qf[i] * qscl);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[RC][GA];
    for (int r = 0; r < RC; r++) for (int g = 0; g < GA; g++) acc[r][g] = 0.0f;
    int2 jr = tq_split(S, T0, (int)split, NSPLIT);
    int j0 = jr.x, j1 = jr.y, ja = S;
    int NIT = j1 > j0 ? (j1 - j0 + 255) / 256 : 0;
    int ksi = (int)sg / (NLN / 32);
    int d0 = (((int)sg % (NLN / 32)) * 32 + (int)lane) * GA;
    for (int it = 0; it < NIT; it++) {
        int base = j0 + it * 256;
        int tb = base + (int)sg * 32;
        int j = tb + (int)lane;
        bool ok = j >= ja && j < j1;
        int jc = min(max(j, ja), j1 - 1);
        float s[RC];
        for (int r = 0; r < RC; r++) s[r] = 0.0f;
        float kscl = 0.0f, vscl = 0.0f;
        if (tb < j1) {
            const device uint* kp = kw + ((size_t)((int)hk * NT + (tb >> 5)) * (G * KB)) * 32 + lane;
@KDOT(kp, s)
            int bb = (int)hk * cap + jc; kscl = (float)ks[bb]; vscl = (float)vs[bb];
        }
        for (int r = 0; r < RC; r++) xs[(((r >> 2) * 256 + (int)tid) << 2) + (r & 3)] = ok ? s[r] * kscl : -INFINITY;
        vsx[tid] = ok ? vscl : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = (int)sg; r < RC; r += 8) {
            float sc[8];
            float mx = -INFINITY;
            for (int i = 0; i < 8; i++) { sc[i] = xs[(((r >> 2) * 256 + (int)lane + 32 * i) << 2) + (r & 3)]; mx = max(mx, sc[i]); }
            mx = simd_max(mx);
            float mo = mrun[r];
            float mn = max(mo, mx);
            float al = (mn == -INFINITY) ? 1.0f : exp(mo - mn);
            float sum = 0.0f;
            for (int i = 0; i < 8; i++) {
                float e = (sc[i] == -INFINITY) ? 0.0f : exp(sc[i] - mn);
                sum += e;
                xs[(((r >> 2) * 256 + (int)lane + 32 * i) << 2) + (r & 3)] = e * vsx[(int)lane + 32 * i];
            }
            sum = simd_sum(sum);
            if (lane == 0) { lrun[r] = lrun[r] * al + sum; mrun[r] = mn; alr[r] = al; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < RC; r++) for (int g = 0; g < GA; g++) acc[r][g] *= alr[r];
        for (int kb = 0; kb < 256 && base + kb < j1; kb += KS * VU) {
            uint cd[VU][GA];
            _Pragma("unroll")
            for (int u = 0; u < VU; u++) {
                int jk = min(max(base + kb + ksi + u * KS, ja), j1 - 1);
                tq_codes<VB, GA, 1>(vw + ((size_t)((int)hk * cap + jk)) * (G * VB), d0, cd[u]);
            }
            _Pragma("unroll")
            for (int u = 0; u < VU; u++) {
                float v[GA];
                for (int g = 0; g < GA; g++) v[g] = cbv_s[cd[u][g]];
                int kk = kb + ksi + u * KS;
                for (int rq = 0; rq < RQ; rq++) {
                    float4 pv = *(threadgroup float4*)(xs + ((rq * 256 + kk) << 2));
                    for (int e = 0; e < 4; e++) if (rq * 4 + e < RC) for (int g = 0; g < GA; g++) acc[rq * 4 + e][g] += pv[e] * v[g];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = 0; r < RC; r++) {
        int row = ((int)hk * (NSPLIT + 1) + (int)split) * REP + r0 + r;
        if (KS == 1) { for (int g = 0; g < GA; g++) po[row * D + d0 + g] = acc[r][g]; }
        else {
            for (int g = 0; g < GA; g++) xs[ksi * D + d0 + g] = acc[r][g];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < (uint)D) { float o = 0.0f; for (int k = 0; k < KS; k++) o += xs[k * D + tid]; po[row * D + tid] = o; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) { pml[row * 2] = mrun[r]; pml[row * 2 + 1] = lrun[r]; }
    }
"""
_DEC2_SRC = _kdot(_DEC2_SRC)

# verify rows on the GPU's matrix units (NAX, M5+): the pool K / V codes of a 32-key block are decoded ONCE into threadgroup fp16 (centroid only; the per-key
# scales stay fp32: ks on the scores, vs on P), then S = Q K^T and O += P V run as 16x16 NAX tiles (sdpa_dec._NAX_SRC layout: WM row groups of 16 rows x WN
# head-dim groups, partial scores summed through threadgroup memory). Same contract as _DEC2_SRC: pool keys [S, T0) of every row, NSPLIT splits of whole
# 32-key tiles, partials po [B * Hk, NSPLIT + 1, REP, D] (unnormalized, rotated domain) and pml [.., 2] (natural-log max, sum); the fp16 part stays in "dec".
_DECN_HDR = """
template <int BITS, int STR>
inline void tq_ld32(const device uint* p, thread uint* w) {
    for (int i = 0; i < BITS; i++) w[i] = p[i * STR];
}

template <int BITS>
inline void tq_dec32(thread const uint* w, const threadgroup half* cb, threadgroup half* dst) {
    _Pragma("unroll")
    for (int j = 0; j < 32; j += 2) {
        uint c[2];
        for (int e = 0; e < 2; e++) {
            c[e] = 0; int rem = BITS, wo = 0;
            for (int W = 4; W >= 1; W >>= 1) {
                if (!(BITS & W)) continue;
                rem -= W;
                const int vpw = 32 / W, jj = j + e;
                c[e] |= ((w[wo + jj / vpw] >> ((jj % vpw) * W)) & ((1u << W) - 1u)) << rem;
                wo += W;
            }
        }
        *(threadgroup half2*)(dst + j) = half2(cb[c[0]], cb[c[1]]);
    }
}
"""

_DECN_SRC = """
    using namespace mlx::steel;
    constexpr int G = D / 32;
    constexpr short kU = 16;
    constexpr int TD = D / kU, TK = BK / kU, TDh = TD / WN, BDh = D / WN, NTH = WM * WN * 32;
    const uint lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint tid = sgi * 32 + lane;
    const uint split = threadgroup_position_in_grid.x;
    const uint bh = threadgroup_position_in_grid.y;
    const int S = info[1], T0 = info[2], cap = info[4];
    const int NT = cap / 32;
    const short row_group = sgi / WN, d_group = sgi % WN;
    const short tm = kU * row_group;
    using otile_t = NAXTile<float, 1, TDh>;
    using stile_t = NAXTile<float, 1, TK>;
    constexpr short kEPF = stile_t::NAXFrag_t::kElemsPerFrag;
    threadgroup half cbk_s[1 << KB];
    threadgroup half cbv_s[1 << VB];
    threadgroup float ksc[BK], vsc[BK];
    threadgroup int kab[BK];
    threadgroup float smf[SMF];                                     // q rotation scratch (16 rows), then the decoded K / V block (fp16 BK x LDK) + the score exchange
    threadgroup half* kvb = (threadgroup half*)smf;
    threadgroup float* xch = smf + (BK * LDK) / 2;
    for (uint i = tid; i < (1u << KB); i += NTH) cbk_s[i] = (half)cbk[i];
    for (uint i = tid; i < (1u << VB); i += NTH) cbv_s[i] = (half)cbv[i];
    const float qscl = scl[0] * 1.44269504089f;                     // scores in the log2 domain (exp2 softmax), max stored back in natural log
    NAXTile<half, 1, 1> Qtiles[TDh];
    const short2 sc0 = otile_t::NAXFrag_t::get_coord();
    const short sm = sc0.y, sn = sc0.x;
    for (int rg = 0; rg < WM; rg++) {                               // q -> H diag(s) q * scale, one row group (16 rows) at a time
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = (int)tid; i < 16 * D; i += NTH) {
            int r = rg * 16 + i / D;
            smf[i] = r < REP ? (float)q[((int)bh * REP + r) * D + i % D] * sgn[i % D] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tq_fwht(smf, 16 * D / 2, D, tid, NTH);
        if (row_group == rg) {
            STEEL_PRAGMA_UNROLL for (short id = 0; id < TDh; id++) {
                thread auto& fq = Qtiles[id].frag_at(0, 0);
                STEEL_PRAGMA_UNROLL for (short i = 0; i < 2; i++) STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++)
                    fq[i * 4 + j] = (half)(smf[(sm + i * 8) * D + d_group * BDh + id * kU + sn + j] * qscl);
            }
        }
    }
    otile_t Otile;
    Otile.clear();
    constexpr short kRowsPT = otile_t::kRowsPerThread;
    metal::vec<float, kRowsPT> max_score, sum_score{0};
    STEEL_PRAGMA_UNROLL for (short i = 0; i < kRowsPT; ++i) max_score[i] = -1e30f;
    const int2 jr = tq_split(S, T0, (int)split, NSPLIT);
    const int j0 = jr.x, j1 = jr.y, ja = S;
    const int key = (int)tid % BK;
    const int nit = j1 > j0 ? (j1 - j0 + BK - 1) / BK : 0;
    for (int it = 0; it < nit; it++) {
        const int kb = j0 + it * BK;                                // a multiple of 32 = one K tile
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const device uint* kp = kw + ((size_t)((int)bh * NT + (kb >> 5)) * (G * KB)) * 32 + key;
        for (int g = (int)tid / BK; g < G; g += NTH / BK) {           // thread = (key, 32-dim groups)
            uint w[KB];
            tq_ld32<KB, 32>(kp + g * KB * 32, w);
            tq_dec32<KB>(w, cbk_s, kvb + key * LDK + g * 32);
        }
        if (tid < (uint)BK) {
            const int j = kb + (int)tid; const int bb = (int)bh * cap + j;
            const bool ok = j >= ja && j < j1;
            ksc[tid] = ok ? (float)ks[bb] : 0.0f; vsc[tid] = ok ? (float)vs[bb] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stile_t Stile;
        Stile.clear();
        STEEL_PRAGMA_UNROLL for (short ik = 0; ik < TK; ik += 2) {
            STEEL_PRAGMA_UNROLL for (short id = 0; id < TDh; id++) {
                NAXTile<half, 2, 1> Ktile;
                Ktile.template load<half, LDK, 1>(kvb + (ik * kU) * LDK + d_group * BDh + id * kU);
                stile_t::NAXFrag_t::mma(Stile.frag_at(0, ik), Stile.frag_at(0, ik + 1), Qtiles[id].frag_at(0, 0), metal::false_type{},
                                        Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{});
            }
        }
        if (WN > 1) {
            constexpr short NE = TK * kEPF;
            threadgroup float* slot = xch + (row_group * WN + d_group) * (NE * 32);
            const short base = short(lane) * NE;
            STEEL_PRAGMA_UNROLL for (short ii = 0; ii < NE; ii++) slot[base + ii] = Stile.elems()[ii];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            STEEL_PRAGMA_UNROLL for (short ii = 0; ii < NE; ii++) {
                float s = 0.0f;
                STEEL_PRAGMA_UNROLL for (short pg = 0; pg < WN; pg++) s += xch[(row_group * WN + pg) * (NE * 32) + base + ii];
                Stile.elems()[ii] = s;
            }
        }
        const bool edge = kb < ja || kb + BK > j1;
        STEEL_PRAGMA_UNROLL for (short ik = 0; ik < TK; ik++) {     // per-key K scale, keys outside [ja, j1) out
            thread auto& fg = Stile.frag_at(0, ik);
            STEEL_PRAGMA_UNROLL for (short ii = 0; ii < stile_t::kFragThrRows; ii++) STEEL_PRAGMA_UNROLL for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
                const int c = ik * kU + jj + sn;
                const auto loc = ii * stile_t::kFragThrCols + jj;
                fg[loc] = (!edge || (kb + c >= ja && kb + c < j1)) ? fg[loc] * ksc[c] : -1e30f;
            }
        }
        metal::vec<float, kRowsPT> new_max, factor;
        STEEL_PRAGMA_UNROLL for (short i = 0; i < kRowsPT; ++i) new_max[i] = max_score[i];
        Stile.template row_reduce<KMaxOp>(new_max);
        Stile.template row_bin_op<KExpSubOp>(new_max);
        STEEL_PRAGMA_UNROLL for (short i = 0; i < kRowsPT; ++i) { factor[i] = fast::exp2(max_score[i] - new_max[i]); max_score[i] = new_max[i]; sum_score[i] *= factor[i]; }
        Stile.template row_reduce<KSumOp>(sum_score);
        Otile.template row_bin_op<KMulOp>(factor);
        STEEL_PRAGMA_UNROLL for (short ik = 0; ik < TK; ik++) {     // per-key V scale on P
            thread auto& fg = Stile.frag_at(0, ik);
            STEEL_PRAGMA_UNROLL for (short ii = 0; ii < stile_t::kFragThrRows; ii++) STEEL_PRAGMA_UNROLL for (short jj = 0; jj < stile_t::kFragThrCols; jj++)
                fg[ii * stile_t::kFragThrCols + jj] *= vsc[ik * kU + jj + sn];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int g = (int)tid / BK; g < G; g += NTH / BK) {
            uint w[VB];
            tq_ld32<VB, 1>(vw + ((size_t)((int)bh * cap + kb + key)) * (G * VB) + g * VB, w);
            tq_dec32<VB>(w, cbv_s, kvb + key * LDK + g * 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        STEEL_PRAGMA_UNROLL for (short id = 0; id < TDh; id += 2) {
            STEEL_PRAGMA_UNROLL for (short ik = 0; ik < TK; ik++) {
                NAXTile<half, 1, 2> Vtile;
                Vtile.template load<half, LDK, 1>(kvb + (ik * kU) * LDK + d_group * BDh + id * kU);
                otile_t::NAXFrag_t::mma(Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Stile.frag_at(0, ik), metal::false_type{},
                                        Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{});
            }
        }
    }
    const int prow = ((int)bh * (NSPLIT + 1) + (int)split) * REP;
    STEEL_PRAGMA_UNROLL for (short id = 0; id < TDh; id++) {
        thread auto& fo = Otile.frag_at(0, id);
        STEEL_PRAGMA_UNROLL for (short i = 0; i < 2; i++) {
            const int r = tm + sm + i * 8;
            if (r < REP) STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) po[(prow + r) * D + d_group * BDh + id * kU + sn + j] = fo[i * 4 + j];
        }
    }
    if (d_group == 0 && sn == 0) {
        STEEL_PRAGMA_UNROLL for (short i = 0; i < kRowsPT; ++i) {
            const int r = tm + (i / stile_t::kFragThrRows) * kU + (i % stile_t::kFragThrRows) * stile_t::kFragRowsJump + sm;
            if (r < REP) { pml[(prow + r) * 2] = nit > 0 ? max_score[i] * M_LN2_F : -INFINITY; pml[(prow + r) * 2 + 1] = sum_score[i]; }
        }
    }
"""

# Decode rows with the codes decoded INTO THE REGISTERS of the matrix units (no key row in threadgroup memory). A product is the same for any order of the head
# dims and of the keys, so the order is the one the loads want: a lane owns a quarter of the head dim (D / 4 dims in a row of V words) and 4 keys in a row of a K
# tile, and reads each word group in one load. The loads of a block come before its products (a product between two loads waits for both). Codes go through a
# table of pairs (two centroids per read). 8 simdgroups walk the 32-key blocks of a split without a barrier; partials as in _DEC2_SRC, the fp16 part stays in "dec".
# Up to 16 rows per kv head (kv/packed_plan.direct_shape). Centroids are rounded to fp16, as in the verify kernel above.
_DIR_HDR = """
// two neighbouring codes at a time: the 4-bit plane byte of the pair, then its low-plane bits -> the pair of centroids
template <int BITS> inline half2 tq_pair_entry(uint i, const device float* cb) {
    constexpr int WL = BITS - 4;
    const uint m = (1u << WL) - 1u, lo = i >> 8;
    return half2(half(cb[((i & 15u) << WL) | (lo & m)]), half(cb[(((i >> 4) & 15u) << WL) | ((lo >> WL) & m)]));
}

// 4 dims [4 e, 4 e + 4) of a 32-dim group for 4 keys at once (word i of the group = w[i], one component per key) -> v[key]
template <int BITS> inline void tq_quads(thread const uint4* w, short e, const threadgroup half2* tab, thread half4* v) {
    constexpr int WL = BITS - 4;
    const uint4 h = w[e >> 1] >> ((e & 1) * 16);
    uint4 a = h & 255u, b = (h >> 8) & 255u;
    if (WL == 2) { const uint4 l = w[4 + (e >> 2)] >> ((e & 3) * 8); a |= (l & 15u) << 8; b |= (l & 240u) << 4; }
    if (WL == 1) { const uint4 l = w[4] >> (e * 4); a |= (l & 3u) << 8; b |= (l & 12u) << 6; }
    _Pragma("unroll") for (short y = 0; y < 4; y++) v[y] = half4(tab[a[y]], tab[b[y]]);
}
"""

_DIR_SRC = """
    using namespace mlx::steel;
    constexpr int G = D / 32, TD = D / 16, NTH = NSG * 32, BK = 32, GL = D / 128, NK = 256 << (2 * (KB - 4)), NV = 256 << (2 * (VB - 4));
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = sg * 32 + lane;
    const uint split = threadgroup_position_in_grid.x, bh = threadgroup_position_in_grid.y;
    const int S = info[1], T0 = info[2], cap = info[4];
    using otile_t = NAXTile<float, 1, TD>;
    using stile_t = NAXTile<float, 1, 2>;
    threadgroup half2 tabk[NK];
    threadgroup half2 tabo[KB == VB ? 1 : NV];                      // one table when K and V have the same width
    threadgroup half2* tabv = KB == VB ? tabk : tabo;
    if (KB != VB) for (int i = (int)tid; i < NV; i += NTH) tabv[i] = tq_pair_entry<VB>(i, cbv);
    for (int i = (int)tid; i < NK; i += NTH) tabk[i] = tq_pair_entry<KB>(i, cbk);
    threadgroup float xs[(REP > NSG ? REP : NSG) * D];
    threadgroup float sml[2 * NSG];
    for (int i = (int)tid; i < REP * D; i += NTH) xs[i] = (float)q[((int)bh * REP) * D + i] * sgn[i % D];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tq_fwht(xs, REP * D / 2, D, tid, NTH);
    const float qscl = scl[0] * 1.44269504089f;                     // scores in the log2 domain
    const short2 c0 = otile_t::NAXFrag_t::get_coord();
    const short sm = c0.y, sn = c0.x, u = sn >> 2;                  // u = this lane's quarter of the head dim
    vec<half, 8> Qf[TD];
    STEEL_PRAGMA_UNROLL for (short id = 0; id < TD; id++) STEEL_PRAGMA_UNROLL for (short i = 0; i < 2; i++) {
        const int r = sm + i * 8;
        STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) Qf[id][i * 4 + j] = r < REP ? (half)(xs[r * D + u * (D / 4) + id * 4 + j] * qscl) : 0.0h;
    }
    otile_t O; O.clear();
    metal::vec<float, 2> mrun(-1e30f), lrun(0.0f);
    const int2 jr = tq_split(S, T0, (int)split, NSPLIT);
    for (int kb = jr.x + (int)sg * BK; kb < jr.y; kb += NSG * BK) {
        const device uint4* kt = (const device uint4*)(kw + ((size_t)((int)bh * (cap / 32) + (kb >> 5)) * (G * KB)) * 32) + (sm & 7);
        const device uint* vt = vw + ((size_t)((int)bh * cap + kb + (sm & 7) * 4)) * (G * VB);
        stile_t P; P.clear();
        STEEL_PRAGMA_UNROLL for (short gl = 0; gl < GL; gl++) {
            uint4 w[KB];
            STEEL_PRAGMA_UNROLL for (short i = 0; i < KB; i++) w[i] = kt[((u * GL + gl) * KB + i) * 8];
            STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) {
                half4 x[4];
                tq_quads<KB>(w, e, tabk, x);
                stile_t::NAXFrag_t::mma(P.frag_at(0, 0), P.frag_at(0, 1), Qf[gl * 8 + e], metal::false_type{}, vec<half, 8>(x[0], x[1]), vec<half, 8>(x[2], x[3]), metal::true_type{});
            }
        }
        const bool edge = kb < S || kb + BK > jr.y;
        const int jl = kb + (int)lane;
        const bool okl = !edge || (jl >= S && jl < jr.y);
        const half2 sl = okl ? half2(ks[(int)bh * cap + jl], vs[(int)bh * cap + jl]) : half2(-1.0h);
        half4 vsc[2];
        STEEL_PRAGMA_UNROLL for (short b = 0; b < 2; b++) {
            thread auto& f = P.frag_at(0, b);
            STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) {     // column c of the block = key 4 (c & 7) + 2 b + (c >> 3) of the tile
                const half2 s = simd_shuffle(sl, ushort(((sn + j) & 7) * 4 + b * 2 + (sn >> 3)));
                const bool ok = !edge || s.x >= 0.0h;
                vsc[b][j] = s.y;
                f[j] = ok ? f[j] * float(s.x) : -1e30f;
                f[4 + j] = ok ? f[4 + j] * float(s.x) : -1e30f;
            }
        }
        metal::vec<float, 2> mn = mrun;
        P.template row_reduce<KMaxOp>(mn);
        const metal::vec<float, 2> al = fast::exp2(mrun - mn);
        mrun = mn;
        P.template row_bin_op<KExpSubOp>(mn);
        lrun *= al;
        P.template row_reduce<KSumOp>(lrun);
        STEEL_PRAGMA_UNROLL for (short b = 0; b < 2; b++) STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) P.frag_at(0, b)[e] *= float(vsc[b][e & 3]);
        STEEL_PRAGMA_UNROLL for (short id = 0; id < TD; id++) STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e++) O.frag_at(0, id)[e] *= al[e >> 2];
        STEEL_PRAGMA_UNROLL for (short gl = 0; gl < GL; gl++) {
            uint4 wt[VB];                                           // word i of the 4 keys: rows read whole, then transposed
            STEEL_PRAGMA_UNROLL for (short y = 0; y < 4; y++) {
                const device uint* p = vt + (y * G + u * GL + gl) * VB;
                const uint4 h = *(const device packed_uint4*)p;
                STEEL_PRAGMA_UNROLL for (short i = 0; i < 4; i++) wt[i][y] = h[i];
                if (VB == 5) wt[4][y] = p[4];
                if (VB == 6) { const uint2 l = *(const device packed_uint2*)(p + 4); wt[4][y] = l.x; wt[VB - 1][y] = l.y; }
            }
            STEEL_PRAGMA_UNROLL for (short e = 0; e < 8; e += 2) {
                half4 x[4], t[4];
                tq_quads<VB>(wt, e, tabv, x);
                tq_quads<VB>(wt, e + 1, tabv, t);
                STEEL_PRAGMA_UNROLL for (short b = 0; b < 2; b++)
                    otile_t::NAXFrag_t::mma(O.frag_at(0, gl * 8 + e), O.frag_at(0, gl * 8 + e + 1), P.frag_at(0, b), metal::false_type{}, vec<half, 8>(x[2 * b], x[2 * b + 1]), vec<half, 8>(t[2 * b], t[2 * b + 1]), metal::false_type{});
            }
        }
    }
    for (int r = 0; r < REP; r++) {                                 // join of the simdgroups, one row at a time
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm == (r & 7)) {
            const short i = r >> 3;
            STEEL_PRAGMA_UNROLL for (short id = 0; id < TD; id++) STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++) xs[sg * D + u * (D / 4) + id * 4 + j] = O.frag_at(0, id)[i * 4 + j];
            if (sn == 0) { sml[sg] = mrun[i]; sml[NSG + sg] = lrun[i]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mt = -1e30f, lt = 0.0f, o = 0.0f;
        for (int s = 0; s < NSG; s++) mt = max(mt, sml[s]);
        for (int s = 0; s < NSG; s++) {
            const float w = fast::exp2(sml[s] - mt);
            lt += w * sml[NSG + s];
            if (tid < (uint)D) o += w * xs[s * D + tid];
        }
        const int row = ((int)bh * (NSPLIT + 1) + (int)split) * REP + r;
        if (tid < (uint)D) po[row * D + tid] = o;
        if (tid == 0) { pml[row * 2] = lt > 0.0f ? mt * M_LN2_F : -INFINITY; pml[row * 2 + 1] = lt; }
    }
"""

# merge of the NSPLIT (+ the fp16 split) partials of one query head + inverse rotation (out = diag(s) H y / sqrt(D)); one threadgroup per head
_MRG_SRC = """
    uint h = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    int hk = (int)h / REP, r = (int)h % REP;
    threadgroup float xs[D];
    float mt = -INFINITY;
    for (int s = 0; s < NUSE; s++) mt = max(mt, pml[((hk * NSPLIT + s) * REP + r) * 2]);
    if (OV) mt = max(mt, pml2[(hk * REP + r) * 2]);
    float lt = 0.0f, o = 0.0f;
    for (int s = 0; s < NUSE; s++) {
        int row = (hk * NSPLIT + s) * REP + r;
        float ms = pml[row * 2];
        float w = (ms == -INFINITY) ? 0.0f : exp(ms - mt);
        lt += w * pml[row * 2 + 1];
        if (tid < (uint)D) o += w * po[row * D + tid];
    }
    if (OV) {                                                       // the separate fp16-part partials (verify rows)
        int row = hk * REP + r;
        float ms = pml2[row * 2];
        float w = (ms == -INFINITY) ? 0.0f : exp(ms - mt);
        lt += w * pml2[row * 2 + 1];
        if (tid < (uint)D) o += w * po2[row * D + tid];
    }
    if (tid < (uint)D) xs[tid] = o / lt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tq_fwht(xs, D / 2, D, tid, 256);
    if (tid < (uint)D) out[h * D + tid] = (T)(xs[tid] * sgn[tid] * scl[0]);
"""

_DEC_IN = ["q", "kw", "ks", "vw", "vs", "sk", "sv", "rk", "rv", "cbk", "cbv", "info", "sgn", "scl"]


def _kernel_args(name):
    """(kernel name, inputs, outputs, source, header) of kernel `name`: "dec" plain decode, "decn" the same with the new row as an input, "dec2" one-pass verify
    rows, "naxq" verify rows on the matrix units, "mrg" split merge, and the pool / row write and dequant kernels."""
    part = ["po", "pml"]
    if name in ("dec", "decn"):
        nr = name == "decn"
        return ("tq_decode_tiled" + ("_new" if nr else ""), _DEC_IN + (["kn", "vn"] if nr else []), part, _DEC_SRC,
                "#define NEWROW %d\n#define QDOT(p, kv) dot(*(threadgroup float4*)(p), kv)\n" % int(nr) + _HEADER + _TG_HDR)
    if name == "dec2":                                              # q rows in threadgroup memory as fp16: twice the rows per threadgroup
        return ("tq_decode_rows", _DEC_IN, part, _DEC2_SRC, "#define QT_ half\n#define QDOT(p, kv) dot(float4(*(threadgroup half4*)(p)), kv)\n" + _HEADER + _TG_HDR)
    if name == "naxq":
        from .sdpa_dec import _nax_header
        return "tq_decode_rows_nax", _DEC_IN, part, _DECN_SRC, _nax_header() + _DECN_HDR + _TG_HDR
    if name == "direct":
        from .sdpa_dec import _nax_header
        return "tq_decode_direct", _DEC_IN, part, _DIR_SRC, _nax_header() + _DIR_HDR + _TG_HDR
    return {"mrg": ("tq_merge", ["po", "pml", "po2", "pml2", "sgn", "scl"], ["out"], _MRG_SRC, _TG_HDR),
            "roww": ("tq_row_write", ["kn", "vn", "rk", "rv", "sk", "sv", "pos", "midk", "cbk", "midv", "cbv", "sgn"],
                     ["wk", "sck", "wv", "scv", "rk2", "rv2", "sk2", "sv2"], _ROWW_SRC, ""),
            "write": ("tq_write", ["y", "mid", "cb"], ["words", "scale"], _WRITE_SRC, _HEADER),
            "deq": ("tq_dequant", ["words", "scale", "cb"], ["out"], _DEQ_SRC, _HEADER),
            "deqt": ("tq_dequant_tiled", ["words", "scale", "cb", "info"], ["out"], _DEQT_SRC, _HEADER)}[name]


def _kernel(name):
    hit = KN._cache.get(("tq", name))
    if hit is not None:
        return hit
    fn, args, out, src, header = _kernel_args(name)
    return KN._kern(("tq", name), name=lambda: fn, input_names=args, output_names=out, source=src, header=header)


def _parts(name, ins, template, grid, tg, shape):
    """One decode / verify launch -> the partials (po [*shape, D] unnormalized, pml [*shape, 2]); shape = (B * Hk, splits, rows), D = the template's."""
    D = dict(template)["D"]
    return _kernel(name)(inputs=ins, template=template, grid=grid, threadgroup=(tg, 1, 1), output_shapes=[(*shape, D), (*shape, 2)], output_dtypes=[mx.float32, mx.float32])


def _nax_parts(ins, D, kbits, vbits, repv, keys, bhk):
    """The verify-rows pass of the pool keys on the matrix units: K / V codes decoded once per 32-key block for all repv rows -> (po, pml, splits)."""
    wm, wn, lds = PP.matrix_verify_groups(D, repv, NAX_PAD)
    nsplit = _nsplit(keys, bhk)
    po, pml = _parts("naxq", ins, [("D", D), ("KB", kbits), ("VB", vbits), ("REP", repv), ("NSPLIT", nsplit), ("BK", 32), ("WM", wm), ("WN", wn),
                                   ("LDK", D + NAX_PAD), ("SMF", (lds - 1024) // 4)],
                     (32 * wm * wn * nsplit, bhk, 1), 32 * wm * wn, (bhk, nsplit + 1, repv))
    return po, pml, nsplit


def _direct_parts(ins, D, kbits, vbits, repv, keys, bhk):
    """The pool keys of a decode step with the codes decoded into the registers of the matrix units -> (po, pml, splits)."""
    nsplit = _nsplit(keys, bhk, DIRECT_TGS_PER_CORE)
    po, pml = _parts("direct", ins, [("D", D), ("KB", kbits), ("VB", vbits), ("REP", repv), ("NSPLIT", nsplit), ("NSG", 8)], (256 * nsplit, bhk, 1), 256,
                     (bhk, nsplit + 1, repv))
    return po, pml, nsplit


def _merge(parts, D, repv, nsplit, nuse, ov, scale, dtype, heads):
    """Merge of the split partials (parts = po, pml, po2, pml2; ov = 1: po2 / pml2 are the separate fp16 pass) + inverse rotation -> [heads, D]."""
    return _kernel("mrg")(inputs=[*parts, fmt_table("mlx", "signs", D), _scl_mx(scale, D, True)], template=[("D", D), ("REP", repv), ("NSPLIT", nsplit), ("NUSE", nuse), ("OV", ov), ("T", dtype)],
                          grid=(256 * heads, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(heads, D)], output_dtypes=[dtype])[0]


@lru_cache(maxsize=None)
def _scl_mx(scale, d, inv):
    """scale / sqrt(d) (query side) or 1 / sqrt(d) (output side) as a 1-element device array."""
    return mx.array([(1.0 if inv else scale) / math.sqrt(d)], dtype=mx.float32)


def _cb_mx(d, bits):
    return fmt_table("mlx", "codebook", d, bits), fmt_table("mlx", "midpoints", d, bits)


def tq_write(y, bits):
    """y fp32 [N, D] rotated -> (words uint32 [N, D / 32 * bits], scale fp16 [N])."""
    n, d = y.shape
    cb, mid = _cb_mx(d, bits)
    nw = d // 32 * bits
    return _kernel("write")(inputs=[y, mid, cb], template=[("D", d), ("BITS", bits), ("NW", nw)], grid=(n * 32, 1, 1), threadgroup=(128, 1, 1),
                            output_shapes=[(n, nw), (n,)], output_dtypes=[mx.uint32, mx.float16])


def tq_dequant(words, scale, bits, d, dtype=mx.float16):
    """words [N, D / 32 * bits], scale [N] -> [N, D] (rotated domain)."""
    n = words.shape[0]
    cb, _ = _cb_mx(d, bits)
    return _kernel("deq")(inputs=[words, scale, cb], template=[("D", d), ("BITS", bits), ("NW", d // 32 * bits), ("T", dtype)], grid=(n * 32, 1, 1),
                          threadgroup=(128, 1, 1), output_shapes=[(n, d)], output_dtypes=[dtype])[0]


def tq_dequant_tiled(words, scale, bits, d, lo, hi, dtype=mx.float16):
    """words [B, H, cap / 32, D / 32 * bits, 32] (tiled K pool), scale [B, H, cap] -> rows [lo, hi) as [B, H, hi - lo, D] (rotated domain)."""
    B, H, nt = words.shape[:3]
    cb, _ = _cb_mx(d, bits)
    n = hi - lo
    info = mx.array([lo, n, nt, scale.shape[-1]], dtype=mx.int32)
    out = _kernel("deqt")(inputs=[words, scale, cb, info], template=[("D", d), ("BITS", bits), ("T", dtype)], grid=(n * 32, B * H, 1), threadgroup=(128, 1, 1),
                          output_shapes=[(B * H, n, d)], output_dtypes=[dtype])[0]
    return out.reshape(B, H, n, d)


def _nsplit(keys: int, groups: int, per_core: float = SPLIT_TGS_PER_CORE) -> int:
    return PP.key_splits(keys, groups, gpu_cores(), forced=NSPLIT, per_core=per_core, min_keys=SPLIT_MIN_KEYS)


def _nax_ok() -> bool:
    """matrix units present (the NAX verify-rows kernel; the shapes it takes: kv/packed_plan.matrix_verify_shape)"""
    from .sdpa_dec import nax_ok
    return nax_ok()


# ---------------------------------------------------------------------------------------------- cache
class TQKVCache(TC.TQPool, _BaseCache):
    """engine/tq_cache.TQPool: the Metal codec kernels and the fused decode / verify launches"""
    o = get_ops("mlx")
    PF_MIN = PF_MIN
    contiguous = staticmethod(mx.contiguous)
    quantize, dequant, dequant_tiled = staticmethod(tq_write), staticmethod(tq_dequant), staticmethod(tq_dequant_tiled)

    def __init__(self, kbits: int = 6, vbits: int = 6, sink: int = 4, window: int = 256, margin: int = MARGIN, f32: bool = False):
        super().__init__(kbits, vbits, sink, window, margin, f32)

    def _kernel_ins(self, queries, scale, sk, sv, rk, rv, info):
        B, Hq, QT, D = queries.shape
        return [queries.reshape(B * Hq * QT, D), self.kq[0], self.kq[1], self.vq[0], self.vq[1], sk, sv, rk, rv, _cb_mx(D, self.kbits)[0], _cb_mx(D, self.vbits)[0], info,
                fmt_table("mlx", "signs", D), _scl_mx(scale, D, False)]

    def _tpl(self, D, repv, rc, QT, nsplit, dtype, ga=4):
        """Template constants of the "dec" / "decn" / "dec2" kernels."""
        return [("D", D), ("KB", self.kbits), ("VB", self.vbits), ("REP", repv), ("RC", rc), ("QT", QT), ("NSPLIT", nsplit), ("GA", ga), ("VU", VU), ("OVU", OVU), ("T", dtype)]

    def launch(self, queries, scale, L, rows, info, new=None):
        """two dispatches: flash-decode over the splits, merge + inverse rotation (arguments: TQPool._decode)"""
        B, Hq, QT, D = queries.shape                                  # QT query rows per head (1 = decode, 2..8 = verify chunk)
        Hk = self.kq[0].shape[1]
        bhk = B * Hk
        plan = PP.tq_decode_plan(Hq, Hk, QT, D, L, self.sink, self.window, self.kbits, self.vbits, rows_min=ROWS_MIN, matrix_ok=_nax_ok(), direct_min=DIRECT_MIN)
        repv, rc, rcv, keys = (plan[n] for n in ("repv", "rc", "rcv", "keys"))
        ins = self._kernel_ins(queries, scale, *rows, info)
        assert new is None or QT == 1, "new row: T = 1 decode of a fixed-shape state"
        row = [] if new is None else [x.astype(queries.dtype) for x in new[:2]]      # read by the fp16 part only
        if plan["mode"] != "plain":
            # verify rows: the pool is read ONCE for all rows (matrix units) or once per chunk of rcv rows (instead of once per rc rows); the fp16 part (sink +
            # ring) keeps the plain kernel as its own pass and both partial sets meet in the merge (as extra splits of the NAX dispatch it finished last and set
            # the latency of the layer: q27 8K verify T2 31.7 -> 26.4 ms, q35 32K T2 12.2 -> 10.2 ms)
            if plan["mode"] == "direct":
                po, pml, nsplit = _direct_parts(ins, D, self.kbits, self.vbits, repv, keys, bhk)
            elif plan["mode"] == "matrix":
                po, pml, nsplit = _nax_parts(ins, D, self.kbits, self.vbits, repv, keys, bhk)
            else:
                nch = repv // rcv
                nsplit = _nsplit(keys, bhk * nch)
                po, pml = _parts("dec2", ins, self._tpl(D, repv, rcv, QT, nsplit, queries.dtype, PP.v_dims_per_lane(rcv, D)), (256 * nsplit, bhk * nch, 1), 256,
                                 (bhk, nsplit + 1, repv))
            po2, pml2 = _parts("dec" if new is None else "decn", ins + row, self._tpl(D, repv, rc, QT, 0, queries.dtype), (256, bhk * (repv // rc), 1), 256, (bhk, 1, repv))
            out = _merge((po, pml, po2, pml2), D, repv, nsplit + 1, nsplit, 1, scale, queries.dtype, B * Hq * QT)
        else:
            nsplit = _nsplit(keys, bhk * (repv // rc))
            po, pml = _parts("dec" if new is None else "decn", ins + row, self._tpl(D, repv, rc, QT, nsplit, queries.dtype), (256 * (nsplit + 1), bhk * (repv // rc), 1), 256,
                             (bhk, nsplit + 1, repv))
            out = _merge((po, pml, po, pml), D, repv, nsplit + 1, nsplit + 1, 0, scale, queries.dtype, B * Hq * QT)
        return out.reshape(B, Hq, QT, D)
