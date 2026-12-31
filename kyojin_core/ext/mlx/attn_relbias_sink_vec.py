# SPDX-License-Identifier: MIT
"""Always on: the relative-bias + sink GQA decode attention core (relative bias + sink, 1 .. 8 rows) as ONE launch (two with a key split), the flash-attention-vec
shape of llama.cpp and of kyojin_mlx.mla_decode_vec. Stock core (inkling2.attn_core) = ~24 small launches per slot call: per-key distances, bias gather, mask, scores matmul, sink concat,
softmax, slice, weighted-sum matmul, layout transposes. Here ONE kernel between the q / k / v / rel / sink producers and the o-projection.

Semantics (same as attn_core, read from kyojin_mlx/inkling2.py; q already carries the scale, tau and the L2 clip, rel = r . table):
  score(row t, head h, key j) = (q[t,h] . k[j, h // G]) * HD^-0.5 + bias,  bias = rel[t, h, dist] when 0 <= dist < EXT else 0,  dist = pos[t] - kpos[j]
  visible  = dist >= 0 (and dist < WIN on local layers; global: WIN = 0 = no upper bound; beyond EXT a global key stays visible with bias 0)
  sink     = one extra logit per (t, h) that joins the softmax denominator only
  out[t, h * HD + d] = sum_j softmax(score, sink)[j] * v[j, h // G, d]   (fp32, [T, NH * HD], the layout attn_core returns)
  kpos[j]  = kstart + j (mode 0: the concat path and the global rows) or the per-key position array of the local ring (mode 1; unwritten slots hold BIG = 2^30: dist < 0, masked).

Kernel:
  grid     one threadgroup (4 simdgroups = 128 threads) per (KV head, query row, key split). The G = NH / NKV = 3 query heads of a KV head share every K / V row load (a row is read once per
           KV head and row, not once per query head). HD = 128: a lane group of 16 lanes owns one key at a time (2 float4 of K, V and of each head's q / acc per lane, coalesced), 8 lane groups per
           threadgroup, UN keys per group per step: the K loads of a block go out together, then the 16-lane dot products (xor shuffles), then ONE max / rescale per block (block-wise online
           softmax), then the V loads and the weighted sums. Masked keys (ring slots outside the window, future keys of a verify block) load nothing.
  split    KS threadgroups per (KV head, row) walk disjoint key ranges (a multiple of one step of 2 * NSG * UN keys each); the partials (unnormalised acc, max, denominator) are merged, with the
           sink, by a second launch (one threadgroup per (head, row)). KS = 1: one launch, the sink joins in the same kernel.
  dtypes   q, K, V are read in their own dtype (bf16 via the high-half trick, f16, f32); scores, softmax and the weighted sum are fp32. The stock core rounds P to the model dtype before P @ V:
           the kernel keeps P in fp32 (a rounding-point difference, not a bug).
  S        the key count is read from k_shape at run time (never a template: the global key count grows every token).
Metal only; rows > 8 (prefill chunks), the CPU device and anything outside the contract run the stock core and count the reason (PATHS). Numpy mirror of the kernel math: emulate().
"""
from __future__ import annotations

import mlx.core as mx
from kyojin_core.engine.exl3_state import cached
from kyojin_core.kv import dense_plan as DP
from . import kernels as KN

UN = 2                                            # keys per lane group per step (2 beat 4 and 1 at every 1-4 row shape, 1K-32K keys: tools sweep)

NSG = 4                                           # simdgroups per threadgroup
MAX_ROWS = 8
MAX_SPLIT = 64
MIN_KEYS_PER_SPLIT = 64                           # split = auto: never fewer keys than this per threadgroup
HD_OK = 128
G_MAX = 4
_k: dict = {}
DT = {mx.float16: "f16", mx.bfloat16: "bf16", mx.float32: "f32"}
_PTR = {"bf16": ("ushort", "ld4_bf16"), "f16": ("half", "ld4_f16"), "f32": ("float", "ld4_f32")}


def split_count(S: int, T: int = 1) -> int:
    """key splits per (KV head, row), measured (M5 Ultra, f16 K/V, NKV 8, compiled chain over distinct caches, 1K-32K keys): the latency-bound
    decode core wants threadgroups, not long splits: 32 splits at 1 row (256 threadgroups; 1K SWA ring 41.7 -> 16.3 us, 9K global 71.4 -> 49 us,
    32K 137 us = 1.0 TB/s), 16 at 2..8 rows (the rows multiply the grid); a power of two, at least MIN_KEYS_PER_SPLIT keys each"""
    return DP.pow2_splits(S, min_keys=MIN_KEYS_PER_SPLIT, top=32 if T <= 1 else 16)


# ------------------------------------------------------------------------------------------------------------------------------ kernel source
_HEADER = r"""
inline float4 ld4_bf16(const device ushort* p) {
    ushort4 u = *(const device ushort4*)p;
    return float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16), as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
}
inline float4 ld4_f16(const device half* p) { return float4(*(const device half4*)p); }
inline float4 ld4_f32(const device float* p) { return *(const device float4*)p; }
inline float ld1_bf16(ushort u) { return as_type<float>(uint(u) << 16); }
inline float ld1_f16(half h) { return float(h); }
inline float ld1_f32(float f) { return f; }
"""

_SRC = r"""
    constexpr uint NL = 16;                                    // lanes per key
    constexpr uint HDV = 32;                                   // float4 per head row (HD = 128); a lane owns float4 jl and jl + 16
    constexpr int GRAN = 2 * int(NSG) * int(UN);               // keys per threadgroup step
    const uint kvh = threadgroup_position_in_grid.x;
    const uint r = threadgroup_position_in_grid.y;
    const uint z = threadgroup_position_in_grid.z;
    const int KS = int(threadgroups_per_grid.z);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32u + lane;
    const uint g = lane / NL;
    const uint jl = lane % NL;
    const int S = k_shape[0];
    const float scale = par[0];
    const float kstart = par[1];
    const float posr = pos[r];
    // For fixed-shape global linear KV buffers (WIN == 0 && KPOS == 1), slot j holds position j (unfilled slots have kpos = 1e9),
    // so stop scanning at posr + 1 without changing tensor shapes inside mx.compile.
    const int Seff = (WIN == 0 && KPOS == 1) ? max(0, min(S, int(posr) + 1)) : S;

    const device KP_T* kb = (const device KP_T*)k;
    const device KP_T* vb = (const device KP_T*)v;
    float4 q4[G][2];
    {
        const device QP_T* qb = (const device QP_T*)q + (ulong(r) * NH + kvh * G) * HD;
        for (uint gh = 0; gh < G; ++gh) {
            q4[gh][0] = LDQ(qb + gh * HD + 4 * jl) * scale;
            q4[gh][1] = LDQ(qb + gh * HD + 4 * (jl + NL)) * scale;
        }
    }
    const device RP_T* rb = (const device RP_T*)rel + (ulong(r) * NH + kvh * G) * EXT;

    int jb = 0, je = Seff;
    if (KS > 1) {
        const int ch = (((Seff + KS - 1) / KS + GRAN - 1) / GRAN) * GRAN;
        jb = min(int(z) * ch, Seff);
        je = min(jb + ch, Seff);
    }

    float m[G], l[G];
    float4 acc[G][2];
    for (uint gh = 0; gh < G; ++gh) { m[gh] = -INFINITY; l[gh] = 0.0f; acc[gh][0] = float4(0.0f); acc[gh][1] = float4(0.0f); }

    for (int j0 = jb; j0 < je; j0 += GRAN) {
        const int jj = j0 + int(sg * 2u + g) * int(UN);
        // visibility of the UN keys of this lane group (uniform across its 16 lanes)
        float dist[UN];
        bool live[UN];
        for (uint u = 0; u < UN; ++u) {
            const int j = jj + int(u);
            live[u] = false;
            dist[u] = 0.0f;
            if (j < je) {
                const float kp = KPOS ? kpos[j] : kstart + float(j);
                const float d = posr - kp;
                dist[u] = d;
                live[u] = (d >= 0.0f) && (WIN == 0 || d < float(WIN));
            }
        }
        // K rows and the bias entries of the block go out together
        float4 kk[UN][2];
        float bs[UN][G];
        for (uint u = 0; u < UN; ++u) {
            kk[u][0] = float4(0.0f);
            kk[u][1] = float4(0.0f);
            for (uint gh = 0; gh < G; ++gh) bs[u][gh] = 0.0f;
            if (live[u]) {
                const device KP_T* kp = kb + (ulong(jj + int(u)) * NKV + kvh) * HD;
                kk[u][0] = LDK(kp + 4 * jl);
                kk[u][1] = LDK(kp + 4 * (jl + NL));
                if (dist[u] < float(EXT)) {
                    for (uint gh = 0; gh < G; ++gh) bs[u][gh] = LDR(rb[ulong(gh) * EXT + int(dist[u])]);
                }
            }
        }
        float sc[UN][G];
        for (uint u = 0; u < UN; ++u) {
            for (uint gh = 0; gh < G; ++gh) {
                float part = dot(kk[u][0], q4[gh][0]) + dot(kk[u][1], q4[gh][1]);
                part += simd_shuffle_xor(part, ushort(8));
                part += simd_shuffle_xor(part, ushort(4));
                part += simd_shuffle_xor(part, ushort(2));
                part += simd_shuffle_xor(part, ushort(1));
                sc[u][gh] = live[u] ? part + bs[u][gh] : -INFINITY;
            }
        }
        // V rows of the block (K registers are dead here)
        float4 vv[UN][2];
        for (uint u = 0; u < UN; ++u) {
            vv[u][0] = float4(0.0f);
            vv[u][1] = float4(0.0f);
            if (live[u]) {
                const device KP_T* vp = vb + (ulong(jj + int(u)) * NKV + kvh) * HD;
                vv[u][0] = LDK(vp + 4 * jl);
                vv[u][1] = LDK(vp + 4 * (jl + NL));
            }
        }
        // block-wise online softmax: one max and one rescale per head and block
        for (uint gh = 0; gh < G; ++gh) {
            float bm = -INFINITY;
            for (uint u = 0; u < UN; ++u) bm = max(bm, sc[u][gh]);
            const float mn = max(m[gh], bm);
            const float a = (mn == -INFINITY) ? 1.0f : exp(m[gh] - mn);
            float ls = 0.0f;
            float4 a0 = acc[gh][0] * a, a1 = acc[gh][1] * a;
            for (uint u = 0; u < UN; ++u) {
                const float p = (sc[u][gh] == -INFINITY) ? 0.0f : exp(sc[u][gh] - mn);
                ls += p;
                a0 += p * vv[u][0];
                a1 += p * vv[u][1];
            }
            l[gh] = l[gh] * a + ls;
            acc[gh][0] = a0;
            acc[gh][1] = a1;
            m[gh] = mn;
        }
    }

    // the two lane groups of this simdgroup
    for (uint gh = 0; gh < G; ++gh) {
        const float m2 = simd_shuffle_xor(m[gh], ushort(16));
        const float l2 = simd_shuffle_xor(l[gh], ushort(16));
        const float M = max(m[gh], m2);
        const float wa = (m[gh] == -INFINITY) ? 0.0f : exp(m[gh] - M);
        const float wb = (m2 == -INFINITY) ? 0.0f : exp(m2 - M);
        l[gh] = l[gh] * wa + l2 * wb;
        acc[gh][0] = acc[gh][0] * wa + simd_shuffle_xor(acc[gh][0], ushort(16)) * wb;
        acc[gh][1] = acc[gh][1] * wa + simd_shuffle_xor(acc[gh][1], ushort(16)) * wb;
        m[gh] = M;
    }
    threadgroup float4 ta[NSG][G][HDV];
    threadgroup float tm[NSG][G];
    threadgroup float tl[NSG][G];
    if (g == 0) {
        for (uint gh = 0; gh < G; ++gh) {
            ta[sg][gh][jl] = acc[gh][0];
            ta[sg][gh][jl + NL] = acc[gh][1];
            if (jl == 0) { tm[sg][gh] = m[gh]; tl[sg][gh] = l[gh]; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float* taf = (threadgroup const float*)ta;      // thread tid owns dimension tid of every head
"""

_FINAL_ONE = r"""
    for (uint gh = 0; gh < G; ++gh) {
        const uint h = kvh * G + gh;
        float Mx = -INFINITY;
        for (uint s2 = 0; s2 < NSG; ++s2) Mx = max(Mx, tm[s2][gh]);
        float den = 0.0f;
        if (HASSINK) { const float sk = LDR(((const device RP_T*)sink)[r * NH + h]); Mx = max(Mx, sk); den = exp(sk - Mx); }
        float o = 0.0f;
        for (uint s2 = 0; s2 < NSG; ++s2) {
            const float ws = (tm[s2][gh] == -INFINITY) ? 0.0f : exp(tm[s2][gh] - Mx);
            den += ws * tl[s2][gh];
            o += ws * taf[(s2 * G + gh) * HD + tid];
        }
        out[(ulong(r) * NH + h) * HD + tid] = (den > 0.0f) ? o / den : 0.0f;
    }
"""

_FINAL_SPLIT = r"""
    // split-K partial of this (head, row, split): UNnormalised acc relative to the max, the max and the denominator; the sink and the merge are the second launch
    for (uint gh = 0; gh < G; ++gh) {
        const uint h = kvh * G + gh;
        float Mx = -INFINITY;
        for (uint s2 = 0; s2 < NSG; ++s2) Mx = max(Mx, tm[s2][gh]);
        float den = 0.0f, o = 0.0f;
        for (uint s2 = 0; s2 < NSG; ++s2) {
            const float ws = (tm[s2][gh] == -INFINITY) ? 0.0f : exp(tm[s2][gh] - Mx);
            den += ws * tl[s2][gh];
            o += ws * taf[(s2 * G + gh) * HD + tid];
        }
        const ulong pi = (ulong(h) * ROWS + r) * KS + z;
        out[pi * HD + tid] = o;
        if (tid == 0) { pm[pi] = Mx; pl[pi] = den; }
    }
"""

# second launch: one threadgroup (128 threads, one dimension each) per (head, row) merges the KS partials and the sink
_COMB = r"""
    const uint h = threadgroup_position_in_grid.x;
    const uint r = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const ulong b = (ulong(h) * ROWS + r) * KS;
    float Mx = -INFINITY;
    for (uint z = 0; z < KS; ++z) Mx = max(Mx, pm[b + z]);
    float den = 0.0f;
    if (HASSINK) { const float sk = LDR(((const device RP_T*)sink)[r * NH + h]); Mx = max(Mx, sk); den = exp(sk - Mx); }
    float o = 0.0f;
    for (uint z = 0; z < KS; ++z) {
        const float ws = (pm[b + z] == -INFINITY) ? 0.0f : exp(pm[b + z] - Mx);
        den += ws * pl[b + z];
        o += ws * pacc[(b + z) * HD + tid];
    }
    out[(ulong(r) * NH + h) * HD + tid] = (den > 0.0f) ? o / den : 0.0f;
"""

MAIN_INPUTS = ["q", "k", "v", "rel", "sink", "pos", "kpos", "par"]
COMB_INPUTS = ["pacc", "pm", "pl", "sink"]


def _rtype(src: str, rt: str) -> str:
    """rel / sink read in their stored dtype `rt` (bf16 / f16 widen exactly to fp32: same values as a host-side astype, one launch fewer each)"""
    return src.replace("RP_T", _PTR[rt][0]).replace("LDR", "ld1_" + rt)


# ------------------------------------------------------------------------------------------------------------------------------ launch
def eligible(q, k, v, rel, sink, pos, kstart, ext: int) -> bool:
    """the kernel's contract (module docstring): GPU, one K / V head dim of 128, 1 .. MAX_ROWS rows, a whole group per KV head, rel / sink of one dtype"""
    d = DP.bind("THD SKD SKD THE TH T", q, k, v, rel, sink, pos, D=HD_OK, E=ext)
    if d is None or mx.default_device() != mx.gpu:
        return False
    H, K = d["H"], d["K"]
    # MLX binds an input of fewer than 8 values in the `constant` address space: the source reads sink through a `device` pointer
    return (1 <= d["T"] <= MAX_ROWS and d["T"] * H >= 8 and d["S"] >= 1 and K >= 1 and H % K == 0 and H // K <= G_MAX
            and DP.floats(q) and DP.floats(k, v) and DP.floats(rel, sink) and pos.dtype == mx.float32
            and not (isinstance(kstart, mx.array) and (kstart.shape != (d["S"],) or kstart.dtype != mx.float32)))


def try_attend(q, k, v, rel, sink, pos, kstart, ext: int, glob: bool, window: int):
    """The core as the vec kernel, or None (the stock core runs). Same arguments as inkling2.attn_core -> [T, NH * HD] fp32."""
    if not eligible(q, k, v, rel, sink, pos, kstart, ext):
        return None
    return attend(q, k, v, rel, sink, pos, kstart, ext, glob, window)


def attend(q, k, v, rel, sink, pos, kstart, ext: int, glob: bool, window: int, ks: int | None = None):
    T, NH, HD = q.shape
    S, NKV = k.shape[0], k.shape[1]
    kt, qt, rt = DT[k.dtype], DT[q.dtype], DT[rel.dtype]
    ks = split_count(S, T) if ks is None else max(1, min(int(ks), MAX_SPLIT))
    karr = isinstance(kstart, mx.array)
    win = 0 if glob else int(window)
    kern = KN._kern((kt, qt, rt, ks > 1), f"kyojin_rbs_vec_{kt}_{qt}_{rt}" + ("_sk" if ks > 1 else ""), MAIN_INPUTS, ["out", "pm", "pl"] if ks > 1 else ["out"],
        lambda: _rtype((_SRC + (_FINAL_SPLIT if ks > 1 else _FINAL_ONE)).replace("KP_T", _PTR[kt][0]).replace("LDK", _PTR[kt][1])
                       .replace("QP_T", _PTR[qt][0]).replace("LDQ", _PTR[qt][1]), rt), _HEADER)
    scale = HD ** -0.5
    k0 = 0.0 if karr else float(kstart)
    make = lambda: mx.array([scale, k0], dtype=mx.float32)
    par = make() if k0 else cached(_k, "par", make)
    kp = kstart if karr else cached(_k, "nokpos", lambda: mx.zeros((1,), mx.float32))
    tm = [("ROWS", T), ("NH", NH), ("NKV", NKV), ("G", NH // NKV), ("HD", HD_OK), ("EXT", int(ext)), ("WIN", win), ("KPOS", int(karr)), ("HASSINK", 1), ("UN", UN), ("NSG", NSG)]
    ins = [q, k, v, rel, sink, pos, kp, par]
    if ks == 1:
        return kern(inputs=ins, template=tm, grid=(32 * NSG * NKV, T, 1), threadgroup=(32 * NSG, 1, 1), output_shapes=[(T, NH * HD)], output_dtypes=[mx.float32])[0]
    pacc, pm, pl = kern(inputs=ins, template=tm, grid=(32 * NSG * NKV, T, ks), threadgroup=(32 * NSG, 1, 1),
                        output_shapes=[(NH, T, ks, HD), (NH, T, ks), (NH, T, ks)], output_dtypes=[mx.float32] * 3)
    ck = KN._kern(("comb", rt), f"kyojin_rbs_vec_comb_{rt}", COMB_INPUTS, "out", lambda: _rtype(_COMB, rt), _HEADER)
    return ck(inputs=[pacc, pm, pl, sink], template=[("ROWS", T), ("NH", NH), ("HD", HD_OK), ("KS", ks), ("HASSINK", 1)], grid=(32 * NSG * NH, T, 1), threadgroup=(32 * NSG, 1, 1),
              output_shapes=[(T, NH * HD)], output_dtypes=[mx.float32])[0]


# ------------------------------------------------------------------------------------------------------------------------------ N sessions
SESSIONS = 8                                      # 5 inputs, 3 buffers a session and 2 outputs: the 31 buffers of a launch


def _session_source(src: str, n: int) -> str:
    """row r of the grid = the one row of session r, which reads its own k / v / kpos; the max and the denominator of the splits share one output"""
    pick = lambda t, x: "0;\n    switch (r) {" + "".join(f" case {i}: {x} = (const device {t}*){x[0] if x != 'kpos' else x}_{i}; break;" for i in range(n)) + " }"
    for old, new in (("k_shape[0]", "int(par[1])"), ("par[1];\n    const float posr", "0.0f;\n    const float posr"),
                     ("(const device KP_T*)k;", pick("KP_T", "kb") + "\n    const device float* kpos = " + pick("float", "kpos")), ("(const device KP_T*)v;", pick("KP_T", "vb"))):
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    return src


_PL = "{}device float* pl = pm + ulong(NH) * ROWS * KS;\n"


def attend_sessions(q, ks, vs, rel, sink, pos, kpos, ext: int, glob: bool, window: int):
    """`attend` of one row for each of N <= SESSIONS sessions, in the launches of one: q [N, NH, HD], rel [N, NH, EXT], sink [N, NH], pos [N]; ks / vs / kpos: the
    session's own [S, NKV, HD] x 2 and [S], one S for all. The key split is that of one row: the bits of N calls. -> [N, NH * HD] fp32"""
    N, NH, HD = q.shape
    S, NKV = ks[0].shape[:2]
    kt, qt, rt, split = DT[ks[0].dtype], DT[q.dtype], DT[rel.dtype], split_count(S)
    sk = split > 1
    names = ["q", "rel", "sink", "pos", "par"] + [f"{b}_{i}" for b in ("k", "v", "kpos") for i in range(N)]
    build = lambda: _rtype((_session_source(_SRC, N) + (_PL.format("") + _FINAL_SPLIT if sk else _FINAL_ONE)).replace("KP_T", _PTR[kt][0]).replace("LDK", _PTR[kt][1])
                           .replace("QP_T", _PTR[qt][0]).replace("LDQ", _PTR[qt][1]), rt)
    kern = KN._kern(("sessions", N, kt, qt, rt, sk), f"kyojin_rbs_sessions{N}_{kt}_{qt}_{rt}" + ("_sk" if sk else ""), names, ["out", "pm"] if sk else ["out"], build, _HEADER)
    tm = [("ROWS", N), ("NH", NH), ("NKV", NKV), ("G", NH // NKV), ("HD", HD_OK), ("EXT", int(ext)), ("WIN", 0 if glob else int(window)), ("KPOS", 1), ("HASSINK", 1),
          ("UN", UN), ("NSG", NSG)]
    out = kern(inputs=[q, rel, sink, pos, cached(_k, ("par", S), lambda: mx.array([HD ** -0.5, S], dtype=mx.float32)), *ks, *vs, *kpos], template=tm,
               grid=(32 * NSG * NKV, N, split), threadgroup=(32 * NSG, 1, 1), output_shapes=[(NH, N, split, HD), (2, NH, N, split)] if sk else [(N, NH * HD)],
               output_dtypes=[mx.float32] * (1 + sk))
    if not sk:
        return out[0]
    ck = KN._kern(("sessions_comb", rt), f"kyojin_rbs_sessions_comb_{rt}", ["pacc", "pm", "sink"], "out", lambda: _rtype(_PL.format("const ") + _COMB, rt), _HEADER)
    return ck(inputs=[*out, sink], template=[("ROWS", N), ("NH", NH), ("HD", HD_OK), ("KS", split), ("HASSINK", 1)], grid=(32 * NSG * NH, N, 1),
              threadgroup=(32 * NSG, 1, 1), output_shapes=[(N, NH * HD)], output_dtypes=[mx.float32])[0]
