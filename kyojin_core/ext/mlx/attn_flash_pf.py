# SPDX-License-Identifier: MIT
"""Generic GQA prompt attention as ONE flash-style kernel on the M5 neural accelerators (Metal 4 `matmul2d`).

Mechanism (any model with grouped-query attention over a [prefix | chunk] key list):
    out[t, h] = softmax_j( scale * q[t, h] . k[j, g(h)] + bias(t, h, d) ; masked when d < 0 or d >= window ; [sink[t, h]] ) @ v[j, g(h)]
    d = qpos[t] - kpos[j]       bias(t, h, d) = tab[t, h, d] for 0 <= d < ext, else 0 (relative-position bias table, optional)
Keys are [P prefix rows (any order, e.g. a ring buffer; positions in kpos, 1e9 = empty) | T chunk rows (positions qpos)], so a query block only
visits the prefix (when its window can reach it) and the chunk rows up to itself. Scores, online exp2 softmax with the sink in the
denominator and P x V stay on chip: no [heads, rows, keys] mask or score matrix in memory.

Layout per threadgroup: one head, NSG simdgroups x 16 query rows, 32 keys per step. Scores, probabilities and the output stay in the registers of the
simdgroup as 16 x 16 pieces (MLX's `steel/attn/nax.h`, the pieces of its own fused SDPA): element x of a lane is row rb + 8 (x >> 2), column cb + (x & 3).
A step whose keys are all visible and past the bias table skips bias and mask. M5 Ultra, 24 x 8 heads of 128, bias 1024 + sink, against the kernel that
passed P through threadgroup memory: 8K chunk 13.5 -> 7.1 ms, 2048 rows at 32K 18.5 -> 11.1, window 1024 6.3 -> 3.1; no bias 10.1 -> 6.2.
"""
from __future__ import annotations

import functools
import hashlib

import mlx.core as mx
from kyojin_core.kv import dense_plan as DP
from . import kernels as KN
from . import msl as MSL

NSG = 4


# params: 0 T, 1 S, 2 P, 3 H, 4 KV, 5 EXT, 6 WIN, 7 qrow, 8 krow, 9 vrow (row strides), 10 qh, 11 kh, 12 vh (head strides), 13 sink row stride
_SOURCE = r"""
    constexpr int HD = HD_, BK = 32, BQ = 16 * NSG_;
    constexpr short ND = HD / 16, TK = BK / 16;
    constexpr float L2E = 1.4426950408889634f, LOW = Limits<float>::finite_min;
    typedef NAXTile<float, 1, TK> stile;
    typedef NAXTile<float, 1, ND> otile;
    typedef typename stile::NAXFrag_t frag;
    const int T = params[0], S = params[1], P = params[2], H = params[3], KV = params[4];
    const int EXT = params[5], WIN = params[6], qrow = params[7], krow = params[8], vrow = params[9];
    const ulong qh = ulong(params[10]), kh = ulong(params[11]), vh = ulong(params[12]);
    const int srow = params[13];
    const float sc2 = scale[0] * L2E;
    const int h = int(threadgroup_position_in_grid.y);
    const int g = h / (H / KV);
    const int q0 = int(threadgroup_position_in_grid.x) * BQ, r0 = q0 + 16 * int(simdgroup_index_in_threadgroup);
    const int nr = T - r0;
    if (nr <= 0) return;
    const short2 at = frag::get_coord();
    const short rb = at.y, cb = at.x;
    float qp[2];
    ulong tb[2];
    for (short e = 0; e < 2; ++e) {
        const int t = min(r0 + rb + 8 * e, T - 1);
        qp[e] = qpos[t];
        tb[e] = (ulong(t) * H + h) * EXT;
    }
    // steps of BK keys from key 0 (a prefix row can be anywhere in a ring) or from the first key the window reaches in the chunk
    const bool use_pre = P > 0 && (WIN == 0 || q0 < WIN);
    const int first = use_pre ? 0 : (P + (WIN > 0 ? max(0, q0 - WIN + 1) : 0)) / BK;
    const int last = (min(S, P + q0 + BQ) + BK - 1) / BK;
    const device QT* Q = q + ulong(r0) * qrow + ulong(h) * qh;
    const device KT* K = k + ulong(g) * kh + ulong(first * BK) * krow;
    const device KT* V = v + ulong(g) * vh + ulong(first * BK) * vrow;
    otile O;
    O.clear();
    metal::vec<float, 2> m = LOW, l = 0.0f;
    for (int kb = first; kb < last; ++kb) {
        const int k0 = kb * BK;
        const int nk = S - k0;
        const bool cut = !WHOLE_K && nk < BK;
        stile X;
        X.clear();
#pragma clang loop unroll_count(4)
        for (short id = 0; id < ND; ++id) {
            NAXTile<QT, 1, 1> qt;
            NAXTile<KT, 2, 1> kt;
            if (!WHOLE_Q && nr < 16) qt.load_rows(Q + id * 16, qrow, nr);
            else qt.load(Q + id * 16, qrow);
            if (cut) kt.load_rows(K + id * 16, krow, nk);
            else kt.load(K + id * 16, krow);
            frag::mma(X.frag_at(0, 0), X.frag_at(0, 1), qt.frag_at(0, 0), metal::false_type{}, kt.frag_at(0, 0), kt.frag_at(1, 0), metal::true_type{});
        }
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < stile::kElemsPerTile; ++i) X.elems()[i] *= sc2;
        float kp[TK * 4], near = INFINITY;
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < TK * 4; ++i) {
            const int j = 16 * (i >> 2) + cb + (i & 3);
            kp[i] = j < nk ? kpos[k0 + j] : 1e30f;                       // past the last key: d < 0 = masked
            near = min(near, min(qp[0], qp[1]) - kp[i]);
        }
        if (WIN > 0 || !simd_all(near >= (HAS_BIAS ? float(EXT) : 0.0f))) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < stile::kElemsPerTile; ++i) {
                const short e = (i >> 2) & 1;
                const float df = qp[e] - kp[4 * (i >> 3) + (i & 3)];
                const int d = int(df);
                if (HAS_BIAS && df >= 0.0f && d < EXT) X.elems()[i] += float(tab[tb[e] + d]) * L2E;
                if (df < 0.0f || (WIN > 0 && d >= WIN)) X.elems()[i] = LOW;
            }
        }
        metal::vec<float, 2> mn = m, al;
        X.template row_reduce<MaxOp>(mn);
        X.template row_bin_op<ExpSubOp>(mn);
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < 2; ++e) {
            al[e] = fast::exp2(m[e] - mn[e]);
            m[e] = mn[e];
            l[e] *= al[e];
        }
        X.template row_reduce<SumOp>(l);
        O.template row_bin_op<MulOp>(al);
        simdgroup_barrier(mem_flags::mem_none);
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < ND; id += 2) {
            if (HD == 128 && id == 4) threadgroup_barrier(mem_flags::mem_none);
            STEEL_PRAGMA_UNROLL
            for (short ik = 0; ik < TK; ++ik) {
                NAXTile<KT, 1, 2> vt;
                if (cut) vt.load_rows(V + ik * 16 * vrow + id * 16, vrow, nk - ik * 16);
                else vt.load(V + ik * 16 * vrow + id * 16, vrow);
                frag::mma(O.frag_at(0, id), O.frag_at(0, id + 1), X.frag_at(0, ik), metal::false_type{}, vt.frag_at(0, 0), vt.frag_at(0, 1), metal::false_type{});
            }
        }
        K += BK * krow;
        V += BK * vrow;
    }
    threadgroup_barrier(mem_flags::mem_none);
    // the sink joins the denominator with a zero value
    metal::vec<float, 2> f;
    for (short e = 0; e < 2; ++e) {
        const int r = rb + 8 * e;
        float a = 1.0f, lt = l[e];
        if (HAS_SINK && r < nr) {
            const float s2 = float(sinks[ulong(r0 + r) * srow + h]) * L2E;
            const float mn = max(m[e], s2);
            a = fast::exp2(m[e] - mn);
            lt = lt * a + fast::exp2(s2 - mn);
        }
        f[e] = lt > 0.0f ? a / lt : 0.0f;
    }
    O.template row_bin_op<MulOp>(f);
    device OT* o = out + ulong(r0) * (H * HD) + h * HD;
    if (!WHOLE_Q && nr < 16) O.store_rows(o, H * HD, nr);
    else O.store(o, H * HD);
"""
_OPS = r"""
using namespace mlx::steel;
struct MaxOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return metal::max(x, y); } };
struct SumOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x + y; } };
struct MulOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x * y; } };
struct ExpSubOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return fast::exp2(x - y); } };
"""


def nax_kernel(stem: str, inputs: str, src: str):
    """A prompt flash kernel on the neural accelerators, output `out`. The source is part of the name: MLX caches libraries by name."""
    return KN._kern(None, f"{stem}_{hashlib.sha1(src.encode()).hexdigest()[:10]}", inputs, "out", src, MSL.NAX_HEADER)


@functools.cache
def _pieces() -> str:
    """the 16 x 16 register pieces of the installed MLX"""
    return KN.mlx_headers("steel/attn/nax.h", "steel/utils.h") + _OPS


@functools.cache
def _kernel(hd: int, nsg: int, has_bias: bool, has_sink: bool, whole_q: bool, whole_k: bool):
    src = _SOURCE.replace("HD_", str(hd)).replace("NSG_", str(nsg))
    for name, on in (("HAS_BIAS", has_bias), ("HAS_SINK", has_sink), ("WHOLE_Q", whole_q), ("WHOLE_K", whole_k)):
        src = src.replace(name, "true" if on else "false")
    return KN._kern(None, f"kyojin_attn_flash_pf_{hashlib.sha1(src.encode()).hexdigest()[:10]}", "q k v tab sinks qpos kpos params scale", "out", src, _pieces())


def enabled() -> bool:
    from . import metal_nax as NX
    return mx.default_device() == mx.gpu and NX.nax_available()


def _hd_ok(hd: int) -> bool:
    """hd 256 runs (tests) but at 24% of the FLOP floor vs 70-77% for MLX's fused causal SDPA (q27 / q35 / ERNIE MLA decomp shapes,
    tools/bench_sdpa_hd.py): not taken until the 16 x 256 fp32 accumulator stops limiting occupancy."""
    return hd in (64, 128)    # size-ok: measured crossing against the fused SDPA


def supported(q, k, v, tab, sinks, *, head_major: bool = False) -> bool:
    """Row-major: q [T, H, hd], k / v [S, KV, hd]. head_major: q [H, T, hd], k / v [KV, cap, hd] (a cache buffer, the live keys its first rows).
    fp16 / bf16 K / V (same dtype), hd 64 / 128 / 256; tab [T, H, ext] or None; sinks [T, H] (per row) or [H] (per head) or None."""
    d = DP.bind("HTD KSD K.D" if head_major else "THD SKD SKD", q, k, v)
    if d is None or not DP.floats(k, v, of=DP.HALF):
        return False
    T, H, S, KV = (d[c] for c in "THSK")
    return ((not head_major or v.shape[1] >= S) and _hd_ok(d["D"]) and H % KV == 0 and S >= T
            and (tab is None or DP.bind("TH.", tab, T=T, H=H) is not None)
            and (sinks is None or tuple(sinks.shape) in ((T, H), (H,))))


def attend(q, k, v, qpos, kpos, *, scale: float, tab=None, sinks=None, window: int = 0, out_dtype=mx.float32, head_major: bool = False,
           n_keys: int | None = None):
    """Row-major: q [T, H, hd]; k / v [S, KV, hd] = [P prefix rows | the T chunk rows]. head_major: q [H, T, hd]; k / v [KV, cap, hd] read in
    place (no copy of a cache buffer), the first n_keys rows live (default cap). qpos [T], kpos [S] float32 positions -> [T, H * hd] out_dtype."""
    dt = k.dtype
    if head_major:
        H, T, hd = q.shape
        KV, cap = k.shape[0], k.shape[1]
        S = cap if n_keys is None else int(n_keys)
        q2, k2, v2 = mx.contiguous(q.astype(dt)), mx.contiguous(k), mx.contiguous(v)
        strides = [hd, hd, hd, T * hd, cap * hd, int(v.shape[1]) * hd]
    else:
        T, H, hd = q.shape
        S, KV = k.shape[0], k.shape[1]
        q2 = q.astype(dt).reshape(T, H * hd)
        k2 = k.reshape(S, KV * hd)
        v2 = v.reshape(S, KV * hd)
        strides = [H * hd, KV * hd, KV * hd, hd, hd, hd]
    ext = int(tab.shape[2]) if tab is not None else 1
    tb = mx.contiguous(tab) if tab is not None else mx.zeros((1,), dtype=mx.float32)
    sk = mx.contiguous(sinks) if sinks is not None else mx.zeros((1,), dtype=mx.float32)
    srow = H if (sinks is not None and sinks.ndim == 2) else 0
    params = mx.array([T, S, S - T, H, KV, ext, int(window or 0), *strides, srow], dtype=mx.int32)
    rows = 16 * NSG
    kern = _kernel(hd, NSG, tab is not None, sinks is not None, T % 16 == 0, S % 32 == 0)
    return kern(inputs=[q2, k2, v2, tb, sk, qpos.astype(mx.float32), kpos.astype(mx.float32), params, mx.array([scale], dtype=mx.float32)],
                template=[("QT", dt), ("KT", dt), ("OT", out_dtype)],
                grid=(((T + rows - 1) // rows) * 32 * NSG, H, 1), threadgroup=(32 * NSG, 1, 1),
                output_shapes=[(T, H * hd)], output_dtypes=[out_dtype])[0]
