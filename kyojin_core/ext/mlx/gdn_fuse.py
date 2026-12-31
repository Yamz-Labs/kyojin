# SPDX-License-Identifier: MIT
"""One fused gated-delta decode step for R = 1..8 rows (B = 1, Hk * 128 q / k, Hv * 128 v, conv kernel 4): the front end of gdn_pf.pre (depthwise conv, silu,
q / k L2 norm, g, beta, conv-state shift), the recurrence of mlx_lm's packed step kernel (state in registers, fp32) and the gated output norm of
gdn_pf.gated_norm, in ONE launch per layer: one 512-thread threadgroup per value head (16 simdgroups, 8 value rows per simdgroup, 4 lanes per row). Every
rounding and every reduction order is the one of the three kernels it replaces (conv -> T, silu -> T, rms -> T, scale -> T; recurrence sums in the
packed-kernel tree; norm sums as 4 sequential + simd_sum), so the output is bit-equal to the chain. The final cast saturates for float16."""


import mlx.core as mx

from kyojin_core.graph import gdn_block as GB
from kyojin_core.graph.gdn_ops import hist_tail
from kyojin_core.graph.rec_rows import ProductStages
from kyojin_core.graph.weight_cache import held
from . import gdn_kda_src as REC
from . import kernels as KN
from . import msl as MSL

ENABLED = True
MAX_ROWS = 8
NSG = 16      # simdgroups per threadgroup: 16 (8 rows each, 4 lanes per row) or 32 (4 rows, 8 lanes)

_SRC = r"""
    constexpr int LB = 32;
    uint hv = threadgroup_position_in_grid.y;
    uint bi = threadgroup_position_in_grid.z;      // batch row (B > 1: one launch for all rows; per-row arithmetic unchanged)
    uint sg = thread_position_in_threadgroup.y;
    uint l = thread_index_in_simdgroup;
    uint hk = hv / (HV / HK);
    bool own_qk = (hv % (HV / HK)) == 0;

    threadgroup T sh_q[8 * 128];
    threadgroup T sh_k[8 * 128];
    threadgroup T sh_v[8 * 128];
    threadgroup T sh_y[8 * 128];
    threadgroup float sh_g[8];
    threadgroup T sh_b[8];

    // phase A: conv + silu (+ L2 norm for q / k) of this head's 3 x 128 channels for every row; one simdgroup per (row, part)
    for (uint job = sg; job < 3 * S; job += NSG) {
        uint t = job / 3;
        uint part = job % 3;
        uint cb = part == 0 ? hk * 128 : (part == 1 ? HK * 128 + hk * 128 : 2 * HK * 128 + hv * 128);
        uint c0 = cb + 4 * l;
        float y[4];
        for (int i = 0; i < 4; i++) {
            uint c = c0 + i;
            float x[4];
            for (int j = 0; j < 4; j++) { uint r = t + j; x[j] = (r < 3) ? (float)cs[bi * cs_strides[0] + r * C + c] : (float)qkv[bi * qkv_strides[0] + (r - 3) * qkv_strides[1] + c]; }
            y[i] = ky_conv_silu<T>(w + c * 4, x[0], x[1], x[2], x[3]);
            if (t == 0 && (part == 2 || own_qk)) {
                for (uint r = 0; r < 3; r++) cn[bi * 3 * C + r * C + c] = (r + S < 3) ? cs[bi * cs_strides[0] + (r + S) * C + c] : qkv[bi * qkv_strides[0] + (r + S - 3) * qkv_strides[1] + c];
            }
        }
        if (part < 2) {
            if (QW4) {      // Qwen4 stock: q * rsqrt(sum(q^2) + 1e-6) (each step rounded to T), then q * 128^-0.5 (k unscaled)
                float s2 = 0.0f;
                for (int i = 0; i < 4; i++) s2 += (float)(T)(y[i] * y[i]);
                s2 = (float)(T)simd_sum(s2);
                float rs = (float)(T)metal::precise::rsqrt((float)(T)(s2 + 1e-6f));
                for (int i = 0; i < 4; i++) {
                    y[i] = (float)(T)(y[i] * rs);
                    if (part == 0) y[i] = (float)(T)(y[i] * (float)(T)0.08838834764831845f);
                }
            } else {
            ky_qk_norm<T>(y, eps[0], part == 0 ? 0.0078125f : 0.08838834764831845f);
            }
        }
        threadgroup T* dst = part == 0 ? sh_q : (part == 1 ? sh_k : sh_v);
        for (int i = 0; i < 4; i++) dst[t * 128 + 4 * l + i] = (T)y[i];
    }
    if (sg == NSG - 1 && l == 0) {
        for (uint t = 0; t < S; t++) {
            float bb = (float)bv[bi * bv_strides[0] + t * bv_strides[1] + hv];
            sh_b[t] = (T)ky_sig(bb);
            sh_g[t] = ky_gdn_decay<T>((float)av[bi * av_strides[0] + t * av_strides[1] + hv], (float)dtb[hv], Al[hv], DTF32);   // DTF32: dt_bias stored f32 (stock promotion)
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // phase B: the packed recurrence, 8 value rows per simdgroup, state in registers
    {
        constexpr int RPS = 128 / NSG;              // value rows per simdgroup
        constexpr int LPR = 32 / RPS;               // lanes per row
        constexpr int EPL = 128 / LPR;              // state elements per lane
        constexpr int NP = EPL / 4;                 // 4-element partials per lane
        uint row_in = l / LPR;
        uint lir = l & (LPR - 1);
        uint dv = sg * RPS + row_in;
        uint n = bi * HV + hv;
        const device float* i_state = state_in + (n * 128 + dv) * 128 + lir * EPL;
        device float* o_state = state_out + (n * 128 + dv) * 128 + lir * EPL;
        float state[EPL];
        for (int i = 0; i < EPL; ++i) state[i] = i_state[i];
        for (uint t = 0; t < S; ++t) {
            float gt = sh_g[t];
            const threadgroup T* k_ = sh_k + t * 128 + lir * EPL;
            const threadgroup T* q_ = sh_q + t * 128 + lir * EPL;
            float part[NP];
            for (int pb = 0; pb < NP; ++pb) {
                float acc = 0.0f;
                for (int i = 0; i < 4; ++i) { int e = pb * 4 + i; state[e] = state[e] * gt; acc = fma(state[e], (float)k_[e], acc); }
                part[pb] = acc;
            }
            float kv_mem = TREE;
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);
            if (LPR == 8) kv_mem += simd_shuffle_xor(kv_mem, 4);
            float delta = ((float)sh_v[t * 128 + dv] - kv_mem) * (float)sh_b[t];
            for (int pb = 0; pb < NP; ++pb) {
                float acc = 0.0f;
                for (int i = 0; i < 4; ++i) { int e = pb * 4 + i; state[e] = fma((float)k_[e], delta, state[e]); acc = fma(state[e], (float)q_[e], acc); }
                part[pb] = acc;
            }
            float o = TREE;
            o += simd_shuffle_xor(o, 1);
            o += simd_shuffle_xor(o, 2);
            if (LPR == 8) o += simd_shuffle_xor(o, 4);
            if (lir == 0) sh_y[t * 128 + dv] = (T)o;
            STEPSTORE
        }
        for (int i = 0; i < EPL; ++i) o_state[i] = state[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // phase C: gated RMS norm, one simdgroup per row
    for (uint t = sg; t < S; t += NSG) {
        const threadgroup T* hp = sh_y + t * 128 + 4 * l;
        const device T* zp = z + bi * z_strides[0] + t * z_strides[1] + hv * 128 + 4 * l;
        float xs[4];
        for (int i = 0; i < 4; i++) xs[i] = (float)hp[i];
        float nrm = ky_rinv(xs, nw[0]);
        for (int i = 0; i < 4; i++) {
            float res = ky_gate_norm<T>(xs[i], nrm, (float)w2[4 * l + i], (float)zp[i], QW4);      // QW4: sigmoid gate in fp32, else silu rounded to T
            if (FP16) res = metal::clamp(res, -65504.0f, 65504.0f);
            OUTSTORE
        }
    }
"""
_STEP = """if (t + 1 < S) { device float* ss_ = ss + (((t * HV + hv) * 128 + dv) * 128 + lir * EPL); for (int i = 0; i < EPL; ++i) ss_[i] = state[i]; }"""      # the state after row t (B == 1): what a partial accept keeps
_TREE = "(NP == 8 ? ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7])) : ((part[0] + part[1]) + (part[2] + part[3])))"
_eps = {}


def _kernel(perm=False, steps=False, K=0):
    """K = 0: state [B, HV, 128, 128] in and out. K > 0 (sessions): batch row bi reads its own [1, HV, 128, 128] array si<bi> and writes so<bi>."""
    def source():
        store = "out[(bi * S + t) * (HV * 128) + " + ("inv[hv * 128 + 4 * l + i]" if perm else "hv * 128 + 4 * l + i") + "] = (T)res;"
        src = _SRC.replace("STEPSTORE", _STEP if steps else "").replace("OUTSTORE", store).replace("TREE", _TREE)
        for d, arr, so in (("i", "state_in", "si"), ("o", "state_out", "so")) if K else ():
            const = "const " if d == "i" else ""
            old = f"        {const}device float* {d}_state = {arr} + (n * 128 + dv) * 128 + lir * EPL;\n"
            assert src.count(old) == 1
            src = src.replace(old, f"        {const}device float* {d}_state = {MSL.pick(so, K, cond='bi == {}')} + (hv * 128 + dv) * 128 + lir * EPL;\n")
        return src
    name = "kyojin_gdn_fuse" + (f"_ms{K}" if K else ("_p" if perm else "") + ("_s" if steps else ""))
    names = ["qkv", "cs", "w", "av", "bv", "Al", "dtb", "eps"] + ([f"si{i}" for i in range(K)] or ["state_in"]) + ["z", "w2", "nw"] + (["inv"] if perm else [])
    outs = ["out", "cn"] + ([f"so{i}" for i in range(K)] or ["state_out"]) + (["ss"] if steps else [])
    return KN._kern((perm, steps, K), name, names, outs, source, REC.HEADER, ensure_row_contiguous=False)


def _e(x):
    r = _eps.get(x)
    if r is None:
        r = _eps[x] = mx.array([x], dtype=mx.float32)
    return r


def _tmpl(T, C, S, hk, hv, qw4, dt_bias):
    return [("T", T), ("C", C), ("S", S), ("HK", hk), ("HV", hv), ("FP16", 1 if T == mx.float16 else 0), ("NSG", NSG), ("QW4", 1 if qw4 else 0),
            ("DTF32", 1 if dt_bias.dtype == mx.float32 else 0)]


MS_K = 6          # sessions per launch: 8 + K state inputs + 3 + 2 + K state outputs + 5 stride buffers <= 31 Metal buffers


def fused_step(qkv, z, a, b, cs, state, conv_w, A_log, dt_bias, norm_w, norm_eps, hk, hv, inv=None, qw4=False, steps=False):
    """qkv [B,S,C], z [B,S,hv,128], a / b [B,S,hv], cs [B,3,C], state [B,hv,128,128] f32 -> (out [B,S,hv*128], conv state [B,3,C], state[, per-row states]).
    out is written permuted through inv (uint32 [hv * 128]) when given (the V-tiled out_proj input).
    state a list: each session's own [1,hv,128,128] array (no gather copy, no output view into a shared [B] array) -> a list, one launch per MS_K
    sessions; the per-row arithmetic is the same (bit-identical to B = 1 launches)."""
    B, S, C = qkv.shape
    own, T = isinstance(state, (list, tuple)), qkv.dtype
    assert not (steps and B > 1) and not (own and (steps or inv is not None))
    parts = []
    for i in range(0, B, MS_K if own else B):
        n = slice(i, i + MS_K) if own and B > MS_K else slice(None)
        sts = list(state[n]) if own else [state]
        q, h, a_, b_, z_ = (t if n == slice(None) else t[n] for t in (qkv, cs, a, b, z))
        ins = [q, h, conv_w, a_, b_, A_log, dt_bias, _e(1e-6 / 128.0), *sts, z_, norm_w, _e(norm_eps)] + ([] if inv is None else [inv])
        outs = [(q.shape[0], S, hv * 128), (q.shape[0], 3, C)] + [t.shape for t in sts] + ([(S - 1, hv, 128, 128)] if steps else [])
        parts.append(_kernel(inv is not None, steps, len(sts) if own else 0)(
            inputs=ins, template=_tmpl(T, C, S, hk, hv, qw4, dt_bias), grid=(32, NSG * hv, q.shape[0]), threadgroup=(32, NSG, 1),
            output_shapes=outs, output_dtypes=[T, T] + [mx.float32] * (len(outs) - 2)))
    if not own:
        return parts[0]
    y, cn = (r[0] if len(r) == 1 else mx.concatenate(r, 0) for r in ([t[j] for t in parts] for j in (0, 1)))
    return y, cn, [t for r in parts for t in r[2:]]


# ==== gated DeltaProduct geometry (former backends/mlx_gated_delta_prod.py): the same gated-delta op over the expanded T * n_hh timeline ====
GDP_PREP_MIN = 64                    # rows from which the split prep kernels run (prefill chunks)


_GP2_SRC = r"""
    uint d = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint h = thread_position_in_grid.z;
    uint hk = h / REP;
    for (uint j = 0; j + 1 < NH; ++j) qe[((t * NH + j) * NV + h) * DK + d] = (DT)0;
    float q = (float)y[t * C + hk * DK + d];
    qe[((t * NH + NH - 1) * NV + h) * DK + d] = (DT)((q * rq[t * NK + hk]) * 0.08838834764831845f);
    for (uint j = 0; j < NH; ++j) {
        float k = (float)y[t * C + NK * DK + hk * NH * DK + j * DK + d];
        ke[((t * NH + j) * NV + h) * DK + d] = (DT)(k * rk[(t * NK + hk) * NH + j]);
    }
    if (d < DV) {
        for (uint j = 0; j < NH; ++j)
            ve[((t * NH + j) * NV + h) * DV + d] = y[t * C + NK * DK * (1 + NH) + h * NH * DV + j * DV + d];
    }
"""
_GP1_SRC = r"""
    // TT consecutive rows per thread: the 4-tap window slides (TT + 3 loads instead of 4 * TT), the taps load once; same per-row rounding chain
    uint c = thread_position_in_grid.x;
    uint t0 = thread_position_in_grid.y * TT;
    uint n = mixed_shape[0];
    float w0 = (float)taps[c * 4], w1 = (float)taps[c * 4 + 1], w2 = (float)taps[c * 4 + 2], w3 = (float)taps[c * 4 + 3];
    DT e0 = (t0 < 3) ? hist[t0 * C + c] : mixed[(t0 - 3) * C + c];
    DT e1 = (t0 + 1 < 3) ? hist[(t0 + 1) * C + c] : mixed[(t0 - 2) * C + c];
    DT e2 = (t0 + 2 < 3) ? hist[(t0 + 2) * C + c] : mixed[(t0 - 1) * C + c];
    for (uint u = 0; u < TT; ++u) {
        uint t = t0 + u;
        if (t >= n) break;
        DT e3 = mixed[t * C + c];
        DT acc = (DT)((float)e0 * w0);
        acc = (DT)((float)acc + (float)(DT)((float)e1 * w1));
        acc = (DT)((float)acc + (float)(DT)((float)e2 * w2));
        acc = (DT)((float)acc + (float)(DT)((float)e3 * w3));
        float yf = (float)acc;
        y[t * C + c] = (DT)(yf * (1.0f / (1.0f + metal::exp(-yf))));
        e0 = e1; e1 = e2; e2 = e3;
    }
"""
GP_CONV_TT = 16                      # rows per thread of the conv kernel of the exact prep

def _gdp_prep_exact(mixed, hist, conv, n_k, n_v, dk, dv, n_hh, conv_k):
    """bit-identical to the reference chain: conv + silu + the l2 statistics stay in mx ops (on [T, n_k, dk], no repeat, no fp32 [T, n_v, n_hh, dk] temporaries);
    ONE Metal launch does the elementwise scale + head repeat + expanded-timeline layout (pure multiplies / copies, no reduction)."""
    T, C = mixed.shape
    dt = mixed.dtype
    taps = conv.reshape(C, conv_k).astype(dt)
    kern = KN._kern(None, "m5_gdp_conv_x", "mixed hist taps", "y", _GP1_SRC, "#pragma METAL fp contract(off)\n")
    y = kern(inputs=[mixed, hist, taps], template=[("DT", dt), ("C", C), ("TT", GP_CONV_TT)], grid=(C, (T + GP_CONV_TT - 1) // GP_CONV_TT, 1), threadgroup=(256, 1, 1), output_shapes=[(T, C)], output_dtypes=[dt])[0]
    q = y[:, :n_k * dk].reshape(T, n_k, dk).astype(mx.float32)
    k = y[:, n_k * dk:n_k * dk * (1 + n_hh)].reshape(T, n_k, n_hh, dk).astype(mx.float32)
    rq = mx.rsqrt((q * q).sum(-1, keepdims=True) + 1e-6).reshape(T, n_k)
    rk = mx.rsqrt((k * k).sum(-1, keepdims=True) + 1e-6).reshape(T, n_k, n_hh)
    kern_ = KN._kern(None, "m5_gdp_prep_x", "y rq rk", "qe ke ve", _GP2_SRC, "#pragma METAL fp contract(off)\n")
    L = T * n_hh
    qe, ke, ve = kern_(inputs=[y, rq, rk], template=[("DT", dt), ("C", C), ("NK", n_k), ("NV", n_v), ("DK", dk), ("DV", dv), ("NH", n_hh), ("REP", n_v // n_k)],
                                  grid=(128, T, n_v), threadgroup=(128, 1, 1), output_shapes=[(1, L, n_v, dk)] * 2 + [(1, L, n_v, dv)], output_dtypes=[dt] * 3)
    return qe, ke, ve


_GPF_SRC = r"""
    // simdgroup = 128 channels x TT rows: the 4-tap window slides, then silu, the l2 norm of a q / k head and the store at its step
    typedef vec<DT, 4> V4;                                            // four channels a thread, read and written whole
    constexpr uint QC = NK * DK, KC = QC * (1 + NH);
    const uint c0 = threadgroup_position_in_grid.x * 128 + 4 * thread_index_in_simdgroup, t0 = threadgroup_position_in_grid.y * TT, n = mixed_shape[0], t1 = min(t0 + TT, n);
    const device V4* x = (const device V4*)(mixed + c0);
    const device V4* tp = (const device V4*)(taps + c0 * 4);
    const float4x4 w = transpose(float4x4(float4(tp[0]), float4(tp[1]), float4(tp[2]), float4(tp[3])));
    V4 e[4];
    for (uint j = 0; j < 3; ++j) e[j] = (t0 + j < 3) ? *(const device V4*)(hist + (t0 + j) * C + c0) : x[(t0 + j - 3) * (C / 4)];
    const bool isq = c0 < QC, isk = c0 < KC;
    const uint a = isk ? c0 - QC : c0 - KC, W = isk ? DK : DV, h = a / (NH * W), j = (a / W) % NH, NW = isk ? NK : NV;
    device V4* o = isq ? (device V4*)(q + c0) : (device V4*)((isk ? k : v) + (j * NW + h) * W + a % W);
    const uint os = isq ? QC / 4 : NH * NW * W / 4;
    for (uint t = t0; t < t1; ++t) {
        e[3] = x[t * (C / 4)];
        V4 acc = V4(float4(e[0]) * w[0]);
        for (uint i = 1; i < 4; ++i) acc = V4(float4(acc) + float4(V4(float4(e[i]) * w[i])));
        e[0] = e[1]; e[1] = e[2]; e[2] = e[3];
        const float4 yf = float4(acc), y = float4(V4(yf * (1.0f / (1.0f + metal::exp(-yf)))));
        float r = 1.0f;
        if (isk) r = metal::rsqrt(simd_sum(metal::dot(y, y)) + 1e-6f);
        o[t * os] = isq ? V4((y * r) * 0.08838834764831845f) : V4(y * r);
    }
    for (uint t = max(t0, n - 3); t < t1; ++t) *(device V4*)(nh + (t + 3 - n) * C + c0) = x[t * (C / 4)];
"""


def _gdp_front(mixed, hist, conv, n_k, n_v, dk, dv, n_hh, conv_k):
    """conv + silu + q / k norm + layout of the step timeline in one launch -> (q [1, T, n_k, dk], k [1, T n_hh, n_k, dk], v [1, T n_hh, n_v, dv], new history):
    the input of linattn_delta with steps = n_hh, no zero query rows and no repeated keys in memory. The
    layer without its projections at 8192 rows, 24 heads, dv 64, 3 steps (M5 Ultra): 7.90 -> 4.58 ms; this launch, four channels read and written whole: 0.96 -> 0.77 ms"""
    T, C = mixed.shape
    dt, L = mixed.dtype, T * n_hh
    kern = KN._kern(None, "m5_gdp_front", "mixed hist taps", "q k v nh", _GPF_SRC, "#pragma METAL fp contract(off)\n")
    q, k, v, nh = kern(inputs=[mixed, hist.astype(dt), conv.reshape(C, conv_k).astype(dt)],
                       template=[("DT", dt), ("C", C), ("NK", n_k), ("NV", n_v), ("DK", dk), ("DV", dv), ("NH", n_hh), ("TT", GP_CONV_TT)],
                       grid=(C // 4, -(-T // GP_CONV_TT), 1), threadgroup=(32, 1, 1),
                       output_shapes=[(1, T, n_k, dk), (1, L, n_k, dk), (1, L, n_v, dv), (3, C)], output_dtypes=[dt] * 4)
    return q, k, v, nh


def _gdp_front_ok(T, conv_k, dk, dv, n_k, n_v, n_hh):
    from .linattn_delta import chunk_ok, whole
    return _gdp_prep_ok(T, conv_k, dk, dv, n_k, n_v) and whole(dv) and n_v * n_hh * dv % 128 == 0 and chunk_ok(dk, dv)


def _gdp_prep_ok(T, conv_k, dk, dv, n_k, n_v):
    return T >= GDP_PREP_MIN and conv_k == 4 and dk == 128 and dv <= 128 and n_v % n_k == 0 and mx.default_device() == mx.gpu


_GDP_SRC = r"""
    constexpr int NSG = 8, DKK = 128;
    // batched: threadgroup z = session; every per-session buffer is offset by its own rows (one session = z 0, the solo launch)
    const uint nb = threadgroup_position_in_grid.z;
    auto x = xb + (size_t)nb * S * C;
    auto hist = histb + (size_t)nb * 3 * C;
    auto ao = aob + (size_t)nb * S * NV;
    auto bo = bob + (size_t)nb * S * NV * NH;
    auto z = zb + (size_t)nb * S * NV * DV;
    auto sin = sinb + (size_t)nb * NV * DV * DKK;
    auto y = yb + (size_t)nb * S * NV * DV;
    auto nh = nhb + (size_t)nb * 3 * C;
    auto sout = soutb + (size_t)nb * NV * DV * DKK;
    uint h = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32, l = tid % 32;
    uint hk = h / REP;
    constexpr int NX = DKK + NH * DKK + NH * DV;
    threadgroup float sh_x[S * NX];
    threadgroup float sh_y[S * DV];
    threadgroup float sh_b[S * NH];
    threadgroup float sh_g[S];
    // phase A: depthwise conv (4 taps over the 3 history rows + the call's rows) + silu of this head's channels, every row
    for (uint i = tid; i < S * NX; i += 256) {
        uint t = i / NX, m = i % NX;
        uint c = m < DKK ? hk * DKK + m : (m < DKK + NH * DKK ? NK * DKK + hk * NH * DKK + (m - DKK) : NK * DKK * (1 + NH) + h * NH * DV + (m - DKK - NH * DKK));
        float acc = 0.0f;
        for (int k = 0; k < 4; k++) {
            uint e = t + k;
            float xv = e < 3 ? (float)hist[e * C + c] : (float)x[(e - 3) * C + c];
            acc += (float)w[c * 4 + k] * xv;
        }
        float cv = (float)(T)acc;
        sh_x[i] = (float)(T)(cv / (1.0f + metal::precise::exp(-cv)));
        if (t == 0 && (m >= DKK + NH * DKK || (h % REP) == 0)) {
            for (uint r = 0; r < 3; r++) nh[r * C + c] = (r + S < 3) ? hist[(r + S) * C + c] : x[(r + S - 3) * C + c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // q / k: L2 norm over 128 (eps inside the root), q scaled by 128^-0.5
    for (uint job = sg; job < S * (1 + NH); job += NSG) {
        uint t = job / (1 + NH), vi = job % (1 + NH);
        threadgroup float* v = sh_x + t * NX + vi * DKK;
        float ss = 0.0f;
        for (int i = 0; i < 4; i++) ss += v[4 * l + i] * v[4 * l + i];
        ss = simd_sum(ss);
        float r = metal::precise::rsqrt(ss + 1e-6f) * (vi == 0 ? 0.08838834764831845f : 1.0f);
        for (int i = 0; i < 4; i++) v[4 * l + i] = v[4 * l + i] * r;
    }
    if (tid >= 224 && (tid - 224) < S) {
        uint t = tid - 224;
        float xs = (float)ao[t * NV + h] + dtb[h];
        float sp = max(xs, 0.0f) + metal::precise::log(1.0f + metal::precise::exp(-metal::abs(xs)));
        sh_g[t] = metal::precise::exp(max(-metal::precise::exp(Al[h]) * sp, eps[1]));       // eps[1]: the bound of the log decay, -inf = none
        for (int j = 0; j < NH; j++) sh_b[t * NH + j] = 1.0f / (1.0f + metal::precise::exp(-(float)bo[t * NV * NH + h * NH + j]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // phase B: gated DeltaProduct recurrence, state rows in registers (8 rows per simdgroup, 4 lanes per row)
    {
        constexpr int RPS = DV / NSG, LPR = 32 / RPS, EPL = DKK / LPR;
        uint row = sg * RPS + l / LPR;
        uint lir = l % LPR;
        const device float* si = sin + (h * DV + row) * DKK + lir * EPL;
        device float* so = sout + (h * DV + row) * DKK + lir * EPL;
        float st[EPL];
        for (int e = 0; e < EPL; e++) st[e] = si[e];
        for (uint t = 0; t < S; t++) {
            threadgroup const float* xt = sh_x + t * NX;
            float gam = sh_g[t];
            for (int e = 0; e < EPL; e++) st[e] *= gam;
            for (int j = 0; j < NH; j++) {
                const threadgroup float* kp = xt + DKK + j * DKK + lir * EPL;
                float kv = 0.0f;
                for (int e = 0; e < EPL; e++) kv += st[e] * kp[e];
                kv += simd_shuffle_xor(kv, 1);
                kv += simd_shuffle_xor(kv, 2);
                float delta = (xt[DKK + NH * DKK + j * DV + row] - kv) * sh_b[t * NH + j];
                for (int e = 0; e < EPL; e++) st[e] += kp[e] * delta;
            }
            const threadgroup float* qp = xt + lir * EPL;
            float o = 0.0f;
            for (int e = 0; e < EPL; e++) o += st[e] * qp[e];
            o += simd_shuffle_xor(o, 1);
            o += simd_shuffle_xor(o, 2);
            if (lir == 0) sh_y[t * DV + row] = (float)(T)o;
        }
        for (int e = 0; e < EPL; e++) so[e] = st[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // phase C: gated RMS norm of the head's dv values, one simdgroup per row
    for (uint t = sg; t < S; t += NSG) {
        float a0 = sh_y[t * DV + l], a1 = sh_y[t * DV + l + 32];
        float gz0 = (float)z[t * NV * DV + h * DV + l], gz1 = (float)z[t * NV * DV + h * DV + l + 32];
        float g0 = GATE == 1 ? 1.0f / (1.0f + metal::precise::exp(-gz0)) : gz0 / (1.0f + metal::precise::exp(-gz0));
        float g1 = GATE == 1 ? 1.0f / (1.0f + metal::precise::exp(-gz1)) : gz1 / (1.0f + metal::precise::exp(-gz1));
        if (GFIRST) { a0 *= g0; a1 *= g1; }
        float ms = simd_sum(a0 * a0 + a1 * a1) / (float)DV;
        float rr = metal::precise::rsqrt(ms + eps[0]);
        uint nb = (NWH == 1 ? 0 : h) * DV;
        float o0 = a0 * rr * nw[nb + l], o1 = a1 * rr * nw[nb + l + 32];
        if (!GFIRST) { o0 *= g0; o1 *= g1; }
        y[t * NV * DV + h * DV + l] = (T)o0;
        y[t * NV * DV + h * DV + l + 32] = (T)o1;
    }
"""


# the same step when the two gate projections are read inside: a [NV, D] / b [NV * NH, D] against the layer input xr [rows, D], two launches less a layer.
# One simdgroup per dot product, the sum rounded to the weights' dtype as the GEMV output is.
_GDP_GATES = r"""
    constexpr int NR = 1 + NH;
    threadgroup float sh_ab[S * NR];
    for (uint job = sg; job < S * NR; job += NSG) {
        uint t = job / NR, r = job % NR;
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(xr + ((size_t)nb * S + t) * D);
        const device vec<T, 4>* wp = (const device vec<T, 4>*)(r == 0 ? aob + (size_t)h * D : bob + (size_t)(h * NH + r - 1) * D);
        float4 acc = 0.0f;
        for (uint i = l; i < D / 4; i += 32) acc += float4(xp[i]) * float4(wp[i]);
        float v = simd_sum(acc.x + acc.y + acc.z + acc.w);
        if (l == 0) sh_ab[job] = (float)(T)v;
    }
"""


def _gdp_gates_src():
    src = _GDP_SRC
    for old, new in (("    auto ao = aob + (size_t)nb * S * NV;\n    auto bo = bob + (size_t)nb * S * NV * NH;\n", ""),
                     ("    // phase A:", _GDP_GATES.lstrip("\n") + "    // phase A:"),
                     ("(float)ao[t * NV + h]", "sh_ab[t * NR]"), ("(float)bo[t * NV * NH + h * NH + j]", "sh_ab[t * NR + 1 + j]")):
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    return src


_GDP_GATES_SRC = _gdp_gates_src()


def _gdp_fused_ok(T, n_hh, dk, dv, n_k, n_v):
    return 1 <= T <= 8 and n_hh == 3 and dk == 128 and dv == 64 and n_v % n_k == 0 and mx.default_device() == mx.gpu


GDP_BATCHED = True      # False = one gdp launch per session (the comparison tests)

# weight-derived constants of the fused gdp kernel (norm, A_log, dt_bias, the reshaped conv weight): their bf16 -> f32 widening was
# materialised as a copy kernel on every step (8 layers are bf16 in the pack) although the values never change; the eager prefill
# call warms the cache with evaluated fp32 copies, the compiled decode step then reads those constants with no cast launch.
_GDP32 = {}


def _evaluated(b) -> bool:
    try:
        mx.eval(b)
    except Exception:                                               # inside an mx.compile trace: leave the op, the eager path warmed it
        return False
    return True


def _gdp_const(a, dt=None, flat=False, reshape=None):
    target = mx.float32 if dt is None else dt

    def make():
        b = a if a.dtype == target else a.astype(target)            # the original always astype'd (f32 for norm/A_log/dt_bias)
        if flat:
            b = b.reshape(-1)
        return b if reshape is None else b.reshape(*reshape)

    return held(_GDP32, (a,), (str(target), flat, reshape), make, keep=_evaluated)


def gdp_batched() -> bool:
    """N-session single-launch gdp in the batch decode (Nano 8u +53 pct, greedy texts identical)."""
    return GDP_BATCHED


def _gdp_fused(mixed, zz, a_o, b_o, hist, S, *, n_k, n_v, dk, dv, conv_k, eps, conv, A_log, dt_bias, norm, gate_act, n_hh, gate_first, n_sess=1, lower_bound=None, gates=None):
    """one launch for a T = 1..8 row gated DeltaProduct step (conv + silu, q / k norm, gates, the 3 delta-rule updates, gated RMS norm), one threadgroup per head
    and session: n_sess > 1 takes the sessions stacked (rows [n_sess * T, .], hist [n_sess * 3, C], S [n_sess, 1, n_v, dv, dk]) and returns them stacked.
    gates = (a, b): the gate projections run inside, a_o / b_o are then both the layer input [rows, D]"""
    if gates is None:
        kern = KN._kern(None, "gdp_rows", "xb histb w aob bob Al dtb zb nw sinb eps", "yb nhb soutb", _GDP_SRC, "")
        row_in, more, width = [a_o.reshape(-1), b_o.reshape(-1)], [], []
    else:
        kern = KN._kern(None, "gdp_rows_gates", "xb histb w aob bob Al dtb zb nw sinb eps xr", "yb nhb soutb", _GDP_GATES_SRC, "")
        row_in, more, width = list(gates), [a_o], [("D", a_o.shape[1])]
    C = mixed.shape[1]
    dt = mixed.dtype
    NS = int(n_sess)
    nw = _gdp_const(norm, flat=True)
    y, nh, So = kern(
        inputs=[mixed, hist, _gdp_const(conv, dt=dt, reshape=(C, conv_k)), *row_in, _gdp_const(A_log), _gdp_const(dt_bias), zz, nw,
                S.astype(mx.float32), mx.array([eps, -float("inf") if lower_bound is None else lower_bound], dtype=mx.float32), *more],
        template=[("T", dt), ("REP", n_v // n_k), ("NK", n_k), ("NH", n_hh), ("NV", n_v), ("S", mixed.shape[0] // NS), ("DV", dv), ("C", C), ("NWH", nw.size // dv), ("GATE", 1 if gate_act == "sigmoid" else 0),
                  ("GFIRST", bool(gate_first)), *width],
        grid=(256, n_v, NS), threadgroup=(256, 1, 1), output_shapes=[(mixed.shape[0], n_v * dv), (NS * (conv_k - 1), C) if NS > 1 else (conv_k - 1, C), S.shape],
        output_dtypes=[dt, dt, mx.float32])
    return y, nh, So


class _Kernels(ProductStages):
    """the launches behind graph/rec_rows.ProductStages; the rule runs the gated-delta op over the expanded T * n_hh timeline"""
    ops = "mlx"

    @staticmethod
    def batches(T, *, n_hh, dk, dv, n_k, n_v, conv_k, **kw):
        return conv_k == 4 and _gdp_fused_ok(T, n_hh, dk, dv, n_k, n_v) and gdp_batched()

    @staticmethod
    def takes_gates(x, a, b, T, *, n_hh, dk, dv, n_k, n_v, conv_k, **_):
        """may the T-row launch compute the gate projections a [n_v, D] / b [n_v * n_hh, D] of x itself? plain dense 16-bit arrays of one dtype only"""
        if not (conv_k == 4 and _gdp_fused_ok(T, n_hh, dk, dv, n_k, n_v) and all(isinstance(t, mx.array) for t in (x, a, b))):
            return False
        D = x.shape[-1]
        return x.ndim == 2 and D % 4 == 0 and a.shape == (n_v, D) and b.shape == (n_v * n_hh, D) and x.dtype == a.dtype == b.dtype and x.dtype in (mx.float16, mx.bfloat16)

    def portable(self, *a, **kw):
        from kyojin_core.ext.mlx import gpu_port_glue
        return gpu_port_glue.gated_norm(*a, **kw)

    def rows(self, p, hist, S, rec, **kw):
        _gdp_const(kw["norm"], flat=True), _gdp_const(kw["A_log"]), _gdp_const(kw["dt_bias"])          # warm for the compiled decode step
        _gdp_const(kw["conv"], dt=p[0].dtype, reshape=(p[0].shape[1], kw["conv_k"]))
        return super().rows(p, hist, S, rec, **dict(kw, dtype=p[0].dtype))

    def one(self, p, hist, S, T, N, *, dtype=None, **kw):
        if kw["conv_k"] == 4 and _gdp_fused_ok(T, kw["n_hh"], kw["dk"], kw["dv"], kw["n_k"], kw["n_v"]):
            return _gdp_fused(*p, hist, S, n_sess=N, **kw)

    def gather(self, p, hists, Ss, T, **kw):
        """one threadgroup per head and session; hists / Ss stacked (pooled states) or one array per session"""
        stacked = isinstance(Ss, mx.array)
        h = hists.reshape(-1, p[0].shape[1]) if stacked else mx.concatenate(hists, 0)
        return h.astype(p[0].dtype), Ss if stacked else mx.stack(Ss, 0)

    def scatter(self, hist, S, hists, Ss):
        return hist.reshape(len(Ss), -1, hist.shape[1]), S

    def front(self, p, hist, rec, T, N, *, n_k, n_v, dk, dv, conv_k, conv, A_log, dt_bias, n_hh, lower_bound=None, **_):
        (mixed, _, a, b), o, L = p, self.o, T * n_hh
        beta, g = GB.gates(o, b, a, A_log, dt_bias, lower_bound)
        dt = mixed.dtype
        if _gdp_front_ok(T, conv_k, dk, dv, n_k, n_v, n_hh) and dt == mx.bfloat16:
            q, k, v, nh = _gdp_front(mixed, hist, conv, n_k, n_v, dk, dv, n_hh, conv_k)
        elif _gdp_prep_ok(T, conv_k, dk, dv, n_k, n_v) and dt == mx.bfloat16:      # the same rows from two launches; bf16 only (fp16 silu differs from mx.sigmoid by an ulp)
            nh = hist_tail(mx.concatenate([hist, mixed], 0), conv_k)
            q, k, v = _gdp_prep_exact(mixed, hist, conv, n_k, n_v, dk, dv, n_hh, conv_k)
        else:
            _, nh, q, k, v = GB.ref_front(o, hist, mixed, conv, conv_k, n_k, n_v, dk, dv, n_hh, silu="wide")
            q = mx.concatenate([mx.zeros((T, n_hh - 1, n_v, dk), mx.float32), q[:, None]], 1)      # step n_hh * t + j: q on the last, the decay on the first
            q, k, v = (t.reshape(1, L, n_v, -1).astype(dt) for t in (q, k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)))
        g = mx.concatenate([mx.exp(g)[:, None], mx.ones((T, n_hh - 1, n_v), mx.float32)], 1).reshape(1, L, n_v)
        return (q, k, v, g, beta.reshape(T, n_v, n_hh).transpose(0, 2, 1).reshape(1, L, n_v).astype(dt)), nh

    def rule(self, seq, S, rec, T, N, *, n_v, dv, n_hh, **_):
        from kyojin_core.ext.mlx.linattn_delta import delta_scan, gated_delta_chunked
        if seq[0].shape[1] != seq[1].shape[1]:                                  # _gdp_front: one query per row
            out, S = gated_delta_chunked(*seq, S, steps=n_hh)
            return out[0], S
        out, S = delta_scan(*seq, S, 48, mx.fast.gated_delta_update)
        return out.reshape(T, n_hh, n_v, dv)[:, -1], S


GDP = _Kernels()
