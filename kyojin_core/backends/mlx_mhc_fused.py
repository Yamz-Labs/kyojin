"""Fused mHC (manifold-constrained hyper-connections) for the MLX backend: TWO Metal launches per mHC site, for any model with hc <= 8 streams (ERNIE-5.5, DeepSeek-V4 /
DS4.1, any (2 + hc) * hc mix layout). Nothing here knows a model; every constant comes from the op attrs.

Why: the one-launch kyojin_mlx.mhc_gates kernel runs ONE threadgroup per token row. At decode (T = 1), that is one GPU core reading the whole fn [M, hc*H] fp32
(1.5 MB for ERNIE) = ~50 us per site, 86 sites = ~4.3 ms/token. The reference mx form is ~100 tiny launches (reductions do not fuse under mx.compile).

  launch A  mix_cols      grid (T * NS) threadgroups, each a slice of the H columns (one column per lane, all hc streams of it): partial dot products with the
                          M gate rows + the partial sum of squares. Optional residual prologue (the previous site's hc_residual): s = post * out + comb^T x is
                          computed for the column, written out, and used for the dots, so hc_residual(site i) + the mix GEMV of site i+1 read the stream once.
                          With an external pre_in (staggered sites, DS4.1) the collapse sum_j pre_in_j s_j (rounded to the stream dtype) and its sum of squares
                          are computed here too.
  launch B  finalize      sum the NS partials (one simdgroup per slot), rms factor (eps_mode inside | outside_sqrt), pre / post gates, softmax + Sinkhorn in the
                          registers of one simdgroup (iters, column first, the reference order); then either the collapse sum_i pre_i x_i (x dtype) + optional
                          RMSNorm on one threadgroup per row, or (A collapsed) only the RMSNorm scaling over NB threadgroups per row.
  Decode cost (ds41 site, T 1, hc 4, H 5120, M5 Ultra GPU time): 58 us (split-K + serial finalize) -> ~31-35 us.

Entry points
  hc_gates(x, ...)                              -> pre, post, comb           (drop-in for the catalog op hc_gates)
  hc_pre(x, ..., norm_w=None, norm_eps=...)     -> layer_in, pre, post, comb (hc_gates + hc_collapse [+ rmsnorm])
  hc_residual_pre(x, post0, out0, comb0, ...)   -> s, layer_in, pre, post, comb (hc_residual of the previous site + hc_pre of this one)
Reference: the pure-mx ops of mlx_hc_moe_ops / mlx_hc_streams (tests/mlx/test_mlx_mhc_fused.py checks against a float64 numpy oracle).
"""
from __future__ import annotations

from functools import cached_property
from types import SimpleNamespace

from kyojin_core.graph import hc_fused as HF
from kyojin_core.graph.hc_fused import FusedHcBlocks
from kyojin_core.graph.block_math import stream_cast
from kyojin_core.ext.mlx import gpu_port_glue as _GG
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.weight_cache import widened

_MX = None


def _mx():
    global _MX
    if _MX is None:
        import mlx.core as mx
        _MX = mx
    return _MX


# fp16 stream stores saturate (hc_sat): an inf in the stream is NaN after the next norm
_SAT = "template <typename T, typename V> inline V hc_sat(V v) { return metal::is_same_v<T, half> ? metal::clamp(v, V(-65504.0f), V(65504.0f)) : v; }\n"
_SIMD_HDR = "#include <metal_simdgroup>\n" + _SAT

# thread ids + stream width shared by every kernel below
_IDS = """
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    const uint H = K / HC;
"""

# per-row residual operands (post0 / comb0) staged in registers
_PC_LOAD = """
    float p0[HC], c0[HC * HC];
    for (uint i = 0; i < HC; i++) {
        p0[i] = post0[row * HC + i];
        for (uint j = 0; j < HC; j++) c0[i * HC + j] = comb0[(row * HC + i) * HC + j];
    }
"""

# norm factor of the group's summed squares (ss -> scl), then the scaled + weighted store of the yl[] registers
_NRM_RED = """
//NRM{
    {
        float t = simd_sum(ss);
        if (lane == 0) red[sg] = t;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint q = 0; q < TGB / 32; q++) tot += red[q];
        scl = rsqrt(tot / (float)H + NEPS);
    }
//NRM}
"""
_NRM_STORE = """
    for (uint n = 0; n < NPL; n++) {
        uint h = tid + n * TGB;
        if (h < H) {
            float y = yl[n];
//NRM{
            y = y * scl * (float)nw[h];
//NRM}
            y_out[(ulong)row * H + h] = (OT)y;
        }
    }
"""

_A_HEAD = """
    uint tg = threadgroup_position_in_grid.x;
    uint row = tg / (NS * MB);
    uint rem = tg - row * (NS * MB);
    uint sp = rem % NS;
    uint mb = rem / NS;
    const uint MG = M / MB;
    const uint m0 = mb * MG;
""" + _IDS

_A_ACC = """
    float acc[M / MB];
    for (uint m = 0; m < MG; m++) acc[m] = 0.0f;
    float ss = 0.0f, ssy = 0.0f;
//COLA{
    float pw[HC];
    for (uint j = 0; j < HC; j++) pw[j] = pre_in[row * HC + j];
//COLA}
"""

_A_SRC = _A_HEAD + """
    const uint P = M + 2;
    const uint CH = (H + NS - 1) / NS;
    uint h0 = sp * CH;
    uint h1 = min(H, h0 + CH);
""" + _A_ACC + """    for (uint h = h0 + tid; h < h1; h += TGA) {
        float v[HC];
//RES{
        {
            float ov = (float)out0[(ulong)row * H + h];
            float xv[HC];
            for (uint i = 0; i < HC; i++) xv[i] = (float)x[(ulong)row * K + i * H + h];
            for (uint j = 0; j < HC; j++) {
                float r = post0[row * HC + j] * ov;
                for (uint i = 0; i < HC; i++) r += comb0[(row * HC + i) * HC + j] * xv[i];
                T rv = (T)hc_sat<T>(r);
                if (mb == 0) s[(ulong)row * K + j * H + h] = rv;
                v[j] = (float)rv;
            }
        }
//RES}
//NORES{
        for (uint j = 0; j < HC; j++) v[j] = (float)x[(ulong)row * K + j * H + h];
//NORES}
        for (uint j = 0; j < HC; j++) {
            ss += v[j] * v[j];
            for (uint m = 0; m < MG; m++) acc[m] += v[j] * (float)fn[(ulong)(m0 + m) * K + j * H + h];
        }
//COLA{
        {
            float y = 0.0f;
            for (uint j = 0; j < HC; j++) y += pw[j] * v[j];
            T yr = (T)hc_sat<T>(y);
            if (mb == 0) y_raw[(ulong)row * H + h] = yr;
            ssy += (float)yr * (float)yr;
        }
//COLA}
    }
    threadgroup float red[(TGA / 32) * P];
    for (uint m = 0; m < MG; m++) { float t = simd_sum(acc[m]); if (lane == 0) red[sg * P + m0 + m] = t; }
    { float t = simd_sum(ss); if (lane == 0) red[sg * P + M] = t; }
    { float t = simd_sum(ssy); if (lane == 0) red[sg * P + M + 1] = t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < P && ((tid >= m0 && tid < m0 + MG) || (mb == 0 && tid >= M))) {
        float t = 0.0f;
        for (uint q = 0; q < TGA / 32; q++) t += red[q * P + tid];
        part[((ulong)row * NS + sp) * P + tid] = t;
    }
"""

_A_V4_SRC = _A_HEAD + """
    const uint H4 = H / 4;
    const uint P = M + 2;
    const uint CH4 = (H4 + NS - 1) / NS;
    uint h4_0 = sp * CH4;
    uint h4_1 = min(H4, h4_0 + CH4);
""" + _A_ACC + "//RES{" + _PC_LOAD + """//RES}
    for (uint h4 = h4_0 + tid; h4 < h4_1; h4 += TGA) {
        const uint h = h4 * 4;
        float4 v[HC];
//RES{
        {
            float4 ov = float4(*(const device vec<T, 4>*)(out0 + (ulong)row * H + h));
            float4 xv[HC];
            for (uint i = 0; i < HC; i++) xv[i] = float4(*(const device vec<T, 4>*)(x + (ulong)row * K + i * H + h));
            for (uint j = 0; j < HC; j++) {
                float4 r = p0[j] * ov;
                for (uint i = 0; i < HC; i++) r += c0[i * HC + j] * xv[i];
                vec<T, 4> rv = vec<T, 4>(hc_sat<T>(r));
                if (mb == 0) *(device vec<T, 4>*)(s + (ulong)row * K + j * H + h) = rv;
                v[j] = float4(rv);
            }
        }
//RES}
//NORES{
        for (uint j = 0; j < HC; j++) v[j] = float4(*(const device vec<T, 4>*)(x + (ulong)row * K + j * H + h));
//NORES}
        if (mb == 0) {
            for (uint j = 0; j < HC; j++) ss += dot(v[j], v[j]);
//COLA{
            {
                float4 y = float4(0.0f);
                for (uint j = 0; j < HC; j++) y += pw[j] * v[j];
                vec<T, 4> yr = vec<T, 4>(hc_sat<T>(y));
                *(device vec<T, 4>*)(y_raw + (ulong)row * H + h) = yr;
                float4 yf = float4(yr);
                ssy += dot(yf, yf);
            }
//COLA}
        }
        for (uint m = 0; m < MG; m++) {
            const ulong moff = (ulong)(m0 + m) * K + h;
            float a = acc[m];
            for (uint j = 0; j < HC; j++) {
                float4 fv = float4(*(const device vec<FNT, 4>*)(fn + moff + (ulong)j * H));
                a += dot(v[j], fv);
            }
            acc[m] = a;
        }
    }
    const ulong pbase = ((ulong)row * NS + sp) * P;
    for (uint m = 0; m < MG; m++) {
        float t = simd_sum(acc[m]);
        if (lane == 0) part[pbase + m0 + m] = t;
    }
    if (mb == 0) {
        float t0 = simd_sum(ss);
        float t1 = simd_sum(ssy);
        if (lane == 0) {
            part[pbase + M] = t0;
            part[pbase + M + 1] = t1;
        }
    }
"""

_B_SRC = """
    uint tg = threadgroup_position_in_grid.x;
    uint row = tg / NB;
    uint b = tg % NB;
""" + _IDS + """    const uint P = M + 2;
    const uint NE = HC * HC;
    const uint R = (NE + 31) / 32;
    threadgroup float g[M + 2];
    threadgroup float pw[HC];
    threadgroup float cb[HC * HC];
    threadgroup float red[TGB / 32];
    for (uint p = sg; p < P; p += TGB / 32) {                  // the NS partials of slot p: one simdgroup, parallel loads + simd_sum
        float t = 0.0f;
        for (uint q = lane; q < NS; q += 32) t += part[((ulong)row * NS + q) * P + p];
        t = simd_sum(t);
        if (lane == 0) g[p] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float fac;
    {
        float ms = g[M] / (float)K;
        fac = MODE_INSIDE ? rsqrt(ms + EPS) : 1.0f / (sqrt(ms) + EPS);
    }
    if (tid < HC) {
        float pv = 1.0f / (1.0f + exp(-(g[tid] * fac * sc[0] + bs[tid]))) + HCEPS;
        if (b == 0) {
            pre[row * HC + tid] = pv;
            post[row * HC + tid] = 1.0f / (1.0f + exp(-(g[HC + tid] * fac * sc[1] + bs[HC + tid]))) * MAG;
        }
//NOEXT{
        pw[tid] = pv;
//NOEXT}
//EXT{
        pw[tid] = pre_in[row * HC + tid];
//EXT}
    }
    if (b == 0) {                                              // softmax rows + Sinkhorn: ONE thread per comb entry (every thread of the group calls it: barriers inside)
        portable_hc_comb_core<HC, ITERS>(cb, g, fac, sc[2], bs, HCEPS, comb + (ulong)row * NE, tid);
    }
//COL{
    {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint NPL = (H + TGB - 1) / TGB;
        float yl[NPL];
        float ss = 0.0f;
        for (uint n = 0; n < NPL; n++) {
            uint h = tid + n * TGB;
            float y = 0.0f;
            if (h < H) {
                for (uint i = 0; i < HC; i++) y += pw[i] * (float)x[(ulong)row * K + i * H + h];
                y = (float)((T)hc_sat<T>(y));
            }
            yl[n] = y;
            ss += y * y;
        }
        float scl = 1.0f;""" + _NRM_RED + _NRM_STORE + """    }
//COL}
//YN{
    {                                                          // launch A collapsed the streams: scale its rounded rows by the norm factor of their summed squares
        float scl = 1.0f;
//NRM{
        scl = rsqrt(g[M + 1] / (float)H + NEPS);
//NRM}
        const uint CB = (H + NB - 1) / NB;
        uint e = min(H, (b + 1) * CB);
        for (uint h = b * CB + tid; h < e; h += TGB) {
            float y = (float)y_raw[(ulong)row * H + h];
//NRM{
            y = y * scl * (float)nw[h];
//NRM}
            y_out[(ulong)row * H + h] = (OT)y;
        }
    }
//YN}
"""

_RES_COL_NORM_SRC = """
    uint row = threadgroup_position_in_grid.x;
""" + _IDS + """    threadgroup float red[TGB / 32];
    float pw[HC];
    for (uint i = 0; i < HC; i++) pw[i] = pre_in[row * HC + i];""" + _PC_LOAD + """
    const uint NPL = (H + TGB - 1) / TGB;
    float yl[NPL];
    float ss = 0.0f;
    for (uint n = 0; n < NPL; n++) {
        uint h = tid + n * TGB;
        float y = 0.0f;
        if (h < H) {
            float ov = (float)out0[(ulong)row * H + h];
            float xv[HC];
            for (uint i = 0; i < HC; i++) xv[i] = (float)x[(ulong)row * K + i * H + h];
            for (uint j = 0; j < HC; j++) {
                float r = p0[j] * ov;
                for (uint i = 0; i < HC; i++) r += c0[i * HC + j] * xv[i];
                T rv = (T)hc_sat<T>(r);
                s[(ulong)row * K + j * H + h] = rv;
                y += pw[j] * (float)rv;
            }
            y = (float)((T)hc_sat<T>(y));
        }
        yl[n] = y;
        ss += y * y;
    }
    float scl = 1.0f;""" + _NRM_RED + _NRM_STORE

NAX_ROWS = 64                                               # gates alone, prompt chunk: the tensor-unit GEMM of ext/mlx/mhc_prefill


class _MetalOps(HF.SplitK):
    """graph.hc_fused kit: the kernel sources above, kernel construction, casts and launches"""
    widths = gate_widths = range(1, 9)
    src_a, src_a_v4, src_b, src_rc, header = _A_SRC, _A_V4_SRC, _B_SRC, _RES_COL_NORM_SRC, _SIMD_HDR

    def __init__(self):
        self.kernels = {}

    @cached_property
    def float32(self):
        return _mx().float32

    @cached_property
    def floats(self):
        return _mx().float16, _mx().bfloat16, _mx().float32

    def on(self, ts, collapse):
        mx = _mx()
        return mx.metal.is_available() and (collapse or mx.default_device() == mx.gpu)

    def cast(self, a, dtype):
        return a if a.dtype == dtype else a.astype(dtype)

    def broadcast_to(self, a, shape):
        return _mx().broadcast_to(a, shape)

    def header_b(self):
        from kyojin_core.ext.mlx import gpu_port_glue as GP              # gpu_port.h + portable_glue.h (portable_hc_comb_core)
        return GP.combined_header() + _SAT

    def kernel(self, name, inputs, outputs, source, header):
        return _mx().fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=source, header=header)

    def launch(self, kernel, inputs, outputs, template, threads, group):
        """outputs: (shape, dtype) per kernel output; one threadgroup dimension"""
        return kernel(inputs=inputs, output_shapes=[o[0] for o in outputs], output_dtypes=[o[1] for o in outputs], template=template,
                      grid=(threads, 1, 1), threadgroup=(group, 1, 1), stream=_mx().gpu)

    def mix(self, s, x2, fn, res, pre):
        mx = _mx()
        if not s.collapse and s.T >= NAX_ROWS and s.hc == 4 and s.K % 256 == 0 and x2.dtype in (mx.float16, mx.float32) and mx.default_device() == mx.gpu:
            from kyojin_core.ext.mlx import mhc_prefill as MP
            if MP.available():                                  # reads an fp16 copy of an fp32 stream; the rms factor is already in the mixes
                s.plan = None
                w = widened(get_ops("mlx"), fn, mx.float32)
                return MP.mixes(stream_cast(get_ops("mlx"), x2, "float16").reshape(1, s.T, s.hc, -1), w, s.eps, eps_mode=s.eps_mode)[0], None, None
        return super().mix(s, x2, fn, res, pre)

    def finalize(self, s, part, x2, y_raw, base, scale, pre, norm_w):
        if s.plan is not None:
            return super().finalize(s, part, x2, y_raw, base, scale, pre, norm_w)
        from kyojin_core.ext.mlx import mhc_prefill as MP
        return MP.sinkhorn(part, scale, base.reshape(-1), hc_eps=s.hc_eps, magnitude=s.magnitude, iters=s.iters)

    def identity_plan(self, s, fn):
        from kyojin_core.ext.mlx import fuse as F, hc_fuse_pf as PF
        if s.hc > 4 or s.H % 4:
            return None
        if s.T >= PF.ROWS_MIN and fn.dtype == self.float32:
            return "row"
        return "split" if s.T <= 16 and F.ENABLED else None

    def identity_row(self, s, x, fn, scale, base, norm):
        from kyojin_core.ext.mlx import hc_fuse_pf as PF
        cur, post = PF.pre(SimpleNamespace(hc=s.hc, fn=fn, scale=scale, base=base, eps=s.hc_eps, magnitude=s.magnitude, norm_eps=s.eps, post_eps=True), x[None])
        return post[0], _mx().fast.rms_norm(cur[0], norm, s.eps)

    def identity_mix(self, s, x, fn):
        from kyojin_core.ext.mlx import fuse as F
        return F.mixvec(x.reshape(s.T, s.K), fn, s.eps)

    def identity_finalize(self, s, part, x, scale, base, norm):
        from kyojin_core.ext.mlx import fuse as F
        fold = norm is not None and norm.shape == (s.H,) and norm.dtype == x.dtype
        cur, post = F.mhc_pre_identity(x, part, scale, base, s.hc_eps, s.magnitude, True, *((norm, s.eps) if fold else ()))
        return post, cur if fold or norm is None else _mx().fast.rms_norm(cur, norm, s.eps)


_OPS = _MetalOps()
hc_gates, hc_pre, hc_residual_pre = HF.bind(_OPS)


class MlxMhcFused(FusedHcBlocks):
    """MLX kernels behind graph.hc_fused.FusedHcBlocks: 2 Metal launches on GPU decode, single-launch res+collapse+norm on GPU prefill."""
    glue = _GG.LAUNCH

    def mhc_kit(self):
        return _OPS


BLOCKS = {"hc_pre_norm": "mlx_mhc_fused: split-K mix kernel + finalize (gates, Sinkhorn, collapse, rmsnorm), 2 launches | composite of the unfused blocks",
          "hc_residual_pre_norm": "mlx_mhc_fused: residual prologue in the split-K kernel + finalize, 2 launches | composite",
          "hc_pre_norm_ext": "mlx_mhc_fused: staggered pre_in variant (collapse with the caller's pre weights), 2 launches decode | composite",
          "hc_residual_pre_norm_ext": "mlx_mhc_fused: staggered residual+pre_in variant (collapse with the caller's pre weights), 2 launches decode / fused res+col+norm prefill"}
