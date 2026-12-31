# SPDX-License-Identifier: MIT
"""DS4.1 mHC mix coefficients for prompt rows: mixes = rms_norm(h.flatten(-2)) @ hc_fn.T of every token, then the Sinkhorn split.

The stock `hc_mix_coeffs` casts the [T, 4 * D] fp16 residual stream to fp32, normalises it and runs an fp32 matmul against a 24-row weight (4 passes over
T * 4 * D * 4 bytes: 9.5 ms per call at T = 2048, two calls per block). Here one NAX kernel reads the fp16 stream once: the 24 dot products on the tensor units
with the weight split in two fp16 halves (hi + lo / 4096, 22 bits, two accumulators: the fp32 product of an fp16 input with the fp32 weight to 1e-7), K split over the 4 simdgroups of
a threadgroup; a second small kernel gives the row scales rsqrt(mean(h^2) + eps) in fp32. The Sinkhorn split is the stock kernel."""
from __future__ import annotations

import functools

import mlx.core as mx
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.weight_cache import per_weight, split16
from .modeldesc import KERNEL as KG

from . import metal_nax as NX
from . import kernels as KN

MIN_ROWS = 64

_GEMM = r"""
    const uint sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
    const uint M = params[0], K = params[1];
    const uint mg = threadgroup_position_in_grid.y * 32;
    threadgroup float part[4 * 32 * 32];
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA((device half*)x, dextents<int32_t, 2>(int(K), int(M)));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH((device half*)whi, dextents<int32_t, 2>(int(K), 32));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tL((device half*)wlo, dextents<int32_t, 2>(int(K), 32));
    auto sA0 = tA.slice(0, int(mg)); auto sH0 = tH.slice(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sH0), float>();
    auto cL = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sH0), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) { cT[i] = 0.0f; cL[i] = 0.0f; }
    const uint kq = K / 4;
    for (uint k = sg * kq; k < (sg + 1) * kq; k += 64) {
        auto sA = tA.slice(int(k), int(mg));
        auto sH = tH.slice(int(k), 0);
        auto sL = tL.slice(int(k), 0);
        op.run(sA, sH, cT);
        op.run(sA, sL, cL);
    }
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
        const auto ix = cT.get_multidimensional_index(i);
        part[sg * 1024 + uint(ix[1]) * 32 + uint(ix[0])] = cT[i] + cL[i] * (1.0f / 4096.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 32 * 24; e += 128) {
        const uint r = e / 24, n = e % 24;
        if (mg + r < M) {
            const uint o = r * 32 + n;
            mixes[ulong(mg + r) * 24 + n] = (part[o] + part[1024 + o] + part[2048 + o] + part[3072 + o]) * rs[mg + r];
        }
    }
"""

# flag mix_rs: the row scales come out of the GEMM kernel itself. Each lane of a simdgroup sums the squares of
# one row of the [32, 64] tile its tensor op just read (cache-hot), the 4 simdgroups' K quarters add up in threadgroup memory: one pass over the stream
# instead of two (a separate row-scale kernel would re-read all T * 4 * D halves). Not bitwise a 2-kernel form: the sum of squares adds in another order (~2e-7 rel).

_GEMM_RS = (_GEMM
            .replace("threadgroup float part[4 * 32 * 32];", "threadgroup float part[4 * 32 * 32];\n    threadgroup float ssp[4 * 32];\n"
                     "    const uint lane = thread_index_in_simdgroup;\n    float ss = 0.0f;")
            .replace("        op.run(sA, sL, cL);\n    }", """        op.run(sA, sL, cL);
        if (mg + lane < M) {
            const device half4* rp = (const device half4*)(x + ulong(mg + lane) * K + k);
            for (uint j = 0; j < 16; ++j) { const float4 v = float4(rp[j]); ss += dot(v, v); }
        }
    }
    ssp[sg * 32 + lane] = ss;""")
            .replace("* rs[mg + r];", "* RSCALE;"))
_SSQ = "((ssp[r] + ssp[32 + r] + ssp[64 + r] + ssp[96 + r]) / float(K))"
assert _GEMM_RS.count("ssp[sg * 32 + lane]") == 1 and _GEMM_RS.count("RSCALE") == 1


@functools.lru_cache(maxsize=None)
def _kernel_rs(eps: float, eps_mode: str = "inside"):
    e = repr(float(eps)) + "f"
    rsc = f"metal::precise::rsqrt({_SSQ} + {e})" if eps_mode == "inside" else f"(1.0f / (metal::precise::sqrt({_SSQ}) + {e}))"    
    src = _GEMM_RS.replace("RSCALE", rsc)
    return KN._kern(None, f"kyojin_mix_gemm_rs_{eps_mode}_{float(eps):g}".replace(".", "p").replace("-", "m"), "x whi wlo params", "mixes", src, NX.HEADER_NAX)


_split: dict = {}               # weight -> (hi, lo) padded to 32 rows


def split_weight(fn: mx.array):
    o = get_ops("mlx")
    return per_weight(o, _split, fn, "hi_lo", lambda: split16(o, mx.pad(fn.astype(mx.float32), ((0, 32 - fn.shape[0]), (0, 0))), 4096.0))     # 1 / 4096 in the kernel


def available() -> bool:
    return NX.site_on("auto")           # on when the GPU has neural accelerators


def mixes(x: mx.array, hc_fn: mx.array, norm_eps: float, eps_mode: str = "inside") -> mx.array:
    """x [1, T, 4, D] fp16, hc_fn [24, 4 * D] fp32 -> [1, T, 24] fp32 = rms_norm(x.flatten(-2)) @ hc_fn.T."""
    _, T, H, D = x.shape
    K = H * D
    hi, lo = split_weight(hc_fn)
    p = mx.array([T, K], dtype=mx.uint32)
    xf = x.reshape(T, K)
    return _kernel_rs(norm_eps, eps_mode)(inputs=[xf, hi, lo, p], grid=(128, -(-T // 32), 1), threadgroup=(128, 1, 1), output_shapes=[(T, 24)],
                                          output_dtypes=[mx.float32])[0].reshape(1, T, 24)


_SINK = r"""
    // one simdgroup per row; lane l < 4 holds row l of comb (float4). Same formulas and order as the op chain of MlxHcMoeOps.hc_gates:
    // pre = sigmoid(m[:4] s0 + b) + eps, post = MAG sigmoid(m[4:8] s1 + b), comb = softmax(m[8:].reshape(4, 4) s2 + b) + eps, column-normalised,
    // then ITERS - 1 rounds of row / column normalisation (each + eps in the denominator).
    const uint lane = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.x;
    const bool act = lane < 4u;
    const uint l = metal::min(lane, 3u);
    const device float* m = mixes + ulong(row) * 24u;
    const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
    if (act) {
        pre[row * 4u + l] = 1.0f / (1.0f + metal::precise::exp(-(m[l] * s0 + base[l]))) + HC_EPS;
        post[row * 4u + l] = MAG * (1.0f / (1.0f + metal::precise::exp(-(m[4u + l] * s1 + base[4u + l]))));
    }
    const uint o = 8u + l * 4u;
    float4 v = float4(m[o], m[o + 1u], m[o + 2u], m[o + 3u]) * s2 + float4(base[o], base[o + 1u], base[o + 2u], base[o + 3u]);
    const float mxv = metal::max(metal::max(v.x, v.y), metal::max(v.z, v.w));
    float4 e = float4(metal::precise::exp(v.x - mxv), metal::precise::exp(v.y - mxv), metal::precise::exp(v.z - mxv), metal::precise::exp(v.w - mxv));
    float4 r = e / (e.x + e.y + e.z + e.w) + HC_EPS;
    r = act ? r : float4(0.0f);
    r = r / (float4(simd_sum(r.x), simd_sum(r.y), simd_sum(r.z), simd_sum(r.w)) + HC_EPS);
    for (int it = 1; it < ITERS; ++it) {
        r = r / ((r.x + r.y + r.z + r.w) + HC_EPS);
        r = act ? r : float4(0.0f);
        r = r / (float4(simd_sum(r.x), simd_sum(r.y), simd_sum(r.z), simd_sum(r.w)) + HC_EPS);
    }
    if (act) {
        device float* c = comb + ulong(row) * 16u + l * 4u;
        c[0] = r.x; c[1] = r.y; c[2] = r.z; c[3] = r.w;
    }
"""


@functools.lru_cache(maxsize=None)
def _sink_kernel(hc_eps: float, magnitude: float):
    src = _SINK.replace("HC_EPS", repr(float(hc_eps)) + "f").replace("MAG", repr(float(magnitude)) + "f")
    return KN._kern(None, "kyojin_hc_sink4", "mixes scale base", "pre post comb", src, "", ensure_row_contiguous=True)


def sinkhorn(mixes2: mx.array, scale3: mx.array, base: mx.array, *, hc_eps: float, magnitude: float, iters: int):
    """mixes [T, 24] fp32, scale3 [3] fp32 (s0, s1, s2), base [24] fp32 -> pre [T, 4], post [T, 4], comb [T, 4, 4] fp32 in one launch (hc = 4)."""
    T = mixes2.shape[0]
    return _sink_kernel(float(hc_eps), float(magnitude))(
        inputs=[mixes2, scale3, base], template=[("ITERS", int(iters))], grid=(T * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(T, 4), (T, 4), (T, 4, 4)], output_dtypes=[mx.float32] * 3)


def supported(x: mx.array, hc_fn: mx.array, hc_mult: int) -> bool:
    return (x.ndim == 4 and x.shape[0] == 1 and x.shape[1] >= MIN_ROWS and x.shape[2] == KG.HC and hc_mult == KG.HC and x.dtype == mx.float16 and hc_fn.dtype == mx.float32
            and hc_fn.shape == (KG.MIXES, KG.HC * x.shape[3]) and (KG.HC * x.shape[3]) % 256 == 0 and available())
