# SPDX-License-Identifier: MIT
"""The scalar blocks of the recurrent kernels (GDN step and prompt rows, KDA step), written once: conv output -> SiLU, q / k norm, decay, gated norm.
The chunked NAX scans (linattn_delta, kda_nax) take their MLX steel headers from `nax_header`: read from the installed package, not vendored.
Every rounding site is the stock graph's (`(T)` = one rounding to the stream dtype); `fp contract(off)` keeps the sums as written."""

import functools
import os
import re

import mlx.core as mx

HEADER = r"""#pragma METAL fp contract(off)
inline float ky_sig(float x) {                                   // mx.sigmoid in fp32
    const float e = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return x < 0.0f ? e : 1.0f - e;
}
template <typename T> inline float ky_silu(float acc) {          // conv -> T, sigmoid -> T, product -> T
    const float cv = (float)(T)acc;
    return (float)(T)(cv * (float)(T)ky_sig(cv));
}
inline float ky_rinv(thread const float* x, float eps) {         // rms_norm factor of 128 channels: one simdgroup, 4 per lane
    float ss = 0.0f;
    for (int i = 0; i < 4; i++) ss += x[i] * x[i];
    return metal::precise::rsqrt(simd_sum(ss) / 128.0f + eps);
}
template <typename T> inline void ky_qk_norm(thread float* x, float eps, float scale) {    // rms_norm -> T, then * scale -> T
    const float r = ky_rinv(x, eps);
    const float sc = (float)(T)scale;
    for (int i = 0; i < 4; i++) x[i] = (float)(T)(sc * (float)(T)(x[i] * r));
}
template <typename T, typename W> inline float ky_conv_silu(const device W* w, float x0, float x1, float x2, float x3) {    // 4 causal taps (stored type W) summed in order, SiLU rounded to T
    float acc = (float)w[0] * x0;
    acc += (float)w[1] * x1; acc += (float)w[2] * x2; acc += (float)w[3] * x3;
    return ky_silu<T>(acc);
}
template <typename T> inline float ky_gate_norm(float x, float nrm, float w, float gt, bool sig) {    // T(w * (x * nrm)) * (sigmoid(gt) | T(silu(gt)))
    const float o = (float)(T)(w * (x * nrm));
    const float sg = ky_sig(gt);
    return (sig ? sg : (float)(T)(gt * sg)) * o;
}
template <typename T> inline float ky_gdn_decay(float a, float dtb, float alog, bool f32) {    // exp(-exp(A_log) * softplus(a + dt_bias)); f32: no rounding to T
    float xs = a + dtb;
    if (!f32) xs = (float)(T)xs;
    float sp = metal::max(xs, 0.0f) + metal::precise::log(1.0f + metal::precise::exp(-metal::abs(xs)));
    if (!f32) sp = (float)(T)sp;
    return metal::precise::exp(-metal::precise::exp(alog) * sp);
}
"""

_INC = os.path.join(os.path.dirname(mx.__file__), "include", "mlx", "backend", "metal", "kernels")

def _read(rel):
    t = open(os.path.join(_INC, rel)).read()
    t = re.sub(r'^\s*#\s*include\s+"mlx/[^"]*"\s*$', "", t, flags=re.M)
    return t.replace("#pragma once", "")

def norefs(t):
    """decltype(x)::member also works when x is an array element (a reference type)."""
    return re.sub(r"decltype\((\w+)\)::", r"metal::remove_reference_t<decltype(\1)>::", t)

@functools.lru_cache(maxsize=None)
def nax_header():
    h = "\n".join(_read(f) for f in ("steel/defines.h", "steel/utils/type_traits.h", "steel/utils/integral_constant.h", "steel/gemm/nax.h", "gated_delta_nax_ops.h"))
    h = norefs(h)
    return "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp;\nusing namespace mpp::tensor_ops;\n" + h
