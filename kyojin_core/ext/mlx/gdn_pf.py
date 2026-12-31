# SPDX-License-Identifier: MIT
"""Fused GDN prefill block (B = 1, S >= MIN_T rows, conv kernel 4, head dim 128): conv1d + silu + split + L2-normalize of q / k + beta = sigmoid(b) +
g = exp(-exp(A_log) * softplus(a + dt_bias)) in ONE launch over [rows, channel groups] (stock: concat of the conv state, depthwise conv, silu, split, 2 rms_norm, 2 scalar
multiplies, g / beta prep = ~12 passes over [S, 8192]); the recurrence runs on mx.fast.gated_delta_update (chunked, same fp32 state layout) and the gated output norm is
one launch for bf16 / fp16 or fp32 norm weights. On a neural-accelerator GPU the recurrence core is linattn_delta (chunked NAX scan with fp32 g / beta: mx.fast.gated_delta_update casts them to bf16, which costs 8x the
logit KL of a chunk-size change on real text); elsewhere the step-wise mlx_lm kernel. Roundings of the stock graph are mirrored (conv -> T, silu -> T, rms_norm -> T, scalar multiply -> T).
Everything else (decode, masks, other shapes) goes to the stock call. MIN_T (64) is the minimum rows."""

import mlx.core as mx

from . import gdn_kda_src as REC
from .gdn_fuse import _e
from . import kernels as KN

MIN_T = 64
CORE = "auto"        # auto = chunk on a neural-accelerator GPU, else step; chunk = linattn_delta (WY prep + threadgroup-staged scan); step = the mlx_lm step kernel
NORM = True
_PRE = """
    uint gi = threadgroup_position_in_grid.x;
    uint t = threadgroup_position_in_grid.y;
    uint l = thread_index_in_simdgroup;
    if (gi < NH) {
        uint c0 = gi * 128 + 4 * l;
        float y[4];
        for (int i = 0; i < 4; i++) {
            uint c = c0 + i;
            float x[4];
            for (int j = 0; j < 4; j++) { uint r = t + j; x[j] = (r < 3) ? (float)cs[r * C + c] : (float)qkv[(r - 3) * qkv_strides[1] + c]; }
            y[i] = ky_conv_silu<T>(w + c * 4, x[0], x[1], x[2], x[3]);
            if (t + 3 >= S) cn[(t + 3 - S) * C + c] = qkv[t * qkv_strides[1] + c];
            if (t == 0 && S < 3) for (uint k2 = 0; k2 < 3 - S; k2++) cn[k2 * C + c] = cs[(k2 + S) * C + c];       // decode / short chunks: the older conv-state rows shift down
        }
        if (gi < 2 * HK) {
            ky_qk_norm<T>(y, eps[0], gi < HK ? 0.0078125f : 0.08838834764831845f);
        }
        for (int i = 0; i < 4; i++) {
            if (gi < HK) q[t * HK * 128 + c0 + i] = (T)y[i];
            else if (gi < 2 * HK) k[t * HK * 128 + c0 - HK * 128 + i] = (T)y[i];
            else v[t * HV * 128 + c0 - 2 * HK * 128 + i] = (T)y[i];
        }
    } else {
        for (uint h = l; h < HV; h += 32) {
            float bb = (float)bv[t * bv_strides[1] + h];
            beta[t * HV + h] = (T)ky_sig(bb);
            g[t * HV + h] = ky_gdn_decay<T>((float)av[t * av_strides[1] + h], (float)dtb[h], Al[h], false);
        }
    }
"""
_NORM = """
    uint row = thread_position_in_grid.y;
    uint l = thread_index_in_simdgroup;
    const device T* hp = h + row * 128 + 4 * l;
    const device T* zp = z + (row / HV) * z_strides[1] + (row % HV) * 128 + 4 * l;          // z may be a column slice of a grouped projection output (one sequence)
    float xs[4];
    for (int i = 0; i < 4; i++) xs[i] = (float)hp[i];
    float nrm = ky_rinv(xs, eps[0]);
    for (int i = 0; i < 4; i++) {
        out[row * 128 + 4 * l + i] = (T)ky_gate_norm<T>(xs[i], nrm, (float)w[4 * l + i], (float)zp[i], SIG);
    }
"""
def pre(qkv, cs, w, a, b, A_log, dt_bias, hk, hv):
    """qkv [1,S,C], cs [1,3,C], w [C,4,1], a / b [1,S,hv] -> q [1,S,hk,128], k, v [1,S,hv,128], conv state [1,3,C], g [1,S,hv] f32, beta [1,S,hv]."""
    kern = KN._kern(None, "kyojin_gdn_pf_pre", "qkv cs w av bv Al dtb eps", "q k v cn g beta", _PRE, REC.HEADER, ensure_row_contiguous=False)
    S, C = qkv.shape[1], qkv.shape[-1]
    T = qkv.dtype
    nh = 2 * hk + hv
    return kern(inputs=[qkv, cs, w, a, b, A_log, dt_bias, _e(1e-6 / 128.0)], template=[("T", T), ("C", C), ("S", S), ("HK", hk), ("HV", hv), ("NH", nh)],
                     grid=((nh + 1) * 32, S, 1), threadgroup=(32, 1, 1),
                     output_shapes=[(1, S, hk, 128), (1, S, hk, 128), (1, S, hv, 128), (1, 3, C), (1, S, hv), (1, S, hv)],
                     output_dtypes=[T, T, T, T, mx.float32, T])


def gated_norm(h, gate, weight, eps, sigmoid_gate=False):
    """Gated RMS norm of the recurrence output."""
    sig = 1 if sigmoid_gate else 0
    kern = KN._kern(None, "kyojin_gdn_pf_norm", "h z w eps", "out", _NORM, REC.HEADER, ensure_row_contiguous=False)
    if gate.ndim != 4 or gate.shape[0] != 1:                 # the kernel reads the gate through its sequence stride: one sequence [1, S, HV, 128] (a column slice is read in place)
        gate = mx.contiguous(gate.reshape(1, -1, *gate.shape[-2:]))
    return kern(inputs=[h, gate, weight, _e(eps)], template=[("T", h.dtype), ("HV", gate.shape[-2]), ("SIG", sig)], grid=(32, h.size // 128, 1), threadgroup=(32, 1, 1),
                      output_shapes=[h.shape], output_dtypes=[h.dtype])[0]
