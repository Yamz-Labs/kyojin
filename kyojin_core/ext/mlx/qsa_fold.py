# SPDX-License-Identifier: MIT
"""Single-launch QSA decode block fold for the fixed-shape indexer state.

At T=1 the indexer updates one ring row and writes one pooled block row: mean of the r ring rows, fp32 RMS norm,
(1 + k_norm), NeoX rope at the block's first position. The generic path builds that row with ~15 small ops
(take, mean, square, mean, add, rsqrt, mul, arange/power, ang, cos, sin, four rot muls, concat, slice_update).
This kernel computes the whole block row in one launch; the ring and block `slice_update`s still write the
state, and the ring rewrite equals the stock gather because R2 = r + KEEP_ROWS > r keeps the new row distinct
from the r-1 rows before it. Same math and precision as the stock fp32 path (ordered rows; reduction order in
the RMS differs only by fp32 associativity)."""
from __future__ import annotations

import mlx.core as mx

from . import kernels as KN

_EPS_CACHE: dict = {}


def _fold(name: str, src: str, outputs: str, head: list, pos, kw, inv, eps, r: int, r2: int, hd: int, rope_dim: int, grid: tuple, shapes: list):
    """One launch of a fold kernel (`head` = its ring and new-key arrays), or None to run the stock op chain (non-GPU / unsupported shape)."""
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()):
        return None
    if hd % 32 or hd > 1024 or rope_dim <= 0 or rope_dim % 2 or rope_dim > hd or r <= 1:
        return None
    e = float(eps)
    ea = _EPS_CACHE.get(e)
    if ea is None:
        ea = _EPS_CACHE[e] = mx.array([e], dtype=mx.float32)
    kern = KN._kern(None, name, f"{head[0][0]} kf {head[2]} kw inv eps_", outputs, src, "")
    return kern(inputs=[head[0][1], head[1], pos.astype(mx.int32), kw, inv, ea], template=[("HD", int(hd)), ("R", int(r)), ("R2", int(r2)), ("ROPE", int(rope_dim))],
                output_shapes=shapes, output_dtypes=[mx.float32] * len(shapes), grid=grid, threadgroup=(int(hd), 1, 1))


# shared tail of every fold kernel: mean of the r ring rows -> fp32 rms (mean_v / rms), then the NeoX rope + (1 + k_norm)
# store; OUT_D is the output element of lane d
_MEAN_RMS = r"""
    const float mean = acc / float(R);
    threadgroup float mean_v[HD];
    mean_v[d] = mean;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0.0f;
    for (int i = 0; i < HD; i++) { const float x = mean_v[i]; ss += x * x; }
    const float rms = metal::precise::rsqrt(ss / float(HD) + eps_[0]);
"""
_ROPE_STORE = r"""
    if (d < ROPE) {
        const int rhalf = ROPE / 2;
        const int j = (d < rhalf) ? d : d - rhalf;
        const float th = posf * inv[j];
        const float c = metal::precise::cos(th);
        const float s = metal::precise::sin(th);
        if (d < rhalf) {
            const float a = mean_v[d] * rms * kw[d];
            const float b = mean_v[d + rhalf] * rms * kw[d + rhalf];
            OUT_D = a * c - b * s;
        } else {
            const float a = mean_v[d - rhalf] * rms * kw[d - rhalf];
            const float b = mean_v[d] * rms * kw[d];
            OUT_D = b * c + a * s;
        }
    } else {
        OUT_D = mean * rms * kw[d];
    }
"""

_SRC = r"""
    const int d = int(thread_position_in_grid.x);
    const int p = pos[0];
    const float posf = float(p - R + 1);
    float acc = 0.0f;
    for (int i = 0; i < R; i++) {
        const int q = p - R + 1 + i;
        int slot = q % R2;
        if (slot < 0) slot += R2;
        const float v = (q == p) ? float(kf[d]) : float(tail[slot * HD + d]);
        acc += v;
    }
""" + _MEAN_RMS + _ROPE_STORE.replace("OUT_D", "out[d]")


def fold_kn(tail, kf, pos, kw, inv, eps, r, r2, hd, rope_dim):
    """One QSA fixed-state block-fold row at T=1: (r, hd fp32) ring + (1, hd) new key -> (1, hd) block key, or None."""
    out = _fold("kyojin_qsa_fold_kn", _SRC, "out", [("tail", tail), kf, "pos"], pos, kw, inv, eps, r, r2, hd, rope_dim, (int(hd), 1, 1), [(1, int(hd))])
    return None if out is None else out[0]


_SESS_SRC = r"""
    const int n = int(threadgroup_position_in_grid.y);
    const int d = int(thread_position_in_threadgroup.x);
    const int p = pos[n];
    const float posf = float(p - R + 1);
    const device float* t_in = tails + (n * R2) * HD;
    device float* t_out = new_tails + (n * R2) * HD;
    int new_slot = p % R2;
    if (new_slot < 0) new_slot += R2;
    const float kfv = float(kf[n * HD + d]);
    for (int s = 0; s < R2; ++s) {
        t_out[s * HD + d] = (s == new_slot) ? kfv : t_in[s * HD + d];
    }
    float acc = 0.0f;
    for (int i = 0; i < R; i++) {
        const int q = p - R + 1 + i;
        int slot = q % R2;
        if (slot < 0) slot += R2;
        const float v = (q == p) ? kfv : float(t_in[slot * HD + d]);
        acc += v;
    }
""" + _MEAN_RMS + "    device float* o = out + n * HD;" + _ROPE_STORE.replace("OUT_D", "o[d]")


def fold_kn_sessions(tails, kf, pos, kw, inv, eps, r, r2, hd, rope_dim):
    """N sessions' QSA block-fold + ring tail update in ONE Metal launch: tails [N, R2, hd], kf [N, hd], pos [N] -> (kn [N, hd], new_tails [N, R2, hd])."""
    N = int(kf.shape[0])
    out = _fold("kyojin_qsa_fold_kn_sess", _SESS_SRC, "out new_tails", [("tails", tails), kf, "pos"], pos, kw, inv, eps, r, r2, hd, rope_dim, (int(hd), N, 1),
                [(N, int(hd)), (N, int(r2), int(hd))])
    return None if out is None else (out[0], out[1])


_BATCH_SRC = r"""
    const int t = int(threadgroup_position_in_grid.x);
    const int d = int(thread_position_in_threadgroup.x);
    const int p0 = pos0[0];
    const int p = p0 + t;
    const float posf = float(p - R + 1);
    float acc = 0.0f;
    for (int i = 0; i < R; i++) {
        const int q = p - R + 1 + i;
        float v;
        if (q >= p0) {
            v = float(kf[(q - p0) * HD + d]);
        } else {
            int slot = q % R2;
            if (slot < 0) slot += R2;
            v = float(tail[slot * HD + d]);
        }
        acc += v;
    }
""" + _MEAN_RMS + _ROPE_STORE.replace("OUT_D", "out[t * HD + d]")


def fold_kn_batch(tail, kf, pos0, kw, inv, eps, r, r2, hd, rope_dim, T):
    """T-token (2..8) QSA fixed-state block-fold rows in one launch: tail is pre-batch ring, kf [T, hd] are the new
    keys at consecutive positions pos0..pos0+T-1. Safe because r2 = r + 8 and T <= 8 keep the r-1 pre-batch ring
    slots a fold reads from being overwritten inside the batch."""
    if T < 2 or T > 8:
        return None
    out = _fold("kyojin_qsa_fold_kn_batch", _BATCH_SRC, "out", [("tail", tail), mx.contiguous(kf), "pos0"], pos0, kw, inv, eps, r, r2, hd, rope_dim,
                (int(T) * int(hd), 1, 1), [(int(T), int(hd))])
    return None if out is None else out[0]
