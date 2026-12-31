"""Fused compressor-state update of the sliding-window + pool attention (mlx_swa_pool.MlxSwaPool._small) for decode / verify rows, ONE Metal launch.

The op-by-op path (copies of the ratio buffers, two scatters, the per-block entry: softmax over the ratio rows, rms_norm, interleaved rope, slice_update of
the pool) is ~15 dependent launches per layer, ~110 us/layer on M5 Ultra for a few hundred KB of traffic (launch latency). This kernel computes the same
values in one launch:

  rows t < T at positions p0 + t: idx_t = (p0 + t) % R, blk_t = (p0 + t) // R  (T <= R, so the idx_t are distinct and at most 2 blocks are touched)
  for B in the touched blocks: kB[r] = kvc[t] if (idx_t == r and blk_t == B) else pk[r] (same for sB / sc / ps)
      e[d] = sum_r kB[r, d] * softmax_r(sB[r, d] + ape[r, d])            (fp32, max-subtracted)
      e    = rms_norm(e) * nrm ; e = rope(e, row min(B * R, cap - 1))      (interleaved pairs of the last rd dims)
      pool[B] = e                                                         (rows B >= P are dropped)
  pk[idx_t] = kvc[t], ps[idx_t] = sc[t]

Outputs are new arrays (Metal kernels do not alias their inputs): the unchanged rows are copied by extra threadgroups, in parallel with the two entry
threadgroups. Generic for any model whose graph uses attn_swa_pool with ratio > 0 (the compressed pool), not tied to a model name.
On by default on the Metal GPU."""
from __future__ import annotations


_K = {}
COPY_GROUPS = 32

_SRC = """
    const uint d = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.y;
    const int p0 = pos0[0];
    if (g >= 2) {                                   // copy threadgroups: pk / ps with the new rows, pool without the rows the entry groups write
        int b0 = p0 / R, b1 = (p0 + T - 1) / R;
        for (uint row = g - 2; row < 2 * R + P; row += NG - 2) {
            if (row < R) {
                float v = pk[row * HD + d];
                for (int t = 0; t < T; ++t) if ((p0 + t) % R == (int)row) v = kvc[t * HD + d];
                npk[row * HD + d] = v;
            } else if (row < 2 * R) {
                uint r = row - R;
                float v = ps[r * HD + d];
                for (int t = 0; t < T; ++t) if ((p0 + t) % R == (int)r) v = sc[t * HD + d];
                nps[r * HD + d] = v;
            } else {
                uint b = row - 2 * R;
                if ((int)b != b0 && (int)b != b1) npool[b * HD + d] = pool[b * HD + d];
            }
        }
        return;
    }
    const int B = (g == 0) ? p0 / R : (p0 + T - 1) / R;
    if (g == 1 && B == p0 / R) return;              // one block touched: group 1 idle
    // softmax over the R rows of column d (rows of block B replaced by the new ones)
    float m = -INFINITY;
    for (int r = 0; r < R; ++r) {
        float s = ps[r * HD + d];
        for (int t = 0; t < T; ++t) if ((p0 + t) % R == r && (p0 + t) / R == B) s = sc[t * HD + d];
        m = max(m, s + ape[r * HD + d]);
    }
    float den = 0.0f, num = 0.0f;
    for (int r = 0; r < R; ++r) {
        float s = ps[r * HD + d], k = pk[r * HD + d];
        for (int t = 0; t < T; ++t) if ((p0 + t) % R == r && (p0 + t) / R == B) { s = sc[t * HD + d]; k = kvc[t * HD + d]; }
        float w = metal::precise::exp(s + ape[r * HD + d] - m);
        den += w; num += k * w;
    }
    float e = num / den;
    // rms_norm over the HD columns (threadgroup reduction)
    threadgroup float red[32];
    threadgroup float row_v[HD];
    float sq = simd_sum(e * e);
    if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < HD / 32; ++i) tot += red[i];
    e = e * metal::precise::rsqrt(tot / (float)HD + epsv[0]) * nrm[d];
    row_v[d] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // interleaved rope on the last RD dims at row min(B * R, CAP - 1)
    if (d >= HD - RD) {
        int c = min(B * R, CAP - 1);
        uint j = (d - (HD - RD)) / 2;
        float cs = cosb[c * (RD / 2) + j], sn = sinb[c * (RD / 2) + j];
        uint base = HD - RD + 2 * j;
        float a = row_v[base], b = row_v[base + 1];
        e = ((d - (HD - RD)) % 2 == 0) ? (a * cs - b * sn) : (a * sn + b * cs);
    }
    if (B < P) npool[B * HD + d] = e;
"""


from kyojin_core.backends.common import make_metal_gpu_flag, swa_comp_supported as supported


def _mx():
    import mlx.core as mx
    return mx


enabled = make_metal_gpu_flag(_mx)


def _kernel():
    import mlx.core as mx
    if "k" not in _K:
        _K["k"] = mx.fast.metal_kernel(name="swa_comp_update", input_names=["kvc", "sc", "pos0", "pk", "ps", "pool", "ape", "nrm", "cosb", "sinb", "epsv"],
                                       output_names=["npk", "nps", "npool"], source=_SRC)
    return _K["k"]



def update(kvc, sc, pos, pk, ps, pool, ape, nrm, cos, sin, *, eps, rope_dim):
    """-> (pk, ps, pool) after the T rows kvc / sc [T, hd] fp32 at positions pos[0] .. pos[0] + T - 1 (contiguous, as in _small)."""
    import mlx.core as mx
    T, hd = kvc.shape
    R, P, cap = pk.shape[0], pool.shape[0], cos.shape[0]
    f32 = mx.float32
    out = _kernel()(inputs=[kvc.astype(f32), sc.astype(f32), pos[:1].astype(mx.int32), pk, ps, pool, ape.astype(f32), nrm.astype(f32), cos, sin, mx.array([eps], dtype=f32)],
                    template=[("T", T), ("R", R), ("P", P), ("HD", hd), ("RD", rope_dim), ("CAP", cap), ("NG", 2 + COPY_GROUPS)],
                    grid=(hd, 2 + COPY_GROUPS, 1), threadgroup=(hd, 1, 1),
                    output_shapes=[pk.shape, ps.shape, pool.shape], output_dtypes=[f32, f32, f32])
    return out[0], out[1], out[2]
