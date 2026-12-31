# SPDX-License-Identifier: MIT
"""linattn_delta: chunked delta-rule scan for linear attention prefill on the Mac neural accelerator (NAX), scalar-gate form (GDN: Qwen3-Next / Qwen3.5 /
Qwen3.6 linear-attention layers). Maths and association of MLX's gated_delta_update_nax.h (16-row chunks, fp32 state master, fp32 g / beta, relaxed-fp32 MMAs);
the work is laid out for throughput instead of one simdgroup per 16 value rows re-reading every chunk from L2:
  prep   one simdgroup per (chunk, head), ALL chunks in parallel: gamma = inclusive prefix of log g over the chunk,
         Tinv_s = e^gamma (I + A0)^-1 e^-gamma with A0[i][j] = beta_i (k_i . k_j) (i > j; Horner, A0^16 = 0; inverting the decayed system
         directly doubled the state error on real layers) and QK[i][j] = (q_i . k_j) e^(gamma_i - gamma_j)
         (i >= j), fp32 [B, n, H, 16, 16] each, gamma [B, n, H, 16].
  scan   one threadgroup per (head, DVT value slices of 16 rows) x P simdgroups splitting the dk contraction, serial over chunks:
         delta = Tinv_s (beta V - e^gamma beta K S^T) ; y = e^gamma (Q S^T) + QK delta ; S <- e^gamma_last S + delta^T (K e^(gamma_last - gamma)).
         DVT > 1: each chunk's Q / K / Tinv_s / QK / gamma / beta is staged once in threadgroup memory (next chunk prefetched into registers). DVT = 1: every
         simdgroup reads its own columns straight into the tiles, no staging, same bits. The P partial products of K S^T and Q S^T are reduced together through
         threadgroup memory: one barrier a chunk, three with staging.
         Without staging the reads of a chunk are 40 % of its time: whole vectors of four (x0.90); issued one chunk ahead they spill registers (x1.4 to x2.5).
Tinv_s multiplies the small residual (beta V - prediction), because the WY form U - W S^T (Tinv folded into U and W) cancels two large terms in
relaxed fp32 and lost ~10x accuracy on real Qwen3.6 layers (fast gates + correlated keys). State error on a captured Qwen3.6 layer vs fp32:
2.0e-4 (MLX's one-simdgroup-per-16-rows layout: 1.9e-4).
Measured: tools/bench_linattn_delta_mac.py (synthetic, warm, M5 Ultra)."""
import functools

import mlx.core as mx

from .gdn_kda_src import nax_header, norefs
from . import kernels as KN
from .tuning import gpu_cores

# P = 4 / DVT = 2 is 1.35x faster on Q27 (2.36 -> 1.78 ms) and 1.57x on Q35 (2.30 -> 1.46 ms) and closer to fp32 (logit KL vs fp32 1.8e-3 vs
# 2.6e-3 for MLX's layout); P = 1 / DVT = 8 is bitwise equal to MLX's layout (V1's core).
P = 4            # simdgroups splitting the dk contraction of a 16-row value slice (1, 2, 4)
DVT = 2        # 16-row value slices per threadgroup (1, 2, 4, 8)
DIRECT_PER_CORE = 4      # up to that many value slices per GPU core: one per threadgroup, operands read without staging. 64 cores, scan alone, 2048 rows, against two
                         # staged slices: 96 slices x0.81, 128 x0.90, 192 x0.84, 256 x0.96, 384 x1.10 (the slices of a head then share one read of its rows)
TG_BYTES = 32768         # threadgroup memory of the device


def tg_bytes(dk, p, dvt, size=2) -> int:
    """the staged panels (dvt > 1), the gates, the two reductions (twice for dvt = 1: buffers in turn)"""
    return (2 * 16 * (dk + 8) * size + 512 * 4 if dvt > 1 else 0) + 32 * 4 + (2 * max(dvt, 2) * p * 256 * 4 if p > 1 else 4)


def split(dk, dvt=DVT) -> int:
    """simdgroups sharing the dk contraction: the most (up to P) that get whole 32-column tiles each, the staged panels within threadgroup memory; 0 = none"""
    return next((p for p in (4, 2, 1) if p <= P and dk > 0 and dk % (32 * p) == 0 and tg_bytes(dk, p, dvt) <= TG_BYTES), 0)


def whole(dv, dvt=DVT) -> bool:
    """value widths the scan runs as they are: whole threadgroups of 16-row slices"""
    return dv > 0 and dv % (16 * dvt) == 0


def slices(hv, dv, dk) -> int:
    """value slices per threadgroup for hv heads of width dv: one while they are few, or when the staged panels would leave room for fewer simdgroups"""
    return 1 if hv * dv <= 16 * DIRECT_PER_CORE * gpu_cores() or split(dk, 1) > split(dk, DVT) else DVT


_COMMON = r"""
  constexpr int C = 16;
  auto n = thread_position_in_grid.z;
  auto b_idx = n / Hv;
  auto hv_idx = n % Hv;
  auto hk_idx = hv_idx / (Hv / Hk);
  const ushort simd_lane_id = __metal_get_thread_index_in_simdgroup(ushort());
  const short qid = simd_lane_id >> 2;
  const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3));         // the lane's two fragment rows: fm, fm + 8
  const short fm1 = fm + mlx::steel::BaseNAXFrag::kElemRowsJump;
  const int nchunk = (T + C - 1) / C;
"""

_PREP = _COMMON + r"""
  const int chunk = thread_position_in_grid.y;
  const int t0 = chunk * C;
  const short valid = short(min(C, T - t0));
  auto g_ = g + (b_idx * T + t0) * Hv;
  auto q_ = q + (b_idx * T + t0) * Hk * Dk + hk_idx * Dk;             // NH == 1 only
  auto k_ = k + (b_idx * T + t0) * Hk * Dk + hk_idx * Dk;
  auto beta_ = beta + (b_idx * T + t0) * Hv;
  const int o_ = (b_idx * nchunk + chunk) * Hv + hv_idx;
  threadgroup float gamma[C];
  float gv = (simd_lane_id < uint(valid)) ? metal::fast::log(metal::max(float(g_[simd_lane_id * Hv + hv_idx]), 1e-6)) : 0.0f;
  float pre = simd_prefix_inclusive_sum(gv);
  if (simd_lane_id < uint(C)) { gamma[simd_lane_id] = pre; gam[o_ * C + simd_lane_id] = pre; }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float bt[2];
  bt[0] = (fm < valid) ? beta_[fm * Hv + hv_idx] : 0.0f;
  bt[1] = (fm1 < valid) ? beta_[fm1 * Hv + hv_idx] : 0.0f;

  mlx::steel::NAXTile<float, 1, 1> KK_tile, QK_tile, Tinv_tile, A_tile, I_tile, TMP_tile;
  STEEL_PRAGMA_UNROLL
  for (short _i = 0; _i < decltype(I_tile)::kElemsPerFrag; _i++) {
    const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i);
    AT_NAX(I_tile, _i) = (_c.x == _c.y) ? 1.0f : 0.0f;
  }
  KK_tile.clear();
  QK_tile.clear();
  for (int kk = 0; kk < Dk; kk += 32) {
    mlx::steel::NAXTile<InT, 1, 2> Qb, Kb;
    if (valid < C) { Kb.load_rows(k_ + kk, Hk * Dk, valid); } else { Kb.load(k_ + kk, Hk * Dk); }
    if constexpr (NH > 1) {                                           // one query per NH steps, on the last: the other rows are zero
      STEEL_PRAGMA_UNROLL
      for (short _j = 0; _j < 2; _j++) {
        STEEL_PRAGMA_UNROLL
        for (short _i = 0; _i < mlx::steel::BaseNAXFrag::kElemsPerFrag; _i++) {
          const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i);
          const int s = t0 + _c.y;
          Qb.frag_at(0, _j)[_i] = (_c.y < valid && s % NH == NH - 1) ? q[((b_idx * (T / NH) + s / NH) * Hk + hk_idx) * Dk + kk + _j * 16 + _c.x] : InT(0);
        }
      }
    } else if (valid < C) { Qb.load_rows(q_ + kk, Hk * Dk, valid); } else { Qb.load(q_ + kk, Hk * Dk); }
    MMA16x16x32(KK_tile, 0, Kb, false, 0, Kb, true, 0);
    MMA16x16x32(QK_tile, 0, Qb, false, 0, Kb, true, 0);
  }
  STEEL_PRAGMA_UNROLL
  for (short _i = 0; _i < decltype(QK_tile)::kElemsPerFrag; _i++) {
    const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i);         // {col j, row i}
    const float dec = metal::fast::exp(gamma[_c.y] - gamma[_c.x]);
    AT_NAX(QK_tile, _i) *= (_c.y >= _c.x) ? dec : 0.0f;
    AT_NAX(A_tile, _i) = (_c.y > _c.x) ? AT_NAX(KK_tile, _i) * bt[_i >> 2] : 0.0f;
  }
  QK_tile.store(qkt + o_ * 256, 16);
  SUB_NAX(Tinv_tile, I_tile, A_tile);
  STEEL_PRAGMA_UNROLL
  for (int step = 0; step < 15; step++) {                             // Horner T <- I - A T (self-correcting; A^16 = 0)
    MM16x16x16(TMP_tile, 0, A_tile, false, 0, Tinv_tile, false, 0);
    SUB_NAX(Tinv_tile, I_tile, TMP_tile);
  }
  SCALE_TRI_NAX(Tinv_tile, gamma)                                     // Tinv_s = e^gamma (I + A0)^-1 e^-gamma (lower)
  Tinv_tile.store(tinv + o_ * 256, 16);
"""

_SCAN = _COMMON + r"""
  constexpr int DKS = Dk / P;
  constexpr int LD = Dk + 8;                                          // padded rows of the staged panels
  constexpr int NT = 32 * DVT * P;                                    // threads of the threadgroup
  constexpr int EPT = (C * Dk) / NT;                                  // staged Q / K elements per thread
  constexpr int MPT = (512 + NT - 1) / NT;                            // staged Tinv_s | QK elements per thread
  const short sg = short(simdgroup_index_in_threadgroup);
  const short dvs = sg / P, ps = sg % P;
  const int tid = int(thread_index_in_threadgroup);
  const int k0 = ps * DKS;
  const int dv_idx = (int(threadgroup_position_in_grid.y) * DVT + dvs) * 16;
  auto y_ = y + b_idx * (T / NH) * Hv * Dv + hv_idx * Dv;
  auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv + dv_idx;
  auto i_state = state_in + (n * Dv + dv_idx) * Dk + k0;
  auto o_state = state_out + (n * Dv + dv_idx) * Dk + k0;
  const int pm0 = (b_idx * nchunk) * Hv + hv_idx;
  constexpr bool STAGED = DVT > 1;
  threadgroup InT Qsh[STAGED ? C * LD : 1], Ksh[STAGED ? C * LD : 1];
  threadgroup float Msh[STAGED ? 512 : 1], gsh[C], bsh[C];            // Msh: Tinv_s | QK
  constexpr int RB = STAGED ? 1 : 2;                                  // direct: two reduction buffers in turn, one barrier a chunk (the staging barriers do it else)
  threadgroup float red[P > 1 ? RB * 2 * DVT * P * 256 : 1];          // K S^T | Q S^T partials

  InT rq[EPT], rk[EPT];
  float rm[MPT], rg = 0.0f, rb = 0.0f;
  const int e0 = tid * EPT, er = e0 / Dk, ec = e0 % Dk;               // this thread's staged row / first column
  auto fetch = [&](int ci) {
    const int t0 = ci * C;
    const int pm = pm0 + ci * Hv;
    const bool ok = (t0 + er) < T;
    const bool okq = ok && (t0 + er) % NH == NH - 1;
    auto qs = q + ((b_idx * (T / NH) + (t0 + er) / NH) * Hk + hk_idx) * Dk + ec;
    auto ks = k + ((b_idx * T + t0 + er) * Hk + hk_idx) * Dk + ec;
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < EPT; j++) { rq[j] = okq ? qs[j] : InT(0); rk[j] = ok ? ks[j] : InT(0); }
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < MPT; j++) { const int e = tid + j * NT; if (e < 512) { rm[j] = (e < 256) ? tinv[pm * 256 + e] : qkt[pm * 256 + e - 256]; } }
    if (tid < C) { rg = gam[pm * C + tid]; rb = (t0 + tid < T) ? float(beta[(b_idx * T + t0 + tid) * Hv + hv_idx]) : 0.0f; }
  };
  auto stage = [&]() {
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < EPT; j++) { Qsh[er * LD + ec + j] = rq[j]; Ksh[er * LD + ec + j] = rk[j]; }
    STEEL_PRAGMA_UNROLL
    for (int j = 0; j < MPT; j++) { const int e = tid + j * NT; if (e < 512) { Msh[e] = rm[j]; } }
    if (tid < C) { gsh[tid] = rg; bsh[tid] = rb; }
  };
  constexpr short EPF = mlx::steel::BaseNAXFrag::kElemsPerFrag;
  auto put = [&](thread auto& tile, int slot) {
    STEEL_PRAGMA_UNROLL
    for (short _i = 0; _i < EPF; _i++) { red[((slot * DVT * P + dvs * P + ps) * EPF + _i) * 32 + simd_lane_id] = AT_NAX(tile, _i); }
  };
  auto gather = [&](thread auto& tile, int slot) {
    STEEL_PRAGMA_UNROLL
    for (short s = 0; s < P; s++) {
      if (s == ps) continue;
      STEEL_PRAGMA_UNROLL
      for (short _i = 0; _i < EPF; _i++) { AT_NAX(tile, _i) += red[((slot * DVT * P + dvs * P + s) * EPF + _i) * 32 + simd_lane_id]; }
    }
  };

  mlx::steel::NAXTile<float, 1, DKS / 16> S_tile;
  S_tile.load(i_state, Dk);
  constexpr int KT = STAGED ? 1 : DKS / 32;                             // staged: a tile is loaded where it is used, fewer live registers
  const short fn = ((qid & 2) | (simd_lane_id & 1)) * 4;              // the lane's four columns: fn .. fn + 3
  struct Ops { mlx::steel::NAXTile<float, 1, 2> k[KT], q[KT]; mlx::steel::NAXTile<float, 1, 1> ti, qk, v; float b[2], g[2], gl; };
  auto K_at = [&](short c, thread Ops& o) { mlx::steel::NAXTile<float, 1, 2> t; if constexpr (STAGED) { t.template load<InT, LD, 1>(Ksh + k0 + 32 * c); } else { t = o.k[c]; } return t; };
  auto Q_at = [&](short c, thread Ops& o) { mlx::steel::NAXTile<float, 1, 2> t; if constexpr (STAGED) { t.template load<InT, LD, 1>(Qsh + k0 + 32 * c); } else { t = o.q[c]; } return t; };
  auto M_at = [&](short c, thread Ops& o) { mlx::steel::NAXTile<float, 1, 1> t; if constexpr (STAGED) { t.template load<float, 16, 1>(Msh + 256 * c); } else { t = c ? o.qk : o.ti; } return t; };
  // a chunk's operands from the buffers: four stored values a read, no test between two reads; `take` widens them and clears the rows past T / without a query
  struct Raw { vec<InT, 4> k[2][2 * KT], q[2][2 * KT], v[2]; float4 ti[2], qk[2]; float b[2], g[2], gl; };
  auto read = [&](int ci, thread Raw& r) {
    const int t0 = ci * C, pm = pm0 + ci * Hv;
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const short f = h ? fm1 : fm;
      const int tc = min(t0 + f, T - 1);
      auto ks = (const device vec<InT, 4>*)(k + ((b_idx * T + tc) * Hk + hk_idx) * Dk + k0 + fn);
      auto qs = (const device vec<InT, 4>*)(q + ((b_idx * (T / NH) + tc / NH) * Hk + hk_idx) * Dk + k0 + fn);
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < 2 * KT; c++) { r.k[h][c] = ks[4 * c]; r.q[h][c] = qs[4 * c]; }
      r.v[h] = *(const device vec<InT, 4>*)(v_ + tc * Hv * Dv + fn);
      r.ti[h] = *(const device float4*)(tinv + pm * 256 + f * 16 + fn);
      r.qk[h] = *(const device float4*)(qkt + pm * 256 + f * 16 + fn);
      r.b[h] = beta[(b_idx * T + tc) * Hv + hv_idx];
      r.g[h] = gam[pm * C + f];
    }
    r.gl = gam[pm * C + C - 1];
  };
  auto take = [&](int ci, thread const Raw& r, thread Ops& o) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int t = ci * C + (h ? fm1 : fm);
      const bool ok = t < T, okq = ok && t % NH == NH - 1;
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 4; j++) {
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 2 * KT; c++) {
          o.k[c / 2].val_frags[c % 2][4 * h + j] = ok ? float(r.k[h][c][j]) : 0.0f;
          o.q[c / 2].val_frags[c % 2][4 * h + j] = okq ? float(r.q[h][c][j]) : 0.0f;
        }
        o.v.val_frags[0][4 * h + j] = ok ? float(r.v[h][j]) : 0.0f;
        o.ti.val_frags[0][4 * h + j] = r.ti[h][j];
        o.qk.val_frags[0][4 * h + j] = r.qk[h][j];
      }
      o.b[h] = ok ? r.b[h] : 0.0f;
      o.g[h] = r.g[h];
    }
    o.gl = r.gl;
  };
  mlx::steel::NAXTile<float, 1, 2> K_tile, Q_tile;
  mlx::steel::NAXTile<float, 1, 1> V_tile, KS_tile, QS_tile, M_tile, D_tile;
  Ops o;
  Raw raw;

  if constexpr (STAGED) { fetch(0); }
  for (int ci = 0; ci < nchunk; ci++) {
    const short valid = short(min(C, T - ci * C));
    if constexpr (STAGED) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      stage();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (ci + 1 < nchunk) { fetch(ci + 1); }
      if (valid < C) { o.v.load_rows(v_ + ci * C * Hv * Dv, Hv * Dv, valid); } else { o.v.load(v_ + ci * C * Hv * Dv, Hv * Dv); }
      o.b[0] = bsh[fm]; o.b[1] = bsh[fm1]; o.g[0] = gsh[fm]; o.g[1] = gsh[fm1]; o.gl = gsh[C - 1];
    } else {
      read(ci, raw);
      take(ci, raw, o);
    }
    const float gl = o.gl;
    float eg[2], dk2[2];
    eg[0] = metal::fast::exp(o.g[0]); eg[1] = metal::fast::exp(o.g[1]);
    dk2[0] = metal::fast::exp(gl - o.g[0]); dk2[1] = metal::fast::exp(gl - o.g[1]);

    KS_tile.clear(); QS_tile.clear();                                 // K S^T, Q S^T (partial over the own dk columns): both read the entry state, one reduction
    STEEL_PRAGMA_UNROLL
    for (int kk = 0; kk < DKS; kk += 32) {
      K_tile = K_at(kk / 32, o);
      SCALE_BETA_NAX(K_tile, o.b);                                    // (beta K) S^T, e^gamma after
      MMA16x16x32(KS_tile, 0, K_tile, false, 0, S_tile, true, kk / 16);
      Q_tile = Q_at(kk / 32, o);
      MMA16x16x32(QS_tile, 0, Q_tile, false, 0, S_tile, true, kk / 16);
    }
    if constexpr (P > 1) {
      const int rb = (ci % RB) * 2;
      put(KS_tile, rb); put(QS_tile, rb + 1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gather(KS_tile, rb);
      if (ps == 0) { gather(QS_tile, rb + 1); }
    }
    V_tile = o.v;
    SCALE_BETA_NAX(V_tile, o.b);
    SCALE_BETA_NAX(KS_tile, eg);
    SUB_NAX(D_tile, V_tile, KS_tile);                                 // residual beta V - (e^gamma beta K) S^T
    M_tile = M_at(0, o);
    MM16x16x16(V_tile, 0, M_tile, false, 0, D_tile, false, 0);        // delta = Tinv_s residual
    D_tile = V_tile;

    if (ps == 0) {                                                    // y = e^gamma (Q S^T) + QK delta
      SCALE_BETA_NAX(QS_tile, eg);
      M_tile = M_at(1, o);
      MMA16x16x16(QS_tile, 0, M_tile, false, 0, D_tile, false, 0);
      STEEL_PRAGMA_UNROLL
      for (short _i = 0; _i < EPF; _i++) {
        const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i);
        const int s = ci * C + _c.y;
        if (_c.y < valid && s % NH == NH - 1) { y_[(s / NH) * Hv * Dv + dv_idx + _c.x] = static_cast<InT>(AT_NAX(QS_tile, _i)); }
      }
    }
    SCALE_NAX(S_tile, metal::fast::exp(gl));                          // S <- e^gamma_last S + delta^T (K e^(gamma_last - gamma)), own columns
    STEEL_PRAGMA_UNROLL
    for (int kk = 0; kk < DKS; kk += 32) {
      K_tile = K_at(kk / 32, o);
      SCALE_BETA_NAX(K_tile, dk2);
      MMA16x32x16(S_tile, kk / 16, D_tile, true, 0, K_tile, false, 0);
    }
  }
  S_tile.store(o_state, Dk);
"""


def _build(prep_src, scan_src, tag=""):
    h = nax_header() + "\n"
    prep = KN._kern(None, f"kyojin_linattn_delta_prep{tag}", "q k g beta T", "tinv qkt gam", norefs(prep_src), h)
    scan = KN._kern(None, f"kyojin_linattn_delta_scan{tag}", "q k v beta tinv qkt gam state_in T", "y state_out", norefs(scan_src), h)
    return prep, scan


@functools.lru_cache(maxsize=None)
def _kernels():
    return _build(_PREP, _SCAN)


def prep_scan(q, k, v, g, beta, state, p=None, dvt=None, steps=1):
    """the two launches as callables: -> (prep(), scan(prep_outputs)) (the microbench times them apart)"""
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2], v.shape[3]
    dvt = slices(B * Hv, Dv, Dk) if dvt is None else dvt
    p = split(Dk, dvt) if p is None else p
    assert q.shape == (B, T // steps, Hk, Dk) and T % steps == 0
    assert p in (1, 2, 4) and dvt in (1, 2, 4, 8) and Dk % (32 * p) == 0 and whole(Dv, dvt) and Hv % Hk == 0, f"dk {Dk} dv {Dv} p {p} dvt {dvt}"
    assert tg_bytes(Dk, p, dvt, q.dtype.size) <= TG_BYTES, "threadgroup memory: lower dvt or p"
    nch = (T + 15) // 16
    g, beta = g.astype(mx.float32), beta.astype(mx.float32)
    kp, ks = _kernels()
    tpl = [("InT", q.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("NH", steps)]
    prep = lambda: kp(inputs=[q, k, g, beta, T], template=tpl, grid=(32, nch, B * Hv), threadgroup=(32, 1, 1),
                      output_shapes=[(B, nch, Hv, 16, 16), (B, nch, Hv, 16, 16), (B, nch, Hv, 16)], output_dtypes=[mx.float32] * 3)
    scan = lambda pw: ks(inputs=[q, k, v, beta, *pw, state, T], template=tpl + [("P", p), ("DVT", dvt)], grid=(32, Dv // 16 * p, B * Hv),
                         threadgroup=(32, dvt * p, 1), output_shapes=[(B, T // steps, Hv, Dv), state.shape], output_dtypes=[q.dtype, mx.float32])
    return prep, scan


def gated_delta_chunked(q, k, v, g, beta, state, p=None, dvt=None, steps=1):
    """k [B, T, Hk, dk], v [B, T, Hv, dv] (bf16 / fp16), g beta [B, T, Hv] (cast to fp32), state [B, Hv, dv, dk] fp32, q [B, T / steps, Hk, dk]: the query of
    every `steps`-th step, read after it (delta product: `steps` updates per row) -> y [B, T / steps, Hv, dv] (q dtype), state_out fp32."""
    prep, scan = prep_scan(q, k, v, g, beta, state, p, dvt, steps)
    return scan(prep())


def chunk_ok(dk, dv) -> bool:
    """this device and these head dims take the chunked kernel"""
    from . import metal_nax
    return split(dk) > 0 and dv > 0 and mx.default_device() == mx.gpu and metal_nax.nax_available()


def delta_scan(q, k, v, g, beta, S, min_rows, step, core="auto"):
    """the gated-delta scan of rows [1, T, H, d]: the chunked kernel from `min_rows` rows on a neural-accelerator GPU (a dv that is not `whole`: v and the state
    rows are zero-padded to the next one, which leaves the real rows untouched), else the sequential `step`. core: "auto" | "chunk" | "step"""
    dv = v.shape[-1]
    if core == "auto":
        core = "chunk" if chunk_ok(q.shape[-1], dv) else "step"
    if core == "step" or q.shape[1] < min_rows:
        return step(q, k, v, g, beta, S)
    if not whole(dv):
        more = -dv % (16 * DVT)
        v, S = mx.pad(v, [(0, 0)] * 3 + [(0, more)]), mx.pad(S, [(0, 0), (0, 0), (0, more), (0, 0)])
    y, S = gated_delta_chunked(q, k, v, g, beta, S)
    return y[..., :dv], S[:, :, :dv]
