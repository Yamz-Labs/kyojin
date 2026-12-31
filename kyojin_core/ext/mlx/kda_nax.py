"""Chunked KDA (vector-gated delta rule, GLM-5.3 linear attention) prefill on the Metal 4 matrix units.

Fork of MLX's gated_delta_update_nax.h for a PER-CHANNEL forget gate. Per head, state S [Dv, Dk], one chunk of C = 16
tokens, G_i[d] = sum_{j<=i} lg_j[d] (lg = lower_bound * sigmoid(exp(A_log) * (a + dt_bias)) in [lower_bound, 0], so G >= 16 * lower_bound = -80 and
exp(+-G) stays inside fp32 for the GLM safe gate):
    Qh_i = q_i e^{G_i}   Kh_i = k_i e^{G_i}   Kt_j = k_j e^{-G_j}   Kd_j = k_j e^{G_C - G_j}
    A = beta tril(Kh Kt^T, -1);  delta = (I + A)^-1 (beta V - beta Kh S^T);  Y = Qh S^T + tril(Qh Kt^T) delta;  S <- S diag(e^{G_C}) + delta^T Kd
(tools/kda_chunk_ref.py checks the algebra against the sequential recurrence in float64: 1e-16, float32 2e-7.)
The gate is evaluated inside the kernel from the raw f_b_proj output `a` (no fp32 [T, H, Dk] gate tensor); the per-chunk cumulative tables e^{G}, e^{-G}
live in threadgroup memory; P simdgroups split the key columns, DVT slices of 16 value rows share a threadgroup (`split`). The 16x16 triangular solve is the Horner form of the GDN scan.
"""
import functools
import mlx.core as mx
from . import gdn_kda_src as REC
from . import kernels as KN
from .tuning import gpu_cores


# The NAX matrix unit TRUNCATES fp32 operands (toward zero, a biased error) to a 10-bit mantissa (tf32-like; the fp32 accumulator is exact): one "fp32" MMA has ~1e-3 relative error
# (tools/g5e: mma_prec). A product A B is recovered to ~1e-6 with x = hi + lo (hi = x with the low 13 mantissa bits cleared, lo = x - hi, both exact in the MMA) and
# A B ~ Ah Bh + Ah Bl + Al Bh (the Al Bl term is 2^-20). Every state-carrying MMA runs that way (state error vs float64 at T=8192: 1e-3 without, 4e-6 with).
_HELP = r"""
METAL_FUNC float tf32_hi(float x) { return as_type<float>(as_type<uint>(x) & 0xffffe000u); }
template <typename T>
METAL_FUNC void split_t(const thread T& x, thread T& hi, thread T& lo) {
  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < T::kNumFrags; f++) {
    STEEL_PRAGMA_UNROLL
    for (short e = 0; e < T::kElemsPerFrag; e++) {
      const float v = x.frag_at(0, f)[e];
      const float h = tf32_hi(v);
      hi.frag_at(0, f)[e] = h;
      lo.frag_at(0, f)[e] = v - h;
    }
  }
}
// two frags (f0, f0 + 1) of a wider tile
template <typename T, typename U>
METAL_FUNC void split_sl(const thread T& x, short f0, thread U& hi, thread U& lo) {
  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < U::kNumFrags; f++) {
    STEEL_PRAGMA_UNROLL
    for (short e = 0; e < U::kElemsPerFrag; e++) {
      const float v = x.frag_at(0, f0 + f)[e];
      const float h = tf32_hi(v);
      hi.frag_at(0, f)[e] = h;
      lo.frag_at(0, f)[e] = v - h;
    }
  }
}
"""

# ---- shared pieces (python-composed into the kernels below) -------------------------------------------------------------------------------------------------------------
_COMMON_SETUP = r"""
  constexpr int C = 16;
  const ushort simd_lane_id = __metal_get_thread_index_in_simdgroup(ushort());
  const short qid = simd_lane_id >> 2;
  const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3));
  const short fn4 = ((qid & 2) | (simd_lane_id & 1)) * 4;
  const short fm1 = fm + mlx::steel::BaseNAXFrag::kElemRowsJump;
  const float lbound = lb[0];
  threadgroup float EG[C * Dk];                                       // e^{G_i[d]}
  threadgroup float EN[C * Dk];                                       // e^{-G_i[d]}
  threadgroup float EL[Dk];                                           // e^{G_C-1[d]}
  float beta_fm[2];
  mlx::steel::NAXTile<float, 1, 2> K_tile, Q_tile, Kt_tile;
  mlx::steel::NAXTile<float, 1, 1> V_tile, KS_tile, QS_tile, delta_tile, QKt_tile, out_tile, Tinv_tile, A_tile, KKt_tile, I_tile, TMP_tile;
  STEEL_PRAGMA_UNROLL
  for (short _i = 0; _i < decltype(I_tile)::kElemsPerFrag; _i++) {
    const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i);
    AT_NAX(I_tile, _i) = (_c.x == _c.y) ? 1.0f : 0.0f;
  }
"""

# gate tables of one chunk: NT threads, thread t handles the channels d = t, t + NT, ... (`apre` = a_ at the chunk's first row); a_, decay, dtb, valid_rows in scope
_TABLES = r"""
    {
      STEEL_PRAGMA_UNROLL
      for (short dd = 0; dd < Dk / NT; dd++) {
        const short d = tdx + dd * NT;
        const float dtb_d = dtb[hv_idx * Dk + d];
        float apre[C];
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < C; r++) { apre[r] = (r < valid_rows) ? float(a_[r * Hv * Dk + d]) : 0.0f; }
        float cum = 0.0f;
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < C; r++) {
          if (r < valid_rows) {
            const float x = decay * (apre[r] + dtb_d);
            const float e = metal::fast::exp(-metal::abs(x));                       // sigmoid(x) = x >= 0 ? 1 / (1 + e) : e / (1 + e)
            const float rc = 1.0f / (1.0f + e);
            cum += lbound * ((x < 0) ? e * rc : rc);
          }
          const float eg = metal::fast::exp(cum);
          EG[r * Dk + d] = eg;
          EN[r * Dk + d] = metal::fast::exp(-cum);
        }
        EL[d] = metal::fast::exp(cum);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
# Qh = q e^G, Kh = k e^G (and Kt = k e^-G when WITH_KT) for the k-step at kk
_SCALE_QK = r"""
      mlx::steel::NAXTile<InT, 1, 2> Qb, Kb;
      load_seq(Qb, q_ + kk, Hv * Dk);
      load_seq(Kb, k_ + kk, Hv * Dk);
      STEEL_PRAGMA_UNROLL
      for (short f = 0; f < 2; f++) {
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < mlx::steel::BaseNAXFrag::kElemsPerFrag; e++) {
          const short r = fm + (e >> 2) * 8;
          const short cidx = kk + f * 16 + fn4 + (e & 3);
          const float eg = EG[r * Dk + cidx];
          const float kf = float(Kb.frag_at(0, f)[e]);
          const float qf = float(Qb.frag_at(0, f)[e]);
          K_tile.frag_at(0, f)[e] = kf * eg;
          Q_tile.frag_at(0, f)[e] = qf * eg;
          WITH_KT
        }
      }
"""

# A = beta tril(Kh Kt^T, -1) (select, never multiply: the masked half holds e^{+G} products); Tinv = (I + A)^-1 by the Horner form; QKt = tril(Qh Kt^T) incl. the diagonal
_SOLVE = r"""
    STEEL_PRAGMA_UNROLL
    for (short _i = 0; _i < decltype(A_tile)::kElemsPerFrag; _i++) {
      const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i);
      AT_NAX(A_tile, _i) = (_c.x >= _c.y) ? 0.0f : AT_NAX(KKt_tile, _i) * beta_fm[_i >> 2];
      AT_NAX(QKt_tile, _i) = (_c.x > _c.y) ? 0.0f : AT_NAX(QKt_tile, _i);
    }
    SUB_NAX(Tinv_tile, I_tile, A_tile);
    {
      mlx::steel::NAXTile<float, 1, 1> Ah_, Al_, Th_, Tl_;
      split_t(A_tile, Ah_, Al_);
      STEEL_PRAGMA_UNROLL
      for (int step = 0; step < 15; step++) {
        split_t(Tinv_tile, Th_, Tl_);
        MM16x16x16(TMP_tile, 0, Ah_, false, 0, Th_, false, 0);
        MMA16x16x16(TMP_tile, 0, Ah_, false, 0, Tl_, false, 0);
        MMA16x16x16(TMP_tile, 0, Al_, false, 0, Th_, false, 0);
        SUB_NAX(Tinv_tile, I_tile, TMP_tile);
      }
    }
"""

_LOAD_SEQ = r"""
    auto load_seq = [&](thread auto& tile, auto src, int ld) {
      if constexpr (B) { tile.load_rows(src, ld, valid_rows); } else { tile.load(src, ld); }
    };
"""

_CHUNK_LOOP = r"""
  int t = 0;
  for (; t + C <= T; t += C) {
    process_chunk(C, metal::false_type{});
    a_ += C * Hv * Dk; q_ += C * Hv * Dk; k_ += C * Hv * Dk; v_ += C * Hv * Dv; beta_ += C * Hv; y_ += C * Hv * Dv; chunk_i++;
  }
  if (t < T) { process_chunk(short(T - t), metal::true_type{}); }
"""


def _mm3(c, a, b, co="0"):
    """c += a b^T for operands already split into a_h / a_l and b_h / b_l tiles: the three partial products (all but lo * lo)"""
    return "".join(f"        MMA16x16x32({c}_tile, {co}, {a}{x}_, false, 0, {b}{y}_, true, 0);\n" for x, y in (("h", "h"), ("h", "l"), ("l", "h")))


_KKT_BLOCK = r"""    {
        mlx::steel::NAXTile<float, 1, 2> Kh_, Kl_, Qh_, Ql_, Th_, Tl_;
        split_t(K_tile, Kh_, Kl_); split_t(Q_tile, Qh_, Ql_); split_t(Kt_tile, Th_, Tl_);
""" + _mm3("KKt", "K", "T") + _mm3("QKt", "Q", "T") + r"""    }"""
_KS_BLOCK = r"""mlx::steel::NAXTile<float, 1, 2> Sh_, Sl_, Kh_, Kl_, Qh_, Ql_;
      split_sl(S_tile, kk / 16, Sh_, Sl_);
      split_t(K_tile, Kh_, Kl_);
""" + _mm3("KS", "K", "S") + r"""      split_t(Q_tile, Qh_, Ql_);
""" + _mm3("QS", "Q", "S")

# main scan: the state-dependent MMAs only, Tinv and QKt come from the prep outputs. One threadgroup = DVT slices of 16 value rows of a head x P simdgroups splitting
# the key columns. The gate tables are shared by the slices (DVT > 1: two barriers a chunk) or belong to one simdgroup's columns (DVT = 1: none); P > 1 adds the
# reduction of Kh S^T and Qh S^T, one barrier (two buffers in turn where no other barrier separates the chunks)
_OWN = (("(short dd = 0; dd < Dk / NT; dd++)", "(short dd = 0; dd < DKS / NT; dd++)"), ("const short d = tdx + dd * NT;", "const short d = k0 + tdx + dd * NT;"),
        ("        EL[d] = metal::fast::exp(cum);\n", ""), ("threadgroup_barrier(mem_flags::mem_threadgroup);", "if constexpr (DVT > 1) { threadgroup_barrier(mem_flags::mem_threadgroup); } else { simdgroup_barrier(mem_flags::mem_threadgroup); }"), ("(int kk = 0; kk < Dk; kk += 32)", "(int kk = k0; kk < k0 + DKS; kk += 32)"),
        ("S_tile, kk / 16,", "S_tile, (kk - k0) / 16,"), ("S_tile.frag_at(0, kk / 16 + f)", "S_tile.frag_at(0, (kk - k0) / 16 + f)"), (", true, kk / 16)", ", true, 0)"))


def _own(src):
    """the shared pieces on the simdgroup's own key columns k0 .. k0 + DKS"""
    for a, b in _OWN:
        src = src.replace(a, b)
    return src


_SRC = _COMMON_SETUP.replace("  threadgroup float EL[Dk];                                           // e^{G_C-1[d]}\n", "") + r"""
  constexpr int DKS = Dk / P;
  const threadgroup float* EL = EG + (C - 1) * Dk;                    // e^{G_C-1[d]}: rows past the end repeat the last cumulated gate
  constexpr int RB = DVT > 1 ? 1 : 2;
  threadgroup float red[P > 1 ? RB * 2 * DVT * P * 256 : 1];
  auto n = thread_position_in_grid.z;
  auto b_idx = n / Hv;
  auto hv_idx = n % Hv;
  const short sg = short(simdgroup_index_in_threadgroup);
  const short dvs = sg / P, ps = sg % P;
  auto dv_idx = (threadgroup_position_in_grid.y * DVT + dvs) * 16;    // this simdgroup owns 16 value rows of the head
  const short tdx = dvs * 32 + simd_lane_id;
  const int k0 = ps * DKS;
  constexpr short NT = 32 * DVT;                                      // threads filling the gate tables of DKS columns
  auto a_ = a + b_idx * T * Hv * Dk + hv_idx * Dk;
  auto q_ = q + b_idx * T * Hv * Dk + hv_idx * Dk;
  auto k_ = k + b_idx * T * Hv * Dk + hv_idx * Dk;
  auto y_ = y + b_idx * T * Hv * Dv + hv_idx * Dv;
  auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
  auto beta_ = beta + b_idx * T * Hv;
  auto i_state = state_in + (n * Dv + dv_idx) * Dk + k0;
  auto o_state = state_out + (n * Dv + dv_idx) * Dk + k0;
  const float decay = adec[hv_idx];
  int chunk_i = 0;
  const int nchunk = (T + C - 1) / C;
  mlx::steel::NAXTile<float, 1, DKS / 16> S_tile;                     // state rows dv_idx..+15, own key columns (fp32 master)
  S_tile.load(i_state, Dk);
  constexpr short EPF = mlx::steel::BaseNAXFrag::kElemsPerFrag;
  auto put = [&](thread auto& tile, int slot) {
    STEEL_PRAGMA_UNROLL
    for (short e = 0; e < EPF; e++) { red[(((slot * DVT + dvs) * P + ps) * EPF + e) * 32 + simd_lane_id] = AT_NAX(tile, e); }
  };
  auto gather = [&](thread auto& tile, int slot) {                    // the same order in every simdgroup: one value of the residual
    STEEL_PRAGMA_UNROLL
    for (short e = 0; e < EPF; e++) {
      float x = red[((slot * DVT + dvs) * P * EPF + e) * 32 + simd_lane_id];
      STEEL_PRAGMA_UNROLL
      for (short i = 1; i < P; i++) { x += red[(((slot * DVT + dvs) * P + i) * EPF + e) * 32 + simd_lane_id]; }
      AT_NAX(tile, e) = x;
    }
  };

  auto process_chunk = [&](const short valid_rows, auto bounded_tag) __attribute__((always_inline)) {
    constexpr bool B = decltype(bounded_tag)::value;
""" + _LOAD_SEQ + r"""
    // ---- gate tables
""" + _own(_TABLES) + r"""
    beta_fm[0] = (fm < valid_rows) ? beta_[fm * Hv + hv_idx] : 0.0f;
    beta_fm[1] = (fm1 < valid_rows) ? beta_[fm1 * Hv + hv_idx] : 0.0f;
    // one pass over the K / Q k-steps: Kh S^T, Qh S^T (fp32 tiles)
    KS_tile.clear();
    QS_tile.clear();
    for (int kk = k0; kk < k0 + DKS; kk += 32) {
""" + _SCALE_QK.replace("WITH_KT", "") + r"""
      """ + _own(_KS_BLOCK) + r"""
    }
    if constexpr (P > 1) {
      const int slot = (chunk_i % RB) * 2;
      put(KS_tile, slot); put(QS_tile, slot + 1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gather(KS_tile, slot);
      if (ps == 0) { gather(QS_tile, slot + 1); }
    }

    {
      auto pm = (b_idx * nchunk + chunk_i) * Hv + hv_idx;
      Tinv_tile.load(tinv + pm * 256, 16);
      QKt_tile.load(qkt + pm * 256, 16);
    }

    STATE_TAIL
  };
""" + _CHUNK_LOOP + r"""
  S_tile.store(o_state, Dk);
"""

# delta, out, state update
_STATE_TAIL = r"""
    // delta = Tinv (beta V - beta Kh S^T);  out = Qh S^T + tril(Qh Kt^T) delta
    SCALE_BETA_NAX(KS_tile, beta_fm);
    load_seq(V_tile, v_ + dv_idx, Dv * Hv);
    SCALE_BETA_NAX(V_tile, beta_fm);
    SUB_NAX(TMP_tile, V_tile, KS_tile);
    if (ps == 0) {
      out_tile = QS_tile;
      mlx::steel::NAXTile<float, 1, 1> Th_, Tl_, Xh_, Xl_, Dh_, Dl_, Qh_, Ql_;
      split_t(Tinv_tile, Th_, Tl_); split_t(TMP_tile, Xh_, Xl_);
      MM16x16x16(delta_tile, 0, Th_, false, 0, Xh_, false, 0);
      MMA16x16x16(delta_tile, 0, Th_, false, 0, Xl_, false, 0);
      MMA16x16x16(delta_tile, 0, Tl_, false, 0, Xh_, false, 0);
      split_t(delta_tile, Dh_, Dl_); split_t(QKt_tile, Qh_, Ql_);
      MMA16x16x16(out_tile, 0, Qh_, false, 0, Dh_, false, 0);
      MMA16x16x16(out_tile, 0, Qh_, false, 0, Dl_, false, 0);
      MMA16x16x16(out_tile, 0, Ql_, false, 0, Dh_, false, 0);
    }
    STEEL_PRAGMA_UNROLL
    for (short _i = 0; ps == 0 && _i < decltype(out_tile)::kElemsPerFrag; _i++) {
      const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i);
      if (_c.y < valid_rows) { y_[_c.y * Hv * Dv + dv_idx + _c.x] = static_cast<InT>(AT_NAX(out_tile, _i)); }
    }
    // S <- S diag(e^{G_C}) + delta^T (K e^{G_C - G_j})
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < DKS / 16; f++) {
      STEEL_PRAGMA_UNROLL
      for (short e = 0; e < mlx::steel::BaseNAXFrag::kElemsPerFrag; e++) {
        S_tile.frag_at(0, f)[e] *= EL[k0 + f * 16 + fn4 + (e & 3)];
      }
    }
    mlx::steel::NAXTile<float, 1, 1> DDh_, DDl_;
    {                                                                 // delta^T straight from the solve: the update MMAs then take a plain (not transposed) A operand
      mlx::steel::NAXTile<float, 1, 1> Th2_, Tl2_, Xh2_, Xl2_, dT_;
      split_t(Tinv_tile, Th2_, Tl2_); split_t(TMP_tile, Xh2_, Xl2_);
      MM16x16x16(dT_, 0, Xh2_, true, 0, Th2_, true, 0);
      MMA16x16x16(dT_, 0, Xh2_, true, 0, Tl2_, true, 0);
      MMA16x16x16(dT_, 0, Xl2_, true, 0, Th2_, true, 0);
      split_t(dT_, DDh_, DDl_);
    }
    for (int kk = 0; kk < Dk; kk += 32) {
      mlx::steel::NAXTile<InT, 1, 2> Kb;
      load_seq(Kb, k_ + kk, Hv * Dk);
      STEEL_PRAGMA_UNROLL
      for (short f = 0; f < 2; f++) {
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < mlx::steel::BaseNAXFrag::kElemsPerFrag; e++) {
          const short r = fm + (e >> 2) * 8;
          const short cidx = kk + f * 16 + fn4 + (e & 3);
          K_tile.frag_at(0, f)[e] = float(Kb.frag_at(0, f)[e]) * EL[cidx] * EN[r * Dk + cidx];
        }
      }
      mlx::steel::NAXTile<float, 1, 2> Kh_, Kl_, Pa_, Pb_, Pc_;       // three independent products (no accumulator dependency chain), summed afterwards
      split_t(K_tile, Kh_, Kl_);
      MM16x32x16(Pa_, 0, DDh_, false, 0, Kh_, false, 0);
      MM16x32x16(Pb_, 0, DDh_, false, 0, Kl_, false, 0);
      MM16x32x16(Pc_, 0, DDl_, false, 0, Kh_, false, 0);
      STEEL_PRAGMA_UNROLL
      for (short f = 0; f < 2; f++) {
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < mlx::steel::BaseNAXFrag::kElemsPerFrag; e++) {
          S_tile.frag_at(0, kk / 16 + f)[e] += (Pb_.frag_at(0, f)[e] + Pc_.frag_at(0, f)[e]) + Pa_.frag_at(0, f)[e];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);                  // the tables are rewritten by the next chunk
"""
_SRC = _SRC.replace("STATE_TAIL", _own(_STATE_TAIL))

# prep kernel (one simdgroup per head and chunk, all chunks in parallel): Tinv and tril(Qh Kt^T), stored as fp32 [B, nchunk, H, 16, 16]
_SRC_PREP = _COMMON_SETUP + r"""
  auto n = thread_position_in_grid.z;
  auto b_idx = n / Hv;
  auto hv_idx = n % Hv;
  const int chunk = thread_position_in_grid.y;
  const int nchunk = (T + C - 1) / C;
  const int t0 = chunk * C;
  const short valid_rows = short(min(C, T - t0));
  const short tdx = thread_position_in_threadgroup.x;
  constexpr short NT = 32;
  auto a_ = a + (b_idx * T + t0) * Hv * Dk + hv_idx * Dk;
  auto q_ = q + (b_idx * T + t0) * Hv * Dk + hv_idx * Dk;
  auto k_ = k + (b_idx * T + t0) * Hv * Dk + hv_idx * Dk;
  auto beta_ = beta + (b_idx * T + t0) * Hv;
  const float decay = adec[hv_idx];
  const bool B = valid_rows < C;
""" + _LOAD_SEQ.replace("if constexpr (B)", "if (B)") + r"""
""" + _TABLES + r"""
  beta_fm[0] = (fm < valid_rows) ? beta_[fm * Hv + hv_idx] : 0.0f;
  beta_fm[1] = (fm1 < valid_rows) ? beta_[fm1 * Hv + hv_idx] : 0.0f;
  KKt_tile.clear();
  QKt_tile.clear();
  for (int kk = 0; kk < Dk; kk += 32) {
""" + _SCALE_QK.replace("WITH_KT", "Kt_tile.frag_at(0, f)[e] = kf * EN[r * Dk + cidx];") + r"""
""" + _KKT_BLOCK + r"""
  }
""" + _SOLVE + r"""
  auto o_ = (b_idx * nchunk + chunk) * Hv + hv_idx;
  Tinv_tile.store(tinv + o_ * 256, 16);
  QKt_tile.store(qkt + o_ * 256, 16);
"""

@functools.lru_cache(maxsize=None)
def _kernels():
    hdr = REC.nax_header() + _HELP + "\n"
    main = KN._kern(None, "kyojin_kda_nax_main", "q k v a beta adec dtb lb state_in T tinv qkt", "y state_out", REC.norefs(_SRC), hdr)
    prep = KN._kern(None, "kyojin_kda_nax_prep", "q k a beta adec dtb lb T", "tinv qkt", REC.norefs(_SRC_PREP), hdr)
    return main, prep


def fits(dk: int, p: int, dvt: int) -> bool:
    """whole 32-column tiles per simdgroup, whole gate columns per thread, the two gate tables and the reduction buffers within 32 KB of threadgroup memory"""
    return dk > 0 and dk % (32 * p * dvt) == 0 and (2 * 16 * dk + (2 * max(dvt, 2) * p * 256 if p > 1 else 1)) * 4 <= 32768


# (P, DVT) in order of preference. 64 cores, whole kda_nax call at 2048 rows against (1, 2), dk 128: 128 value slices (4, 1) x0.51, (2, 2) x0.74; 256 slices x0.87, x0.81;
# 384 x0.89, x0.88; 512 x0.96, x0.96 (8192 rows: x1.21, x0.96)
FEW_PER_CORE = 2         # value slices per GPU core up to which the simdgroups go to the key columns first
_FEW = ((4, 1), (2, 1), (2, 2), (1, 2), (1, 1))
_MANY = ((2, 2), (1, 2), (4, 1), (2, 1), (1, 1))


def split(hv: int, dv: int, dk: int):
    """(P, DVT) of hv heads of width dv, None when no split fits"""
    order = _FEW if hv * dv <= 16 * FEW_PER_CORE * gpu_cores() else _MANY
    return next((o for o in order if fits(dk, *o) and dv % (16 * o[1]) == 0), None)


def takes(dk: int, dv: int) -> bool:
    return dv > 0 and dv % 16 == 0 and split(1, dv, dk) is not None


def kda_nax(q, k, v, a, beta, a_log, dt_bias, lower_bound, state, p_dvt=None):
    """q, k, a [B,T,H,Dk], v [B,T,H,Dv] (bf16/fp16; a = raw f_b_proj output), beta [B,T,H] (sigmoid(b), cast to fp32), a_log [H] or [H,1], dt_bias [H,Dk] or [H*Dk],
    state [B,H,Dv,Dk] fp32 -> y [B,T,H,Dv] (q dtype), state_out fp32. Safe gate only: lower_bound in [-5, 0) so that |G| <= 80 inside a 16-token chunk."""
    B, T, H, Dk = k.shape
    Dv = v.shape[3]
    assert takes(Dk, Dv) and v.shape[2] == H and q.shape[2] == H and a.shape == k.shape and lower_bound < 0
    main, pre = _kernels()
    adec = mx.exp(a_log.astype(mx.float32)).reshape(H)
    beta = beta.astype(mx.float32)
    dtb = dt_bias.astype(mx.float32).reshape(H, Dk)
    lb = mx.array([lower_bound], dtype=mx.float32)
    tpl = [("InT", q.dtype), ("Dk", Dk), ("Dv", Dv), ("Hv", H)]
    ins = [q, k, v, a, beta, adec, dtb, lb, state, T]
    nchunk = (T + 15) // 16
    tinv, qkt = pre(inputs=[q, k, a, beta, adec, dtb, lb, T], template=tpl, grid=(32, nchunk, B * H), threadgroup=(32, 1, 1),
                    output_shapes=[(B, nchunk, H, 16, 16)] * 2, output_dtypes=[mx.float32] * 2)
    p, dvt = p_dvt or split(B * H, Dv, Dk)
    return main(inputs=ins + [tinv, qkt], template=tpl + [("P", p), ("DVT", dvt)], grid=(32, Dv // 16 * p, B * H), threadgroup=(32, p * dvt, 1),
                output_shapes=[(B, T, H, Dv), state.shape], output_dtypes=[q.dtype, mx.float32])
