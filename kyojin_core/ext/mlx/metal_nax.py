# SPDX-License-Identifier: MIT
"""S6: fused EXL3 trellis decode + M5 neural-accelerator GEMM (Metal 4 tensor ops, `matmul2d`).

Y[m, n] = sum_k A[m, k'] * Wr[n, k]  with Wr^T the inner (rotated) weight of one projection of one expert, decoded in registers
and never written to memory. The result is the same as `decode_pf` (fp16 weights) followed by `mx.gather_mm`, up to the order of the
fp32 accumulation inside the matmul.

Register path (`coop_source`): one simdgroup owns a 32-column slab (two 16x16 trellis tiles) and the whole 32*NMB-row block of one
expert. Per 16-wide k-step each lane decodes its 16 weights straight into the right-input cooperative tensor of the simdgroup's
`matmul2d`. The cooperative layout of the right input (measured on M5, `layout1.py`) is
    element i = 8 * tile + 4 * hi + c :   (k', n') = (4 * G + c, nb + 16 * tile + 8 * hi)     G = c0(i=0) / 4,  nb = c1(i=0)
so a lane works on run g = nb of both tiles and trellis positions p = 8 * G .. 8 * G + 7 of that run (consecutive, one 64-bit window
register per tile). The stored weight order inside a 16-wide k-block is permuted so that the lane's four k' values land on one
trellis run:
    k' = 4 * G + c   <->   k = 2 * G + (c & 1) + 8 * (c >> 1)         (`KPERM`)
The activations A must carry the same permutation inside every 16-block of k (the rotation kernels that produce A write it for free).
"""
from __future__ import annotations

import functools
import itertools
import logging
import sys

import mlx.core as mx

from . import kernels as KN

from . import metal_src as S

HEADER_NAX = S.HEADER_MOE + S.HEADER_MOE_ROOF + r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

# The trellis decode of the fused NAX kernels (routed prefill GEMMs, the gate/up epilogue kernel, the dense stacks) of an exact mul1 pack is dec_mul1r2 (lane
# sum and byte pairs by subtract-imad): the same fp16 weight bit for bit (exhaustive over the 65536 states in tests/test_moeroof.py), 2-3 integer ops fewer per
# decoded weight. The decode is the ALU limit of these kernels (pfroof: 35-45 TF with it, 85-91 TF without).


def dec_cb(cb: str) -> str:
    """Codebook name the NAX kernels decode with: the exact mul1 swaps to its cheaper integer form (part of every kernel cache key)."""
    return "mul1r2" if cb == "mul1" else cb


def _k2(K) -> int:
    """2K: the trellis width of a tile is 4 * k2 words (ref/exl3_k.py; odd k2 = HalfK)."""
    return K.k2 if isinstance(K, S.HalfK) else 2 * K


def tile_words(K) -> int:
    return 4 * _k2(K)


def tile_bits(K) -> int:
    return 128 * _k2(K)


def win_offs(K) -> list[int]:
    """Bit offset of the end of window i (i = 0..7) of a lane's 8 consecutive trellis positions p = 8 * G + i, relative to window 0, the same for
    every G. Integer K: i * K. HalfK: from `S._half_ends` (the window widths D(j) = KA + (j & 1) restart at an even j for every 8 * G)."""
    if not isinstance(K, S.HalfK):
        return [i * K for i in range(8)]
    e = S._half_ends(K)
    return [e[i] - e[0] for i in range(8)]


def b0_line(K) -> str:
    """`B0`: bit position (inside the tile, circular) of the first window of this lane, i.e. the start of window p = 8 * G of run nb.
    Integer K: run nb starts at 32 K nb, window p ends at (p + 1) K. HalfK: run nb starts at 16 k2 nb (the odd runs 16 bits into a word) and window 8 G ends at
    S._half_ends(K)[8 G] = (G >> 1) * (bits of 16 positions) + (G odd ? ends[8] : ends[0])."""
    tb = tile_bits(K)
    if isinstance(K, S.HalfK):
        he = S._half_ends(K)
        e = f"((G >> 1) * {he[16] - he[0]}u + ((G & 1u) ? {he[8]}u : {he[0]}u))"
        return f"uint B0 = {16 * K.k2}u * nb + {e} + {tb}u - 16u; if (B0 >= {tb}u) B0 -= {tb}u;"
    return f"uint B0 = {32 * K}u * nb + {K}u + 8u * G * {K}u + {tb}u - 16u; if (B0 >= {tb}u) B0 -= {tb}u;"


def chunk_plan(K) -> list[tuple[int, int]]:
    """[(first window, number of windows)] over the 8 windows of a lane: one 64-bit register when the 8 windows fit in it (7K + 16 <= 64), else two."""
    return [(0, 8)] if win_offs(K)[7] + 16 <= 64 else [(0, 4), (4, 4)]


@functools.lru_cache(maxsize=None)
def chunk_words(K) -> int:
    """Words a lane loads per chunk: 2 when every lane's windows end inside the 64 bits from the word they start in (K = 1 to 4 and 8), else 3."""
    if isinstance(K, S.HalfK):
        he = S._half_ends(K)
        first = [16 * K.k2 * nb + (G >> 1) * (he[16] - he[0]) + (he[8] if G & 1 else he[0]) - 16 for nb in range(8) for G in range(4)]
    else:
        first = [K + 8 * G * K - 16 for G in range(4)]                    # a run starts on a word
    offs = win_offs(K)
    return 2 if all((b + offs[i0]) % 32 + offs[i0 + n - 1] - offs[i0] + 16 <= 64 for b in first for i0, n in chunk_plan(K)) else 3


def lane_words(K) -> int:
    """Words a lane holds of one tile"""
    return chunk_words(K) * len(chunk_plan(K))


def _chunk_consts(K) -> list[str]:
    """Lane constants of the word windows (loop invariant): per chunk the word indices a0 a1 (a2) and the bit shift."""
    out = []
    for ci, (i0, n) in enumerate(chunk_plan(K)):
        out += [f"uint b{ci} = B0 + {win_offs(K)[i0]}u; if (b{ci} >= {tile_bits(K)}u) b{ci} -= {tile_bits(K)}u;",
                f"const uint a0_{ci} = b{ci} >> 5, sh_{ci} = b{ci} & 31u;",
                f"uint a1_{ci} = a0_{ci} + 1u; if (a1_{ci} >= {tile_words(K)}u) a1_{ci} -= {tile_words(K)}u;",
                f"uint a2_{ci} = a1_{ci} + 1u; if (a2_{ci} >= {tile_words(K)}u) a2_{ci} -= {tile_words(K)}u;"][:2 + chunk_words(K)]
    return out


def _tile_loads(K, tile_expr: str, dst: str) -> list[str]:
    """Loads of the lane's trellis words of one tile into dst[0 .. lane_words(K) - 1]."""
    out, cw = [f"{{ const device uint* tp = {tile_expr};"], chunk_words(K)
    for ci in range(len(chunk_plan(K))):
        out.append("  " + " ".join(f"{dst}[{cw * ci + j}] = tp[a{j}_{ci}];" for j in range(cw)))
    out.append("}")
    return out


def _tile_decode_w(K, cb: str, src: str, dst: str, base: int = 0) -> list[str]:
    """Lines decoding the lane's 8 weights of one tile into dst[0..7], from the words already loaded in src[] (_tile_loads, _chunk_consts). The 64-bit
    window register is two 32-bit words (funnel shifts by the lane's bit offset, written so that a zero shift is defined) and every 16-bit window is ONE extract_bits of a word, or of the 32-bit word that straddles the
    two (windows sit at compile-time offsets): no 64-bit shift per weight."""
    out, cw = [], chunk_words(K)
    for ci, (i0, n) in enumerate(chunk_plan(K)):
        w0, w1, w2 = (f"{src}[{cw * ci + j}]" for j in range(3))
        sh = f"sh_{ci}"
        out.append(f"{{ const uint shi = ({w0} << {sh}) | (({w1} >> 1u) >> (31u - {sh}));       // bits 63..32 of the 64-bit window")
        low = f" | (({w2} >> 1u) >> (31u - {sh}))" if cw == 3 else ""                 # two words: no window reaches the bits a third one would fill
        out.append(f"  const uint slo = ({w1} << {sh}){low};       // bits 31..0")
        out.append("  const uint smid = insert_bits(slo >> 16, shi, 16u, 16u);                  // bits 47..16")
        for i in range(n):
            c = 48 - win_offs(K)[i0 + i] + win_offs(K)[i0]
            if c >= 32:
                e = f"extract_bits(shi, {c - 32}u, 16u)"
            elif c + 16 <= 32:
                e = f"extract_bits(slo, {c}u, 16u)"
            else:
                e = f"extract_bits(smid, {c - 16}u, 16u)"
            out.append(f"  {dst}[{base + i0 + i}] = dec_{cb}({e});")
        out.append("}")
    return out


def _mm_text(nmb: int, bmu: int, tname: str, ktexpr: str, ta: str = "tA", ct: str = "cT", row: str = "int(mg) + ") -> str:
    """The matmul runs of one k step against right-input tensor `tname` (one per 32-row sub-block of `ta` into `ct{mb}`), from the k tile `ktexpr`;
    a sub-block past the expert's last row skips its run."""
    return " ".join(f"{'if (mg + %du < M) ' % (bmu * mb) if mb else ''}"
                    f"{{ auto sA = {ta}.slice(int({ktexpr}) * 16, {row}{bmu * mb}); op.run(sA, {tname}, {ct}{mb}); }}"
                    for mb in range(nmb))


_CT_NS = "mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t"


def ct_decl(c: str, a: str, b: str, ind: str = "  ") -> str:
    """Declare the cooperative destination tensor `c` of a matmul of `a`-typed by `b`-typed inputs."""
    return f"{ind}auto {c} = op.get_destination_cooperative_tensor<{_CT_NS}<decltype({a})>, {_CT_NS}<decltype({b})>, float>();"


def ct_each(c: str, ind: str = "  ") -> str:
    """Loop header over the elements of `c` this thread owns (the statement follows)."""
    return f"{ind}for (uint16_t i = 0; i < {c}.get_capacity(); ++i) if ({c}.is_valid_element(i)) "


def ct_zero(c: str, ind: str = "  ") -> str:
    return ct_each(c, ind) + f"{c}[i] = 0.0f;"


def ct_at(c: str, ind: str = "  ") -> str:
    """`ct_each` opening a block that has the element's (column, row) in `ix`."""
    return ct_each(c, ind) + f"{{ const auto ix = {c}.get_multidimensional_index(i);"


def tile_at(K, kt: str, jj: int) -> str:
    """Pointer to the words of tile (kt, nt0 + jj); `tile_steps` declares the 32-bit word steps (one multiply per k step, no 64-bit product per tile)."""
    return f"tbase + (({kt}) * NTW + NT0W + {jj * tile_words(K)}u)"


def tile_steps(K) -> str:
    return f"const uint NTW = NT * {tile_words(K)}u, NT0W = nt0 * {tile_words(K)}u;"


def _split_store(ws: int, bmu: int, nmb: int, bns: int = 32) -> str:
    """The `ws` simdgroups of a threadgroup hold partial sums (fp32) of the same `bns` columns: summed in threadgroup memory, a pass of rows at a time
    (28 KB at most), stored fp16 with the saturating clamp."""
    rc = min(bmu, 7168 // (ws * bns))
    out = [f"  threadgroup float red[{ws}][{rc * bns}];"]
    for mb in range(nmb):
        for c in range(0, bmu, rc):
            nr = min(rc, bmu - c)          # the last pass is shorter: the rows after it belong to the next block's threadgroup
            out += [ct_at(f"cT{mb}") + f" const uint m = uint(ix[1]) - {c}u; if (m < {nr}u) red[sg][m * {bns}u + uint(ix[0])] = cT{mb}[i]; }}",
                    "  threadgroup_barrier(mem_flags::mem_threadgroup);",
                    f"  for (uint j = sg * 32u + lane; j < {nr * bns}u; j += {32 * ws}u) {{ const uint m = mg + {bmu * mb + c}u + j / {bns}u; if (m < M) {{"
                    f" float v = 0.0f; for (uint w = 0; w < {ws}u; ++w) v += red[w][j]; Yp[ulong(m) * N + n0 + j % {bns}u] = OUTT(clamp(v, -65504.0f, 65504.0f)); }} }}",
                    "  threadgroup_barrier(mem_flags::mem_threadgroup);"]
    return "\n".join(out)


def ct_to_y(c: str, row: int, ind: str = "  ") -> str:
    """Store `c` (rows from mg + row) into Yp [M, N] at column n0, dropping the rows past M."""
    return ct_at(c, ind) + f" const uint m = mg + {row}u + uint(ix[1]); if (m < M) Yp[ulong(m) * N + n0 + uint(ix[0])] = OUTT({c}[i]); }}"


def fin_store(cts: list, bmu: int) -> str:
    """The finalize epilogue (_FIN_STORE) of the accumulators `cts`, `bmu` rows each; FINT = the output type, left to the caller."""
    rows = "\n".join(ct_at(c) + f" fb[({bmu * i}u + uint(ix[1])) * 128 + sg * 32 + uint(ix[0])] = half({c}[i]); }}" for i, c in enumerate(cts))
    return _FIN_STORE.replace("STORE_ROWS", rows).replace("BUTTERFLY", S._BUTTERFLY).replace("RSQRT", S.RSQRT_HAD).replace("ROWS", str(bmu * len(cts)))


@functools.lru_cache(maxsize=None)
def coop_source(Ks: tuple[int, ...], cb: str = "mul1", bmu: int = 32, nmb: int = 2, bns: int = 32, bks: int = 16,
                out_half: bool = True, ws: int = 1, nproj: int = 1, fin: str = "", prev: bool = False,
                btab: bool = False, own: bool = False) -> str:
    """Inputs: eids i32 [GL], rowoff u32 [nproj * GL + 1] (rows of z = pj * GL + local expert: rowoff[z] .. rowoff[z+1] of A / Y),
    tr0 (tr1) u32 trellis words, off0 (off1) u32 [E+1], kk0 (kk1) u8 [E], A half [rows, KD] (k permuted inside 16-blocks),
    params u32 [KT, NT, GL]. Output Y [rows, N]. nproj 2 = gate and up in one launch (z >= GL selects the second stack).
    A simdgroup owns `bns` columns (bns / 16 tiles) and bmu * nmb rows, steps k by `bks`. Four simdgroups per threadgroup.
    ws > 1 (few rows): the threadgroup owns `bns` columns and its `ws` simdgroups split k, so few output columns still feed every core and no partial sum
    leaves the threadgroup. Grid (ceil(NT / (bns / 16)) * 32 ws, row blocks, 1), threadgroup 32 ws.
    Grid (ceil(NT / (4 * bns / 16)) * 128, ceil(maxrows / (bmu * nmb)), G), threadgroup 128.
    btab (pf_moe_btab): extra input btab u32 [NB], one entry per non-empty row block, (local expert << 16) | first row / 16; grid (.., NB, nproj) instead of
    (.., ceil(maxrows / rows per block), nproj * GL), so a skewed launch has no empty threadgroups (z = projection * GL + local expert as before).
    prev: extra input Yprev [rows, N] (same dtype as Y); a tile whose expert bitrate is not in Ks copies Yprev instead of writing zeros (per-bitrate passes
    over one slot list: the second pass carries the first pass's tiles through, no host ids).
    own: a tile whose expert bitrate is not in Ks is left as it is (one launch a bitrate over one output)."""
    nt_sg, nk = bns // 16, bks // 16
    ksp = ws > 1
    assert not ksp or (nproj == 1 and not fin and not btab and not prev), "k split: the plain dense product only"
    bodies = []
    for K in Ks:
        nw, nsub = lane_words(K), nk * nt_sg
        tiles = [(t, jj, t * nt_sg + jj) for t in range(nk) for jj in range(nt_sg)]
        loads = lambda kt, ind, dst="nw_": [ind + ln for t, jj, i in tiles
                                 for ln in _tile_loads(K, tile_at(K, f"{kt} + {t}u", jj), f"{dst}[{i}]")]
        # the words of step kt + nk are loaded before step kt decodes (software prefetch); the lane decodes straight into the right-input tensor
        lines = [f"if (K == {K}u) {{", "  " + b0_line(K), "  " + tile_steps(K)] + ["  " + ln for ln in _chunk_consts(K)]
        if ksp:                    # a split has few steps: its words are read where they are decoded
            lines += [f"  for (uint kt = sg * {nk}u; kt < KT; kt += {nk * ws}u) {{", f"    uint cw[{nsub}][{nw}];"] + loads("kt", "    ", "cw")
        else:
            lines += [f"  uint cw[{nsub}][{nw}], nw_[{nsub}][{nw}];", "  {"] + loads("0u", "    ")
            lines += ["  }", f"  for (uint kt = 0; kt < KT; kt += {nk}u) {{",
                      f"    for (uint t_ = 0; t_ < {nsub}; ++t_) for (uint w_ = 0; w_ < {nw}; ++w_) cw[t_][w_] = nw_[t_][w_];",
                      f"    if (kt + {nk}u < KT) {{"] + loads(f"kt + {nk}u", "      ") + ["    }"]
        lines += ["    " + ln for _, _, i in tiles for ln in _tile_decode_w(K, cb, f"cw[{i}]", "rB", i * 8)]
        lines += ["    MATMULS", "  }", "}"]
        bodies.append("\n".join(lines))
    body = " else ".join(bodies)
    mm = _mm_text(nmb, bmu, "rB", "kt")
    zero = "\n".join(ct_zero(f"cT{mb}") for mb in range(nmb))
    decl = "\n".join(ct_decl(f"cT{mb}", "tA0", "rB") for mb in range(nmb))
    store = _split_store(ws, bmu, nmb, bns) if ksp else "\n".join(ct_to_y(f"cT{mb}", bmu * mb) for mb in range(nmb))
    if fin:
        assert bns == 32 and nproj == 1, "the fused finalize needs one 128-column block per threadgroup"
        store = fin_store([f"cT{mb}" for mb in range(nmb)], bmu).replace("FINT", fin)
    src = (_COOP.replace("BODY", body).replace("MATMULS", mm).replace("ZERO", zero).replace("DECL", decl).replace("STORE", store)
           .replace("OUTT", "half" if out_half else "float").replace("ROWS", str(bmu * nmb)).replace("BMU", str(bmu))
           .replace("BNS", str(bns)).replace("BKS", str(bks)).replace("NTSG", str(nt_sg)))
    src = src.replace("TRSEL", S._trsel(nproj, "pj", "z >= GL")).replace("FINDT", fin or "half")
    if nproj == 2:
        src = S.sel2(src, "pj")
    if prev:
        assert not fin, "prev: plain store modes only"
        miss = " && ".join(f"K != {K}u" for K in Ks)
        src = src.replace("PREVCOPY", f"    if ({miss}) {{ const uint m1 = min(M, mg + ROWS), w = NTSG * 16u; for (uint i = lane; i < (m1 - mg) * w; i += 32u) {{ "
                                      "const uint m = mg + i / w, c = n0 + i % w; if (c < N) Yp[ulong(m) * N + c] = Yprev[(ulong(row0) + m) * N + c]; } return; }"
                          .replace("ROWS", str(bmu * nmb)).replace("NTSG", str(nt_sg)))
    else:
        src = src.replace("PREVCOPY", "    if (" + " && ".join(f"K != {K}u" for K in Ks) + ") return;" if own else "")
    src = src.replace("NT0EXPR", f"threadgroup_position_in_grid.x * {nt_sg}" if ksp else f"(threadgroup_position_in_grid.x * 4 + sg) * {nt_sg}")
    if btab:
        # pf_moe_btab: one threadgroup per non-empty row block, read from the block table. The grid of the plain launch is sized by the BIGGEST
        # expert, so a skewed routing (ERNIE 8K: 6797 rows max, 14 median) launches ~33x more threadgroups than blocks, all but ~3% exiting at once
        # (synthetic ERNIE gate + up: 17.7 ms uniform, 19.4 with the same work on a 6797-row grid). Same blocks, same tiles, same arithmetic: bit-identical.
        old = "const uint z = threadgroup_position_in_grid.z;\n    const uint KT = params[0], NT = params[1], GL = params[2];"
        assert src.count(old) == 1, "btab: z line moved"
        src = src.replace(old, "const uint KT = params[0], NT = params[1], GL = params[2];\n    const uint bt_ = btab[threadgroup_position_in_grid.y];"
                               " if (bt_ == 0xffffffffu) return; const uint z = threadgroup_position_in_grid.z * GL + (bt_ >> 16u);")
        old = f"const uint mg = threadgroup_position_in_grid.y * {bmu * nmb};"
        assert src.count(old) == 1, "btab: row-block line moved"
        src = src.replace(old, "const uint mg = (bt_ & 0xffffu) * 16u;")
    return src


def block_table(counts, rows: int) -> mx.array:
    """pf_moe_btab: u32 [NB] = (local expert << 16) | first row / 16 for every non-empty `rows`-row block of the experts with `counts` rows (host ints)."""
    import numpy as np
    nb = -(-np.asarray(counts, dtype=np.int64) // rows)
    assert rows % 16 == 0 and len(nb) < 65536 and (len(nb) == 0 or int(nb.max()) * (rows // 16) < 65536), "btab: 16-bit expert and row fields"
    loc = np.repeat(np.arange(len(nb), dtype=np.uint32), nb)
    blk = (np.arange(int(nb.sum()), dtype=np.int64) - np.repeat(np.cumsum(nb) - nb, nb)).astype(np.uint32)
    return mx.array((loc << 16) | (blk * (rows // 16)))


# Finalize folded into the epilogue (bns = 32: the 4 simdgroups of a threadgroup own one 128-column block of the output). The accumulators go to
# threadgroup memory as half (the rounding of the fp16 partial the separate finalize launch reads), then every simdgroup runs H128 / sqrt(128) * svh on
# its rows with the same butterfly and operand order as metal_src.final_source: the bits equal the two-launch path.
_FIN_STORE = r"""
  threadgroup half fb[ROWS * 128];
STORE_ROWS
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < ROWS; r += 4) {
    if (mg + r >= M) continue;
    const half4 hv = *((threadgroup half4*)(fb + r * 128 + lane * 4));
    float v0 = float(hv.x), v1 = float(hv.y), v2 = float(hv.z), v3 = float(hv.w);
BUTTERFLY
    const float4 sv = float4(*((const device half4*)(svh + threadgroup_position_in_grid.x * 128 + lane * 4)));
    const float4 o4 = float4(v0, v1, v2, v3) * RSQRT * sv;
    *((device vec<FINT, 4>*)(Yf + ulong(mg + r) * N + threadgroup_position_in_grid.x * 128 + lane * 4)) = vec<FINT, 4>(o4);
  }
"""

_COOP = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint z = threadgroup_position_in_grid.z;
    const uint KT = params[0], NT = params[1], GL = params[2];
    const uint e = uint(eids[z % GL]);
    TRSEL
    const uint row0 = rowoff[z], M = rowoff[z + 1] - row0;
    const uint mg = threadgroup_position_in_grid.y * ROWS;
    const uint nt0 = NT0EXPR;
    if (mg >= M || nt0 >= NT) return;
    const uint K = uint(kk[e]);
    const ulong KD = ulong(KT) * 16, N = ulong(NT) * 16;
    const uint n0 = nt0 * 16;
    const device uint* tbase = trellis + off[e];

    constexpr auto desc = matmul2d_descriptor(BMU, BNS, BKS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA((device half*)(A + ulong(row0) * KD), dextents<int32_t, 2>(int(KD), int(M)));
    device OUTT* Yp = (device OUTT*)(Y + ulong(row0) * N);
    device FINDT* Yf = (device FINDT*)(Y + ulong(row0) * N);
PREVCOPY
    auto tA0 = tA.slice(0, int(mg));
    auto rB = op.get_right_input_cooperative_tensor<half, half, float>();
DECL
ZERO
    const ushort i0 = 0;
    const auto ix0 = rB.get_multidimensional_index(i0);
    const uint G = uint(ix0[0]) >> 2, nb = uint(ix0[1]);
BODY
STORE
"""


# ---------------------------------------------------------------------------------------------------------------- launcher
_ids = itertools.count()


# ---------------------------------------------------------------------------------------------------------------- capability probe
# One probe per process, cached: NAX when the GPU is applegpu_g17 or newer (M5, A19) AND a 32x32x64 `matmul2d` compiles, runs and matches numpy;
# M1-M4 take the non-NAX kernels.
# The per-site switch takes "1" / "auto" through `site_on`.
_PROBE = r"""
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA((device half*)a, dextents<int32_t, 2>(64, 32));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB((device half*)b, dextents<int32_t, 2>(64, 32));
    auto sA = tA.slice(0, 0); auto sB = tB.slice(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(sA, sB, cT);
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
        const auto ix = cT.get_multidimensional_index(i);
        c[uint(ix[1]) * 32 + uint(ix[0])] = cT[i];
    }
"""
_status: dict | None = None
_forced: bool | None = None


def _architecture() -> str:
    try:
        return str(mx.device_info(mx.gpu)["architecture"]) if hasattr(mx, "device_info") else str(mx.metal.device_info()["architecture"])
    except Exception:
        return ""


def _arch_nax(arch: str) -> bool:
    digits = "".join(itertools.takewhile(str.isdigit, arch.split("applegpu_g")[-1])) if "applegpu_g" in arch else ""
    return bool(digits) and int(digits) >= 17


def _compile_probe() -> tuple[bool, str]:
    """Compile and run one matmul2d tile, compare with numpy: (ok, reason)."""
    try:
        import numpy as np
        rng = np.random.default_rng(1)
        a = rng.standard_normal((32, 64)).astype(np.float16)
        b = rng.standard_normal((32, 64)).astype(np.float16)
        k = mx.fast.metal_kernel(name="kyojin_nax_probe", header=HEADER_NAX, input_names=["a", "b"], output_names=["c"], source=_PROBE)
        c = k(inputs=[mx.array(a), mx.array(b)], grid=(32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(32, 32)], output_dtypes=[mx.float32],
              stream=mx.gpu)[0]                                    # the answer is kept: it must not depend on the default device of the first caller
        mx.eval(c)
        ref = a.astype(np.float32) @ b.astype(np.float32).T
        err = float(np.abs(np.array(c) - ref).max() / (np.abs(ref).max() + 1e-9))
        return err < 1e-2, f"matmul2d probe max-rel {err:.1e}" if err < 1e-2 else f"matmul2d probe gave a WRONG result (max-rel {err:.1e})"
    except Exception as e:
        msg = str(e).strip().splitlines()
        return False, "matmul2d probe failed to compile/run" + (": " + msg[0][:120] if msg else "")


def nax_status() -> dict:
    """The cached probe result {arch, arch_nax, compiles, on, reason}; the first call probes and logs one line."""
    global _status
    if _status is None:
        arch = _architecture()
        arch_nax = _arch_nax(arch)
        if not arch_nax:
            compiles, reason = False, f"architecture {arch or 'unknown'} has no neural accelerators"
        else:
            compiles, reason = _compile_probe()
        _status = dict(arch=arch, arch_nax=arch_nax, compiles=compiles, on=compiles, reason=reason)
        line = f"[kyojin] NAX {'ON' if compiles else 'OFF (non-NAX kernels)'}: {arch or 'unknown gpu'}, {reason}"
        logging.getLogger("kyojin.nax").info(line)
        print(line, file=sys.stderr, flush=True)
    return _status


def nax_available() -> bool:
    """True when the NAX kernels may run: a GPU with neural accelerators (applegpu_g17 and newer: M5, A19) whose matmul2d probe passed."""
    return nax_status()["on"]


def site_on(setting: str) -> bool:
    """A call site's switch ("1" force, anything else auto): auto follows the device probe; "1" forces the NAX path wherever matmul2d
    compiles and runs; a GPU without it falls back to the non-NAX kernel."""
    global _forced
    if setting == "1":
        if _forced is None:
            _forced = True if nax_status()["compiles"] else _compile_probe()[0]
        return _forced
    return nax_available()


# Time of one row block (bmu * nmb rows) for a group of 8 experts on the Air (ms, w1 5120 x 2304 K = 3, DS4.1; tools/sweep_nax_cfg.py, quiet Air):
# the cost model of `pick_cfg`. A block pays the weight decode once, so 16 rows cost 0.78 and 64 rows 1.52: bigger blocks amortize it.
_BLOCK_COST = {16: 0.78, 32: 1.01, 64: 1.52}
# block cost, so a bigger block costs about the same as a small one: 16 rows 0.35, 32 rows 0.37, 64 rows 0.42 (the Air table above makes (16,1) win the small experts)
# simdgroup (bns = 16) halves the registers of the kernel and the occupancy more than doubles - 8 experts, ms per launch: 32 rows 0.347 -> 0.118, 64 rows 0.486 -> 0.200,
# 128 rows 0.635 -> 0.395, 256 rows 0.967 -> 0.689 with (32,2,32,32). Block costs of the bns = 16 tiles: 16 rows 0.097, 32 rows 0.118, 64 rows 0.20.
_BLOCK_CFG = {16: (16, 1, 32, 64), 32: (32, 1, 32, 64), 64: (32, 2, 32, 64)}


def _expert_cost(c: int, rows: int, nmb: int) -> float:
    """Summed block cost of an expert with `c` rows under a config of `rows` = bmu * nmb rows per block. A tail block that fits in the first
    sub-block costs what a one-sub-block config of half the rows costs."""
    full, tail = divmod(c, rows)
    cost = full * _BLOCK_COST[rows]
    if tail:
        half = rows // nmb
        cost += _BLOCK_COST[half] if nmb > 1 and tail <= half else _BLOCK_COST[rows]
    return cost


def pick_cfg(counts) -> tuple[int, int, int, int]:
    """(bmu, nmb, bns, bks) for experts that have `counts` rows each: the row block that minimizes the summed block cost (every row
    block of an expert decodes its weights again). The cfgs of _BLOCK_CFG step k by 64 (`expert_gemm` falls back to 32 when kt % 4)."""
    return _BLOCK_CFG[min(_BLOCK_COST, key=lambda b: sum(_expert_cost(int(c), b, _BLOCK_CFG[b][1]) for c in counts))]


def split_cfg(rows: int, cols: int = 32) -> tuple[int, int, int, int]:
    """The tile of a k split (`coop_source` ws > 1): one sub-block of 16 or 32 rows x `cols` columns. Two 32-row blocks (each decodes) beat one of 64: 17408x5120 K = 4
    R64 239 against 256 us, 5120x1024 48 against 71."""
    return (16 if rows <= 16 else 32, 1, cols, 64)


class SingleStack:
    """One dense EXL3 linear (or `groups` equal slices laid one after the other in `words`, e.g. the 8 groups of DS4.1 wo_a) shaped as a stack
    for `expert_gemm` (words u32 flat, kt x nt tiles per slice, one bitrate K)."""

    def __init__(self, words: mx.array, K, kt: int, nt: int, cb: str = "mul1", groups: int = 1):
        self.words, self.kt, self.nt, self.cb, self.ks = words, kt, nt, cb, (K,)
        per = kt * nt * tile_words(K)
        assert int(words.size) == groups * per, (int(words.size), groups, per)
        self.offset = _device_array(mx.array([g * per for g in range(groups + 1)], dtype=mx.uint32))      # padded once: a call adds no concatenate / fill node
        self.k = _device_array(mx.array([K] * groups, dtype=mx.uint8))
        mx.eval(self.offset, self.k)
        self.kin, self.nout, self.experts = kt * 16, nt * 16, groups
        self.bound = words                                                                  # a dense linear: no bank view (same attribute as moe.Stack.bound)


_params: dict = {}      # (kt, nt, GL) -> params array, built once


_FIN_T = {mx.float16: "half", mx.bfloat16: "bfloat", mx.float32: "float"}


def _device_array(a: mx.array) -> mx.array:
    """MLX passes inputs of a few bytes in the `constant` address space; the kernel reads the stack tables through device pointers."""
    return a if a.size >= 16 else mx.concatenate([a, mx.zeros(16 - a.size, dtype=a.dtype)])


def expert_gemm(stacks, eids: mx.array, rowoff: mx.array, A: mx.array | None, rows_out: int, maxrows: int,
                cfg: tuple[int, int, int, int] | None = None, out_half: bool = True,
                fin: tuple[mx.array, mx.Dtype] | None = None, ws: int = 1, ks: tuple[int, ...] | None = None,
                prev: mx.array | None = None,
                btab: mx.array | None = None, own: bool = False, into: mx.array | None = None, after: mx.array | None = None) -> mx.array:
    """Y[rows_out, N] (half) with Y[r] = A[r] @ Wr_e^T for the rows r of expert eids[z % GL] given by rowoff (z = pj * GL + local expert).
    stacks: 1 stack, or 2 (gate and up: rows pj * n .. of A / Y belong to stacks[pj]); A half [rows, KD] with the k permutation inside
    16-blocks (`kernels.rot(..., perm=True)`, `metal_pf.rot_pf_source(..., perm=True)`). The decoded weights never leave the registers.
    btab (pf_moe_btab): `block_table(counts, bmu * nmb)` of the launch's experts: one threadgroup per non-empty row block (`maxrows` ignored), same bits.
    own: the tiles of the experts of `ks` alone are written. into: they are written in place in this Y of an earlier launch, and what comes back is a token: whoever
    reads Y takes it as an input too, so that it waits for this launch. after: the token of the launch this one waits for (`into` alone: they run together)."""
    s0, nproj, GL = stacks[0], len(stacks), int(eids.shape[0])
    bt = btab is not None
    if bt:
        assert ws == 1, "btab: plain row-block grid only"
    Ks = ks or tuple(sorted(set().union(*[set(s.ks) for s in stacks])))      # ks: the bitrates of the experts in eids only (a smaller kernel)
    bmu, nmb, bns, bks = cfg or _BLOCK_CFG[64]
    if bks % 64 == 0 and s0.kt % (bks // 16):      # k steps of bks / 16 tiles: fall back to 32 (kt is even for every fused linear)
        bks = 32
    fint = _FIN_T[fin[1]] if fin else ""
    tg = ws if ws > 1 else 4                              # simdgroups of a threadgroup; its columns: bns when they split k, else bns each
    cbk = dec_cb(s0.cb)
    key = (Ks, cbk, nproj, bmu, nmb, bns, bks, out_half, ws, fint, prev is not None) + (("bt",) if bt else ()) + (("own", into is not None, after is not None) if own else ())
    kern = KN._cache.get(("nax_coop",) + key)
    if kern is None:
        names = ["eids", "rowoff"] + [f"tr{i}" for i in range(nproj)] + [f"off{i}" for i in range(nproj)] + [f"kk{i}" for i in range(nproj)]
        names = names + ["A", "params"] + (["svh"] if fint else []) + (["Yprev"] if prev is not None else []) + (["btab"] if bt else []) + (["Yin"] if into is not None else []) + (["wait"] if after is not None else [])
        src = coop_source(Ks, cbk, bmu, nmb, bns, bks, out_half, ws, nproj, fint, prev is not None, bt, own)
        if into is not None:
            assert own and not fint
            src = f"    device {'half' if out_half else 'float'}* Y = (device {'half' if out_half else 'float'}*)Yin;\n" + src
        suffix = ("_f" + fint) if fint else ""
        kern = KN._kern(("nax_coop",) + key,
            name=lambda: f"kyojin_nax_{cbk}_{'_'.join(map(str, Ks))}_p{nproj}_{bmu}_{nmb}_{bns}_{bks}_w{ws}{suffix}{'_pv' if prev is not None else ''}{'_bt' if bt else ''}_{next(_ids)}",
            header=HEADER_NAX, input_names=names, output_names=["Y" if into is None else "done"], source=src)
    pk = (s0.kt, s0.nt, GL)
    params = _params.get(pk)
    if params is None:
        params = _params[pk] = mx.array(pk, dtype=mx.uint32)
    mid = [eids, rowoff] + [s.bound for s in stacks] + [_device_array(s.offset) for s in stacks] + [_device_array(s.k) for s in stacks]
    ins = mid + [A, params] + ([fin[0]] if fin else []) + ([prev] if prev is not None else []) + ([btab] if bt else []) + ([into] if into is not None else []) + ([after] if after is not None else [])
    odt = fin[1] if fin else (mx.float16 if out_half else mx.float32)
    gy = int(btab.shape[0]) if bt else -(-maxrows // (bmu * nmb))
    return kern(inputs=ins, grid=(-(-s0.nt // (bns // 16 * (1 if ws > 1 else tg))) * 32 * tg, max(gy, 1), nproj if bt else nproj * GL), threadgroup=(32 * tg, 1, 1),
                output_shapes=[(rows_out, s0.nout) if into is None else (16,)], output_dtypes=[odt])[0]
