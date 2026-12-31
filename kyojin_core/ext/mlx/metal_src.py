# SPDX-License-Identifier: MIT
"""Metal source generators for the EXL3 `mul1` kernels. Pure Python strings: no mlx import, so the window
and index logic can be emulated and tested on any machine (tests/test_emulation.py).

Ideas reused (Apache-2.0) from daig/omlx-exl3 (src/omlx/exl3/kernels.py) and beamivalice/PonyExl3
(ponyexl3/mlx/gemv_metal.py):
  * a lane owns one "run" (32 consecutive trellis positions = tile columns g and g+8, all 16 rows) and builds its
    16-bit states by funnel shifts of the K stream words of the run plus the word before (omlx gen_windows);
  * mul1 decode by a two-lane byte-pair sum and ONE half fma (omlx dec1; Pony uses a byte loop, same value);
  * 8 simdgroups per threadgroup: 2 column halves x 4 k-splits, reduced in a fixed order (omlx);
  * stream words for the next k-slice are loaded before the current slice is decoded (omlx gen_prefetch).
Differences from both: fp32 rotated input, k split across threadgroups goes through a partials buffer plus a
finalize kernel (no atomics, deterministic), one codebook (mul1), no sibling groups.
"""
from __future__ import annotations

import functools

from ...ref.exl3_k import HalfK

def glu_text(a: str, b: str, act=None, limit=None, sig: str | None = None) -> tuple[str, str]:
    """THE Metal text of a gated activation in f32: (clamp statement, expression) over the lvalues a (gate) and b (up).
    act None: silu(min(a, limit)) * clip(b, -limit, limit); ("situ", sg, sl): ((sg tanh(a / sg)) * sigmoid(a)) * (sl tanh(b / sl)), no clamp (the tanh bounds
    both). sig: an already computed sigmoid(a)."""
    sig = sig or f"(1.0f / (1.0f + metal::precise::exp(-{a})))"
    if act is not None:
        kind, sg, sl = act
        if kind != "situ" or not (sg > 0.0 and sl > 0.0):
            raise ValueError(f"no Metal text for activation {act!r}")
        sg, sl = f"{float(sg)!r}f", f"{float(sl)!r}f"
        return "", f"(({sg} * metal::precise::tanh({a} / {sg})) * {sig}) * ({sl} * metal::precise::tanh({b} / {sl}))"
    L = "" if limit is None else f"{float(limit)!r}f"
    return L and f"{a} = min({a}, {L}); {b} = clamp({b}, -{L}, {L}); ", f"{a} * {sig} * {b}"


def unary_text(a: str, act=None, limit: float = 0.0) -> str:
    """the Metal expression of a non-gated activation of the f32 value a. relu2_clamp: relu(limit tanh(a / limit))^2"""
    if act is None:
        return a
    if act != "relu2_clamp":
        raise ValueError(f"no Metal text for activation {act!r}")
    L = f"{float(limit)!r}f"
    u = f"max({L} * metal::precise::tanh({a} / {L}), 0.0f)" if limit else f"max({a}, 0.0f)"
    return f"({u} * {u})"


HEADER = r"""
inline half dec_mul1(uint s)
{
    uint h = s * 0x83DCD12Du;
    uint t = (h & 0x00ff00ffu) + ((h >> 8) & 0x00ff00ffu);        // (b0+b1, b2+b3) in two 16-bit lanes
    half r = as_type<half>(ushort(ushort(t) + ushort(t >> 16) + ushort(0x6400)));   // 1024 + bytesum
    return fma(r, as_type<half>(ushort(0x1eee)), as_type<half>(ushort(0xc931)));
}

inline half dec_mul1af(uint s)                                  // dec_mul1 before its affine (r * A + B): the affine-folded GEMVs apply it once per output
{
    uint h = s * 0x83DCD12Du;
    uint t = (h & 0x00ff00ffu) + ((h >> 8) & 0x00ff00ffu);
    return as_type<half>(ushort(ushort(t) + ushort(t >> 16) + ushort(0x6400)));
}

inline float fmad(half d, float x, float a) { return fma(float(d), x, a); }     // accumulate one decoded weight (every GEMV emit site)
inline float fmad(half2 d, float x, float a) { return fma(float(d.y), x, fma(float(d.x), x, a)); }     // dec_mul1fd: the two lane sums of the byte sum, no lane add

inline half2 dec_mul1fd(uint s)                                 // fast decode (KYOJIN_MOE_FASTDEC): the byte sum left as two denormal-half lane sums (bits = integer, value S * 2^-24): no lane add, no 1024 bias; affine folded like mul1af
{
    uint h = s * 0x83DCD12Du;
    return as_type<half2>((h & 0x00ff00ffu) + ((h >> 8) & 0x00ff00ffu));
}

inline half dec_mul1fg(uint s)                                  // dec_mul1fd with its two lanes added in fp16 (integers, exact): one multiply-accumulate per row
{
    const half2 v = dec_mul1fd(s);
    return v.x + v.y;
}

inline half dec_mcg(uint s)
{
    uint h = s * 0xCBAC1FEDu;
    half2 v = as_type<half2>((h & 0x8fff8fffu) ^ 0x3b603b60u);
    return v.x + v.y;
}

inline half dec_3inst(uint s)
{
    uint h = s * 89226354u + 64248484u;
    half2 v = as_type<half2>((h & 0x8fff8fffu) ^ 0x3b603b60u);
    return v.x + v.y;
}
"""

RSQRT_HAD = "0.08838834764831845f"      # 1/sqrt(128)


def run_kk(p: int) -> int:
    """Row (k inside the 16-slice) of position p of a run."""
    return 2 * (p // 8) + (p % 2) + 8 * ((p % 4) // 2)


def _half_ends(K: HalfK) -> list[int]:
    """Window end bit E(p), p = 0..31, of a run of a half-integer K = KA + 0.5 (graph/exl3_layout: D(i) = KA + ((0xAAAA >> (i & 15)) & 1),
    S(p) = (p >> 4) * bpb + sum_{j <= p & 15} D(j)), counted from the first bit of the run in the 16-bit-aligned frame of `gen_loads`."""
    ka = K.ka
    d = [ka + ((0xAAAA >> j) & 1) for j in range(16)]
    bpb = sum(d)
    cum = [sum(d[:j + 1]) for j in range(16)]
    return [(p >> 4) * bpb + cum[p & 15] for p in range(32)]


def _half_nw(K: HalfK) -> int:
    """shifted stream words w0..w{nw-1} a half-integer run reads."""
    return (_half_ends(K)[31] - 1) // 32 + 1


def _half_sub(text: str, K: HalfK, name: str) -> str:
    """A half-integer K in the TW / wprev lines of a body: the tile word count (8 * K = 4 * k2) and the run's first word (K * g -> g * k2 / 2, whole words: the
    odd runs start 16 bits into one, see gen_loads)."""
    out = text.replace(f"8 * {name}", str(4 * K.k2)).replace(f"({name} * g + TW - 1) % TW", f"((g * {K.k2}u >> 1) + TW - 1) % TW")
    assert name not in out.replace("// BITS", ""), f"half-integer K: a {name} use outside the TW / wprev lines"
    return out


def ksub(text: str, K) -> str:
    """The `KV` placeholder of a kernel body: the integer K itself (text unchanged from the integer-only generators), or _half_sub."""
    return _half_sub(text, K, "KV") if isinstance(K, HalfK) else text.replace("KV", str(K))


def bsub(text: str, K) -> str:
    """ksub for the kernels that take BITS as a template argument (integer K: unchanged)."""
    return _half_sub(text, K, "BITS") if isinstance(K, HalfK) else text


def gen_windows(K: int) -> tuple[list[str], list[str]]:
    """(mid lines, 32 state expressions) over the words w0..w{K-1} and wp of a run."""
    srcs, mids = [], set()
    half = isinstance(K, HalfK)
    ends = _half_ends(K) if half else None
    for p in range(32):
        e = ends[p] if half else (p + 1) * K
        ih = (e - 1) // 32
        s = (ih + 1) * 32 - e
        if s <= 16:
            srcs.append(f"extract_bits(w{ih}, {s}u, 16u)" if s else f"(w{ih} & 0xffffu)")
        else:
            prev = f"w{ih - 1}" if ih > 0 else "wp"
            mids.add((ih, prev))
            srcs.append(f"extract_bits(m{ih}, {s - 16}u, 16u)")
    mid_lines = [f"uint m{ih} = insert_bits(w{ih} >> 16, {prev}, 16u, 16u);" for ih, prev in sorted(mids)]
    return mid_lines, srcs


def gen_loads(K: int, ptr: str = "tp") -> tuple[list[tuple[str, str, str]], list[str]]:
    """Loads of the run's words from `ptr` (uint*, tile base): [(var, type, expr)] plus the unpack lines.
    Expressions use g and wprev. Vector loads when K allows (the run offset K*g words stays aligned).
    Half-integer K: a run is 16 * k2 bits, so the odd runs start 16 bits into a word. The raw words r0..r{nw} (whole words from g * k2 / 2, wrapped inside the
    tile) and rp are funnel-shifted by 16 bits on odd g into the w0.. / wp the windows read, so the window code is the integer one with the half-K bit ends."""
    if isinstance(K, HalfK):
        nw = _half_nw(K)
        base = f"(g * {K.k2}u >> 1)"
        loads = [(f"r{c}", "uint", f"{ptr}[{base} + {c}u >= TW ? {base} + {c}u - TW : {base} + {c}u]") for c in range(nw + 1)]
        loads.append(("rp", "uint", f"{ptr}[wprev]"))
        unpack = ["const uint h16s = (g & 1u) * 16u, h16m = (g & 1u) ? 0xffffu : 0u;"]
        unpack += [f"const uint w{c} = (r{c} << h16s) | ((r{c + 1} >> 16) & h16m);" for c in range(nw)]
        unpack.append("const uint wp = (rp << h16s) | ((r0 >> 16) & h16m);")
        return loads, unpack
    if K % 4 == 0:
        loads = [(f"q{v}", "uint4", f"((const device uint4*) {ptr})[{K // 4} * g + {v}]") for v in range(K // 4)]
        unpack = [f"uint w{4 * v + c} = q{v}.{'xyzw'[c]};" for v in range(K // 4) for c in range(4)]
    elif K % 2 == 0:
        loads = [(f"q{v}", "uint2", f"((const device uint2*) {ptr})[{K // 2} * g + {v}]") for v in range(K // 2)]
        unpack = [f"uint w{2 * v + c} = q{v}.{'xy'[c]};" for v in range(K // 2) for c in range(2)]
    else:
        loads = [(f"w{c}", "uint", f"{ptr}[{K} * g + {c}]") for c in range(K)]
        unpack = []
    loads.append(("wp", "uint", f"{ptr}[wprev]"))
    return loads, unpack


AF_A, AF_B = "float(as_type<half>(ushort(0x1eee)))", "float(as_type<half>(ushort(0xc931)))"   # the mul1 affine, w = r * A + B

def af_consts(cb: str) -> tuple[str, str]:
    """(A, B) of the folded affine: w = A * v + B, v the value the decoder returns. mul1fd returns lane sums as denormal halves, value S * 2^-24, so A' = 2^24 * A and B' = B + 1024 * A."""
    if cb in ("mul1fd", "mul1fdr", "mul1fg", "mul1fgr"):
        return f"(16777216.0f * {AF_A})", f"({AF_B} + 1024.0f * {AF_A})"
    return AF_A, AF_B


def af_fold(cb: str) -> bool:
    """Affine-folded mul1 (cb "mul1af"): the GEMV accumulates r * x and sum(x), then y = A * acc + B * sum(x). Not bit-identical
    (w is not rounded to half, fp32 sums), KL-gated, opt-in."""
    return cb in ("mul1af", "mul1fd", "mul1fdr", "mul1fg", "mul1fgr")


def run_decode_lines(K: int, emit, cb: str = "mul1") -> list[str]:
    """The 32 decoded values of a run; `emit(p, kk, hi, value_expr)` returns the statement for each."""
    mid, srcs = gen_windows(K)
    return mid + [emit(p, run_kk(p), (p % 8) >= 4, f"dec_{cb}({srcs[p]})") for p in range(32)]


# ------------------------------------------------- statement builders shared by the GEMV kernels (dense, row group, gather, union, grouped)
def load_pipe(K: int, ahead: bool = False) -> tuple[list[str], list[str]]:
    """(lines before the k loop, lines at the top of a step) of the run's words; `ahead`: one k tile of trellis words in flight ahead of the decode
    (tile i + 1 issued before tile i decodes). The loads are only reordered."""
    loads, unpack = gen_loads(K)
    if not ahead:
        return [], [f"{t} {v} = {e};" for v, t, e in loads] + unpack
    fill = lambda ls: " ".join(f"n{v} = {e};" for v, _, e in ls)
    pre = [f"{t} n{v} = {t}(0);" for v, t, _ in loads] + ["if (myn > 0) { " + fill(loads) + " }"]
    top = [f"{t} {v} = n{v};" for v, t, _ in loads]
    nxt = gen_loads(K, "tn")[0]                                              # same loads on the next tile
    top.append("if (i + 1 < myn) { const device uint* tn = tp + tstride; " + fill(nxt) + " }")
    return pre, top + unpack


def x_row(r: int, at) -> list[str]:
    """Row r of x in registers: its 16 values x{r}_{k} of the slice, read as the four float4 `at(q)`."""
    return [f"float4 xq{r}_{q} = {at(q)};" for q in range(4)] + [f"float x{r}_{k} = xq{r}_{k // 4}.{'xyzw'[k % 4]};" for k in range(16)]


def acc_decl(rows: int) -> list[str]:
    return [f"float a{r}_lo0 = 0.0f, a{r}_hi0 = 0.0f;" for r in range(rows)]


def fma_rows(rows: int, x=lambda r, k: f"x{r}_{k}"):
    """`run_decode_lines` emitter: one decoded weight multiply-accumulated into `rows` rows."""
    def emit(p, k, hi, e):
        h = "hi" if hi else "lo"
        return f"{{ auto d = {e}; " + " ".join(f"a{r}_{h}0 = fmad(d, {x(r, k)}, a{r}_{h}0);" for r in range(rows)) + " }"
    return emit


def af_sum(r: int) -> str:
    return f"sx{r} += (xq{r}_0 + xq{r}_1) + (xq{r}_2 + xq{r}_3);"


def af_store(cb: str, rows: int) -> str:
    """The folded affine of `rows` rows applied to their accumulators: y = A * acc + B * sum(x)."""
    A, B = af_consts(cb)
    return " ".join(f"{{ const float bs = {B} * ((sx{r}.x + sx{r}.y) + (sx{r}.z + sx{r}.w)); a{r}_lo0 = fma(a{r}_lo0, {A}, bs); a{r}_hi0 = fma(a{r}_hi0, {A}, bs); }}"
                    for r in range(rows))


def _sub(text: str, old: str, new: str, count: int = 1) -> str:
    """`old` -> `new` in a kernel template that must hold `old` exactly `count` times."""
    assert text.count(old) == count, f"template changed, {old!r} found {text.count(old)} times"
    return text.replace(old, new)


# --------------------------------------------------------------------------------------------- rot

# ------------------------------------------------------------------------------------------ finalize

# ---------------------------------------- simdgroup Hadamard (v1: registers + simd_shuffle_xor, no barriers)

_STAGE = r"""
    { const bool up = (lane & D) != 0;
      const float p0 = simd_shuffle_xor(v0, D), p1 = simd_shuffle_xor(v1, D), p2 = simd_shuffle_xor(v2, D), p3 = simd_shuffle_xor(v3, D);
      v0 = up ? (p0 - v0) : (v0 + p0); v1 = up ? (p1 - v1) : (v1 + p1);
      v2 = up ? (p2 - v2) : (v2 + p2); v3 = up ? (p3 - v3) : (v3 + p3); }          // h = 4 * D
"""

_BUTTERFLY = r"""
    // H128 over one 128-block held by a simdgroup: lane owns v0..v3 = elements 4*lane .. 4*lane+3.
    // Same stages and operand order as the reference (stage h: lower = a + b, upper = a - b with a = lower element).
    { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3; v0 = a0; v1 = a1; v2 = a2; v3 = a3; }          // h = 1
    { float a0 = v0 + v2, a2 = v0 - v2, a1 = v1 + v3, a3 = v1 - v3; v0 = a0; v1 = a1; v2 = a2; v3 = a3; }          // h = 2
STAGES"""

_BUTTERFLY = _BUTTERFLY.replace("STAGES", "".join(_STAGE.replace("D)", f"{d})").replace("D,", f"{d},").replace("* D", f"* {d}") for d in (1, 2, 4, 8, 16)))


def had(src: str) -> str:
    """The 128-point Hadamard of a template: the butterfly stages and the 1 / sqrt(128) constant."""
    return src.replace("BUTTERFLY", _BUTTERFLY).replace("RSQRT", RSQRT_HAD)

_ROT_V1 = r"""
    // xh = H128(x * suh) / sqrt(128). One simdgroup per (128-block, row), 4 blocks per threadgroup of 128 threads.
    const uint lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint r = threadgroup_position_in_grid.y;
    const uint KD = params[0];
    if (blk * 128 >= KD) return;
    const ulong o = ulong(r) * KD + blk * 128 + lane * 4;
    const float4 xv = float4(*((const device XV4*)(x + o)));
    const float4 sv = float4(*((const device half4*)(suh + blk * 128 + lane * 4)));
    float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
BUTTERFLY
    *((device OV4*)(xh + o)) = OV4(float4(v0, v1, v2, v3) * RSQRT);
"""

_FINAL_V1 = r"""
    // y = H128(sum over k-blocks of partials) / sqrt(128) * svh. One simdgroup per (128-block, row).
    const uint lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint r = threadgroup_position_in_grid.y;
    const uint TGK = params[0], N = params[1], MRT = params[2];
    if (blk * 128 >= N) return;
    float4 acc = float4(0.0f);
    for (uint kb = 0; kb < TGK; ++kb) acc += float4(*((const device PV4*)(part + (ulong(kb) * MRT + r) * N + blk * 128 + lane * 4)));
    float v0 = acc.x, v1 = acc.y, v2 = acc.z, v3 = acc.w;
BUTTERFLY
    const float4 sv = float4(*((const device half4*)(svh + blk * 128 + lane * 4)));
    const float4 o4 = float4(v0, v1, v2, v3) * RSQRT * sv;
    *((device vec<OT, 4>*)(y + ulong(r) * N + blk * 128 + lane * 4)) = vec<OT, 4>(o4);
"""


_XV_LOAD = "const float4 xv = float4(*((const device XV4*)(x + o)));"

_FQ8_BLOCK = r"""
    // fp8 e4m3 (ue8m0 power-of-two scale, blocks of 32 = 8 lanes of 4) round trip of the input, the arithmetic of deepseek_v41_fp8_roundtrip
    // (mlx-vlm fakequant.py) lane by lane: amax is a max (order free), every element is stored as half like that kernel's output, then read back.
    const float4 xr = float4(*((const device half4*)(x + o)));
    float am = metal::max(metal::max(metal::abs(xr.x), metal::abs(xr.y)), metal::max(metal::abs(xr.z), metal::abs(xr.w)));
    am = metal::max(am, simd_shuffle_xor(am, 1));
    am = metal::max(am, simd_shuffle_xor(am, 2));
    am = metal::max(am, simd_shuffle_xor(am, 4));
    am = metal::max(am, 1e-4f);
    const uint amb = as_type<uint>(am * (1.0f / 448.0f));
    const uint fq_e = (amb >> 23) + ((amb & 0x7fffff) != 0 ? 1u : 0u);
    const float fq_scale = as_type<float>(fq_e << 23);
    const float fq_inv = as_type<float>((254u - fq_e) << 23);                  // 1 / fq_scale, exact (a power of two): x * fq_inv == x / fq_scale bit for bit
    float4 xv;
FQ8_ELEMS"""

_FQ8_ELEM = r"""    { const float q = metal::clamp(xr.C * fq_inv, -448.0f, 448.0f);
      const uint qb = as_type<uint>(metal::abs(q));
      const uint se = uint(metal::max(int(qb >> 23) - 3, 118));
      const float step = as_type<float>(se << 23), istep = as_type<float>((254u - se) << 23);      // power of two: q * istep == q / step exactly
      xv.C = float(half((metal::rint(q * istep) * step) * fq_scale)); }
"""


def with_fq8(src: str) -> str:
    """`src` (a rot / rot_gather kernel body that loads its input with _XV_LOAD, fp16 input) with the fp8 round trip of that input folded into the load:
    one launch fewer than a separate fake-quant kernel in front, same bits."""
    assert src.count(_XV_LOAD.replace("XV4", "half4")) == 1, "rot template changed"
    block = _FQ8_BLOCK.replace("FQ8_ELEMS", "".join(_FQ8_ELEM.replace(".C", f".{c}") for c in "xyzw"))
    return src.replace(_XV_LOAD.replace("XV4", "half4"), block.strip("\n"))


def perm_store(ptr: str, val: str, half: bool) -> str:
    """Store of the lane's float4 `val` (elements 4 * lane .. 4 * lane + 3 of a 128-block that starts at `ptr`) with the k permutation
    inside every 16-block that the fused EXL3 + NAX kernels (metal_nax) expect: stored position 8 * (q & 1) + 4 * (c >> 1) + 2 * (q >> 1) + (c & 1)
    holds element 4 * q + c of the 16-block (q = lane & 3). The values are the same, only their order inside the 16-block changes."""
    ot = "half" if half else "float"
    return (f"{{ const float4 pv = {val}; device {ot}* pd = (device {ot}*)({ptr}) + (lane >> 2) * 16 + 8 * (lane & 1) + 2 * ((lane >> 1) & 1);\n"
            f"      pd[0] = {ot}(pv.x); pd[1] = {ot}(pv.y); pd[4] = {ot}(pv.z); pd[5] = {ot}(pv.w); }}")


@functools.lru_cache(maxsize=None)
def rot_source(in_half: bool, out_half: bool, fq8: bool = False, perm: bool = False) -> str:
    s = _ROT_V1
    if perm:
        old = "*((device OV4*)(xh + o)) = OV4(float4(v0, v1, v2, v3) * RSQRT);"
        s = _sub(s, old, perm_store("xh + ulong(r) * KD + blk * 128", "float4(v0, v1, v2, v3) * RSQRT", out_half))
    src = (had(s)
           .replace("XV4", "half4" if in_half else "float4").replace("OV4", "half4" if out_half else "float4"))
    assert not fq8 or in_half, "the folded fp8 round trip is for fp16 activations"
    return with_fq8(src) if fq8 else src


@functools.lru_cache(maxsize=None)
def final_source(part_half: bool = False) -> str:
    return had(_FINAL_V1).replace("PV4", "half4" if part_half else "float4")


def had_grid(blocks: int, rows: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """(grid, threadgroup) of the simdgroup Hadamard kernels: 4 blocks of 128 per threadgroup."""
    return (((blocks + 3) // 4) * 128, rows, 1), (128, 1, 1)


# --------------------------------------------------------------------------------------------- decode

_DECODE_SOURCE = r"""
    // Wr^T fp16 [n, k] (inner weight before the Hadamards). One thread per (tile, run g).
    constexpr uint TW = 8 * BITS;
    const uint gid = thread_position_in_grid.x;
    const uint KT = params[0], NT = params[1];
    const uint g = gid & 7, t = gid >> 3;
    if (t >= KT * NT) return;
    // Four consecutive threads-of-8 take four consecutive k tiles of one 16-row block: a row's 4 x 32 bytes leave as one 128-byte line (the plain tile order
    // writes 32-byte pieces, 25 % of a line: the kernel is store bound at 60 GB/s). KT % 4 != 0: the plain order.
    const bool q4 = true && (KT & 3u) == 0u;
    const uint kt = q4 ? ((t >> 2) / NT) * 4u + (t & 3u) : t / NT;
    const uint nt = q4 ? (t >> 2) % NT : t % NT;
    const uint tile = kt * NT + nt;
    const uint wprev = (BITS * g + TW - 1) % TW;
    const device uint* tp = trellis + ulong(tile) * TW;
    LOADS
    const ulong KD = ulong(KT) * 16;
    device half* wlo = w + (ulong(nt) * 16 + g) * KD + kt * 16;
    device half* whi = w + (ulong(nt) * 16 + 8 + g) * KD + kt * 16;
    half lo[16], hi[16];
    RUN
    STORES
"""

# The 16 values of a row slice go to registers first, then leave as 4 x half4 per row (scalar stores would be 32 two-byte writes per thread at a row stride of 2 * KD bytes).
_DECODE_STORES = "\n    ".join(f"*((device half4*)(w{r} + {4 * j})) = half4({r2}[{4 * j}], {r2}[{4 * j + 1}], {r2}[{4 * j + 2}], {r2}[{4 * j + 3}]);"
                             for r, r2 in (("lo", "lo"), ("hi", "hi")) for j in range(4))


def decode_source(K: int, cb: str = "mul1") -> str:
    run = run_decode_lines(K, lambda p, kk, hi, e: f"{'hi' if hi else 'lo'}[{kk}] = {e};", cb)
    return bsub(_DECODE_SOURCE.replace("LOADS", "\n    ".join(load_pipe(K)[1])).replace("RUN", "\n    ".join(run)).replace("STORES", _DECODE_STORES), K)


# ------------------------------------------------------------------------------------------ GEMV partial

_BLK_me1 = r"""    const uint half_ = warp & 1u, split = warp >> 1;
    const uint g = lane & 7;
    const uint nt = blk * 8 + half_ * 4 + (lane >> 3);

    const uint S = TGK * WS;
    const uint chunk = (KT + S - 1) / S;
    const uint ks0 = (kblock * WS + split) * chunk;
    const uint myn = ks0 < KT ? min(chunk, KT - ks0) : 0u;
"""
_BLK_me4 = r"""    const uint lane = thread_index_in_simdgroup;
    const uint warp = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const uint blk = threadgroup_position_in_grid.x;        // 128-column output block
    const uint kblock = threadgroup_position_in_grid.y;
"""
# sum of the WS k-splits of column c (row slot AT) in a fixed order, from threadgroup red[split][half][lane][row slot]
_KSUM = """const uint h = c >> 6, l = ((c & 63) >> 4) * 8 + (c & 7), hl = (c >> 3) & 1;
        float v = 0.0f;
        for (uint j = 0; j < WS; ++j) v += red[j][h][l][AT];"""

_GEMV_SOURCE = r"""
    constexpr uint TW = 8 * BITS;
    constexpr uint WS = 4;                                  // k-splits per threadgroup (x 2 column halves)
""" + _BLK_me4 + r"""    const uint KT = params[0], NT = params[1], TGK = params[2];
    const uint KD = KT * 16, N = NT * 16;
""" + _BLK_me1 + r"""
    ACC_DECL

    const uint wprev = (BITS * g + TW - 1) % TW;
    const device uint* tp = trellis + (ulong(ks0) * NT + nt) * TW;
    const ulong tstride = ulong(NT) * TW;
    const device float4* xp = (const device float4*)(xh + ks0 * 16);

    PRELOAD
    for (uint i = 0; i < myn; ++i) {
        LOAD_WORDS
        X_DECL
        RUN_CODE
        tp += tstride;
        xp += 4;
    }

    // ---- k-splits of this threadgroup -> 128-column partial (fixed order) ----
    threadgroup float red[WS][2][32][2 * MR];
    STORE_RED
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < MR * 128; idx += 256) {
        const uint r = idx >> 7, c = idx & 127;
        """ + _KSUM.replace("AT", "2 * r + hl") + r"""
        part[(ulong(kblock) * MR + r) * N + blk * 128 + c] = v;
    }
"""


HALF_ROWS = 4                                     # ON at 4 rows (real-text NLL vs fp32 rows +0.002 nats, within noise; +4.5 % served MTP decode); >= 2: the fused decode GEMV of that many rows or more multiply-accumulates in packed fp16 (half4 FMA against x staged as half4 by the prologue, flushed into the fp32 accumulators every HALF_FLUSH tiles); 0 = fp32 FMAs. Row results differ from the fp32 bits at one fp16 ulp of the output (KL-gated)
HALF_FLUSH = 4


def half_on(mr: int) -> bool:
    """Packed-fp16 row FMAs for a fused launch of mr rows (HALF_ROWS is a module constant that tools may flip between calls)."""
    return bool(HALF_ROWS) and mr >= HALF_ROWS


def run_decode_half(K: int, mr: int, cb: str = "mul1") -> list[str]:
    """The 32 decoded weights of a run as 8 half4 groups (positions 4m..4m+3: k rows 2j, 2j+1, 8+2j, 9+2j of the 16-slice, j = m // 2), each FMA'd against every
    row's staged half4 of x (xh{r}_{j}) into a half4 accumulator per (row, lo/hi); the accumulators go into the fp32 ones every HALF_FLUSH tiles."""
    mid, srcs = gen_windows(K)
    out = list(mid)
    for m in range(8):
        hh = "hi" if m % 2 else "lo"
        out.append("{ half4 dv = half4(" + ", ".join(f"dec_{cb}({srcs[4 * m + c]})" for c in range(4)) + "); "
                   + " ".join(f"hacc{r}_{hh} = fma(dv, xh{r}_{m // 2}, hacc{r}_{hh});" for r in range(mr)) + " }")
    fl = " ".join(f"a{r}_{h}0 += (float(hacc{r}_{h}.x) + float(hacc{r}_{h}.y)) + (float(hacc{r}_{h}.z) + float(hacc{r}_{h}.w)); hacc{r}_{h} = half4(0);"
                  for r in range(mr) for h in ("lo", "hi"))
    out.append(f"if ((i % {HALF_FLUSH}u) == {HALF_FLUSH - 1}u || i + 1 == myn) {{ {fl} }}")
    return out


def gemv_source(K: int, mr: int, prefetch: bool = True, cb: str = "mul1", half: bool = False) -> str:
    """half: packed-fp16 row FMAs; only valid under fuse_gemv (its prologue stages x as half4, see _FUSED_PRO_HALF)."""
    pre, load_lines = load_pipe(K, prefetch)

    xdecl = []
    for r in range(mr):
        xdecl += [f"half4 xh{r}_{j} = xhp[{j} + {r} * (KD / 4)];" for j in range(4)] if half else x_row(r, lambda q: f"xp[{q} + {r} * (KD / 4)]")
    acc = "\n    ".join(acc_decl(mr))
    store = "\n    ".join(f"red[split][half_][lane][{2 * r}] = a{r}_lo0; red[split][half_][lane][{2 * r + 1}] = a{r}_hi0;" for r in range(mr))

    if af_fold(cb) and not half:                                     # affine folded out of the per-weight decode (see af_fold): y = A * acc + B * sum(x), per row
        acc += "\n    " + " ".join(f"float4 sx{r} = float4(0.0f);" for r in range(mr))
        xdecl += [af_sum(r) for r in range(mr)]
        store = af_store(cb, mr) + "\n    " + store

    run = run_decode_half(K, mr, cb) if half else run_decode_lines(K, fma_rows(mr), cb)
    if half:
        acc += "\n    " + "\n    ".join(f"half4 hacc{r}_lo = half4(0), hacc{r}_hi = half4(0);" for r in range(mr))
    return bsub(_GEMV_SOURCE.replace("ACC_DECL", acc)
            .replace("PRELOAD", "\n    ".join(pre))
            .replace("LOAD_WORDS", "\n        ".join(load_lines))
            .replace("X_DECL", "\n        ".join(xdecl))
            .replace("RUN_CODE", "\n        ".join(run))
            .replace("STORE_RED", store), K)



# ------------------------------------------------------------------------------------------ fused linear (one launch)
# rot + GEMV + finalize of one EXL3 linear in ONE kernel (decode, 1..MAX_ROWS rows). Same grid as the GEMV: (blocks x TGK) threadgroups.
#   prologue  the threadgroup rotates the 128-blocks that cover its own k range into threadgroup memory (same butterfly, same arithmetic as the rot
#             kernel; the fp8 fake quant of the input folds into the load as in with_fq8), then the GEMV body reads x from there
#   tail      each threadgroup stores its partial (fp32 bits, relaxed atomics) and bumps the counter of its 128-column block; the arrival that completes a
#             round (TGK is a power of two, the counter wraps harmlessly and is never reset) sums the TGK partials in k order and runs the finalize butterfly:
#             the same operations in the same order as final_source, so the result is bit-identical to the three-launch path
# The counter array is private to the module and shared between calls: calls that can run concurrently need different counter sets (Mul1Gemv.fused rotates them).
# `fuse_gemv` rewrites any of the GEMV templates (single, same-input group, grouped) with asserted substitutions, like the group kernels do.

_FUSED_PRO = r"""
    threadgroup float sm[SMN];
    threadgroup uint last_;
    {
        // ---- prologue: xh = H128(x * suh) / sqrt(128) for the 128-blocks that cover this threadgroup's k range (all rows) ----
        const uint tb = kblock * WS * chunk;
        const uint eb0 = (tb * 16) / 128;
        const uint eb1 = tb < KT ? (min(tb + WS * chunk, KT) * 16 + 127) / 128 : eb0;
        for (uint rr = 0; rr < MR; ++rr) {
            for (uint bb = eb0 + warp; bb < eb1; bb += 8) {
                const ulong o = XO;
                const float4 xv = float4(*((const device XV4*)(x + o)));
                const float4 sv = float4(*((const device half4*)(SUH)));
                float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
BUTTERFLY
                *((threadgroup float4*)(sm + rr * XSR + (bb - eb0) * 128 + lane * 4)) = float4(v0, v1, v2, v3) * RSQRT;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float4* xp = (const threadgroup float4*)(sm + (ks0 * 16 - ((kblock * WS * chunk * 16) / 128) * 128));
"""

_SYNC_SC = ("        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);\n"
            "        const uint old = atomic_fetch_add_explicit(((device atomic_uint*)(ctr)) + CTRI, 1u, memory_order_relaxed);\n"
            "        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);\n")
_SYNC_POST = "    if (last_ == 0u) return;\n    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);\n"

_LDP_ATOM = """#define LDP(j) float4(as_type<float>(atomic_load_explicit(pb + (ulong(kb) + (j)) * ks, memory_order_relaxed)), as_type<float>(atomic_load_explicit(pb + (ulong(kb) + (j)) * ks + 1, memory_order_relaxed)), \\
                      as_type<float>(atomic_load_explicit(pb + (ulong(kb) + (j)) * ks + 2, memory_order_relaxed)), as_type<float>(atomic_load_explicit(pb + (ulong(kb) + (j)) * ks + 3, memory_order_relaxed)))
        uint kb = 0;
        for (; kb + 4 <= TGK; kb += 4) {                                                // four independent loads in flight, summed in k order
            const float4 p0 = LDP(0), p1 = LDP(1), p2 = LDP(2), p3 = LDP(3);
            acc += p0; acc += p1; acc += p2; acc += p3;
        }
        for (; kb < TGK; ++kb) acc += LDP(0);
#undef LDP
"""

_FUSED_TAIL = r"""
    // ---- tail: the last threadgroup of this column block finalizes ----
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
""" + _SYNC_SC + r"""        last_ = ((old + 1u) & (TGK - 1u)) == 0u ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" + _SYNC_POST + r"""    if (warp < MR) {
TAIL_PRE
        float4 acc = float4(0.0f);
        const device atomic_uint* pb = (const device atomic_uint*)(part + PB);
        const ulong ks = KS;                                                            // stride of one k-split
""" + _LDP_ATOM + r"""        float v0 = acc.x, v1 = acc.y, v2 = acc.z, v3 = acc.w;
BUTTERFLY
        const float4 sv = float4(*((const device half4*)(SVH)));
        const float4 o4 = float4(v0, v1, v2, v3) * RSQRT * sv;
        *((device vec<OT, 4>*)(YOUT)) = vec<OT, 4>(o4);
    }
"""


# the finalize's partial reads: one plain 16-byte load per (k-split, this lane's 4 columns) after the arrival block's fence
_LDP_VEC = """        const device float4* pf4 = (const device float4*)pb;                            // one 16-byte load per (k-split, lane's 4 columns)
        const ulong ks4 = ks / 4;
        uint kb = 0;
        for (; kb + 4 <= TGK; kb += 4) {                                                // four independent loads in flight, summed in k order
            const float4 p0 = pf4[ulong(kb) * ks4], p1 = pf4[ulong(kb + 1) * ks4], p2 = pf4[ulong(kb + 2) * ks4], p3 = pf4[ulong(kb + 3) * ks4];
            acc += p0; acc += p1; acc += p2; acc += p3;
        }
        for (; kb < TGK; ++kb) acc += pf4[ulong(kb) * ks4];
"""


def tail_reads(tail: str) -> str:
    """The finalize's partial reads of the template's scalar atomic loads as one plain float4 load per k-split (same values, same order of the adds)."""
    assert tail.count(_LDP_ATOM) == 1, "fused tail template changed"
    return tail.replace(_LDP_ATOM, _LDP_VEC)


_HALF_STORE = """{
                    threadgroup half* smh = (threadgroup half*)sm;
                    threadgroup half* tph = smh + rr * XSR + (bb - eb0) * 128 + (lane >> 2) * 16;
                    const float4 v4 = float4(v0, v1, v2, v3) * RSQRT;
                    for (uint c = 0; c < 4; ++c) {
                        const uint e = 4 * (lane & 3u) + c;                         // element of the 16-slice -> half4 j = (e & 7) / 2, component (e & 1) + 2 (e >> 3)
                        tph[((e & 7u) >> 1) * 4 + (e & 1u) + ((e >> 3) << 1)] = half(v4[c]);
                    }
                }"""


def stage_half(pro: str) -> str:
    """_FUSED_PRO with the x tile stored as half4 vectors (j = (x[2j], x[2j+1], x[8+2j], x[9+2j]) per 16-slice) instead of float4 columns."""
    old = "                *((threadgroup float4*)(sm + rr * XSR + (bb - eb0) * 128 + lane * 4)) = float4(v0, v1, v2, v3) * " + RSQRT_HAD + ";"
    pro = _sub(pro, old, _HALF_STORE.replace("RSQRT", RSQRT_HAD))
    old = "    const threadgroup float4* xp = (const threadgroup float4*)(sm + (ks0 * 16 - ((kblock * WS * chunk * 16) / 128) * 128));"
    return _sub(pro, old, "    const threadgroup half4* xp = (const threadgroup half4*)((threadgroup half*)sm + (ks0 * 16 - ((kblock * WS * chunk * 16) / 128) * 128));")


def fused_dims(kt: int, tgk: int) -> int:
    """Floats per row of the threadgroup x buffer: the widest k range (in whole 128-blocks) over the TGK k-splits (WS = 4 per threadgroup)."""
    chunk = (kt + tgk * 4 - 1) // (tgk * 4)
    w = 0
    for kb in range(tgk):
        tb = kb * 4 * chunk
        if tb < kt:
            w = max(w, (min(tb + 4 * chunk, kt) * 16 + 127) // 128 - (tb * 16) // 128)
    return w * 128


def fuse_gemv(s: str, mr: int, xsr: int, in_half: bool, fq8: bool, *, xo: str, suh: str, ctri: str, pb: str, ks: str, svh: str, yout: str,
              tail_pre: str = "", xp_old: str = "    const device float4* xp = (const device float4*)(xh + ks0 * 16);\n", prologue: bool = True) -> str:
    """`s` (a gemv_source or a derivative: same-input group, grouped) as a one-launch rot + GEMV + finalize kernel. Expressions (C++ text, in the scope of the
    kernel body): xo = element offset of x for row rr / block bb (rr, bb, lane, KD), suh = pointer of the half4 suh, ctri = counter index, pb = element offset of the
    partial (k-split 0) of row `warp` at this lane's 4 columns, ks = element stride of a k-split, svh = pointer of the half4 svh, yout = pointer of the 4 outputs
    (row `warp`), tail_pre = declarations the finalize needs first, xp_old = the x pointer line of `s` the prologue replaces. The kernel also needs the inputs x, suh, svh, ctr and the outputs part, y(s) declared by the caller.
    prologue=False: no rot in the kernel, the GEMV reads the already rotated xh (input `xh`, a separate rot launch) and only the finalize tail is fused;
    the repeated per-column-block prologue is what makes the one-launch form slower on big linears."""
    half = "half4 xh0_0" in s
    smn = max((mr * xsr + 1) // 2 if half else mr * xsr, 4 * 2 * 32 * 2 * mr)
    xv4 = "half4" if in_half else "float4"
    pro = had(_FUSED_PRO).replace("XV4", xv4)
    if half:                                                                    # packed-fp16 GEMV (gemv_source half=True): x staged as half4 in the run's k order
        pro = stage_half(pro)
        s = s.replace("xhp[", "xp[")
    assert not fq8 or in_half
    if fq8:
        pro = with_fq8(pro)
    pro = pro.replace("SMN", str(smn)).replace("XSR", str(xsr)).replace("XO", xo).replace("SUH", suh)
    tail = tail_reads(had(_FUSED_TAIL)).replace("TAIL_PRE\n", tail_pre + "\n" if tail_pre else "")
    tail = tail.replace("CTRI", ctri).replace("PB", pb).replace("KS", ks).replace("SVH", svh).replace("YOUT", yout)

    def sub(old, new, cnt=1):
        nonlocal s
        assert s.count(old) == cnt, f"gemv template changed: {old!r} x{s.count(old)}"
        s = s.replace(old, new)
    if prologue:
        sub(xp_old, "")
        sub("    for (uint i = 0; i < myn; ++i) {\n", pro + "    for (uint i = 0; i < myn; ++i) {\n")      # after PRELOAD: the first weight loads are in flight during the prologue
        sub("(KD / 4)", f"({xsr} / 4)", mr * 4)
    else:
        sub("    for (uint i = 0; i < myn; ++i) {\n", f"    threadgroup float sm[{smn}];\n    threadgroup uint last_;\n" + "    for (uint i = 0; i < myn; ++i) {\n")
    sub("    threadgroup float red[WS][2][32][2 * MR];\n",
        "    threadgroup_barrier(mem_flags::mem_threadgroup);                       // sm is reused for the k-split reduction\n"
        "    threadgroup float (*red)[2][32][2 * MR] = (threadgroup float (*)[2][32][2 * MR])sm;\n")
    i0 = s.index("        part[")
    i1 = s.index("] = v;\n", i0)
    idx = s[i0 + len("        part["):i1]
    s = (s[:i0] + f"        atomic_store_explicit((device atomic_uint*)(part + ({idx})), as_type<uint>(v), memory_order_relaxed);\n" + s[i1 + len("] = v;\n"):])
    return s + tail


def pair_slots(blocks: int) -> int:
    """arrival counters a launch that stores `blocks` 128-column blocks and their squares needs beside its own (_add_out)"""
    return blocks - 32 if 32 < blocks <= 64 else 0


def norm_scale(eps: float, stored: bool = True) -> str:
    """inv_ = 1 / sqrt(mean(h^2) + eps) of one row h [KD], KD % 128 == 0, from hsq, the squares that the launch of h summed (_add_out), in the order of the adds of the
    add + norm launch (portable_add_rmsnorm_core: one simdgroup per 128 columns up to 32, a longer row wraps): same bits. Up to 8192 columns hsq holds the sum of every
    simdgroup and nothing else is read: a pass over h in each of the ~1000 threadgroups of a product costs what the launch it saves does. A longer row reads h again
    for the simdgroups that hold two pieces or more. stored=False (no hsq: a norm whose row no launch summed): every simdgroup sums from h. Scope: threadgroup sq_[32], warp (of 8), lane; every simdgroup gets inv_."""
    short_ = "    if (KD <= 8192u) inv_ = simd_sum(lane < KD / 128u ? hsq[lane] : 0.0f);\n    else " if stored else "    "
    held = "g_ * 128u + 4096u < KD" if stored else "true"
    other = " else if (lane == 0u) a_ = hsq[g_];" if stored else ""
    return f"""    float inv_ = 0.0f;
{short_}{{
        for (uint g_ = warp; g_ < 32u; g_ += 8u) {{
            float a_ = 0.0f;
            if ({held}) {{
                for (uint i = g_ * 32u + lane; i < KD / 4u; i += 1024u) {{
                    const float4 v = float4(((const device half4*)x)[i]);
                    a_ += v.x * v.x; a_ += v.y * v.y; a_ += v.z * v.z; a_ += v.w * v.w;
                }}
                a_ = simd_sum(a_);
            }}{other}
            if (lane == 0u) sq_[g_] = a_;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_ = simd_sum(sq_[lane]);
    }}
    inv_ = metal::precise::rsqrt(inv_ / float(KD) + {float(eps)!r}f);
"""


def with_norm(s: str, eps: float, stored: bool = True) -> str:
    """`s` (a fused one-row kernel, fp16 input) reading n = rms_norm(x) * nw in place of x. Extra inputs nw (fp16) and, if stored, hsq (norm_scale)."""
    s = _sub(s, "    threadgroup uint last_;\n    {\n", "    threadgroup uint last_;\n    threadgroup float sq_[32];\n" + norm_scale(eps, stored) + "    {\n")
    old = _XV_LOAD.replace("XV4", "half4")
    if old not in s:                                    # the input's fp8 round trip is folded into the load (with_fq8): it reads the normed value
        old = "const float4 xr = float4(*((const device half4*)(x + o)));"
    return _sub(s, old, old.split(" = ")[0] + " = float4(*((const device half4*)(nw + bb * 128 + lane * 4)) * half4(float4(*((const device half4*)(x + o))) * inv_));")


def _add_out(v: str, ctr0: str) -> str:
    """the store of y + rs, both rounded as the add launch rounds them, and of the squares of these 128 columns in sqo[blk]; one simdgroup runs it. Columns 4096 .. 8191
    continue the sums of the simdgroups of the first ones: of such two blocks the later one sums both, in the order of the columns (h goes through `part`, whose
    partials of the block are used up; the arrival is the protocol of the tail). ctr0: the first of the pair_slots counters."""
    return f"""        const half4 h_ = half4(clamp(float4(half4({v})) + float4(*((const device half4*)(rs + blk * 128 + lane * 4))), -65504.0f, 65504.0f));
        *((device half4*)(y + blk * 128 + lane * 4)) = h_;
        float4 q_ = float4(h_);
        float a_ = 0.0f;
        const uint nb_ = N / 128u, g_ = blk % 32u;
        bool own_ = true;
        if (nb_ > 32u && nb_ <= 64u && g_ + 32u < nb_) {{
            device atomic_uint* mine = (device atomic_uint*)(part + blk * 128 + lane * 4);
            for (uint c = 0; c < 4; ++c) atomic_store_explicit(mine + c, as_type<uint>(q_[c]), memory_order_relaxed);
            simdgroup_barrier(mem_flags::mem_device);
            uint n_ = 0u;
            if (lane == 0) {{
                device atomic_uint* pc = (device atomic_uint*)(ctr) + {ctr0} + g_;
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                n_ = atomic_fetch_add_explicit(pc, 1u, memory_order_relaxed);
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                if (n_ == 1u) atomic_store_explicit(pc, 0u, memory_order_relaxed);
            }}
            own_ = simd_broadcast_first(n_) == 1u;
            if (own_) {{
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                const device atomic_uint* first = (const device atomic_uint*)(part + g_ * 128 + lane * 4);
                float4 p_;
                for (uint c = 0; c < 4; ++c) p_[c] = as_type<float>(atomic_load_explicit(first + c, memory_order_relaxed));
                for (uint c = 0; c < 4; ++c) q_[c] = as_type<float>(atomic_load_explicit(first + 4096 + c, memory_order_relaxed));
                a_ += p_.x * p_.x; a_ += p_.y * p_.y; a_ += p_.z * p_.z; a_ += p_.w * p_.w;
            }}
        }}
        if (own_) {{
            a_ += q_.x * q_.x; a_ += q_.y * q_.y; a_ += q_.z * q_.z; a_ += q_.w * q_.w;
            a_ = simd_sum(a_);
            if (lane == 0) sqo[nb_ <= 64u ? g_ : blk] = a_;
        }}"""


def with_add(s: str) -> str:
    """`s` (a fused one-row kernel, fp16 output) storing y + rs. Extra input rs (fp16), extra output sqo [N / 128] fp32."""
    return _sub(s, "        *((device vec<OT, 4>*)(y + ulong(warp) * N + blk * 128 + lane * 4)) = vec<OT, 4>(o4);", _add_out("o4", "params[3] + N / 128u"))


def chain_with_add(s: str) -> str:
    """with_add of an expert chain's down launch (chain_dn_source, one row, YT = half): the combined row is stored as y + rs."""
    return _sub(s, "        *((device vec<YT, 4>*)(y + ulong(r) * N + blk * 128 + lane * 4)) = vec<YT, 4>(out);", _add_out("out", "N / 128u"))


@functools.lru_cache(maxsize=None)
def fused_source(K: int, mr: int, cb: str, in_half: bool, fq8: bool, xsr: int, prefetch: bool = True, prologue: bool = True, half: bool = False) -> str:
    """The fused single linear. Inputs x, suh (fp16), svh (fp16), trellis, params u32 [KT, NT, TGK, counter base], ctr (u32); outputs part (scratch), y.
    prologue=False: GEMV + finalize only, inputs xh (rotated, fp32) instead of x / suh."""
    return fuse_gemv(gemv_source(K, mr, prefetch, cb, half=half and prologue), mr, xsr, in_half, fq8, prologue=prologue,
                     xo="ulong(rr) * KD + bb * 128 + lane * 4", suh="suh + bb * 128 + lane * 4", ctri="params[3] + blk",
                     pb="ulong(warp) * N + blk * 128 + lane * 4", ks="ulong(MR) * N", svh="svh + blk * 128 + lane * 4",
                     yout="y + ulong(warp) * N + blk * 128 + lane * 4")


@functools.lru_cache(maxsize=None)
def gemv_rg_source(K: int, cb: str = "mul1", mr: int = 4) -> str:
    """gemv_source(K, mr) for ANY number of rows, one launch: grid z = (group of the weights) * row groups + row group, mr rows per row group.
    Every row group is the mr-row kernel on its own rows, so the arithmetic of a row (and its bits) is that of the mr-row launch; the last row
    group re-reads its final row for the rows it does not have (their results are not stored).
    params u32 [KT, NT, TGK, ROWS, GN]: ROWS rows per weight group, GN weight groups (1 for a plain linear; trellis words of group zg at
    zg * KT * NT * TW, its xh rows at zg * ROWS). Output part [TGK, GN * ROWS, N] f32."""
    t = gemv_source(K, mr, False, cb)
    t = _sub(t, "const uint KT = params[0], NT = params[1], TGK = params[2];",
             "const uint KT = params[0], NT = params[1], TGK = params[2], ROWS = params[3], GN = params[4];\n"
             "    const uint RGN = (ROWS + MR - 1) / MR, zz = threadgroup_position_in_grid.z, zg = zz / RGN, rbase = (zz % RGN) * MR;")
    t = _sub(t, "const device uint* tp = trellis + (ulong(ks0) * NT + nt) * TW;",
             "const device uint* tp = trellis + ulong(zg) * (ulong(KT) * NT * TW) + (ulong(ks0) * NT + nt) * TW;")
    t = _sub(t, "(const device float4*)(xh + ks0 * 16);", "(const device float4*)(xh + ulong(zg) * ROWS * KD + ks0 * 16);")
    for r in range(mr):
        t = _sub(t, f" + {r} * (KD / 4)]", f" + min(rbase + {r}u, ROWS - 1u) * (KD / 4)]", 4)
    t = _sub(t, "part[(ulong(kblock) * MR + r) * N + blk * 128 + c] = v;",
             "if (rbase + r < ROWS) part[((ulong(kblock) * GN + zg) * ROWS + rbase + r) * N + blk * 128 + c] = v;")
    return t


# ================================================================================================ MoE gather kernels
# One MoE layer at decode (1..4 rows, top-k experts per row) in five launches. Pair p = row * TOPK + j owns expert ids[p].
#   rot_gather      xh[p*NPROJ+proj]  = H128(x[p / DIV] * suh_proj[e]) / sqrt(128)                    (gate and up share one launch)
#   gemv_gather     part[(p*NPROJ+proj)*TGK + kb]  = trellis partial of expert e (K read from the table, uniform per threadgroup)
#   mid             act = silu(min(gate, L)) * clip(up, -L, L) [* w] [fp8 fake quant]; xh2[p] = H128(act * suh_down[e]) / sqrt(128)
#   gemv_gather     (NPROJ = 1) down projection partials
#   final_gather    y[row] = sum_j [w_j *] H128(sum_kb part)/sqrt(128) * svh_down[e_j]                 (fp32, j in order)
# Stacked layout: convert_stack.py (ragged-u32-v1). Same per-weight arithmetic and order as gemv_source (bit-identical partials).

HEADER_MOE = HEADER + "\n#pragma METAL fp contract(off)\n"

# ---- integer-form decoders (routed MoE; HEADER_MOE_ROOF is added to the header of the kernels that use them) ----
# Same values as dec_mul1 / dec_mul1fd bit for bit (exhaustive over all 65536 states in tests/test_moeroof.py), fewer integer ops:
#   lane sum:   (t * 0x00010001) puts lo + hi in the upper 16 bits (lanes <= 510 each, no carry); the + 0x64000000 builds the half bits 0x6400 + S
#               in the same imad and the half is read from the upper register half (as_type<half2>(..).y): replaces shr, add, add.
#   byte pairs: (h & m) + ((h >> 8) & m) == h - 255 * ((h >> 8) & m)  (h = e + 256 * o per lane): shr, and, imad instead of and, shr, and, add.
_BLK_me3 = r"""inline half dec_mul1r1(uint s)                                  // dec_mul1, lane sum by imad
{
    uint h = s * 0x83DCD12Du;
    uint t = (h & 0x00ff00ffu) + ((h >> 8) & 0x00ff00ffu);
    half r = as_type<half2>(t * 0x00010001u + 0x64000000u).y;
    return fma(r, as_type<half>(ushort(0x1eee)), as_type<half>(ushort(0xc931)));
}

inline half dec_mul1r2(uint s)                                  // dec_mul1, lane sum by imad and byte pairs by one subtract-imad
{
    uint h = s * 0x83DCD12Du;
    uint t = h - 255u * ((h >> 8) & 0x00ff00ffu);
    half r = as_type<half2>(t * 0x00010001u + 0x64000000u).y;
    return fma(r, as_type<half>(ushort(0x1eee)), as_type<half>(ushort(0xc931)));
}
"""
HEADER_MOE_ROOF = r"""
""" + _BLK_me3 + r"""
inline half2 dec_mul1fdr(uint s)                                // dec_mul1fd with the byte pairs by one subtract-imad
{
    uint h = s * 0x83DCD12Du;
    return as_type<half2>(h - 255u * ((h >> 8) & 0x00ff00ffu));
}

inline half dec_mul1fgr(uint s)                                 // dec_mul1fg by the same imad
{
    const half2 v = dec_mul1fdr(s);
    return v.x + v.y;
}
"""

# Dense (non-routed) profile: the same two exact decoders without the MoE header's `#pragma METAL fp contract(off)`
# (the dense kernels keep the default contraction they were calibrated with).
DEC_R1R2 = r"""
""" + _BLK_me3
HEADER_ROOF = HEADER + DEC_R1R2                 # dense header for the mul1r1 / mul1r2 decode (dec_mul1fd is already in HEADER)
_ROOF_CBS = ("mul1r1", "mul1r2", "mul1fdr")


FOLD_ROWS = 2            # dense rows up to here take the folded decode; from HALF_ROWS on the packed fp16 products need the finished weight, and 3 rows keep the bits of 4


def dense_cb(cb: str, rows: int = 0) -> str:
    """Decode of a dense (non-routed) trellis GEMV of `rows` rows. mul1: up to FOLD_ROWS rows the byte sum alone, its affine applied once per output (mul1fg); above,
    the finished weight with the lane sum by imad (mul1r1, the bits of mul1). Every other codebook is unchanged.
    M5 Ultra, dependent chain of 24 matrices of 5120 x 17408, 3 to 5 bits: 1 row 15.54 -> 14.44 ms, 2 rows 18.95 -> 17.67; folded at 4 rows 21.9 -> 28.5."""
    if cb != "mul1":
        return cb
    return "mul1fg" if 1 <= rows <= FOLD_ROWS else "mul1r1"


def dense_header(cb: str) -> str:
    return HEADER_ROOF if cb in _ROOF_CBS else HEADER



_ROT_GATHER = r"""
    // xh[p * NPROJ + proj] = H128(x[p / DIV] * suh_proj[ids[p]]) / sqrt(128). One simdgroup per (128-block, pair*proj).
    const uint lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint zz = threadgroup_position_in_grid.y;
    const uint KD = params[0], DIV = params[1];
    if (blk * 128 >= KD) return;
    const uint p = zz / NPROJ;
    const uint e = uint(ids[p]);
    const device half* sp = SUHSEL + ulong(e) * KD;
    const ulong o = ulong(p / DIV) * KD + blk * 128 + lane * 4;
    const float4 xv = float4(*((const device XV4*)(x + o)));
    const float4 sv = float4(*((const device half4*)(sp + blk * 128 + lane * 4)));
    float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
BUTTERFLY
    *((device float4*)(xh + ulong(zz) * KD + blk * 128 + lane * 4)) = float4(v0, v1, v2, v3) * RSQRT;
"""


@functools.lru_cache(maxsize=None)
def rot_gather_source(nproj: int, in_half: bool, fq8: bool = False) -> str:
    sel = "suh0" if nproj == 1 else "((zz % 2u) ? suh1 : suh0)"
    src = (had(_ROT_GATHER).replace("NPROJ", str(nproj))
           .replace("SUHSEL", sel).replace("XV4", "half4" if in_half else "float4"))
    assert not fq8 or in_half, "the folded fp8 round trip is for fp16 activations"
    return with_fq8(src) if fq8 else src


@functools.lru_cache(maxsize=None)
def rot_gather_perm_source(nproj: int, in_half: bool, fq8: bool = False, half: bool = True) -> str:
    """rot_gather with xh stored in the run's k order (perm_store: j = (x[2j], x[2j+1], x[8+2j], x[9+2j]) per 16-slice): as half for the packed-fp16 grouped
    GEMV, as float for the union GEMV."""
    s = rot_gather_source(nproj, in_half, fq8)
    old = "*((device float4*)(xh + ulong(zz) * KD + blk * 128 + lane * 4)) = float4(v0, v1, v2, v3) * " + RSQRT_HAD + ";"
    return _sub(s, old, perm_store("xh + ulong(zz) * KD + blk * 128", "float4(v0, v1, v2, v3) * " + RSQRT_HAD, half))


_GATHER_GEMV = r"""
    constexpr uint WS = 4;                                  // k-splits per threadgroup (x 2 column halves)
""" + _BLK_me4 + r"""    const uint zz = threadgroup_position_in_grid.z;         // pair * NPROJ + proj
    const uint KT = params[0], NT = params[1], TGK = params[2];
    const uint KD = KT * 16, N = NT * 16;
    const uint p = zz / NPROJ;
    const uint e = uint(ids[p]);
    TRSEL
    const uint K = uint(kk[e]);
    const device uint* tbase = trellis + off[e];
""" + _BLK_me1 + r"""
    float a0_lo0 = 0.0f, a0_hi0 = 0.0f;
    float4 sx0 = float4(0.0f);
    const device float4* xp0 = (const device float4*)(xh + ulong(zz) * KD + ks0 * 16);
    BODIES

    // ---- k-splits of this threadgroup -> 128-column partial (fixed order) ----
    threadgroup float red[WS][2][32][2];
    AFSTORE
    red[split][half_][lane][0] = a0_lo0; red[split][half_][lane][1] = a0_hi0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 128; idx += 256) {
        const uint c = idx;
        """ + _KSUM.replace("AT", "hl") + r"""
        part[(ulong(zz) * TGK + kblock) * N + blk * 128 + c] = v;
    }
"""

_BLK_me5 = r"""        constexpr uint TW = 8 * KV;
        const uint wprev = (KV * g + TW - 1) % TW;
        const device uint* tp = tbase + (ulong(ks0) * NT + nt) * TW;
        const ulong tstride = ulong(NT) * TW;
"""
_GATHER_BODY_PF = r"""{
""" + _BLK_me5 + r"""        const device float4* xp = xp0;
        DECL_NEXT
        if (myn > 0u) { LOAD_NEXT }
        for (uint i = 0; i < myn; ++i) {
            COPY_CUR
            if (i + 1u < myn) { tp += tstride; LOAD_NEXT }                  // prefetch: the next tile's words are in flight while this one decodes
            X_DECL
            RUN_CODE
            xp += 4;
        }
    }"""


def sel2(src: str, pj: str) -> str:
    """nproj == 2: off / kk of the two projections may sit in the constant address space while trellis is device, so a `const device` pointer cannot be
    chosen with `?:`. Select the scalar instead (the one-projection sources never go through here)."""
    return src.replace("kk[e]", f"({pj} ? kk1[e] : kk0[e])").replace("off[e]", f"({pj} ? off1[e] : off0[e])")


def _trsel(nproj: int, name: str = "pj1", cond: str = "pj != 0u") -> str:
    """The trellis / offset tables a pair decodes from: the only projection, or the trellis of projection `cond`."""
    if nproj == 1:
        return "const device uint* trellis = tr0; const device uint* off = off0; const device uint8_t* kk = kk0;"
    return f"const bool {name} = {cond}; const device uint* trellis = {name} ? tr1 : tr0;"


def gather_gemv_source(Ks: tuple[int, ...], nproj: int, cb: str = "mul1", ragged: str | None = None) -> str:
    """Gather GEMV partial for the bit widths `Ks` (a runtime branch on the expert's K, uniform per threadgroup).
    Inputs: xh [NZ, KD] f32, ids [npairs] i32, trellis{0,1} u32, off{0,1} u32 [E+1], kk{0,1} u8 [E], params [KT, NT, TGK].
    Output part [NZ, TGK, N] f32 (NZ = npairs * nproj).
    One k tile of the pair's trellis is in flight ahead of the decode (software prefetch: loads reordered only, same bits)."""
    trsel = _trsel(nproj, "pj", "(zz % 2u) != 0u")
    af = af_fold(cb)
    xdecl = x_row(0, lambda q: f"xp[{q}]") + ([af_sum(0)] if af else [])
    afstore = af_store(cb, 1) if af else ""

    bodies = []
    for K in Ks:
        loads, unpack = gen_loads(K)
        run = run_decode_lines(K, fma_rows(1), cb)
        decl = " ".join(f"{t} n_{v};" for v, t, _ in loads)
        nxt = " ".join(f"n_{v} = {e};" for v, _, e in loads)
        cur = "\n            ".join(f"{t} {v} = n_{v};" for v, t, _ in loads)
        body = ksub(_GATHER_BODY_PF, K).replace("DECL_NEXT", decl).replace("LOAD_NEXT", nxt).replace("COPY_CUR", cur + "\n            " + "\n            ".join(unpack))
        bodies.append(body.replace("X_DECL", "\n            ".join(xdecl)).replace("RUN_CODE", "\n            ".join(run)).replace("KV", str(K)))
    chain = " else ".join(f"if (K == {K}u) {b}" for K, b in zip(Ks, bodies))
    src = _GATHER_GEMV.replace("NPROJ", str(nproj)).replace("TRSEL", trsel).replace("BODIES", chain).replace("AFSTORE", afstore)
    if nproj == 2:
        src = sel2(src, "pj")
    if ragged:
        src = _ragged_widths(src, ragged)
    return src


def _ragged_widths(src: str, side: str) -> str:
    """per-expert intermediate width iof[e] (input `iof`): strides stay those of the widest expert (params), the tile extent is the expert's own.
    "up" (gate / up): a 128-column output block past I_e writes zeros and ends; "down": the k extent is I_e / 16 tiles."""
    src = _sub(src, "const uint KT = params[0], NT = params[1], TGK = params[2];", "const uint KT0 = params[0], NT0 = params[1], TGK = params[2];")
    src = _sub(src, "const uint KD = KT * 16, N = NT * 16;", "const uint KD = KT0 * 16, N = NT0 * 16;")
    own = "const uint KT = uint(iof[e]) / 16u, NT = NT0;" if side == "down" else \
        "const uint KT = KT0, NT = uint(iof[e]) / 16u;\n    if (blk * 8u >= NT) {\n        for (uint c = tid; c < 128u; c += 256u) part[(ulong(zz) * TGK + kblock) * N + blk * 128 + c] = 0.0f;\n        return;\n    }"
    return _sub(src, "const uint e = uint(ids[p]);", "const uint e = uint(ids[p]);\n    " + own)


_UNION_GEMV = r"""
    constexpr uint WS = 4;                                  // k-splits per threadgroup (x 2 column halves)
    threadgroup float red[WS][2][32][2];                    // one row at a time: threadgroup memory (occupancy) does not grow with the members
""" + _BLK_me4 + r"""    const uint zz = threadgroup_position_in_grid.z;         // pair * NPROJ + proj
    const uint KT = params[0], NT = params[1], TGK = params[2], NPAIRS = params[3];
    const uint KD = KT * 16, N = NT * 16;
    const uint p = zz / NPROJ;
    const uint pj = zz - p * NPROJ;
    const int eid = ids[p];
    // Members = every pair routed to this expert (at most one per row). The lowest pair leads and does all the work: the
    // trellis of the expert is decoded once and applied to the inputs of all members; the other threadgroups end here.
    uint mem[MOST];
    uint m = 0u;
    bool led = false;
    for (uint q0 = 0u; q0 < NPAIRS; q0 += 32u) {                       // 32 pairs a step, one a lane
        const uint q = q0 + lane;
        uint hit = simd_or((q < NPAIRS && ids[min(q, NPAIRS - 1u)] == eid) ? (1u << lane) : 0u);
        if (q0 <= p && p < q0 + 32u) led = led || (hit & ((1u << (p - q0)) - 1u)) != 0u;
        else if (q0 < p) led = led || hit != 0u;
        while (hit != 0u && m < MOST) { mem[m++] = q0 + ctz(hit); hit &= hit - 1u; }
    }
    if (led) return;
    TRSEL
    const uint e = uint(eid);
    const uint K = uint(kk[e]);
    const device uint* tbase = trellis + off[e];
""" + _BLK_me1 + r"""    BODIES
"""

_UNION_BODY = r"""{
""" + _BLK_me5 + r"""        ACC_DECL
        XP_DECL
        for (uint i = 0; i < myn; ++i) {
            LOAD_WORDS
            X_DECL
            RUN_CODE
            tp += tstride;
            XP_ADV
        }
        STORE_RED
    }"""


UNION_ROWS = 32          # most rows of a union call: the chain keeps one bit a member
_UNION_PASS = 8          # rows one decode is applied to at once; an expert with more members is decoded again for the next ones
_RUN_POS = [4 * (k % 8 >> 1) + 2 * (k >> 3) + (k & 1) for k in range(16)]   # where perm_store puts element k of a 16-slice


def union_gemv_source(Ks: tuple[int, ...], nproj: int, cb: str = "mul1", most: int = UNION_ROWS, cb1: str | None = None) -> str:
    """Union GEMV partial: like gather_gemv_source, but pairs routed to the same expert share one decode of its trellis, and xh comes in the run's k order
    (rot_gather_perm_source / mid_perm_source, fp32): 8 weights in a row then take one float4 of each member.
    The leader threadgroup (lowest pair index of the expert) accumulates one row per member: a body for 1 .. _UNION_PASS members, picked at runtime, more of
    them by passes of that many; the other threadgroups of the expert return at once. Output layout of the gather kernel, params[3] = number of pairs,
    `most` = the rows of the call at most.
    cb1: decode of the experts only one row picked (default cb): the gather kernel's arithmetic in its order, so its bits. cb: decode of the shared ones, one
    multiply-accumulate per row; a folded cb (mul1fgr) sums the same integers as cb1's mul1fdr, in another order."""
    cb1 = cb1 or cb
    assert 1 <= most <= UNION_ROWS
    widest = min(most, _UNION_PASS)

    def body(K: int, mv: int) -> str:
        solo, paged = mv == 1, mv == widest < most                             # paged: members c0 .. c0 + mv - 1
        at = [f"c0 + {r}u" if paged else f"{r}u" for r in range(mv)]
        pre, load_lines = load_pipe(K, solo)
        acc, fold = acc_decl(mv), ""
        # two constant indices, not one computed: mem stays in registers (shared experts 7 % faster)
        xpd = [f"const device float4* xp{r} = (const device float4*)(xh + ulong(({f'{at[r]} < m ? mem[{at[r]}] : ' if r else ''}mem[{at[0]}]) * NPROJ + pj) * KD + ks0 * 16);"
               for r in range(mv)]
        xel = lambda v, k: f"{v}{_RUN_POS[k] // 4}.{'xyzw'[_RUN_POS[k] % 4]}"
        if solo:
            xdecl = [f"float4 xr{q} = xp0[{q}];" for q in range(4)] + [f"float x0_{k} = {xel('xr', k)};" for k in range(16)]
            if af_fold(cb1):                                                   # sum(x) in the gather kernel's order
                xdecl += [f"float4 xq0_{q} = float4({', '.join(f'x0_{4 * q + c}' for c in range(4))});" for q in range(4)] + [af_sum(0)]
                acc, fold = acc + ["float4 sx0 = float4(0.0f);"], af_store(cb1, 1)
            run = run_decode_lines(K, fma_rows(1), cb1)
        else:
            rows = fma_rows(mv, lambda r, k: xel(f"g{r}_", k))

            def emit(p, k, hi, e):                                             # a group of 8 weights reads one float4 of every member
                load = " ".join(f"const float4 g{r}_{p // 8} = xp{r}[{p // 8}];" for r in range(mv)) if p % 8 == 0 else ""
                return ("{ " + load + " " if load else "") + rows(p, k, hi, e) + (" }" if p % 8 == 7 else "")
            xdecl, run = [], run_decode_lines(K, emit, cb)
            if af_fold(cb):                                                    # sum(x) once per member, shared out over the lanes
                A, B = af_consts(cb)
                fold = " ".join(f"{{ const device float4* xs = (const device float4*)(xh + ulong(mem[min({at[r]}, m - 1u)] * NPROJ + pj) * KD + ks0 * 16); float sx = 0.0f; "
                                f"for (uint i = lane; i < myn * 4u; i += 32u) {{ const float4 q = xs[i]; sx += (q.x + q.y) + (q.z + q.w); }} const float bs = {B} * simd_sum(sx); "
                                f"a{r}_lo0 = fma(a{r}_lo0, {A}, bs); a{r}_hi0 = fma(a{r}_hi0, {A}, bs); }}" for r in range(mv))
        store = fold + "\n        " + "\n        ".join(
            f"if (m > {at[r]}) {{ red[split][half_][lane][0] = a{r}_lo0; red[split][half_][lane][1] = a{r}_hi0;\n"
            "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "            for (uint idx = tid; idx < 128; idx += 256) {\n"
            "                const uint c = idx;\n        " + _KSUM.replace("AT", "hl") + "\n"
            f"                part[(ulong(mem[{at[r]}] * NPROJ + pj) * TGK + kblock) * N + blk * 128 + c] = v;\n"
            "            }\n"
            "            threadgroup_barrier(mem_flags::mem_threadgroup); }"
            for r in range(mv))
        text = (ksub(_UNION_BODY, K).replace("ACC_DECL", "\n        ".join(acc)).replace("XP_DECL", "\n        ".join(xpd + pre))
                .replace("LOAD_WORDS", "\n            ".join(load_lines)).replace("X_DECL", "\n            ".join(xdecl)).replace("RUN_CODE", "\n            ".join(run))
                .replace("XP_ADV", " ".join(f"xp{r} += 4;" for r in range(mv))).replace("STORE_RED", store).replace("KV", str(K)))
        return f"for (uint c0 = 0u; c0 < m; c0 += {mv}u) {text}" if paged else text

    def per_k(K: int) -> str:
        return " else ".join(f"if ({f'm <= {mv}u' if mv < widest else 'true'}) {body(K, mv)}" for mv in range(1, widest + 1))

    chain = " else ".join(f"if (K == {K}u) {{ {per_k(K)} }}" for K in Ks)
    src = _UNION_GEMV.replace("BODIES", chain).replace("NPROJ", str(nproj)).replace("MOST", str(most)).replace("TRSEL", _trsel(nproj))
    return sel2(src, "pj1") if nproj == 2 else src


# ---------------------------------------------------------------------------------- grouped experts (several rows per expert)
# Pairs (row, expert) are grouped by expert on the GPU: group_plan lists, per expert read, its member pairs (ascending pair index), in five
# classes by member count k (GROUP_CLASSES). grouped_gemv decodes the trellis of each listed expert ONCE per pass and applies it to the
# rows of the class (1, 2, 3, 4 or 8 member rows per pass, x in registers like the dense row-group kernel); k > 8 loops over passes.
# 3:3 has its own class: a 3-member group in the 4-row pass paid for a dead row (served MTP3 +1.3 %, identical text, ab20). A k == 1 group is
# the gather kernel's arithmetic (same fma order), so every row's partial is bit-identical to the per-row path.

GROUP_CLASSES = ((1, 1), (2, 2), (3, 3), (4, 4), (5, 8))      # (lowest k, rows per pass; the last class loops over passes for more members): a group of k members runs in the class with the highest lowest-k <= k
def group_classes(hotk: int = 0) -> tuple[tuple[int, int], ...]:
    """The classes the GEMV kernel serves: all of GROUP_CLASSES, or those below `hotk` when groups of hotk or more rows go to the NAX GEMM."""
    return tuple(c for c in GROUP_CLASSES if not hotk or c[0] < hotk)


def plan_caps(npairs: int, hotk: int = 0) -> tuple[int, ...]:
    """Slot capacity of each GEMV class (a group of k >= lo members takes lo pairs: at most npairs // lo groups)."""
    return tuple(npairs // lo for lo, _ in group_classes(hotk))


def hot_cap(npairs: int, hotk: int) -> int:
    """Slots of the NAX groups (k >= hotk): at most npairs // hotk."""
    return npairs // hotk


# Per-class slot layout for up to NPMAX pairs (256, or 1024 for a CED decoder-tail pass of 128 rows x top-6), one threadgroup of 256 threads, each owning
# the pairs tid, tid + 256, ...: count + rank over all pairs, class position, slot fill.
_GROUP_PLAN = r"""
    // Outputs: lead[slot] = leader pair (lowest pair of the expert) of each group of the class (class 0 slots first, then class 1, ...; ~0u = empty),
    // cnt_[leader] = members, mem[leader * ROWS + j] = member pairs ascending.
    // HOTK > 0: groups of HOTK or more members are not listed; they are the rows of a NAX GEMM: hrow[pair] = row of the pair when the hot
    // groups are laid out one after the other (~0u for the others), heids[l] = expert of hot group l, roff_gu / roff_d = row offsets of
    // the groups for the gate + up launch (up rows after gate rows) and the down launch, hinfo[0] = hot rows.
    const uint tid = thread_position_in_threadgroup.x;
    const uint NP = params[0], ROWS = params[1];
    threadgroup uint cls_[NPMAX];
    threadgroup uint pos_[NPMAX];
    threadgroup uint cntv[NPMAX];
    threadgroup uint first_[NPMAX];
    threadgroup uint rank_[NPMAX];
    threadgroup uint pre_[HOTCAP1];
    for (uint p = tid; p < NP; p += 256u) {
        const int e = ids[p];
        uint cnt = 0, rank = 0, first = p;
        bool seen = false;
        for (uint q = 0; q < NP; ++q) if (ids[q] == e) { if (!seen) { first = q; seen = true; } cnt += 1; if (q < p) rank += 1; }
        uint c = NCLS + 1;                                 // not a leader
        if (rank == 0) {
            c = 0; for (uint k = 1; k < NCLS; ++k) if (cnt >= LOWK[k]) c = k;
            HOTCLASS
            if (c < NCLS) {
                cnt_[p] = cnt;
                uint j = 0;
                for (uint q = 0; q < NP; ++q) if (ids[q] == e) mem[p * ROWS + j++] = q;
            }
        }
        cls_[p] = c;
        cntv[p] = cnt;
        first_[p] = first;
        rank_[p] = rank;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < NP; p += 256u) {
        uint pos = 0;
        if (cls_[p] <= NCLS) for (uint q = 0; q < p; ++q) pos += (cls_[q] == cls_[p]) ? 1u : 0u;
        pos_[p] = pos;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0;
    for (uint k = 0; k < NCLS; ++k) {
        const uint cap = NP / LOWK[k];
        for (uint s = tid; s < cap; s += 256u) {
            uint v = 0xffffffffu;
            for (uint q = 0; q < NP; ++q) if (cls_[q] == k && pos_[q] == s) v = q;
            lead[base + s] = v;
        }
        base += cap;
    }
    HOTCODE
"""

_HOT_PLAN = r"""
    for (uint s = tid; s <= GH; s += 256u) {              // rows before hot group s
        uint sum = 0;
        for (uint q = 0; q < NP; ++q) if (cls_[q] == NCLS && pos_[q] < s) sum += cntv[q];
        pre_[s] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < NP; p += 256u) {
        const uint fp = first_[p];
        hrow[p] = (cls_[fp] == NCLS) ? pre_[pos_[fp]] + rank_[p] : 0xffffffffu;
    }
    for (uint s = tid; s < GH; s += 256u) {
        int he = 0;
        for (uint q = 0; q < NP; ++q) if (cls_[q] == NCLS && pos_[q] == s) he = ids[q];
        heids[s] = he;
        roff_gu[s] = pre_[s];
        roff_gu[GH + s] = pre_[GH] + pre_[s];
        roff_d[s] = pre_[s];
    }
    if (tid == 0) { roff_gu[2 * GH] = 2 * pre_[GH]; roff_d[GH] = pre_[GH]; hinfo[0] = pre_[GH]; }
"""


@functools.lru_cache(maxsize=None)
def group_plan_source(hotk: int = 0, big: bool = False, np_max: int = 1024) -> str:
    """Inputs: ids [NP] i32, params u32 [NP, ROWS]. Outputs: lead u32 [sum(plan_caps(NP))], cnt_ u32 [NP], mem u32 [NP * ROWS]; with hotk also
    hrow u32 [NP], heids i32 [GH], roff_gu u32 [2 * GH + 1], roff_d u32 [GH + 1], hinfo u32 [1] (GH = hot_cap(NP, hotk)). NP <= 256.
    big: NP up to np_max instead of 256 (pf_tail_grp)."""
    cap = np_max if big else 256
    cl = group_classes(hotk)
    lowk = "constexpr uint LOWK[" + str(len(cl)) + "] = {" + ", ".join(f"{lo}u" for lo, _ in cl) + "};\n"
    src = _GROUP_PLAN.replace("NCLS", str(len(cl)))
    if hotk:
        src = (src.replace("HOTCLASS", f"if (cnt >= {hotk}u) c = {len(cl)}u;").replace("HOTCODE", _HOT_PLAN.replace("NCLS", str(len(cl))))
               .replace("HOTCAP1", str(cap // hotk + 1)).replace("GH", f"(NP / {hotk}u)"))
    else:
        src = src.replace("HOTCLASS", "").replace("HOTCODE", "").replace("HOTCAP1", "1")
    return lowk + src.replace("NPMAX", str(cap))


_GROUPED_GEMV = r"""
    constexpr uint WS = 4;                                  // k-splits per threadgroup (x 2 column halves)
""" + _BLK_me4 + r"""    const uint zz = threadgroup_position_in_grid.z;         // slot * NPROJ + proj
    const uint KT = params[0], NT = params[1], TGK = params[2], NP = params[3], ROWS = params[4];
    const uint KD = KT * 16, N = NT * 16;
    const uint slot = zz / NPROJ;
    const uint pj = zz - slot * NPROJ;
    const uint lp = lead[slot];
    if (lp == 0xffffffffu) return;
    const uint cnt = (slot < NP) ? 1u : cnt_[lp];                         // class 0 (the first NP slots) holds the single-member groups
    const device uint* mm = mem + ulong(lp) * ROWS;
    const int eid = ids[lp];
    TRSEL
    const uint e = uint(eid);
    const uint K = uint(kk[e]);
    PREVCOPY
    const device uint* tbase = trellis + off[e];
""" + _BLK_me1 + r"""    RED_DECL
    uint cbase[NCLS + 1];
    CBASE
    BODIES
"""

_GROUPED_BODY = r"""{
        constexpr uint TW = 8 * KV;
        constexpr uint MR = MRV;
        const uint wprev = (KV * g + TW - 1) % TW;
        const device uint* tp0 = tbase + (ulong(ks0) * NT + nt) * TW;
        const ulong tstride = ulong(NT) * TW;
        for (uint c0 = 0; c0 < cnt; c0 += MR) {
            const device uint* tp = tp0;
            XP_DECL
            ACC_DECL
            for (uint i = 0; i < myn; ++i) {
                LOAD_WORDS
                X_DECL
                RUN_CODE
                tp += tstride;
                XP_ADV
            }
            STORE_RED
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < MR * 128; idx += 256) {
                const uint r = idx >> 7, c = idx & 127;
                if (c0 + r < cnt) {
                    """ + _KSUM.replace("AT", "2 * r + hl") + """
                    part[(ulong(mm[c0 + r] * NPROJ + pj) * TGK + kblock) * N + blk * 128 + c] = v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }"""


@functools.lru_cache(maxsize=None)
def grouped_gemv_source(Ks: tuple[int, ...], nproj: int, cb: str = "mul1", hotk: int = 0, prev: bool = False, half: bool = False) -> str:
    """Grouped GEMV partial for `Ks` bit widths. Inputs: xh [npairs * nproj, KD] f32, lead / cnt_ / mem (group_plan), ids [NP] i32, trellis{0,1},
    off{0,1}, kk{0,1}, params u32 [KT, NT, TGK, NP, ROWS]. Grid z = (C0 + C1 + C2) * nproj: slots are laid out class by class (plan_caps), a class runs
    its GROUP_CLASSES rows per pass. Output part [npairs * nproj, TGK, N] f32, same layout and bits as gather_gemv_source.
    prev: extra input pprev (a part of the same shape); a slot whose expert bitrate is not in Ks copies its members' partials from pprev (per-bitrate
    passes over one plan: pass 1 writes its class, every later pass computes its own class and carries the rest through)."""
    assert not (half and af_fold(cb))
    trsel = _trsel(nproj)

    def body(K: int, mrv: int) -> str:
        load_lines = load_pipe(K)[1]
        xt = "half4" if half else "float4"
        xp = "\n            ".join(
            f"const device {xt}* xp{r} = (const device {xt}*)(xh + ulong(mm[min(c0 + {r}u, cnt - 1u)] * NPROJ + pj) * KD + ks0 * 16);" for r in range(mrv))
        xdecl = []
        hfma = half and half_on(mrv)                                    # half-staged x; classes below HALF_ROWS widen it back and FMA in fp32
        for r in range(mrv):
            if hfma:
                xdecl += [f"half4 xh{r}_{q} = xp{r}[{q}];" for q in range(4)]
                continue
            if half:
                xdecl += [f"half4 xs{r}_{q} = xp{r}[{q}];" for q in range(4)]
                pos = lambda k: 4 * (k >> 1) + (k & 1) if k < 8 else 4 * ((k - 8) >> 1) + 2 + (k & 1)
                xdecl += [f"float x{r}_{k} = float(xs{r}_{pos(k) // 4}.{'xyzw'[pos(k) % 4]});" for k in range(16)]
                continue
            xdecl += x_row(r, lambda q: f"xp{r}[{q}]")
        acc = "\n            ".join(a + (f" half4 hacc{r}_lo = half4(0), hacc{r}_hi = half4(0);" if hfma else "") for r, a in enumerate(acc_decl(mrv)))
        store = "\n            ".join(f"red[split][half_][lane][{2 * r}] = a{r}_lo0; red[split][half_][lane][{2 * r + 1}] = a{r}_hi0;" for r in range(mrv))
        affine = ""
        if af_fold(cb):
            acc += "\n            " + " ".join(f"float4 sx{r} = float4(0.0f);" for r in range(mrv))
            xdecl += [af_sum(r) for r in range(mrv)]
            affine = af_store(cb, mrv)
            store = affine + "\n            " + store

        run = run_decode_half(K, mrv, cb) if hfma else run_decode_lines(K, fma_rows(mrv), cb)
        return (ksub(_GROUPED_BODY, K).replace("XP_DECL", xp).replace("ACC_DECL", acc).replace("LOAD_WORDS", "\n                ".join(load_lines))
                .replace("X_DECL", "\n                ".join(xdecl)).replace("RUN_CODE", "\n                ".join(run))
                .replace("XP_ADV", " ".join(f"xp{r} += 4;" for r in range(mrv))).replace("STORE_RED", store)
                .replace("MRV", str(mrv)).replace("KV", str(K)))

    def per_class(mrv: int) -> str:
        return " else ".join(f"if (K == {K}u) {body(K, mrv)}" for K in Ks)

    cl = group_classes(hotk)
    mrs = [m for _, m in cl]
    red_decl = f"threadgroup float red[WS][2][32][{2 * max(mrs)}];"
    bounds = " ".join(f"cbase[{c + 1}] = cbase[{c}] + NP / {lo}u;" for c, (lo, _) in enumerate(cl))
    chain = " else ".join([f"if (slot < cbase[{c + 1}]) {{ {per_class(m)} }}" for c, m in enumerate(mrs[:-1])] + [f"{{ {per_class(mrs[-1])} }}"])
    miss = " && ".join(f"K != {K}u" for K in Ks)
    pc = (f"if ({miss}) {{ for (uint idx = tid; idx < cnt * 128u; idx += 256u) {{ const ulong o = (ulong(mm[idx >> 7] * NPROJ + pj) * TGK + kblock) * N + blk * 128 + (idx & 127u); "
          "part[o] = pprev[o]; } return; }") if prev else ""
    src = (_GROUPED_GEMV.replace("PREVCOPY", pc).replace("BODIES", chain).replace("NPROJ", str(nproj)).replace("MRMAX", str(max(mrs))).replace("TRSEL", trsel)
            .replace("NCLS", str(len(cl))).replace("CBASE", "cbase[0] = 0u; " + bounds).replace("RED_DECL", red_decl))
    return sel2(src, "pj1") if nproj == 2 else src


# ------------------------------------------------------------- NAX variants of rot / mid / final for the hot groups (k >= hotk members)
# The rows of a hot group go through the fused trellis-decode + NAX GEMM (metal_nax): its activations are half with the k permutation inside the
# 16-blocks (perm_store), rows laid out group after group (plan hrow). Pairs of other groups keep the fp32 GEMV layout.

@functools.lru_cache(maxsize=None)
def rot_hot_source(in_half: bool) -> str:
    """rot_gather (gate + up) for the grouped path with hot groups. Inputs: x, ids, suh0, suh1, hrow u32 [NP], hinfo u32 [1], params [KD, DIV].
    Outputs: xh f32 [2 * NP, KD] (pairs outside hot groups), A half [2 * NP, KD] (hot pairs: row pj * hot_rows + hrow, k permuted)."""
    s = _ROT_GATHER
    old = "*((device float4*)(xh + ulong(zz) * KD + blk * 128 + lane * 4)) = float4(v0, v1, v2, v3) * RSQRT;"
    s = _sub(s, old, "const uint hr = hrow[p];\n    if (hr == 0xffffffffu) { " + old + " }\n    else " +
                  perm_store("A + ulong((zz - p * 2u) * hinfo[0] + hr) * KD + blk * 128", "float4(v0, v1, v2, v3) * RSQRT", True))
    return (had(s).replace("NPROJ", "2")
            .replace("SUHSEL", "((zz % 2u) ? suh1 : suh0)").replace("XV4", "half4" if in_half else "float4"))


@functools.lru_cache(maxsize=None)
def mid_hot_source(limit: float, wpre: bool, fq: bool, alpha: float = 1.0, beta: float = 0.0, act: str = "swiglu") -> str:
    """mid for the grouped path with hot groups. Inputs: part (GEMV partials), yn f32 [2 * hot_rows, N] (NAX gate + up), ids, wts, svh0, svh1, suhd,
    hrow, hinfo, params [TGK, N]. Outputs: xh2 f32 [NP, N] (pairs outside hot groups), A2 half [NP, N] (hot pairs at row hrow, k permuted)."""
    s = mid_source(limit, wpre, fq, alpha, beta, act)
    old_e = "const uint e = uint(ids[p]);"
    s = _sub(s, old_e, old_e + "\n    const uint hr = hrow[p];")
    old_a = "for (uint kb = 0; kb < TGK; ++kb) acc += *((const device float4*)(part + (ulong(p * 2 + pj) * TGK + kb) * N + col));"
    s = _sub(s, old_a, "if (hr != 0xffffffffu) acc = *((const device float4*)(yn + (ulong(pj) * hinfo[0] + hr) * N + col));\n        else " + old_a)
    old_s = "*((device float4*)(xh2 + ulong(p) * N + col)) = float4(v0, v1, v2, v3) * " + RSQRT_HAD + ";"
    return _sub(s, old_s, "if (hr == 0xffffffffu) { " + old_s + " }\n    else " + perm_store("A2 + ulong(hr) * N + blk * 128", "float4(v0, v1, v2, v3) * " + RSQRT_HAD, True))


@functools.lru_cache(maxsize=None)
def final_hot_source(wpost: bool) -> str:
    """final_gather for the grouped path with hot groups: inputs part, yd f32 [hot_rows, N] (NAX down), ids, wts, svh, hrow, params [TGK, N, TOPK]."""
    s = final_gather_source(wpost)
    old = "for (uint kb = 0; kb < TGK; ++kb) acc += *((const device float4*)(part + (ulong(p) * TGK + kb) * N + col));"
    return _sub(s, old, "const uint hr = hrow[p];\n        if (hr != 0xffffffffu) acc = *((const device float4*)(yd + ulong(hr) * N + col));\n        else " + old)


FQ_FP8 = r"""
    // FP8 e4m3 round trip with ue8m0 (power of two) scales, blocks of 32 = 8 lanes x 4 values (DS4.1 activation fake quant).
    { const float4 hq = float4(half4(a4));                       // activations are fp16 at this point
      float m = max(max(abs(hq.x), abs(hq.y)), max(abs(hq.z), abs(hq.w)));
      m = max(m, simd_shuffle_xor(m, 1)); m = max(m, simd_shuffle_xor(m, 2)); m = max(m, simd_shuffle_xor(m, 4));
      const float amax = max(m, 1e-4f);
      const uint sb = as_type<uint>(amax * (1.0f / 448.0f));
      const uint se = (sb >> 23) + (((sb & 0x7fffffu) != 0u) ? 1u : 0u);
      const float scale = as_type<float>(se << 23);
      float ov[4]; const float hv[4] = {hq.x, hq.y, hq.z, hq.w};
      for (int i = 0; i < 4; ++i) {
          const float v = clamp(hv[i] / scale, -448.0f, 448.0f);
          const uint vb = as_type<uint>(abs(v));
          const uint qe = uint(max(int(vb >> 23) - 3, 118));
          const float step = as_type<float>(qe << 23);
          ov[i] = float(half((rint(v / step) * step) * scale));
      }
      a4 = float4(ov[0], ov[1], ov[2], ov[3]); }
"""

_MID = r"""
    // act = silu(min(gate, L)) * clip(up, -L, L) [* w]  [fp8 fake quant]; xh2[p] = H128(act * suh_down[e]) / sqrt(128).
    // gate / up = H128(sum of partials) / sqrt(128) * svh, as in the finalize kernel. One simdgroup per (128-block, pair).
    const uint lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint p = threadgroup_position_in_grid.y;
    const uint TGK = params[0], N = params[1];
    if (blk * 128 >= N) return;
    const uint e = uint(ids[p]);
    const ulong col = blk * 128 + lane * 4;
    float4 gu[NPROJ];
    for (uint pj = 0; pj < NPROJ; ++pj) {
        float4 acc = float4(0.0f);
        for (uint kb = 0; kb < TGK; ++kb) acc += *((const device float4*)(part + (ulong(p * NPROJ + pj) * TGK + kb) * N + col));
        float v0 = acc.x, v1 = acc.y, v2 = acc.z, v3 = acc.w;
BUTTERFLY
        const float4 sv = float4(*((const device half4*)((pj ? svh1 : svh0) + ulong(e) * N + col)));
        gu[pj] = float4(v0, v1, v2, v3) * RSQRT * sv;
    }
    float4 g4 = min(gu[0], float4(LIMIT)), u4 = clamp(gu[1], float4(-LIMIT), float4(LIMIT));
    float4 sg;
    for (int i = 0; i < 4; ++i) {                                    // mlx sigmoid: y = 1 / (1 + exp(|x|)); x < 0 ? y : 1 - y
        const float x = g4[i] ALPHAMUL;
        const float y = 1.0f / (1.0f + metal::precise::exp(abs(x)));
        sg[i] = (x < 0.0f) ? y : 1.0f - y;
    }
    float4 a4 = (g4 * sg) * UBETA;
    WPRE
    FQ
    const float4 sd = float4(*((const device half4*)(suhd + ulong(e) * N + col)));
    float v0 = a4.x * sd.x, v1 = a4.y * sd.y, v2 = a4.z * sd.z, v3 = a4.w * sd.w;
BUTTERFLY
    *((device float4*)(xh2 + ulong(p) * N + col)) = float4(v0, v1, v2, v3) * RSQRT;
"""


ACT_KINDS = ("swiglu", "situ", "relu2_clamp")                                      # activation kinds of the expert kernels; "swiglu" is the clamped silu-gated form of _MID
_MID_ACT_SWIGLU = (_MID[_MID.index("    float4 g4 = min(gu[0]"):_MID.index("    float4 a4 = (g4 * sg) * UBETA;\n") + len("    float4 a4 = (g4 * sg) * UBETA;\n")])
_MID_ACT_SITU = r"""    float4 g4 = gu[0], u4 = gu[1];                                   // SiTU: no clamp (the tanh bounds both), a = SITU_B tanh(g / SITU_B) sigmoid(g) * SITU_LB tanh(u / SITU_LB)
    float4 a4;
    for (int i = 0; i < 4; ++i) {                                    // mlx sigmoid: y = 1 / (1 + exp(|x|)); x < 0 ? y : 1 - y
        const float y = 1.0f / (1.0f + metal::precise::exp(abs(g4[i])));
        const float sg = (g4[i] < 0.0f) ? y : 1.0f - y;
        a4[i] = ((SITU_B * metal::precise::tanh(g4[i] / SITU_B)) * sg) * (SITU_LB * metal::precise::tanh(u4[i] / SITU_LB));
    }
"""
_MID_ACT_RELU2C = r"""    const float4 u4 = gu[0];                                          // non-gated clamped ReLU2 (NPROJ = 1): a = relu(L tanh(u / L))^2
    const float4 t4 = metal::precise::tanh(u4 / LIMIT);
    const float4 r4 = max(LIMIT * t4, 0.0f);
    float4 a4 = r4 * r4;
"""
assert _MID.count(_MID_ACT_SWIGLU) == 1
_MID_SITU = _MID.replace(_MID_ACT_SWIGLU, _MID_ACT_SITU)
_MID_RELU2C = _MID.replace(_MID_ACT_SWIGLU, _MID_ACT_RELU2C)


@functools.lru_cache(maxsize=None)
def mid_source(limit: float, wpre: bool, fq: bool, alpha: float = 1.0, beta: float = 0.0, act: str = "swiglu") -> str:
    """act "swiglu": min(g, L) * sigmoid(alpha * min(g, L)) * (clip(u, -L, L) + beta): silu-gated (alpha 1, beta 0) or swigluoai.
    act "situ": (alpha * tanh(g / alpha) * sigmoid(g)) * (beta * tanh(u / beta)); alpha is the gate scale, beta the linear scale, limit is not used."""
    assert act in ACT_KINDS, act
    assert act != "relu2_clamp" or limit > 0.0
    assert act != "situ" or (alpha > 0.0 and beta > 0.0)
    src = {"swiglu": _MID, "situ": _MID_SITU, "relu2_clamp": _MID_RELU2C}[act]
    # each placeholder exists only in the template(s) of the activation that reads it
    return (had(src.replace("NPROJ", "1" if act == "relu2_clamp" else "2"))
            .replace("SITU_LB", repr(float(beta)) + "f").replace("SITU_B", repr(float(alpha)) + "f").replace("LIMIT", repr(float(limit)) + "f")
            .replace("ALPHAMUL", f"* {float(alpha)!r}f" if alpha != 1.0 else "").replace("UBETA", f"(u4 + {float(beta)!r}f)" if beta != 0.0 else "u4")
            .replace("WPRE", "a4 = a4 * wts[p];" if wpre else "").replace("FQ", FQ_FP8 if fq else ""))


@functools.lru_cache(maxsize=None)
def mid_perm_source(limit: float, wpre: bool, fq: bool, alpha: float = 1.0, beta: float = 0.0, act: str = "swiglu", half: bool = True) -> str:
    """mid with xh2 stored in the run's k order (see rot_gather_perm_source)."""
    s = mid_source(limit, wpre, fq, alpha, beta, act)
    old = "*((device float4*)(xh2 + ulong(p) * N + col)) = float4(v0, v1, v2, v3) * " + RSQRT_HAD + ";"
    return _sub(s, old, perm_store("xh2 + ulong(p) * N + blk * 128", "float4(v0, v1, v2, v3) * " + RSQRT_HAD, half))


_BLK_me6 = r"""        const uint p = r * TOPK + j;
        const uint e = uint(ids[p]);
        float4 acc = float4(0.0f);
        for (uint kb = 0; kb < TGK; ++kb) acc += *((const device float4*)(part + (ulong(p) * TGK + kb) * N + col));
        float v0 = acc.x, v1 = acc.y, v2 = acc.z, v3 = acc.w;
BUTTERFLY
        const float4 sv = float4(*((const device half4*)(svh + ulong(e) * N + col)));
        float4 y4 = float4(v0, v1, v2, v3) * RSQRT * sv;
        WPOST
"""
_FINAL_GATHER = r"""
    // y[r] = sum_j [w_j *] H128(sum_kb part[r*TOPK + j]) / sqrt(128) * svh[ids[r*TOPK + j]]  (fp32, j in order)
    const uint lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint r = threadgroup_position_in_grid.y;
    const uint TGK = params[0], N = params[1], TOPK = params[2];
    if (blk * 128 >= N) return;
    const ulong col = blk * 128 + lane * 4;
    float4 out = float4(0.0f);
    for (uint j = 0; j < TOPK; ++j) {
""" + _BLK_me6 + r"""        out = out + y4;
    }
    *((device float4*)(y + ulong(r) * N + col)) = out;
"""


@functools.lru_cache(maxsize=None)
def final_gather_source(wpost: bool) -> str:
    return (had(_FINAL_GATHER)
            .replace("WPOST", "y4 = y4 * wts[p];" if wpost else ""))


# ---------------------------------------------------------------------------------------------------------------- moe_chain
# KYOJIN_MOE_CHAIN: the routed decode chain in three launches instead of five. mid rides the tail of the gate/up gather GEMV and final (the combine) rides the
# tail of the down gather GEMV: the last threadgroup to finish a 128-column block (arrival counter, reset by that last arriver so the buffer is zero again for
# the next launch) runs the very statements of the stand-alone mid / final on the partials the others stored. Same arithmetic in the same order: bit-identical.
_CH_LDF4 = r"""
#define LDF4(ptr) float4(as_type<float>(atomic_load_explicit((const device atomic_uint*)((ptr)), memory_order_relaxed)), as_type<float>(atomic_load_explicit((const device atomic_uint*)((ptr)) + 1, memory_order_relaxed)), \
                         as_type<float>(atomic_load_explicit((const device atomic_uint*)((ptr)) + 2, memory_order_relaxed)), as_type<float>(atomic_load_explicit((const device atomic_uint*)((ptr)) + 3, memory_order_relaxed)))
"""

_CH_ARRIVE = r"""
    threadgroup_barrier(mem_flags::mem_device);
    const uint chain_tgk = threadgroups_per_grid.y, chain_blocks = threadgroups_per_grid.x;    // both read from the launch itself: nothing about the grid is baked into the source
    threadgroup uint chain_last;
    if (tid == 0) {
""" + _SYNC_SC + r"""        const bool lst = (old + 1u) == ARRIVE;
        if (lst) atomic_store_explicit(((device atomic_uint*)(ctr)) + CTRI, 0u, memory_order_relaxed);
        chain_last = lst ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (chain_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
"""

_CH_MID_HEAD = ("    const uint lane = thread_index_in_simdgroup;\n"
                "    const uint blk = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;\n"
                "    const uint p = threadgroup_position_in_grid.y;\n"
                "    const uint TGK = params[0], N = params[1];\n"
                "    if (blk * 128 >= N) return;\n"
                "    const uint e = uint(ids[p]);\n")
_CH_PART_LD = "acc += *((const device float4*)(part + (ulong(p * 2 + pj) * TGK + kb) * N + col));"


def _chain_check(gemv: str, src: str) -> None:
    """Refuse a GEMV template the arrival protocol was not verified on: no early `return` may precede the arrival (a threadgroup that leaves without arriving
    would leave its block's counter short), the only returns are the non-last-arriver one in _CH_ARRIVE and the combine's own, and no grid size is baked."""
    assert "return" not in gemv, "gather GEMV template has an early return before the arrival"
    assert src.count("if (chain_last == 0u) return;") == 1 and src.index("atomic_fetch_add") > src.index(gemv[-40:])
    assert "CTRI" not in src and "ARRIVE" not in src


def chain_gu_source(Ks: tuple[int, ...], cb: str, blocks: int, limit: float, wpre: bool, fq: bool, alpha: float, beta: float,
                    act: str = "swiglu") -> str:
    """gather_gemv_source (gate + up) with mid in its tail. Extra inputs after the GEMV's: wts, svh0, svh1, suhd, ctr. Outputs part, xh2 [npairs, N]."""
    gemv = gather_gemv_source(Ks, 2, cb)
    mid = mid_source(limit, wpre, fq, alpha, beta, act)
    assert mid.count(_CH_MID_HEAD) == 1 and mid.count(_CH_PART_LD) == 1, "mid template changed"
    mid = mid.replace(_CH_MID_HEAD, "").replace(_CH_PART_LD, "acc += LDF4(part + (ulong(p * 2 + pj) * TGK + kb) * N + col);")
    arrive = _CH_ARRIVE.replace("CTRI", "(p * chain_blocks + blk)").replace("ARRIVE", "(2u * chain_tgk)")
    out = _CH_LDF4 + gemv + arrive + "    if (warp == 0) {\n" + mid + "    }\n"
    _chain_check(gemv, out)
    return out


CHAIN_SG = 8                                                        # simdgroups of the chain launches (threadgroup (256, 1, 1)); the combine tail keeps one slot per simdgroup up to this many
CHAIN_TOPK_MAX = 16                                                 # slots per row of the combine tail: ys[TOPK][32] float4 = 512 B per slot of threadgroup memory (8 KB at 16)


def chain_dn_source(Ks: tuple[int, ...], cb: str, blocks: int, topk: int, wpost: bool) -> str:
    """gather_gemv_source (down) with the combine (final_gather's arithmetic) in its tail. Extra inputs after the GEMV's: ids is the GEMV's, then wts, svh, ctr.
    Outputs part, y [rows, N] of the template type YT. One simdgroup per pair of the row computes its term, simdgroup 0 adds them in order j."""
    assert topk <= CHAIN_TOPK_MAX, f"chain combine tail holds {CHAIN_TOPK_MAX} slots per row at most"
    gemv = gather_gemv_source(Ks, 1, cb)
    arrive = _CH_ARRIVE.replace("CTRI", f"((zz / {topk}u) * chain_blocks + blk)").replace("ARRIVE", f"({topk}u * chain_tgk)")
    out = _CH_LDF4 + gemv + arrive + _combine_slots(topk) + _combine_tail(topk, wpost)
    _chain_check(gemv, out)
    return out


def _combine_slots(topk: int) -> str:
    return f"    threadgroup float4 ys[{topk}][32];\n"


def _combine_tail(topk: int, wpost: bool) -> str:
    """the combine of the row of pair `zz` in one threadgroup: final_gather's arithmetic, one simdgroup per pair of the row, simdgroup 0 adds them in order j"""
    tail = r"""
    if (warp < TOPK) {
        const uint j = warp;
        const uint r = zz / TOPK;
        const ulong col = blk * 128 + lane * 4;
        const uint pp = r * TOPK + j;
        const uint e2 = uint(ids[pp]);
        float4 acc = float4(0.0f);
        for (uint kb = 0; kb < TGK; ++kb) acc += LDF4(part + (ulong(pp) * TGK + kb) * N + col);
        float v0 = acc.x, v1 = acc.y, v2 = acc.z, v3 = acc.w;
BUTTERFLY
        const float4 sv = float4(*((const device half4*)(svh + ulong(e2) * N + col)));
        float4 y4 = float4(v0, v1, v2, v3) * RSQRT * sv;
        WPOST
        
        ys[j][lane] = y4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        const uint r = zz / TOPK;
        float4 out = float4(0.0f);
        for (uint q = 0; q < TOPK; ++q) out = out + ys[q][lane];
        *((device vec<YT, 4>*)(y + ulong(r) * N + blk * 128 + lane * 4)) = vec<YT, 4>(out);
    }
"""
    if topk > CHAIN_SG:                                                 # more slots than simdgroups: each simdgroup strides over the slots (the in-order sum below is unchanged)
        old_t = "    if (warp < TOPK) {\n        const uint j = warp;\n"
        tail = _sub(tail, old_t, "    for (uint j = warp; j < TOPK; j += CHAIN_SGu) {\n").replace("CHAIN_SGu", f"{CHAIN_SG}u")
    return (had(tail)
            .replace("WPOST", "y4 = y4 * wts[pp];" if wpost else "").replace("TOPK", str(topk)))


# The chain over the union election (2 .. UNION_ROWS rows): the leader threadgroup of an expert holds the partials of all its members, so it arrives once for each of them (the
# followers left at once and never arrive) and runs the tail of every member whose block it completes. Same statements in the same order as union GEMV + mid / final.
_UCH_ARRIVE = r"""
    threadgroup_barrier(mem_flags::mem_device);
    const uint chain_tgk = threadgroups_per_grid.y, chain_blocks = threadgroups_per_grid.x;
    threadgroup uint chain_last;
    if (tid == 0) {
        uint done = 0u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        for (uint i = 0; i < m; ++i) {
            const uint old = atomic_fetch_add_explicit(((device atomic_uint*)(ctr)) + CTRI, 1u, memory_order_relaxed);
            if (old + 1u == ARRIVE) {
                atomic_store_explicit(((device atomic_uint*)(ctr)) + CTRI, 0u, memory_order_relaxed);
                done |= 1u << i;
            }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        chain_last = done;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint chain_done = chain_last;                             // bit i: this threadgroup was the last of member i's block
    if (chain_done == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
"""


def union_chain_gu_source(Ks: tuple[int, ...], cb: str, limit: float, wpre: bool, fq: bool, alpha: float, beta: float, most: int, act: str = "swiglu",
                          cb1: str | None = None) -> str:
    """union_gemv_source (gate + up) with mid in its tail, the members shared out over the simdgroups. Inputs / outputs of chain_gu_source."""
    mid = _sub(_sub(mid_perm_source(limit, wpre, fq, alpha, beta, act, False), _CH_MID_HEAD, ""), _CH_PART_LD, "acc += LDF4(part + (ulong(p * 2 + pj) * TGK + kb) * N + col);")
    assert "barrier" not in mid and "return" not in mid, "mid template changed: it runs in a loop of one simdgroup"
    arrive = _UCH_ARRIVE.replace("CTRI", "(mem[i] * chain_blocks + blk)").replace("ARRIVE", "(2u * chain_tgk)")
    return (_CH_LDF4 + union_gemv_source(Ks, 2, cb, most, cb1) + arrive
            + f"    for (uint mi = warp; mi < m; mi += {CHAIN_SG}u) {{\n        if (((chain_done >> mi) & 1u) == 0u) continue;\n        const uint p = mem[mi];\n" + mid + "    }\n")


def union_chain_dn_source(Ks: tuple[int, ...], cb: str, topk: int, wpost: bool, most: int, cb1: str | None = None) -> str:
    """union_gemv_source (down) with the combine of every completed row in its tail. Inputs / outputs of chain_dn_source."""
    arrive = _UCH_ARRIVE.replace("CTRI", f"((mem[i] / {topk}u) * chain_blocks + blk)").replace("ARRIVE", f"({topk}u * chain_tgk)")
    return (_CH_LDF4 + union_gemv_source(Ks, 1, cb, most, cb1) + arrive + _combine_slots(topk)
            + "    for (uint mi = 0; mi < m; ++mi) {\n        if (((chain_done >> mi) & 1u) == 0u) continue;\n        const uint zz = mem[mi];\n" + _combine_tail(topk, wpost)
            + "        threadgroup_barrier(mem_flags::mem_threadgroup);          // the slots are free for the next row\n    }\n")


# KYOJIN_ROUTED_FX: the rot launch folded into the prologue of the gate/up gather GEMV. Every threadgroup rotates (sign, 128-Hadamard, fp8 fake quant: the very statements
# of rot_gather_source) the 128-blocks of the k slice its four k-splits read, into threadgroup memory, and the GEMV reads x from there: one launch fewer per layer, same bits.
_FX_PRO = r"""
    threadgroup float4 rfx[RFX_NB * 32];
    const uint rfx_a = kblock * WS * chunk * 16;                    // first k of this threadgroup's slice (a multiple of 128: chunk is even)
RFX_SPLIT    {
        const device half* rsp = ((zz & 1u) ? suh1 : suh0) + ulong(e) * KD;
        for (uint bi = warp; bi < RFX_NB; bi += 8) {
            const uint kb0 = rfx_a + bi * 128;
            if (kb0 >= KD) break;
            const ulong o = ulong(p / RFX_TOPK) * KD + kb0 + lane * 4;
            RFX_XLOAD
            const float4 sv = float4(*((const device half4*)(rsp + kb0 + lane * 4)));
            float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
BUTTERFLY
            rfx[bi * 32 + lane] = float4(v0, v1, v2, v3) * RSQRT;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""


def fx_ok(kt: int, tgk: int, ws: int = 4, cap: int = 24) -> bool:
    """The folded rot needs the threadgroup's k slice to start on a 128-block (even chunk) and to fit `cap` blocks of threadgroup memory."""
    chunk = (kt + tgk * ws - 1) // (tgk * ws)
    return chunk % 2 == 0 and (ws * chunk * 16 + 127) // 128 <= cap


def chain_gu_fx_source(Ks, cb, blocks, limit, wpre, fq, alpha, beta, kt: int, tgk: int, topk: int, fq8: bool, act: str = "swiglu") -> str:
    """chain_gu_source with the rot in the GEMV prologue. Inputs: xh is the fp16 activation [rows, KD] (not rotated), extras after the chain's: suh0, suh1."""
    assert fx_ok(kt, tgk)
    chunk = (kt + tgk * 4 - 1) // (tgk * 4)
    nb = min((4 * chunk * 16 + 127) // 128, kt * 16 // 128)
    src = chain_gu_source(Ks, cb, blocks, limit, wpre, fq, alpha, beta, act=act)
    xl = _XV_LOAD.replace("XV4", "half4")
    xl = with_fq8(xl) if fq8 else xl
    assert xl.count("x + o") >= 1
    xl = xl.replace("(x + o)", "(xh + o)")
    assert "(x + o)" not in xl
    pro = (had(_FX_PRO).replace("RFX_XLOAD", xl)
           .replace("RFX_NB", str(nb)).replace("RFX_TOPK", str(topk) + "u"))
    old = "const uint myn = ks0 < KT ? min(chunk, KT - ks0) : 0u;"
    assert src.count(old) == 1
    head, comp = pro.split("RFX_SPLIT")
    import re                                           # the first tile's trellis words are issued before the rot: their latency hides behind it
    pat = re.compile(r"if \(myn > 0u\) \{ [^}]*\}")
    src, n = pat.subn(lambda m: m.group(0) + "\n    " + comp, src)
    assert n == len(Ks)
    src = src.replace(old, old + head)
    old = "const device float4* xp0 = (const device float4*)(xh + ulong(zz) * KD + ks0 * 16);"
    src = _sub(src, old, "const threadgroup float4* xp0 = rfx + ((ks0 * 16 - rfx_a) >> 2);")
    old = "const device float4* xp = xp0;"
    assert src.count(old) == len(Ks)
    return src.replace(old, "const threadgroup float4* xp = xp0;")
