# SPDX-License-Identifier: MIT
"""DS4.1 attention decode cut (one token, one user): the ~35 small ops around the attention core become 2 kernels per layer.

Stock `DeepseekV41Attention._attention` for one decoded token of a compressed layer runs (reuse layer, launches): rope of q (1), kv rope + fp8 round trip
+ ring write + history gather + concatenate + window index math (~6), the sparse pooled attention (gather, 2 x cast, 4 x matmul, 2 x logsumexp, logaddexp,
split softmax, adds: 22) and the inverse rope (1). Here:

  kv_ring   kv (post kv_norm) -> rope tail -> fp8 round trip (blocks of 32, ue8m0) -> row `start_pos % window` of a NEW ring (a copy; caches are values:
            forks share buffers). Bit-identical to the stock rope + `fake_quant_fp8_ue8m0` + scatter (tests/test_fuse_attn.py).
  attend    q rope (tail), scores against the ring and the pooled rows picked by the indexer top-k, softmax with the sink in the denominator, P @ V, inverse rope:
            the two passes of sparse_attn (simdgroup 8x8 matrices, 8 heads a group). The rope arithmetic is the stock one (cos / sin come from `mx.fast.rope`
            itself: one probe per token and rope module, shared by all layers); the summation order differs from the stock matmuls, so the result is checked
            by error against an fp64 reference.

The ring after the write holds exactly the keys of positions start_pos - W + 1 .. start_pos (slot p % W), so the stock "history ++ new" concatenation is not built:
the kernel reads the ring directly and masks the slots that no position has reached yet (start_pos < W - 1).
Switch: module attribute ENABLED (default True). Anything outside the covered case (batch > 1, S > 1, no pooled rows yet, head dim, dtype, heads % 8) runs the stock code."""
from __future__ import annotations

from collections import OrderedDict

import mlx.core as mx
import numpy as np

from kyojin_core.engine.exl3_state import cached, lru
from . import cdecpack as CD
from . import kernels as KN
from . import msl as MSL
from kyojin_core.graph.lazy_fold import _lazy_get

ENABLED = True
KMAX = 1024                                                   # largest top-k list the served fused path takes

_KV_RING = r"""
    // grid W threadgroups x 64 threads; threadgroup b = ring slot b, thread t = dims 8 t .. 8 t + 7 (a block of 32 dims = 4 consecutive threads).
    const uint b = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    const uint slot = uint(pos[0]) % uint(W);
    const uint o = b * D + t * 8;
    if (b != slot) {
        *(device uint4*)(out + o) = *(const device uint4*)(ring + o);
        return;
    }
    float v[8];
    for (uint i = 0; i < 8; ++i) { v[i] = float(kv[t * 8 + i]); }
    if (t * 8 >= uint(D - RD)) {                                  // rope tail: 4 interleaved pairs per thread (mx.fast.rope traditional=True)
        const uint p0 = (t * 8 - uint(D - RD)) / 2;
        for (uint j = 0; j < 4; ++j) {
            const float c = rt[2 * (p0 + j)], s = rt[2 * (p0 + j) + 1];
            const float x1 = v[2 * j], x2 = v[2 * j + 1];
            v[2 * j] = float(static_cast<T>(x1 * c - x2 * s));
            v[2 * j + 1] = float(static_cast<T>(x1 * s + x2 * c));
        }
    }
    float amax = 0.0f;
    for (uint i = 0; i < 8; ++i) { amax = metal::max(amax, metal::abs(v[i])); }
    amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
    amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
    amax = metal::max(amax, 1e-4f);
    const uint bits = as_type<uint>(amax * (1.0f / 448.0f));
    const uint exponent = (bits >> 23) + ((bits & 0x7fffffu) != 0);
    const float scale = as_type<float>(exponent << 23);
    for (uint i = 0; i < 8; ++i) {
        const float vv = metal::clamp(v[i] / scale, -448.0f, 448.0f);
        const uint vbits = as_type<uint>(metal::abs(vv));
        const uint qexp = metal::max(int(vbits >> 23) - 3, 118);
        const float step = as_type<float>(qexp << 23);
        out[o + i] = static_cast<T>((metal::rint(vv / step) * step) * scale);
    }
"""

def _write_rings(kern, inputs, S: int, ring: mx.array, rd: int) -> mx.array:
    """one launch of a ring writer: S rings of the shape / dtype of `ring` [., W, D], one threadgroup of 64 threads per ring row -> [S, W, D]"""
    _, W, D = ring.shape
    assert D == 512, "kv_ring: 64 threads of 8 dims per ring row (head dim 512)"
    return kern(inputs=inputs, template=[("T", ring.dtype), ("W", W), ("D", D), ("RD", rd)], grid=(S * W * 64, 1, 1), threadgroup=(64, 1, 1),
                output_shapes=[(S, W, D)], output_dtypes=[ring.dtype])[0]


def _kv_ring_norm_source(eps: float) -> str:
    """_KV_RING reading rms_norm(kv) * nw in place of kv: the sums in the order of mx.fast.rms_norm's own launch (metal_src.with_norm), same bits"""
    return MSL.derive(_KV_RING, ("    float v[8];\n    for (uint i = 0; i < 8; ++i) { v[i] = float(kv[t * 8 + i]); }\n", f"""    threadgroup float sq[32];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    if (sg == 0) sq[lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = sg; g < uint(D) / 128u; g += 2) {{                // 64 threads = 2 simdgroups, 128 values a simdgroup and pass
        const float4 a = float4(((const device half4*)kv)[g * 32 + lane]);
        float s = 0.0f;
        s += a.x * a.x; s += a.y * a.y; s += a.z * a.z; s += a.w * a.w;
        s = simd_sum(s);
        if (lane == 0) sq[g] = s;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt(simd_sum(sq[lane]) / float(D) + {float(eps)!r}f);
    float v[8];
    for (uint i = 0; i < 8; ++i) {{ v[i] = float(nw[t * 8 + i] * half(float(kv[t * 8 + i]) * inv)); }}
"""))


def kv_ring(kv: mx.array, ring: mx.array, rt: mx.array, pos: mx.array, rd: int) -> mx.array:
    """kv [1, 1, D] (post kv_norm), ring [1, W, D], rt = interleaved cos / sin of the position [rd] fp32, pos int32 [1] -> new ring [1, W, D]."""
    pend = _lazy_get(kv, "norm") if ring.dtype == mx.float16 else None         # kv = rms_norm(h) * w not computed yet: here, in the row's own threads
    if pend is not None:
        h, w, eps, _ = pend                                                       # the ring threads sum the row themselves
        k = KN._kern(("kv_ring_n", eps), "kyojin_attn_kv_ring" + KN.fold_key(eps)[1], "kv nw ring rt pos", "out", lambda: _kv_ring_norm_source(eps), "")
        return _write_rings(k, [h, w, ring, rt, pos], 1, ring, rd)
    return _write_rings(KN._kern(None, "kyojin_attn_kv_ring", "kv ring rt pos", "out", _KV_RING, ""), [kv, ring, rt, pos], 1, ring, rd)


def _kv_ring_rows_source(bind: str, pos: str) -> str:
    """_KV_RING with the session row = threadgroup / W one more grid dimension; `bind` declares the row's `ring` pointer, `pos` is its write position."""
    src = MSL.derive(_KV_RING,
        ("    const uint b = threadgroup_position_in_grid.x;\n",
         "    const uint row = threadgroup_position_in_grid.x / uint(W);\n    const uint b = threadgroup_position_in_grid.x % uint(W);\n"
         + bind + "    const device float* rtr = rt + ulong(row) * uint(RD);\n"),
        ("    const uint slot = uint(pos[0]) % uint(W);\n    const uint o = b * D + t * 8;\n",
         f"    const uint slot = uint({pos}) % uint(W);\n    const uint o = b * D + t * 8;\n    device T* outr = out + ulong(row) * uint(W) * D;\n"),
        ("*(device uint4*)(out + o) = *(const device uint4*)(ring + o);", "*(device uint4*)(outr + o) = *(const device uint4*)(ring + o);"),
        ("v[i] = float(kv[t * 8 + i]);", "v[i] = float(kv[ulong(row) * D + t * 8 + i]);"),
        ("const float c = rt[2 * (p0 + j)], s = rt[2 * (p0 + j) + 1];", "const float c = rtr[2 * (p0 + j)], s = rtr[2 * (p0 + j) + 1];"),
        ("out[o + i] = static_cast<T>(", "outr[o + i] = static_cast<T>("))
    assert "_shape" not in src
    return src


def kv_ring_sessions(kvs: mx.array, rings: list, rt_all: mx.array, pos: mx.array, rd: int) -> mx.array:
    """S sessions' kv_ring in ONE launch: kvs [S, D] (post kv_norm), rings: S arrays [1, W, D], rt_all fp32 [S, rd], pos int32 [S] -> new rings [S, W, D];
    row r == kv_ring(kvs[r], rings[r], rt_all[r], pos[r]) bit for bit."""
    from .sparse_attn import SESS_MAX
    S = len(rings)
    assert 1 <= S <= SESS_MAX
    # one variant of SESS_MAX slots: unused slots bind the first ring, the grid covers the S rows only
    k = KN._kern((), "kyojin_attn_kv_ring_sessions", ["kv"] + [f"ring{i}" for i in range(SESS_MAX)] + ["rt", "pos"], "out", lambda: _kv_ring_rows_source(f"    const device T* ring = {MSL.pick('ring', SESS_MAX)};\n", "pos[row]"), "")
    return _write_rings(k, [kvs.reshape(S, -1)] + list(rings) + [rings[0]] * (SESS_MAX - S) + [rt_all, pos], S, rings[0], rd)


def kv_ring_pooled(kvs: mx.array, ring_pool: mx.array, rt_all: mx.array, tbl: mx.array, rd: int) -> mx.array:
    """S sessions' kv_ring in ONE launch over a pooled ring slab (5 Metal buffers total for ANY S):
    kvs [S, D] (post kv_norm), ring_pool [R, W, D], rt_all fp32 [S, rd], tbl int32 [S, 4] = [pool_off, pool_len, ring_slot, pos] -> new rings [S, W, D];
    row r == kv_ring(kvs[r], ring_pool[ring_slot:ring_slot+1], rt_all[r], pos, rd) bit for bit."""
    S = int(tbl.shape[0])
    assert S >= 1 and tbl.shape == (S, 4)
    k = KN._kern((), "kyojin_attn_kv_ring_pooled", "kv ring_pool rt tbl", "out", lambda: _kv_ring_rows_source("    const device T* ring = ring_pool + ulong(uint(tbl[row * 4 + 2])) * uint(W) * D;\n", "tbl[row * 4 + 3]"), "")
    return _write_rings(k, [kvs.reshape(S, -1), ring_pool, rt_all, tbl], S, ring_pool, rd)


_trunc: list = []


def tensor_unit_trunc() -> bool:
    """True when this machine's fp32 matmul rounds its operands toward zero to 10 mantissa bits (M5 tensor units, MLX 0.32: measured error against the
    emulation 1e-7, against exact fp32 4e-4). The stock attention matmuls then have that systematic rounding and the kernel reproduces it, so it agrees
    with the stock path up to the accumulation order. Probed once with a random matmul."""
    if not _trunc:
        rng = np.random.default_rng(0)
        a = rng.standard_normal((16, 512)).astype(np.float32)
        b = np.array(mx.array(rng.standard_normal((512, 64)).astype(np.float32)).astype(mx.bfloat16).astype(mx.float32))
        got = np.array(mx.array(a) @ mx.array(b)).astype(np.float64)
        emu = (a.view(np.uint32) & np.uint32(0xFFFFE000)).view(np.float32).astype(np.float64) @ b.astype(np.float64)
        exact = a.astype(np.float64) @ b.astype(np.float64)
        n = np.linalg.norm(exact)
        _trunc.append(bool(np.linalg.norm(got - emu) / n < 5e-6 < np.linalg.norm(got - exact) / n))
    return _trunc[0]


def _attend(q, ring, pool, idx, sink, rt, it, pos, heads: int, rd: int, scale: float, rows: bool):
    """one decode row or n verify rows on the passes of sparse_attn (the only body of the ring-pool attention). A packed pool is read as fp4 codes by the fp16
    form; the bf16 form takes its 16-bit rows (the selected ones only, or the dense layer)."""
    from . import sparse_attn as SA
    assert SA.usable(q, ring, heads), "ring-pool attention: q fp16 / bf16, heads % 8 == 0 (callers run the stock ops otherwise)"
    if not hasattr(pool, "codes"):
        keys = (ring, pool)
    elif q.dtype == mx.float16:
        keys = (ring, pool.codes, pool.scales)
    elif rows or getattr(pool, "forced_packed", False):
        pool, idx = CD.compact(pool, idx)                       # cdecpack: the K selected rows only, no dense mirror of the layer
        keys = (ring, pool)
    else:
        keys = (ring, pool.dense())
    return (SA.attend_rows if rows else SA.attend)(q, *keys[:2], idx, sink, rt, it, pos, heads, rd, scale, tensor_unit_trunc(), *keys[2:])


def attend(q: mx.array, ring: mx.array, pool: mx.array, idx: mx.array, sink: mx.array, rt: mx.array, it: mx.array, pos: mx.array, heads: int, rd: int,
           scale: float) -> mx.array:
    """q [1, 1, H * D] (post wq_b, before rope), ring [1, W, D] (written), pool [1, N, D] or a packed view, idx int32 [K] (-1 = none), sink fp32 [H], rope
    tables [rd], pos int32 [1] -> o [1, H, 1, D] in q.dtype (attention output after the inverse rope)."""
    return _attend(q, ring, pool, idx, sink, rt, it, pos, heads, rd, scale, False)


# --------------------------------------------------------------------------------------------------------------- n rows at once (chained verify)
# A reuse layer of a chained verify of n rows runs, per row, kv_ring (a new ring) + attend: 2 n launches. Here: kv_proc (the n new kv rows through rope tail +
# fp8 round trip, one launch), attend_rows (n x heads threadgroups; the keys of row j are the base ring with the slots of rows 0 .. j replaced by their
# processed kv, read through the index math instead of through n rings) and, deferred, kv_apply: the n rings of the rows in ONE launch, evaluated only when
# a later step reads the ring of the accepted row (the rings of rejected rows are never evaluated). Same arithmetic as kv_ring / attend per element (the
# index lists are padded with -1, which adds exp(-inf) = 0 to a sum and skips the P @ V term: bit-identical).
_KV_PROC = _KV_RING.split("    const uint slot = uint(pos[0]) % uint(W);", 1)[1].split("    float v[8];", 1)
assert len(_KV_PROC) == 2
_KV_PROC = r"""
    // grid n threadgroups x 64 threads; threadgroup b = row b (its own rope table), thread t = dims 8 t .. 8 t + 7.
    const uint b = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    const device float* rt = rt_all + b * RD;
    const uint o = b * D + t * 8;
    float v[8];""" + _KV_PROC[1]
_KV_PROC = _KV_PROC.replace("kv[t * 8 + i]", "kv[o + i]")
assert "kv[o + i]" in _KV_PROC

_KV_APPLY = r"""
    // grid (n * W) threadgroups x 64 threads; threadgroup (j, b): slot b of the ring of row j = processed kv of row i if slot b is the slot of row i <= j, else the base ring.
    const uint tg = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    const uint j = tg / uint(W);
    const uint b = tg % uint(W);
    const uint i = (b + uint(W) - uint(pos[0]) % uint(W)) % uint(W);
    const device T* src = (i <= j) ? (kvp + ulong(i) * D) : (ring + ulong(b) * D);
    *(device uint4*)(out + ulong(tg) * D + t * 8) = *(const device uint4*)(src + t * 8);
"""

def kv_proc(kv: mx.array, rt_all: mx.array, rd: int) -> mx.array:
    """kv [n, D] (post kv_norm), rt_all [n, rd] rope tables of the n positions -> processed kv rows [n, D] (rope tail + fp8 round trip, as kv_ring writes them)."""
    n, D = kv.shape
    k = KN._kern(None, "kyojin_attn_kv_proc", "kv rt_all", "out", _KV_PROC, "")
    assert D // 8 == 64
    return k(inputs=[kv, rt_all], template=[("T", kv.dtype), ("D", D), ("RD", rd)], grid=(n * 64, 1, 1), threadgroup=(64, 1, 1),
             output_shapes=[(n, D)], output_dtypes=[kv.dtype])[0]


def kv_apply(ring: mx.array, kvp: mx.array, pos: mx.array) -> mx.array:
    """ring [1, W, D] (before the n rows), kvp [n, D] (kv_proc), pos int32 [n] (positions) -> rings [n, W, D]: row j = the ring after the writes of rows 0 .. j."""
    _, W, D = ring.shape
    n = kvp.shape[0]
    k = KN._kern(None, "kyojin_attn_kv_apply", "ring kvp pos", "out", _KV_APPLY, "")
    return k(inputs=[ring, kvp, pos], template=[("T", ring.dtype), ("W", W), ("D", D)], grid=(n * W * 64, 1, 1), threadgroup=(64, 1, 1),
             output_shapes=[(n, W, D)], output_dtypes=[ring.dtype])[0]


def kv_apply_sessions(rings: list, kvp: mx.array, pos: mx.array, rows: int) -> mx.array:
    """`kv_apply` of S sessions x `rows` rows in ONE launch: rings: S arrays [1, W, D] (before the rows), kvp [S * rows, D] (kv_proc, session major),
    pos int32 [S * rows] -> [S * rows, W, D]; rows s * rows .. == kv_apply(rings[s], kvp of s, pos of s) bit for bit. One buffer per session, read in place."""
    from .sparse_attn import SESS_MAX
    S = len(rings)
    assert 1 <= S <= SESS_MAX and 1 <= rows <= rings[0].shape[1] and kvp.shape[0] == S * rows
    _, W, D = rings[0].shape
    k = KN._kern((), "kyojin_attn_kv_apply_sessions", [f"ring{i}" for i in range(SESS_MAX)] + ["kvp", "pos"], "out", _kv_apply_sessions_source, "")
    return k(inputs=list(rings) + [rings[0]] * (SESS_MAX - S) + [kvp, pos], template=[("T", rings[0].dtype), ("W", W), ("D", D), ("NR", rows)],
             grid=(S * rows * W * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(S * rows, W, D)], output_dtypes=[rings[0].dtype])[0]


def _kv_apply_sessions_source() -> str:
    """_KV_APPLY with the session = row / NR: its own base ring (`pick`), its first position and its rows of kvp"""
    from .sparse_attn import SESS_MAX
    return MSL.derive(_KV_APPLY,
        ("    const uint j = tg / uint(W);\n",
         "    const uint jr = (tg / uint(W)) % uint(NR);\n    const uint row = (tg / uint(W)) / uint(NR);\n"
         f"    const device T* ring = {MSL.pick('ring', SESS_MAX)};\n    const uint first = row * uint(NR);\n"),
        ("uint(pos[0]) % uint(W)", "uint(pos[first]) % uint(W)"),
        ("(i <= j) ? (kvp + ulong(i) * D)", "(i <= jr) ? (kvp + ulong(first + i) * D)"))


def attend_rows(q: mx.array, rings: mx.array, pool: mx.array, idx: mx.array, sink: mx.array, rt_all: mx.array, it_all: mx.array, pos: mx.array,
                heads: int, rd: int, scale: float) -> mx.array:
    """q [n, H * D] (post wq_b, before rope), rings [n, W, D] (kv_apply: the ring each row reads), pool [1, N, D] (the longest of the rows; each row reads its own
    top-k), idx int32 [n, K] (-1 = none), rope tables [n, rd], pos int32 [n] -> o [n, H, D] in q.dtype (attention output after the inverse rope)."""
    return _attend(q, rings, pool, idx, sink, rt_all, it_all, pos, heads, rd, scale, True)


# --------------------------------------------------------------------------------------------------------------- per token shared inputs
_tab: OrderedDict = OrderedDict()
_pos: OrderedDict = OrderedDict()
_probe: dict = {}
_KEEP = 64                                                   # entries kept per table: a chained verify asks for several positions per layer, a solo token for one


def rope_key(rope):
    """the frequencies of a rope module, kept on it: layers with the same rope share the tables"""
    return cached(rope.__dict__, "_kfa_key", lambda: (rope.dims, rope.freq_scale, np.array(rope._freqs).astype(np.float32).tobytes()))


def _rope_probe_tables(rope, p0: int, n: int, shape: tuple) -> tuple[mx.array, mx.array]:
    """(forward, inverse) cos / sin of positions p0 .. p0 + n - 1, taken from `mx.fast.rope` itself on an fp32 probe [1, 0, 1, 0, ...] along the sequence axis
    (y1 = cos, y2 = sin: exactly the factors the stock op uses). Cached per (frequencies, p0, n): a chained verify of n rows asks for n positions in every layer."""
    d = rope.dims

    def make():
        pr = cached(_probe, (d, n), lambda: mx.array(np.tile(np.array([1.0, 0.0], np.float32), (n, d // 2))).reshape(1, 1, n, d))
        return tuple(mx.fast.rope(pr, d, traditional=True, base=None, scale=1.0, offset=p0, freqs=rope._get_freqs(d, inv)).reshape(shape) for inv in (False, True))

    return lru(_tab, (rope_key(rope), p0, shape), make, _KEEP)


def rope_tables(rope, start_pos: int) -> tuple[mx.array, mx.array]:
    """(forward, inverse) interleaved cos / sin [dims] of `start_pos` for the rope tail of a DeepseekV4RoPE."""
    return _rope_probe_tables(rope, start_pos, 1, (rope.dims,))


def pos_array(start_pos: int) -> mx.array:
    return lru(_pos, start_pos, lambda: mx.array([start_pos], dtype=mx.int32), _KEEP)


def pos_range(p0: int, n: int) -> mx.array:
    """int32 positions p0 .. p0 + n - 1, one array for every layer of the pass"""
    return lru(_pos, (p0, n), lambda: mx.arange(p0, p0 + n, dtype=mx.int32), _KEEP)


def rope_range(rope, p0: int, n: int) -> tuple[mx.array, mx.array]:
    """`rope_tables` of the n consecutive positions p0 .. p0 + n - 1 -> [n, dims] each, one `mx.fast.rope` per table."""
    return _rope_probe_tables(rope, p0, n, (n, rope.dims))
