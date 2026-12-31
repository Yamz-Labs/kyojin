"""MLX kernels of the routed experts on quantised stacks (graph/packed_experts holds the op: stacks, checks, route, activation).

few rows   T <= DECODE_ROWS on the GPU with tile-laid NVFP4 stacks (`prepare_tiles`; more rows too while the stored layout is dropped, TILE_SLOTS_PER_EXPERT):
           the fp4tile gathered GEMV, gate | up | activation in one launch, down in one;
           non-gated MXFP4 stacks as stored, up to STORED_PER_EXPERT slots per expert: ext/mlx/gather_rows, up | activation in one launch; at 2..8 rows a long down reads an expert once too
fused      prompt chunks on NAX, one launch per product with the activation in it: NVFP4 from 12288 slots int8 (ext/mlx/foreign_pfq8), every other 4-bit block
           format, gated or not, in the 16-bit type of the stream (ext/mlx/foreign_kqnax.PackedGrouped)
the rest   mx.gather_qmm on the stored bytes, slots grouped by expert from SORT_MIN slots"""
from __future__ import annotations

import numpy as np

from kyojin_core.graph import block_math as _BM, packed_experts as PX
from kyojin_core.graph.expert_pass import ExpertPass
from kyojin_core.graph.grouped_experts import RowKernels
from kyojin_core.graph.moe_block import DECODE_ROWS, combine, fp16_rows
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.formats import NVFP4_FMT, NVFP4_FMTS

SORT_MIN = 64                       # T * k slots from which equal experts are grouped (one gather per expert run)
# Tiles-only stacks past DECODE_ROWS rows: routed slots per expert of the stack up to which the tile GEMVs keep the call. Every other launch reads the stored bytes,
# rebuilt for ALL experts of the layer at every call (M5 Ultra, 16 layers, 1536 x 1536 x 3 an expert: 512 experts, 16 rows x 16: 12 against 865 ms). The rebuild
# wins past ~50 slots per expert (512 experts, k 16: ~1600 rows; 128, k 8: ~850).
TILE_SLOTS_PER_EXPERT = 32
STORED_PER_EXPERT = 2               # routed slots per expert up to which StoredRows serves (above: MLX's one gather per expert run)
UB, GLU_NSG, DOWN_NSG = 2, 8, 8     # tile unit blocks, simdgroups of the gate | up and of the down launches (nsg 2..24 measured flat)

# the eager chain wrote five fp32 [slots, hidden] temporaries (16.8 ms per 82K x 4096 prefill chunk); the compiled elementwise fusion is bit-identical (measured) at 2.0 ms
RELU2_COMPILE = True
relu2_clamp = _BM.make_relu2_clamp(
    "mlx",
    compile_fn=lambda f: _mx().compile(f, shapeless=True),
    can_compile=lambda u: RELU2_COMPILE and u.size >= (1 << 16) and u.dtype == _mx().bfloat16,
)


def _mx():
    import mlx.core as mx
    return mx


# ------------------------------------------------------------------------------------------------------------ tile layout (fp4tile)
def prepare_tiles(gate_up: PX.PackedExperts, down: PX.PackedExperts, ub: int = UB, drop_stored: bool = True, force: bool = False,
                  *, act: str = "situ", beta: float = 0.0, linear_beta: float = 0.0, clamp: float = 0.0) -> bool:
    """Lay NVFP4 stacks out for the fp4tile decode kernels (gate and up tiled separately, any K % (32 ub) == 0). drop_stored: one resident copy (a call past
    TILE_SLOTS_PER_EXPERT rebuilds the stored bytes, one layer alive); False = both layouts resident. force: layout only, off the GPU (tests). False when the shapes / format do not fit."""
    mx = _mx()
    from kyojin_core.ext.mlx import fp4tile as FT
    if gate_up.mode != NVFP4_FMT or down.mode != NVFP4_FMT or not (force or mx.default_device() == mx.gpu):
        return False
    E, n2, H = gate_up.shape
    ff = n2 // 2
    if down.shape != (E, H, ff) or not (FT.tile_ok(ff, H, ub, True) and FT.tile_ok(H, ff, ub, True)):
        return False
    m13, m2 = gate_up.scales.view(mx.uint16), down.scales.view(mx.uint16)             # e4m3 bytes [E, N, K/16] -> meta uint16 [E, N, K/32]
    if gate_up.rows == "interleaved":
        gq, uq, gm, um = gate_up.q[:, 0::2], gate_up.q[:, 1::2], m13[:, 0::2], m13[:, 1::2]
    else:
        gq, uq, gm, um = gate_up.q[:, :ff], gate_up.q[:, ff:], m13[:, :ff], m13[:, ff:]
    gate_up.tiles = (FT.to_tile(gq, gm, ub), FT.to_tile(uq, um, ub))
    down.tiles = (FT.to_tile(down.q, m2, ub),)
    gate_up.ub = down.ub = ub
    mx.eval(*gate_up.tiles, *down.tiles)
    if drop_stored:
        gate_up.q = gate_up.scales = down.q = down.scales = None
    elif not force and mx.default_device() == mx.gpu:
        from kyojin_core.ext.mlx import foreign_pfq8 as Q8
        Q8.warm_qexperts(gate_up, down, act=act, beta=beta, linear_beta=linear_beta, clamp=clamp)
    return True


def _stored(gu, dn):
    """(gate_up, down) in the stored layout, rebuilt transiently from the tiles when prepare_tiles dropped it"""
    if gu.q is not None and dn.q is not None:
        return gu, dn
    mx = _mx()
    from kyojin_core.ext.mlx import fp4tile as FT
    E, n2, H = gu.shape
    ff = n2 // 2
    halves = [FT.from_tile(t, ff, H, gu.ub) for t in gu.tiles]
    (gq, uq), (gm, um) = [h[0] for h in halves], [h[1].view(mx.uint8) for h in halves]
    dq, dm = FT.from_tile(dn.tiles[0], H, ff, dn.ub)
    join = (lambda a, b: mx.stack([a, b], axis=2).reshape(E, n2, -1)) if gu.rows == "interleaved" else (lambda a, b: mx.concatenate([a, b], axis=1))
    return gu.like(q=join(gq, uq), scales=join(gm, um), factor=gu.factor), dn.like(q=dq, scales=dm.view(mx.uint8), factor=dn.factor)


def _gqmm(x, qe, idx, srt):
    kw = {} if qe.biases is None else {"biases": qe.biases}
    return _mx().gather_qmm(x, qe.q, qe.scales, rhs_indices=idx, transpose=True, group_size=qe.group_size, bits=qe.bits, mode=qe.mode, sorted_indices=srt, **kw)


# Sorted-slot tail of a prompt chunk in one launch: out[t] = sum_j y[inv[t*k + j]] * (factor[idx[inv[t*k + j]]] * w[t, j]), fp32. The mx form casts [T*k, H] to fp32,
# multiplies by the factor, gathers the rows back to token order, multiplies by w and sums over k: five passes over a [T*k, H] fp32 array (GLM-5.3, 4096 rows,
# k = 8, H = 4096: 5.1 ms -> 0.55 ms per layer). Same products, fp32 accumulation in slot order (the factor and weight are folded first: last-bit differences only).
_COMBINE_SRC = """
    uint gid = thread_position_in_grid.x;
    const uint H4 = H / 4;
    uint t = gid / H4;
    uint c4 = (gid - t * H4) * 4;
    float4 acc = 0.0f;
    for (uint j = 0; j < K; j++) {
        uint r = inv[t * K + j];
        float g = factor[idx[r]] * w[t * K + j];
        acc += float4(*(const device vec<Y, 4>*)(y + (ulong)r * H + c4)) * g;
    }
    *(device float4*)(out + (ulong)t * H + c4) = acc;
"""
_KC: dict = {}


# Token-order tail (experts already back in token order, y [T, k, H]): out[t] = sum_j y[t, j] * w[t, j] in fp32, cast to the stream dtype. The mx form writes the
# [T, k, H] fp32 product before its sum (GLM-5.3 ForeignSwitchGLU prefill, GGUF stacks). Same products, fp32 accumulation over k in slot order.
_WSUM_SRC = """
    uint gid = thread_position_in_grid.x;
    const uint H4 = H / 4;
    uint t = gid / H4;
    uint c4 = (gid - t * H4) * 4;
    float4 acc = 0.0f;
    for (uint j = 0; j < K; j++) acc += float4(*(const device vec<Y, 4>*)(y + ((ulong)t * K + j) * H + c4)) * w[t * K + j];
    *(device vec<O, 4>*)(out + (ulong)t * H + c4) = vec<O, 4>(acc);
"""


def wsum_ok(y, w) -> bool:
    """the one-launch slot sum applies: GPU, y [T, k, H] 16 / 32-bit with H % 4 == 0, w [T, k]"""
    mx = _mx()
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False
    if y.ndim < 2 or w.ndim < 1 or y.shape[:-1] != w.shape:
        return False
    return w.size > 0 and y.shape[-1] % 4 == 0 and y.dtype in (mx.float16, mx.bfloat16, mx.float32)


def weighted_sum_k(y, w, out_dtype):
    """y [..., k, H], w [..., k] -> [..., H] = sum_k fp32(y) * fp32(w), out_dtype; one launch"""
    mx = _mx()
    lead, k, H = y.shape[:-2], y.shape[-2], y.shape[-1]
    T = y.size // (k * H)
    if "w" not in _KC:
        _KC["w"] = mx.fast.metal_kernel(name="moe_wsum_k", input_names=["y", "w"], output_names=["out"], source=_WSUM_SRC,
                                             header="#pragma METAL fp contract(off)\n")        # every product rounded: the bits of the multiply + sum it replaces
    out, = _KC["w"](inputs=[y.reshape(T * k, H), w.astype(mx.float32).reshape(T * k)], template=[("Y", y.dtype), ("O", out_dtype), ("H", H), ("K", k)],
                    output_shapes=[(T, H)], output_dtypes=[out_dtype], grid=(T * (H // 4), 1, 1), threadgroup=(256, 1, 1))
    return out.reshape(*lead, H)


# each row: the slot sum above + sigmoid(x . g) * shared, in one launch of 16 simdgroups a row. The scalar gate keeps the bits of the product it replaces: the sums of MLX's
# dot_product (32 loads of 16 bytes a thread, a simdgroup's lanes side by side; a thread's 4 columns, its simdgroup, the 16 simdgroups), rounded to the stream
_GATED_SUM_SRC = """
    const uint lid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y, at = row * uint(H);
    threadgroup float part[32];
    constexpr uint V = 16u / uint(sizeof(P));
    float4 c = 0.0f;
    for (uint i = sg * 1024u + lane * V; i < min(uint(H), sg * 1024u + 1024u); i += 32u * V)
        for (uint j = 0; j < V; j += 4u) c += float4(vec<P, 4>(*(const device vec<X, 4>*)(x + at + i + j))) * float4(*(const device vec<P, 4>*)(g + i + j));
    const float s = simd_sum(c[0] + c[1] + c[2] + c[3]);
    if (sg == 0u) part[lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float z = float(as_type<X>(as_type<ushort>(static_cast<X>(simd_sum(part[lane])))));
    const float e = 1.0f / (1.0f + metal::precise::exp(metal::abs(z))), gate = z < 0.0f ? e : 1.0f - e;
    for (uint d = lid * 4u; d < uint(H); d += 2048u) {
        float4 acc = 0.0f;
        for (uint j = 0; j < uint(K); j++) acc += float4(*(const device vec<X, 4>*)(y + (row * uint(K) + j) * uint(H) + d)) * w[row * uint(K) + j];
        const vec<X, 4> r = vec<X, 4>(acc), t = vec<X, 4>(float4(*(const device vec<X, 4>*)(sh + at + d)) * gate);
        *(device vec<X, 4>*)(out + at + d) = r + t;
    }
"""


def gated_sum_k(y, w, sh, x, g):
    """y [T, k, H], w [T, k], sh [T, H], x [T, H], g [1, H] -> [T, H] = sum_k y w + sigmoid(x . g) sh on a 16-bit stream (y, sh and x of one dtype, g of it or fp32), the
    bits of the slot sum, the product, the sigmoid gate and the add; None: not these operands"""
    mx = _mx()
    H, st = x.shape[-1], x.dtype
    T = x.size // H
    if (st not in (mx.float16, mx.bfloat16) or y.dtype != st or sh.dtype != st or g.dtype not in (st, mx.float32) or sh.size != x.size or g.size != H or w.size % T
            or y.size != w.size * H or H % 128 or H > 16384 or mx.default_device() != mx.gpu or not mx.metal.is_available()):
        return None
    if "gs" not in _KC:
        _KC["gs"] = mx.fast.metal_kernel(name="moe_gated_sum_k", input_names=["y", "w", "sh", "x", "g"], output_names=["out"], source=_GATED_SUM_SRC,
                                              header="#pragma METAL fp contract(off)\n")
    return _KC["gs"](inputs=[y.reshape(-1, H), w.astype(mx.float32).reshape(-1), sh, x, g], template=[("X", st), ("P", g.dtype), ("H", H), ("K", w.size // T)],
                     output_shapes=[(T, H)], output_dtypes=[st], grid=(512, T, 1), threadgroup=(512, 1, 1))[0]


def combine_ok(y, T: int, k: int, x) -> bool:
    """the one-launch sorted tail applies (flag KYOJIN_MOE_PF_COMBINE, default 1, read per call): GPU, H % 4 == 0, 16 / 32-bit expert outputs"""
    mx = _mx()
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False
    H = y.size // max(1, T * k)
    return H % 4 == 0 and y.size == T * k * H and y.dtype in (mx.float16, mx.bfloat16, mx.float32)


def unsort_combine(y, idx, inv, w, factor=None):
    """y [T*k, H] expert outputs in sorted-slot order, idx [T*k] their experts, inv [T*k] slot -> sorted position, w fp32 [T, k], factor fp32 [E] | None -> fp32 [T, H]"""
    mx = _mx()
    T, k = w.shape
    H = y.shape[-1]
    hf = factor is not None
    if hf not in _KC:
        src = _COMBINE_SRC if hf else _COMBINE_SRC.replace("factor[idx[r]] * w[t * K + j]", "w[t * K + j]")
        names = ["y", "idx", "inv", "w"] + (["factor"] if hf else [])
        _KC[hf] = mx.fast.metal_kernel(name="moe_unsort_combine" + ("_f" if hf else ""), input_names=names, output_names=["out"], source=src)
    ins = [y, idx.astype(mx.uint32), inv.astype(mx.uint32), w.astype(mx.float32)] + ([factor.astype(mx.float32)] if hf else [])
    out, = _KC[hf](inputs=ins, template=[("Y", y.dtype), ("H", H), ("K", k)], output_shapes=[(T, H)], output_dtypes=[mx.float32],
                   grid=(T * (H // 4), 1, 1), threadgroup=(256, 1, 1))
    return out


class TileRows(RowKernels):
    """the fp4tile gathered GEMVs on tile-laid NVFP4 stacks"""

    def __init__(self, c):
        from kyojin_core.ext.mlx import fp4tile, kernels
        mx = _mx()
        self.o, self.FT = get_ops("mlx"), fp4tile
        self.tok, self.pairs = kernels.slot_rows(c.T * c.k, c.k)
        self.f13, self.f2 = (mx.ones((q.n_expert,), mx.float32) if q.factor is None else q.factor for q in (c.gate_up, c.down))

    def gate_up(self, c, ids):
        mx, gu = _mx(), c.gate_up
        act = ("situ", c.beta, c.linear_beta) if c.act == "situ" else None
        x = fp16_rows(self.o, c.x)
        return self.FT.gather_glu(x, self.tok, ids, *gu.tiles, self.f13, self.f13, c.ff, gu.n_in, None if act else (c.limit or None), gu.ub, GLU_NSG, act=act)

    def down(self, c, ids, h):
        dn = c.down
        return self.FT.gather(h, self.pairs, ids, dn.tiles[0], self.f2, dn.n_out, c.ff, dn.ub, DOWN_NSG)


class StoredRows(RowKernels):
    """non-gated MXFP4 stacks as stored: up | activation in one launch, then the down product; no sort"""

    def __init__(self, c):
        from kyojin_core.ext.mlx import kernels
        self.o = get_ops("mlx")
        self.tok, self.pairs = kernels.slot_rows(c.T * c.k, c.k)
        self.out = c.x.dtype                                  # the stream's type at once: the block rounds the sum to it anyway

    @staticmethod
    def takes(c) -> bool:
        return c.relu2 and StoredRows.reads(c.gate_up, c.down, c.x.dtype, c.T * c.k)

    @staticmethod
    def reads(up, dn, dtype, slots: int) -> bool:
        """these stacks, under the non-gated activation: `slots` pairs come out as rows of `dtype`, bf16"""
        from kyojin_core.ext.mlx import gather_rows as GR
        return (up.mode == dn.mode == "mxfp4" and up.factor is None and dn.factor is None and dtype == _mx().bfloat16 and slots <= STORED_PER_EXPERT * up.n_expert
                and GR.takes(up.n_out, up.n_in))

    def gate_up(self, c, ids):
        from kyojin_core.ext.mlx import gather_rows as GR
        up = c.gate_up
        return GR.gather(c.x, self.tok, ids, up.q, up.scales, up.n_out, up.n_in, "relu2_clamp", c.limit, shared=2 <= c.T <= GR.SHARED_ROWS)

    def down(self, c, ids, h):
        from kyojin_core.ext.mlx import gather_rows as GR
        dn = c.down
        if GR.takes_shared(dn.n_out, dn.n_in, c.T, c.T * c.k):
            return GR.gather(h, self.pairs, ids, dn.q, dn.scales, dn.n_out, dn.n_in, shared=True)
        if GR.takes_long(dn.n_out, dn.n_in, c.T * c.k):
            return GR.gather(h, self.pairs, ids, dn.q, dn.scales, dn.n_out, dn.n_in, rows=1)
        return _mx().gather_qmm(h[:, None, :], dn.q, dn.scales, lhs_indices=self.pairs, rhs_indices=ids, transpose=True, group_size=dn.group_size, bits=dn.bits,
                                mode=dn.mode).reshape(c.T * c.k, dn.n_out)


class MlxPacked(PX.ExpertKernels):
    def __init__(self):
        self.o, self.rebuilt = get_ops("mlx"), False

    def by_row(self, c):
        mx, gu, dn = _mx(), c.gate_up, c.down
        if mx.default_device() == mx.gpu and StoredRows.takes(c) and not self._grouped_few(c):
            c.sel = c.sel.astype(mx.uint32)
            return StoredRows(c)
        if mx.default_device() != mx.gpu or c.act not in ("situ", "swiglu", "silu") or (c.act == "situ" and not c.linear_beta > 0):
            return None                                                    # an activation the tile kernels do not carry
        if getattr(gu, "_auto_tile", False) and gu.tiles is None:
            gu._auto_tile = False
            prepare_tiles(gu, dn, drop_stored=not _room_for_two(), act=c.act, beta=c.beta, linear_beta=c.linear_beta, clamp=c.limit)
        if gu.tiles is None or dn.tiles is None or c.T > DECODE_ROWS and not ((gu.q is None or dn.q is None) and c.T * c.k <= TILE_SLOTS_PER_EXPERT * gu.n_expert):
            return None
        c.sel = c.sel.astype(mx.uint32)
        return TileRows(c)

    @staticmethod
    def _grouped_few(c) -> bool:
        from kyojin_core.ext.mlx import foreign_kqnax as NX, metal_nax as MN
        return NX.PackedGrouped.few(c) and MN.nax_available() and NX.PackedGrouped.serves(c)

    def _stacks(self, c):
        self.rebuilt = c.gate_up.q is None or c.down.q is None
        return _stored(c.gate_up, c.down)

    def grouped(self, c):
        from kyojin_core.ext.mlx import foreign_kqnax as NX, foreign_pfq8 as Q8
        mx, s, gu, dn = _mx(), PX.shape(c), c.gate_up, c.down
        if mx.default_device() != mx.gpu:
            return s, ()
        kinds = [k for k, ok in ((Q8.Q8Grouped, not Q8.Q8Grouped.takes.why_not(s)), (NX.PackedGrouped, NX.PackedGrouped.serves(c))) if ok]      # before the stored stacks are rebuilt
        if not kinds or not Q8.MN.nax_available():
            return s, ()
        return s, (kinds[0](c, *self._stacks(c)),)

    def per_expert(self, c):
        return _QPass(c, *self._stacks(c), c.T * c.k >= SORT_MIN)

    def finish(self, c, y):
        if c.relu2:
            y = y.astype(c.x.dtype)
        if self.rebuilt:
            _mx().eval(y)                                                  # the rebuilt stored arrays die here: one rebuilt layer alive at a time
        return y


def _room_for_two() -> bool:
    """host memory is ample: the stored layout stays beside the tiles (else every prompt chunk rebuilds all experts from them)"""
    try:
        from kyojin_core.backends.mlx_memory import _ram_bytes
        ram = _ram_bytes()
        return ram >= 64 * (2 ** 30) and _mx().get_active_memory() < int(0.45 * ram)
    except Exception:
        return False


class _QPass(ExpertPass):
    """MLX's gathered quantized matmul reads the stored bytes, so the decode is the stored stack itself. Few slots (srt False) run unsorted."""
    inner = ("gate_up",)

    def __init__(self, c, gate_up, down, srt: bool):
        mx = _mx()
        self.c, self.stacks, self.grouped, self.o, self.E = c, {"gate_up": gate_up, "down": down}, srt, get_ops("mlx"), gate_up.n_expert
        if gate_up.mode in NVFP4_FMTS and c.x.dtype == mx.float32 and mx.default_device() == mx.gpu:
            self.dtype = mx.bfloat16

    def decode(self, role, s, c):
        return self.stacks[role]

    def mm(self, role, weight, s, c, rows):
        return _gqmm(rows if rows.ndim == 3 else rows[:, None, :], weight, s.ids, self.grouped)

    def act(self, s, c, gu):
        mx, c, dt, factor = _mx(), self.c, s.xs.dtype, self.stacks["gate_up"].factor
        if c.relu2:
            return relu2_clamp(gu, c.limit)
        if mx.default_device() == mx.gpu and c.act != "geglu":
            from kyojin_core.ext.mlx import hybrid_ops_metal as io
            if io.enabled() and gu.dtype in io._OUT_CTYPE and dt in io._OUT_CTYPE:
                return io.moe_glu_metal(gu, s.ids, factor, act=c.act, interleaved=c.interleaved, beta=c.beta, lbeta=c.linear_beta, clamp=c.limit, out_dtype=dt)
        g2 = gu.reshape(gu.shape[0], -1).astype(mx.float32)
        return PX.hidden(self.o, g2 if factor is None else g2 * factor[s.ids][:, None], c).astype(dt)[:, None, :]

    def combine(self, s, ys):
        y, factor = ys[0], self.stacks["down"].factor
        if self.grouped and not self.c.relu2 and combine_ok(y, s.T, s.k, s.xs):      # (non-gated stacks keep the plain combine: the one-launch fold differs in the last bit)
            inv = _mx().argsort(s.order) if s.inv is None else s.inv       # no one-launch grouping: the kernel reads the inverse
            return unsort_combine(y.reshape(s.T * s.k, -1), s.ids, inv, s.wt, factor)
        y = y.reshape(s.T * s.k, -1).astype(_mx().float32)
        if factor is not None:
            y = y * factor[s.ids][:, None]
        if self.grouped:
            y = self.o.unsort(y, s.order, s.inv)
        return combine(self.o, y.reshape(s.T, s.k, -1), s.wt)


BLOCKS = {
    "moe_experts": "PackedExperts stacks (nvfp4 / mxfp8 / mxfp4 / affine, per-expert factor, gate_up interleaved | concat): fp4tile gathered GEMV (tiled NVFP4 on GPU: T <= 8, or more rows on the tiles alone) | mx.gather_qmm",
}
