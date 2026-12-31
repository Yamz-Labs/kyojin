"""MLX dense-path compositions (norm weights, residual add, dense / quantised linear routing, GLU MLP, embed, lm head, sdpa mask),
over the MLXBackend handle `be` (be.xp = mlx.core, be.km kernel loader, be.OPS op table, be.stream).
A kernel is only reached through be.km(...)."""
import functools

from kyojin_core.graph.logits_op import HeadOp, head_entry
from kyojin_core.backend import BlockUnsupported
from kyojin_core.backends import linear_route as _LR
from kyojin_core.graph import block_exp as BX
from kyojin_core.graph import block_math as _BM
from kyojin_core.graph.moe_block import relu2_limit
from kyojin_core.graph.shared_blocks import GatedMlp
from kyojin_core.graph.stored_linear import SharedInput
from kyojin_core.graph import head_screen as HS
from kyojin_core.graph import weight_cache as WC


def cast_stream(y, dt):
    return y if y.dtype == dt else y.astype(dt)


def norm_weight(be, x, weight, off):
    """the RMSNorm weight this stream uses. fp32 stream: weight + off in fp32. 16-bit stream (x in it): V1's numerics, i.e. the offset added in the
    stored dtype (mlx-lm's sanitize `w + 1.0` on the bf16 tensor) and the result cast to the model dtype (load_foreign: bf16 -> model dtype)"""
    return WC.norm_weight(be.OPS, be.__dict__.setdefault("_rmsw", {}), weight, off, x.dtype if x.dtype == be.stream != be.xp.float32 else None)


def add_in_stream(be, a, b, scale, base):
    mx = be.xp
    st = be.stream
    if (scale is None and getattr(a, "size", 0) >= 1 << 20 and a.shape == b.shape and st != mx.float32):
        f = be.__dict__.setdefault("_add_fused", {}).get(st)       # prompt chunk: a + b and the stream cast as ONE compiled elementwise kernel (bit-identical to the two ops)
        if f is None:
            f = be.__dict__["_add_fused"][st] = mx.compile(lambda p, q, _st=st: cast_stream(p + q, _st), shapeless=True)
        return f(a, b)
    y = base(a, b, scale=scale)
    return y if st == y.dtype or st == mx.float32 else y.astype(st)     # 16-bit arm: a block's fp32 output does not promote the stream


def norm_rows(be, x, weight, eps, scale):
    mx = be.xp
    y = mx.fast.rms_norm(x, mx.ones((x.shape[-1],), dtype=x.dtype) if weight is None else weight, eps)
    return y if scale == 1.0 else y * float(scale)


class MlxMlp(GatedMlp):
    """the launches of dense_mlp; stored-format weights are ForeignLinear / Mul1Gemv / affine dicts"""

    def _stored_silu(self, act, limit, ws):
        return act in ("swiglu", "silu") and not limit and not isinstance(ws[0], self.xp.array)

    def _mlp_linear(self, act, limit, ws):
        if isinstance(ws[0], self.xp.array):
            if act == "situ":
                from kyojin_core.backends.mlx_hc_moe_ops import mm_w16
                return mm_w16
            if act in ("swiglu", "silu") and not limit:
                return self.km("dense_rows").mm
        return self._linear

    def _mlp_act(self, g, u, act, beta, linear_beta, limit, ws, dtype):
        if act.startswith("relu2_clamp@"):
            from kyojin_core.backends.mlx_moe_experts import relu2_clamp
            return relu2_clamp(u, relu2_limit(act))
        if self._stored_silu(act, limit, ws):              # the quantized-matmul output / input scales run in the activation kernel
            return self.km("foreign_linear").silu_mul(g, u, ws[2])
        if limit and act in ("swiglu", "silu"):            # clamp, clamp, sigmoid and two products: one elementwise launch, same bits
            return self.OPS.fused(("glu_limit", float(limit)), lambda a, b: _BM.glu_act(self.OPS, a, b, act, limit=limit))(g, u)
        return super()._mlp_act(g, u, act, beta, linear_beta, limit, ws, dtype)

    def _mlp_whole(self, x, act, limit, ws):
        if act.startswith("relu2_clamp@") and isinstance(ws[1], self.xp.array) and x.dtype == ws[1].dtype:
            kw, rows = dict(act="relu2_clamp", limit=relu2_limit(act)), self.km("dense_rows")   # few rows: up | activation in one launch
            h = dense_g16(self, x, ws[1], **kw)
            if h is None and rows.use(x, ws[1]):
                h = rows.product(x, ws[1], **kw)
            return None if h is None else self._linear(h, ws[2])
        if act not in ("swiglu", "silu") or isinstance(ws[0], self.xp.array):
            return None
        h = glu_launch(self, x, *ws[:2], limit)
        if h is None and limit:
            return None
        return self.km("foreign_linear").dense_glu(x, *ws) if h is None else self._linear(h, ws[2])


def glu_launch(be, x, gate, up, limit=0.0):
    """silu(gate x) * (up x) (limit > 0: both clamped, block_math.glu_act) from the one launch of a merged trellis gate / up, None where their group does not compute it (rows, shapes, other formats)"""
    g = (be.__dict__.get("_lin_merge") or {}).get(id(gate))
    k = getattr(g, "kernel", None)
    if not hasattr(k, "glu_ok") or [id(p) for p in g.ops] != [id(gate), id(up)] or g.broken is not None:
        return None
    if x.dtype != be.xp.float16 or not k.glu_ok(x.size // x.shape[-1]):
        return None
    return k.glu(x, limit) if x.ndim == 2 else k.glu(x.reshape(1, -1), limit).reshape(*x.shape[:-1], -1)


def cast_shared(be, x, dtype):
    """x.astype(dtype), computed once for sibling dense linears that read the same x (e.g. q / k / v / gate projections of one normed
    hidden): mx.array is immutable, so the same object means the same values and the cast is reused as is (same bits as a fresh cast).
    Only the last (x, dtype) pair is kept, and only for prompt blocks (> 8 rows: decode steps / compiled traces never hold it).
    Prefill 8192 x 2304 rows: each redundant cast is ~0.18 ms on M5."""
    if x.dtype == dtype:
        return x
    if x.ndim < 2 or x.size <= 8 * x.shape[-1]:
        return to16(be, x, dtype)
    return be.__dict__.setdefault("_cast_last", SharedInput()).open(x).get(dtype, lambda: to16(be, x, dtype))


def linear_single(be, x, weight):
    """weight: a ForeignLinear / SplitLinear (any stored GGUF format), a kernels.Mul1Gemv (trellis), or a dict
    {"fmt": "affine4" | "affine8" | "nvfp4_mlx", w, scales, biases, group_size}."""
    mx = be.xp
    if type(weight).__name__ == "Fp8BlockWeight":         # block-128 fp8 kept as stored (mlx_weights.fp8_block)
        from kyojin_core.backends.mlx_gemv32 import linear_fp8
        y = linear_fp8(x, weight)
        if y is not None:
            return y
        weight = weight.widen(mx.bfloat16)                 # prompt rows: the bf16 matrix the loader used to keep (exact: e4m3 x 2^k fits bf16), per call
    if isinstance(weight, mx.array):                       # dense [out, in]
        xw = be._cast_shared(x, weight.dtype) if (mx.default_device() == mx.gpu and weight.dtype in (mx.bfloat16, mx.float16) and x.dtype == mx.float32) else x
        if x.dtype != mx.float32 and x.dtype != weight.dtype and x.dtype == be.stream:       # 16-bit stream: no fp32 promotion, out in stream dtype
            xw = be._cast_shared(x, weight.dtype)
            return dense_mm(be, xw, weight).astype(x.dtype)
        return dense_mm(be, xw, weight)
    if type(weight) is dict:
        fmt = weight["fmt"]
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        if fmt in ("affine4", "affine8") and _LR.route_mlx(fmt, x2.shape[0], x2.shape[1], weight.get("group_size", 64), x2.dtype == mx.float16) == _LR.MLX_Q4MMA:
            q4 = be.km("q4mma")
            y = q4.q4mma(q4.prep_x(x2), weight["w"], weight["scales"], weight["biases"], x2.shape[0])
        elif fmt in ("affine4", "affine8"):
            y = mx.quantized_matmul(x2, weight["w"], weight["scales"], weight["biases"], transpose=True, group_size=weight.get("group_size", 64),
                                    bits=4 if fmt == "affine4" else 8)
        else:
            raise BlockUnsupported("linear fmt " + str(fmt))
        return y.reshape(*lead, -1)
    return weight(x)


@functools.cache
def _window_arg() -> bool:
    """this MLX has the sliding window as an argument of its fused attention"""
    import mlx.core as mx
    return "window_size" in (mx.fast.scaled_dot_product_attention.__doc__ or "")


FEW_ROWS_KEYS = 4096      # H 32 / 24 / 16, KV 1 .. 8, D 128 / 256, 9 .. 32 rows (M5 Ultra): never slower than the stock call from here on, 2 .. 7 x faster at 8K .. 32K keys; mixed below


def _few_causal_rows(mx, q, k, v, scale, window):
    """causal (and windowed) rows 9 .. 32 on ext/mlx/sdpa_dec, else None: the stock kernel leaves its few-row form above 8 rows (H 32 KV 2 D 128, 8192 keys, 16 rows:
    2.05 -> 0.57 ms)"""
    T, N = q.shape[2], k.shape[2]
    if not 8 < T <= 32 or N < FEW_ROWS_KEYS:
        return None
    from kyojin_core.ext.mlx import sdpa_dec
    qi, kj = mx.arange(N - T, N)[:, None], mx.arange(N)[None, :]
    mask = kj <= qi
    if window:
        mask = mask & (kj > qi - window)
    return sdpa_dec.route(q, k, v, scale, mask)


def causal_sdpa(q, k, v, scale, window=0):
    """prompt rows, bottom-right aligned (query i of T sees keys <= S - T + i), over the last `window` keys of each (0 = all), without a mask array: the
    kernel starts at the window's first key tile and tests positions on the edge tiles only. A mask costs every (row, key) pair of the chunk: 8192 rows,
    window 2048, 32 heads of 128: 20.5 -> 3.5 ms; window 512: 17.5 -> 1.1; 24 heads of 256: 39 -> 6.9. None = this MLX has no window argument.
    9 .. 32 rows over FEW_ROWS_KEYS keys or more take the split-K kernel of the masked verify rows instead (matrix units only)."""
    import mlx.core as mx
    y = _few_causal_rows(mx, q, k, v, scale, window)
    if y is not None:
        return y
    if window and not _window_arg():
        return None
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal", **({"window_size": int(window)} if window else {}))


def attn_sdpa(mx, q, k, v, *, scale, causal=True, window=0):
    mask = None
    if causal and q.shape[2] > 8:
        y = causal_sdpa(q, k, v, scale, window)
        if y is not None:
            return y
    if causal or window:
        T, S = q.shape[2], k.shape[2]
        qi = mx.arange(S - T, S)[:, None]
        kj = mx.arange(S)[None, :]
        ok = kj <= qi if causal else mx.ones((T, S), dtype=mx.bool_)
        if window:
            ok = ok & (kj > qi - window)
        mask = ok
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


def rope_tables(be, kind, **kw):
    mx = be.xp
    if kind == "yarn":
        from .mlx_mla_dsa import _DSA                                                    # the one cos / sin table of the DSA layers
        return _DSA.index_cos_sin(kw["length"], kw["rope_dim"], kw["theta"], tuple(kw["yarn"]))
    if kind == "plain":
        d, n = kw["rope_dim"], kw["length"]
        f = 1.0 / (kw["theta"] ** (mx.arange(0, d, 2, dtype=mx.float32) / d))
        ang = mx.arange(n, dtype=mx.float32)[:, None] * f[None]
        return mx.cos(ang), mx.sin(ang)
    raise BlockUnsupported("rope_tables kind " + kind)


class MlxHead(HeadOp):
    OPS = "mlx"

    def stored(self, c):
        return not isinstance(c.weight, self.be.xp.array)

    def product(self, c):
        return self.be._linear(c.x, c.weight)

    def wide(self, lg):
        return lg if self.be.stream == self.be.xp.float32 else super().wide(lg)      # 16-bit stream: logits (and softcap) in fp32

    def dense(self, c):
        be, x, weight, mx = self.be, c.x, c.weight, self.be.xp
        if mx.default_device() == mx.gpu and weight.dtype in (mx.bfloat16, mx.float16) and x.dtype == mx.float32:
            return be.km("dense_mm").mm(to16(be, x, weight.dtype), weight[:c.vocab]).astype(mx.float32)   # R > 64 rows: NT order (ext/mlx/dense_mm)
        return self.wide(be.km("dense_mm").mm(x, weight[:c.vocab]))

    SCREEN_ULP = 2.0 ** -7                                    # the full head's logits are in the weight's dtype (bf16 at worst)

    def screen_copy(self, c):
        be, mx = self.be, self.be.xp
        if mx.default_device() != mx.gpu or not HS.eligible(c, (mx.bfloat16, mx.float16)):
            return None

        def make():
            from kyojin_core.backends.mlx_mtp_quant import GROUP, quantize
            w = c.weight[:c.vocab]
            q = quantize(w, 4)
            en, wn = [], []
            for a in range(0, c.vocab, 16384):
                f = w[a:a + 16384].astype(mx.float32)
                e = mx.dequantize(q["w"][a:a + 16384], q["scales"][a:a + 16384], q["biases"][a:a + 16384], group_size=GROUP, bits=4).astype(mx.float32) - f
                en.append(mx.sqrt((e * e).sum(-1))); wn.append(mx.sqrt((f * f).sum(-1)))
                mx.eval(en[-1], wn[-1])
            err = HS.row_err(be.OPS, mx.concatenate(en), mx.concatenate(wn), w.shape[1])
            mx.eval(err)
            return q, err
        return WC.held(be.__dict__.setdefault("_head_screen", {}), (c.weight,), c.vocab, make)

    def screen_rows(self, c):
        return to16(self.be, c.x, c.weight.dtype)             # the rows the full head multiplies

    def screen_product(self, x, handle):
        mx = self.be.xp                                       # not _linear: its 4-bit GEMV (q4mma) takes 2x the time on a vocab-sized matrix
        return mx.quantized_matmul(x.astype(mx.float16), handle["w"], handle["scales"], handle["biases"], transpose=True, group_size=handle["group_size"], bits=4)

    def rescore(self, *a):
        from kyojin_core.ext.mlx.gpu_port_glue import head_rescore
        return head_rescore(*a)

    def screen_round(self, c, lg):
        return lg.astype(c.weight.dtype).astype(self.be.xp.float32)


lm_head = head_entry(MlxHead)


def dense_mm(be, xw, weight):
    """xw @ weight.T for a dense [out, in] weight: 1..6 rows by a large weight of bf16 values read its copy of 8.25 (ext/mlx/gemv_b8) or 1..5 rows of 11.25 bits (gemv_bx, gemv_bx_rows), one row of
    another 16-bit weight it goes to the split-K GEMV (ext/mlx/gemv16) where its measured routing rule says it beats MLX's. 2..40 rows by a matrix of 4 MB or
    more go to the matrix units (ext/mlx/dense_rows, its own rule)."""
    y = dense_g16(be, xw, weight)
    if y is not None:
        return y
    if xw.ndim >= 2 and weight.ndim == 2:
        x2 = xw if xw.ndim == 2 else xw.reshape(-1, xw.shape[-1])
        if be.km("dense_rows").use(x2, weight):
            return be.km("dense_rows").product(x2, weight).reshape(*xw.shape[:-1], weight.shape[0])
    if xw.ndim == 2 and be.km("dense_mm").nt_ok(xw, weight):                        # R > 64 rows: NT operand order, bit-identical (ext/mlx/dense_mm)
        return be.km("dense_mm").nt(xw, weight)
    return xw @ weight.T


def dense_g16(be, xw, weight, **act):
    """the product of `dense_mm`'s rule for one row and for the few rows that read the compressed copy, or None (stock). act, limit: a non-gated activation
    of it, in the same launch"""
    if xw.ndim < 2:
        return None
    lead = xw.shape[:-1]
    rows = _BM.flat_rows(xw.shape)
    if rows > 6:
        return None
    x2 = xw.reshape(rows, xw.shape[-1])
    if weight.ndim == 2 and weight.dtype in (be.xp.bfloat16, be.xp.float16) and x2.dtype == weight.dtype:
        bits = BX.bits(weight, x2.dtype)
        few = be.km("gemv_b8") if bits == 8 else (be.km("gemv_bx") if rows == 1 else be.km("gemv_bx_rows"))
        if few.use(x2, weight):
            packer = few if bits == 8 else be.km("gemv_bx")
            planes = None if bits == 16 else WC.held(be.__dict__.setdefault("_wbx", {}), (weight,), ("block_exp", bits), lambda: packer.pack(weight))
            if planes is not None:
                return few.gemv(x2, planes, **act).reshape(*lead, weight.shape[0])
    if rows != 1:
        return None
    g16 = be.km("gemv16")
    if not g16.use(x2, weight):
        return None
    return g16.gemv(x2, weight, **act).reshape(*lead, weight.shape[0])


def to16(be, x, dt):
    """x in a 16-bit dense weight's dtype dt for their product (the weight is never promoted): from fp32 to fp16 it saturates at the fp16 range
    (the hidden-stream clamp), any other cast is plain"""
    mx = be.xp
    if x.dtype == dt:
        return x
    if dt == mx.float16 and x.dtype == mx.float32:
        x = mx.clip(x, -65504.0, 65504.0)
    return x.astype(dt)
