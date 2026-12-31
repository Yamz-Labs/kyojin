"""MLX blocks of GLM-5.3 (glm5_next): kda (Kimi delta-attention layer) and mean_streams (the final collapse of the hyper-connection streams).

kda follows V1 mlx-vlm 0.7.12 models/glm5_next/language.py Glm5NextLinearAttention (+ ShortConv1d, gated_delta.gated_delta_update with lower_bound):
  mixed = qkv(x) -> causal depthwise conv over [hist | mixed] + SiLU -> q, k, v per head; q = l2norm(q) * dk^-1/2, k = l2norm(k) (V1: scale^2 * rms_norm(q,
  1e-6 / dk), scale * rms_norm(k, 1e-6 / dk), the same numbers); f = f_b(f_a(x)) + dt_bias, gate g = lower_bound * sigmoid(exp(A_log) * f) per channel,
  beta = sigmoid(b(x)); S <- S * exp(g) (per key channel), S <- S + k (beta (v - S k))^T, y = S q; y = rmsnorm(y) * o_norm * sigmoid(g_b(g_a(x))); o(y).
State: hist [conv_k - 1, C] (the conv window) and S [1, heads, dv, dk] fp32 (V1's and kda_nax's layout), in the graph's recurrent slot (dict when the slot
is fixed, attributes otherwise, as the gdn block).
Paths: the fp32 sequential reference (any device, every fp32 stream: the accuracy arm, and the CPU goldens), and on the GPU for a checked 16-bit stream
the vendored V1 chunked scan kda_nax (the head widths kda_nax.takes, lower_bound < 0). GPU check (GLM-5.3 layer-0 shapes, T = 64 / 512 / 4096, on an M5): bf16 within 1 output ulp of the reference, prefill x6 / x33 / x26; fp16
max rel err 4.5-6.6e-4 over two carried chunks of T = 64 / 512 / 2048 (bf16 4-5e-3 on the same data); fp32 rel 5e-5 (the matrix unit's tf32 split), hence fp32
stays sequential."""
from __future__ import annotations

from kyojin_core.graph import rec_rows as _RR
from kyojin_core.graph.block_math import gated_rmsnorm
from kyojin_core.graph.gdn_block import ref_front
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.weight_cache import joined

BLOCKS = {
    "kda": "mx fp32 sequential Kimi delta rule (the V1 mlx-vlm reference), conv window + S [1, H, dv, dk] state | kyojin_mlx.kda_nax chunked scan (GPU, bf16 stream)",
    "mean_streams": "mx fp32 mean over the hyper-connection streams",
}


_NAX_DTYPES = ("bfloat16", "float16")                                    # 16-bit streams checked on the GPU against the reference (GLM-5.3 shapes, T 64..2048,
                                                                         # two chunks: fp16 max rel err 4.5-6.6e-4, bf16 4-5e-3; blk-mlx-out/check_kda_fp16.py)


def nax_on(dtype, on_gpu: bool, dk: int, dv: int, lower_bound: float) -> bool:
    """the chunked kda_nax path for this call: on the GPU for a checked 16-bit stream; the kernel's own limits
    (kda_nax.takes, lower_bound < 0) always apply"""
    if not (on_gpu and lower_bound < 0 and str(dtype).rsplit(".", 1)[-1] in _NAX_DTYPES):
        return False
    from kyojin_core.ext.mlx.kda_nax import takes
    return takes(dk, dv)


DEC_FUSED_MAX_TOKENS = 8                                                 # kda_decode_fused.MAX_TOKENS: threadgroup arrays sized by the token count


# Flag kda_dec_fused: decode / verify rows (T <= DEC_FUSED_MAX) of a kda layer run the conv + silu, q / k norms, f_b / g_b, gate / beta, the delta rule and
# o_norm * sigmoid(gate) as ONE launch (V1's G10b kernel, ext/mlx/kda_decode_fused) between the qkv / f_a / b / g_a projections and o (the op-by-op graph is ~20 launches per layer).
DEC_FUSED_MAX = 16                                                       # the widest multi-row (verify) call the fused kernel takes, run as consecutive launches
                                                                         # of <= DEC_FUSED_MAX_TOKENS rows chained through the conv window and S (the recurrence is
                                                                         # row-sequential: exact). Past it: the chunked / stock path.


def _q8_parts(w):
    """(qs, mt, gs) of a q8_0 stored linear (ext/mlx/foreign_linear.ForeignLinear: no bias, no input permutation) the fused kernel reads as stored, else None"""
    from kyojin_core.weights.formats import Q8_0_FMT
    dev = getattr(w, "dev", None)
    if (dev is None or getattr(dev, "fmt", None) != Q8_0_FMT or getattr(w, "_in_perm", None) is not None or getattr(w, "_bias", None) is not None
            or getattr(dev, "meta", None) is None or getattr(dev, "gs", None) is None or getattr(dev, "E", 0)):
        return None
    return dev.qs, dev.meta, dev.gs


def _dims(w):
    """(out, in) of a dense [out, in] weight or of a stored linear (out_features / in_features), else None"""
    sh = getattr(w, "shape", None)
    if sh is not None and len(sh) == 2:
        return tuple(sh)
    o, i = getattr(w, "out_features", None), getattr(w, "in_features", None)
    return (int(o), int(i)) if o is not None and i is not None else None


def dec_fused_why(x, raw, hist, S, *, heads, dk, dv, conv_k, f_a, g_a, b, f_b, g_b, conv, A_log, dt_bias, o_norm) -> str:
    """'' when the fused decode kernel takes this call, else the first guard that keeps the op-by-op graph (pure shape / dtype checks). f_a / b / g_a may be
    any linear (their projection runs before the kernel); f_b / g_b are read inside it: both dense, or both q8_0 as stored."""
    import mlx.core as mx
    P = heads * dk
    if mx.default_device() != mx.gpu:
        return "cpu"
    if raw.dtype not in (mx.float16, mx.bfloat16) or x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        return f"dtype:x={str(x.dtype).rsplit('.', 1)[-1]},raw={str(raw.dtype).rsplit('.', 1)[-1]}"
    if dk != 128 or dv != 128 or conv_k != 4:
        return "dims"
    if raw.shape[-1] != 3 * P or hist is None or tuple(hist.shape) != (3, 3 * P) or S is None or tuple(S.shape) != (1, heads, 128, 128) or S.dtype != mx.float32:
        return "state"
    dense_b = isinstance(f_b, mx.array) and isinstance(g_b, mx.array)
    if not isinstance(conv, mx.array) or not (dense_b or (_q8_parts(f_b) is not None and _q8_parts(g_b) is not None)):
        return "quantized_small_proj"
    if _dims(f_a) != (128, x.shape[-1]) or _dims(g_a) != (128, x.shape[-1]) or _dims(b) != (heads, x.shape[-1]):
        return "rank"
    if _dims(f_b) != (P, 128) or _dims(g_b) != (P, 128) or conv.size != 3 * P * 4:
        return "proj_b"
    if A_log.size != heads or dt_bias.size != P or o_norm.size != 128:
        return "gate_params"
    return ""


def _kda_dec_core(raw3, fbg3, hist, S, *, dk, eps, lower_bound, heads, dt, conv, f_b, g_b, A_log, dt_bias, o_norm, cast=None):
    """the fused KDA recurrence (ext/mlx/kda_decode_fused.kda_decode) of T <= DEC_FUSED_MAX_TOKENS rows from the conv history hist [K-1, C] (fp32) and S:
    -> (y [1, T, heads * dv], conv state [1, K-1, C], S). B sessions: every array with its batch axis (S also as a list, one array per session)"""
    import mlx.core as mx
    from kyojin_core.ext.mlx import kda_decode_fused as GS
    cv = cast if cast is not None else (lambda w, d: w if w.dtype == d else w.astype(d))
    consts = 1e-6 / dk, float(eps), float(lower_bound)
    fb, gb = _q8_parts(f_b), _q8_parts(g_b)                    # q8_0 as stored (exact weights, kernel variant) when both are, else dense in the stream dtype
    if fb is None or gb is None:
        fb, gb = cv(f_b, dt), cv(g_b, dt)
    return GS.kda_decode(raw3, fbg3, cv(conv, dt).reshape(-1, 4, 1), (hist if hist.ndim == 3 else hist[None]).astype(dt), S, A_log.reshape(-1).astype(mx.float32),
                         dt_bias.reshape(-1).astype(mx.float32), o_norm.reshape(-1).astype(mx.float32), fb, gb, consts,
                         heads=heads, out_dtype=dt)


class KdaDecode(_RR.Stages):
    """decode / verify rows p = (qkv rows, [f_a | b | g_a] rows) in the 16-bit stream dtype: launches of <= DEC_FUSED_MAX_TOKENS rows, each starting from
    the conv window / S the previous one left (the fp32 S and window hold the kernel's own state values exactly)"""

    def __init__(self, blocks, ws, **kw):
        self.blocks, self.ws, self.kw = blocks, ws, kw

    def project(self, be, x, mixed):
        kw = self.kw
        return mixed, self.blocks._kda_fbg_proj(x.astype(kw["dt"]), *self.ws, kw["dt"])

    def rows(self, p, hist, S, rec, **geo):
        y, hist, S = self._chain(*(t[None] for t in p), hist[None], S)
        return y[0], hist[0], S

    def _chain(self, raw, fbg, hist, S):
        """[N, T, ..] rows of N sessions over (hist [N, conv_k - 1, C], S [N, ..] or the list of the sessions' own arrays)"""
        import mlx.core as mx
        ys, M = [], max(DEC_FUSED_MAX_TOKENS, 1)
        for t in range(0, raw.shape[1], M):
            y, cs, S = _kda_dec_core(raw[:, t:t + M], fbg[:, t:t + M], hist, S, **self.kw)
            hist = cs.astype(mx.float32)
            ys.append(y)
        return ys[0] if len(ys) == 1 else mx.concatenate(ys, 1), hist, S

    def sessions(self, p, hists, Ss, T, **geo):
        import mlx.core as mx
        from kyojin_core.ext.mlx.kda_decode_fused import MS_SLOTS
        raw, fbg = (t.reshape(-1, T, t.shape[-1]) for t in p)
        flat = lambda y: y.reshape(-1, y.shape[-1])
        if isinstance(Ss, mx.array):                              # the round's packed states: one launch for any number of sessions
            y, hist, S = self._chain(raw, fbg, hists, Ss)
            return flat(y), hist, S
        done = [self._chain(raw[i:i + MS_SLOTS], fbg[i:i + MS_SLOTS], mx.stack(hists[i:i + MS_SLOTS]), list(Ss[i:i + MS_SLOTS])) for i in range(0, len(Ss), MS_SLOTS)]
        ys, hs, new = zip(*done)
        return flat(ys[0] if len(ys) == 1 else mx.concatenate(ys, 0)), [h[r] for h in hs for r in range(h.shape[0])], [S for g in new for S in g]


class KdaScan(_RR.Stages):
    """prompt rows p = (qkv rows, z, raw decay f, beta) on the chunked kda_nax scan, which applies the decay gate itself. From 64 rows its front and norm
    are V1's kda_pf kernels: one prework launch (4-tap conv + silu + q / k L2 norm and scale, stock rounding sites) and one o_norm * sigmoid(gate) launch
    instead of the fp32 chains (GLM shapes T 2048: 6.9 + 1.3 ms -> 0.5 + 0.35 ms per layer)"""

    def __init__(self, blocks, *, dt, conv, conv_k, A_log, dt_bias, o_norm, eps, lower_bound, f_a, f_b, g_a, g_b, b):
        self.blocks, self.dt, self.conv, self.gate, self.lb = blocks, dt, conv, (A_log, dt_bias), lower_bound
        self.out, self.ws, self.conv_k = (o_norm, eps), (f_a, f_b, g_a, g_b, b), conv_k

    def pf(self, T):
        return T >= 64 and self.conv_k == 4

    def project(self, be, x, mixed):
        import mlx.core as mx
        f_a, f_b, g_a, g_b, b = self.ws
        two = lambda w1, w2: be.linear(be.linear(x, weight=w1), weight=w2)
        return mixed, two(g_a, g_b), two(f_a, f_b), mx.sigmoid(be.linear(x, weight=b).astype(mx.float32))

    def front(self, p, hist, rec, T, N, *, n_k, dk, dv, conv_k, **_):
        import mlx.core as mx
        mixed, _, f, beta = p
        C = mixed.shape[1]
        c = lambda t: t.astype(self.dt)[None]
        if self.pf(T):
            from kyojin_core.ext.mlx import kda_pf as KP
            q, k, v, nh = KP.prework(c(mixed), c(hist), mx.contiguous(self.conv.astype(self.dt).reshape(C, 4, 1)), n_k, dk)
            nh = nh[0].astype(hist.dtype)                          # the last 3 input rows (16-bit values: exact in the fp32 state)
        else:
            _, nh, q, k, v = ref_front(get_ops("mlx"), hist, mixed.astype(mx.float32), self.conv, conv_k, n_k, n_k, dk, dv, flat=True)
            q, k, v = c(q), c(k), c(v)
        return (q, k, v, c(f.reshape(T, n_k, dk)), beta[None]), nh

    def rule(self, seq, S, rec, T, N, **_):
        return self.blocks.linear_attn_kda(*seq, *self.gate, S, lower_bound=self.lb)

    def norm(self, out, z, **_):
        import mlx.core as mx
        _, T, heads, dv = out.shape
        if self.pf(T):
            from kyojin_core.ext.mlx import kda_pf as KP
            return KP.norm_gate(out.astype(self.dt), z.astype(self.dt).reshape(out.shape), *self.out, heads, dv)[0]
        y = gated_rmsnorm(get_ops("mlx"), out[0].astype(mx.float32), z.reshape(T, heads, dv), *self.out, "sigmoid")
        return y.reshape(T, heads * dv).astype(self.dt)


class _KdaRec(_RR.ValueRec):
    """graph/rec_rows state of a kda layer: fp32 history, S stored [1, H, dv, dk] (kda_nax's layout)"""

    def s_shape(self, n_v, dk, dv):
        return 1, n_v, dv, dk

    def kda_kernels(self, x, mixed, state, *, rows=None, heads, dk, dv, conv_k, eps, lower_bound, f_a, f_b, g_a, g_b, b, conv, A_log, dt_bias, o_norm):
        import mlx.core as mx
        w = dict(conv=conv, A_log=A_log, dt_bias=dt_bias, o_norm=o_norm, eps=eps, lower_bound=lower_bound, f_b=f_b, g_b=g_b)
        T = rows or x.shape[0]
        if T <= max(DEC_FUSED_MAX_TOKENS, DEC_FUSED_MAX):
            from kyojin_core.ext.mlx import fired as FD
            _, hist, S = self.open(self.o, state, mixed, None, heads, dk, dv, conv_k)
            why = dec_fused_why(x, mixed, hist, S, heads=heads, dk=dk, dv=dv, conv_k=conv_k, f_a=f_a, g_a=g_a, b=b, f_b=f_b, g_b=g_b, conv=conv, A_log=A_log,
                                dt_bias=dt_bias, o_norm=o_norm)
            if not why:
                FD.fire("kda_dec_fused")                 # dt: the 16-bit stream (x itself is fp32 when the layer norm weight's dtype differs from the stream's)
                return KdaDecode(self.be, (f_a, b, g_a), heads=heads, dk=dk, dt=mixed.dtype, cast=self.be._kda_cast, **w)
            FD.fb("kda_dec_fused", why)
        if rows is None and nax_on(x.dtype, mx.default_device() == mx.gpu, dk, dv, lower_bound):
            return KdaScan(self.be, dt=x.dtype, conv_k=conv_k, f_a=f_a, g_a=g_a, b=b, **w)
        return None

    @staticmethod
    def rule(o, q, k, v, g, beta, S):
        out, S = _RR.ValueRec.rule(o, q, k, v, g, beta, S[0].transpose(0, 2, 1))
        return out, S.transpose(0, 2, 1)[None]


class MlxKdaBlocks:
    def _kda_fbg_proj(self, xh, f_a, b, g_a, dt):
        """the 3 tiny projections as one product over [f_a; b; g_a] when all are dense (plan_aux_caches joins them before a compiled trace)"""
        import mlx.core as mx
        ws = (f_a, b, g_a)
        if all(isinstance(w, mx.array) for w in ws):
            return (xh @ joined(get_ops("mlx"), self.__dict__.setdefault("_kda_fbg_cache", {}), *ws, dtype=dt).T).astype(dt)
        return mx.concatenate([self._linear(xh, w).astype(dt) for w in ws], axis=-1)

    def _kda_cast(self, w, dt):
        """w in dtype dt. A cast here is an op of the (compiled) step graph on every call, so it is counted (fired kda_dec_fused.cast): the loader should
        hand these small weights over in the stream dtype."""
        if w.dtype == dt:
            return w
        from kyojin_core.ext.mlx import fired as FD
        FD.fire("kda_dec_fused.cast")
        return w.astype(dt)

    def kda(self, x, *, state, **kw):
        return _RR.kda(_RR.ValueKern(self, get_ops("mlx"), _KdaRec), x, state=state, **kw)

    def kda_batch(self, x, *, states, rows, **kw):
        return _RR.kda_batch(_RR.ValueKern(self, get_ops("mlx"), _KdaRec), x, states=states, rows=rows, **kw)
    kda_batch.compile_safe = True                       # shape-static branches, no host reads
