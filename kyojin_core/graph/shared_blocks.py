"""Catalog blocks that are one composition of graph/block_math over the backend's OpTable (`OPS`) and its `linear`: a backend class mixes this in
and defines only what differs (state layout, kernels); a method it defines itself (a fused kernel path) wins."""
import functools

from . import block_math as BM
from . import mixer_math as MM
from . import stream_ops as SO
from .conv_ring import conv_taps
from .stored_linear import gated_mlp
from .weight_cache import norm_weight, per_weight


class EmbedBlocks:
    """the `embed` block. Hooks: embed_table (a stored table bound once), staged_rows (rows the engine read before a captured / compiled step),
    embed_rms, embed_dtype (the residual stream's dtype)"""

    def embed_table(self, table):
        return table

    def staged_rows(self, table, ids):
        return None

    def embed_dtype(self):
        return self.stream

    def embed_rms(self, rows, w, eps):
        return BM.rms_weighted(self.OPS, rows, None if w is None else self.OPS.to(w, self.OPS.device_of(rows)), eps)

    def embed_rows(self, table, ids):
        """the rows of `ids`: gathered on the device from stored blocks or a dense table, else read on the host by a table with `.rows`"""
        o, table = self.OPS, self.embed_table(table)
        ids = ids if o.is_tensor(ids) else [int(i) for i in ids]
        if callable(getattr(table, "device_ok", None)) and table.device_ok():
            return table.take(o.as_long(ids, None))
        if not hasattr(table, "rows"):
            return table[o.as_long(ids, o.device_of(table))]
        rows = self.staged_rows(table, ids)
        return table.rows(ids.tolist() if o.is_tensor(ids) else ids) if rows is None else rows

    def embed(self, ids, *, norm_eps, table, norm=None, scale=1.0, embed_norm=False):
        rows = self.OPS.cast(self.embed_rows(table, ids), "float32")
        rows = BM.embed_tail(rows, scale=scale, norm=norm, eps=norm_eps, embed_norm=embed_norm, rms=lambda r, w: self.embed_rms(r, w, norm_eps))
        return self.OPS.cast(rows, self.embed_dtype())


class GatedMlp:
    """the `dense_mlp` block. Hooks (ws = (gate, up, down), gate None = non-gated act): _mlp_rows (dtype of the rows), _mlp_linear (the product),
    _mlp_act (a one-launch activation), _mlp_whole (launches that serve the whole MLP, or None)"""

    def dense_mlp(self, x, *, act, gate=None, up, down, beta=0.0, linear_beta=0.0, limit=0.0):
        """gated MLP; the activation is graph/block_math.glu_act (limit > 0: swiglu clamp, Hy4 / DS4.1 / GLM)"""
        ws = (None if act.startswith("relu2_clamp@") else gate, up, down)
        x = self._mlp_rows(x)
        return gated_mlp(x, *ws, self._mlp_linear(act, limit, ws), lambda g, u: self._mlp_act(g, u, act, beta, linear_beta, limit, ws, x.dtype),
                         lambda: self._mlp_whole(x, act, limit, ws), self._mlp_last(x))

    def _mlp_rows(self, x):
        return x

    def _mlp_linear(self, act, limit, ws):
        return lambda v, w: self.linear(v, weight=w)

    def _mlp_last(self, x):
        """the down product (rows, weight), None: as _mlp_linear"""
        return None

    def _mlp_act(self, g, u, act, beta, linear_beta, limit, ws, dtype):
        return BM.glu_act(self.OPS, g, u, act, beta, linear_beta, limit)

    def _mlp_whole(self, x, act, limit, ws):
        return None


class NormBlocks:
    """the block rmsnorm: weight rule, layouts, scale. A backend gives the norm of whole rows (`_norm_rows`)"""

    def _norm_weight(self, x, weight, offset):
        return norm_weight(self.OPS, self.__dict__.setdefault("_rmsw", {}), weight, offset)

    def _norm_rows(self, x, weight, eps, scale):
        return BM.rms_weighted(self.OPS, x, weight, eps, scale)

    def rmsnorm(self, x, *, eps, weight=None, split=None, weight_offset=0.0, head_dim=None, scale=1.0):
        if weight is not None:
            weight = self._norm_weight(x, weight, weight_offset)
        return BM.rms_layout(self.OPS, x, weight, lambda v, w: self._norm_rows(v, w, eps, scale), split=split, head_dim=head_dim)


class SharedBlocks(GatedMlp, EmbedBlocks, NormBlocks):
    OPS = None                                      # the backend's OpTable (get_ops("mlx" | "torch"))
    conv_hist_dtype = None                          # dtype of a new short-conv history (None: the rows' own)

    depth_mix_f32 = True                            # the reference depth mix accumulates its norm in fp32 (else in the states' dtype)

    def depth_mix(self, *states, n_query, eps, query, rows=None):
        q = MM.query_rows(query, states[0].shape[-1], rows)
        return MM.depth_mix(self.OPS, states, q, n_query=n_query, eps=eps, cast_f32=self.depth_mix_f32)

    def conv_kernel(self, x, dyn, taps, state, *, k, off, heads):
        """the fused short conv on its own state layout, None outside its contract"""
        return None

    def short_conv(self, x, *dyn, k, channels, dynamic, off, heads, taps, state):
        o, C, dyn = self.OPS, x.shape[1], dyn[0] if dynamic else None
        taps = conv_taps(taps, k, C)
        y = self.conv_kernel(x, dyn, taps, state, k=k, off=off, heads=heads)
        if y is not None:
            return y
        if "hist" not in state:
            spec = state.spec if hasattr(state, "spec") else state["spec"]
            state["hist"] = o.zeros((k - 1, spec["channels"]), self.conv_hist_dtype or x.dtype, x)
        y, new = MM.short_conv_hist(o, x, state["hist"][:, off:off + C], taps, k=k, heads=heads, dyn=dyn)
        if new is not None:
            state["hist"] = o.slice_update(state["hist"], new, off, 1)
        return y

    gated_conv_mix = None        # a backend's one launch of the gates + conv (block_math.gated_short_conv)

    def gated_short_conv(self, x, *, state=None, **kw):
        return self.gated_short_conv_batch(x, states=[state], rows=x.shape[0], **kw)

    def gated_short_conv_batch(self, x, *, k, in_proj, conv, out_proj, conv_bias=None, states, rows):
        """gated short causal depthwise conv over N sessions (block_math.gated_short_conv), the taps moved to the rows' device"""
        from kyojin_core.spec import kda_rec
        o = self.OPS
        conv, bias = (None if w is None else o.to(w, o.device_of(x)) for w in (conv, conv_bias))
        return BM.gated_short_conv(o, lambda a, w: self.linear(a, weight=w), x, k=k, in_proj=in_proj, conv=conv, out_proj=out_proj, conv_bias=bias, states=states,
                                   capture=functools.partial(kda_rec.capture, self), mix=self.gated_conv_mix)

    gated_short_conv_batch.compile_safe = True                # shape-static branches, no host reads

    def hc_gates(self, x, *, hc, eps, hc_eps, magnitude, iters, fn, base, scale, eps_mode="inside"):
        """x [T, hc, D] -> pre [T, hc], post [T, hc], comb [T, hc, hc] (fp32)"""
        return BM.mhc_gates(self.OPS, x, hc=hc, eps=eps, hc_eps=hc_eps, magnitude=magnitude, iters=iters, fn=fn, base=base, scale=scale, eps_mode=eps_mode)

    def loop_extrapolate(self, h, h1, *, omega):
        return BM.loop_extrapolate(self.OPS, h, h1, omega)

    def pos_scale(self, x, pos, *, alpha, floor):
        return BM.pos_scale(self.OPS, x, pos, alpha, floor)

    def head_norm_clip(self, x, *, heads, dim, mode, clip, scale=None):
        return BM.head_norm_clip(self.OPS, x, heads, dim, mode, clip, scale)

    def split_gate(self, x, *, n_head, head_dim):
        return BM.split_gate(x, n_head, head_dim)

    def sigmoid_gate(self, x, g, *, round_sigmoid=False):
        return BM.sigmoid_gate(self.OPS, x, g, round_sigmoid)

    def ctl_linear(self, x, w):
        return self.linear(x, weight=w)

    def loop_control(self, cur, msg, *, eps, down, gain, forget):
        return BM.loop_control(self.OPS, self.ctl_linear, cur, msg, eps, down, gain, forget)

    def hc_gated_mix(self, x, *, hc, eps, use_combine=True, norm, down, up, inject=None):
        return BM.hc_gated_mix(self.OPS, lambda v, w: self.linear(v, weight=w), x, hc, eps, use_combine, norm, down, up, inject)

    def add(self, a, b, *, scale=None):
        y = a + b
        if scale is None:
            return y
        return y * self.OPS.cast_like(scale, y) if self.OPS.is_tensor(scale) else y * float(scale)

    def expand_streams(self, x, *, hc):
        return SO.expand_streams(self.OPS, x, hc)

    def mean_streams(self, x):
        return SO.mean_streams(self.OPS, x)

    def row_select(self, x, rows):
        if isinstance(rows, str):
            return x[-1:] if rows == "last" else x
        return x[rows] if rows is not None else x

    def vha_postmix(self, o, *, n_head, U, V):
        heads, dt = o.reshape(o.shape[0], n_head, -1), self.OPS.dtype_of(o)
        mix = per_weight(self.OPS, self.__dict__.setdefault("_vha_mix", {}), (U, V), dt, lambda: SO.vha_mix(self.OPS, U, V, dt))
        return self.mix_heads(mix, heads).reshape(o.shape)

    def mix_heads(self, mix, heads):
        """[H, H] x [T, H, D], both in the heads' dtype"""
        return mix @ heads

    def logit_multimax(self, x, *, ranges, ts, fp32=False):
        return SO.logit_multimax(self.OPS, x, ranges, ts, fp32)
