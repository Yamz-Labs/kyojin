# SPDX-License-Identifier: MIT
"""Block bodies written ONCE over the OpTable (graph/ops.py): `o` = get_ops("mlx" | "torch"). Backends keep their fused kernels and call
these for the array-op path; no framework import here. Each function documents the one rule it settled between the old twins."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from kyojin_core.graph.ops import get_ops

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def rel_bias_table(R, extent: int, table):
    """R [..., NR] @ table: taken as is when already [NR, extent], else transposed from [extent, NR]."""
    return R @ table if table.shape[-1] == extent and table.shape[0] == R.shape[-1] else R @ table.T


def flat_rows(shape) -> int:
    n = 1
    for d in shape[:-1]:
        n *= int(d)
    return n


class _NumpyOps:
    """Minimal numpy OpTable: the primitives of rms_factor / rms_norm (spec/heads/dflash2.py) and of pack_ops.ring_values (a step's table rows)."""
    kind = "numpy"
    _DT = {"float32": np.float32, "float16": np.float16, "float64": np.float64, "int32": np.int32, "int64": np.int64, "bool": np.bool_}

    def dtype_of(self, x):
        return str(np.asarray(x).dtype)

    def cast(self, x, dtype):
        return np.asarray(x, dtype=self._DT.get(dtype, dtype))

    def mean_last(self, x):
        return np.mean(x, axis=-1, keepdims=True)

    def rsqrt(self, x):
        return 1.0 / np.sqrt(x)

    def sqrt(self, x):
        return np.sqrt(x)

    def view(self, x, dtype):
        return x.view(self._DT[dtype])

    def arange_like(self, n, ref):
        return np.arange(n)

    def concat(self, xs, axis=0):
        return np.concatenate(xs, axis)


NP_OPS = _NumpyOps()


def mhc_split(o, mixes, *, hc, scale, base, hc_eps, magnitude, iters):
    """mHC gates from the normalised mixes [T, (2 + hc) * hc] (fp32): pre = sigmoid + hc_eps, post = magnitude * sigmoid, comb = softmax rows then
    `iters` Sinkhorn passes (SGLang `_mhc_pre_torch` op order). scale = [pre, post, res]; base flat [(2 + hc) * hc]. -> pre, post [T, hc], comb [T, hc, hc]"""
    T = mixes.shape[0]
    pre = o.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + hc_eps
    post = magnitude * o.sigmoid(mixes[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    if mixes.shape[-1] == 2 * hc:                       # identity form: no residual mixing matrix
        return pre, post, None
    comb = mixes[:, 2 * hc:].reshape(T, hc, hc) * scale[2] + base[2 * hc:].reshape(hc, hc)
    comb = o.softmax(comb, -1) + hc_eps
    comb = comb / (o.ssum(comb, -2) + hc_eps)
    for _ in range(iters - 1):
        comb = comb / (o.ssum(comb, -1) + hc_eps)
        comb = comb / (o.ssum(comb, -2) + hc_eps)
    return pre, post, comb


def mhc_gates(o, x, *, hc, eps, hc_eps, magnitude, iters, fn, base, scale, eps_mode="inside"):
    """x [T, hc, D] (stream dtype), fn [(2 + hc) * hc, hc * D] fp32 -> pre, post, comb (fp32); mixes = (x.flat @ fn.T) * rms factor,
    eps_mode 'inside' rsqrt(mean + eps) | 'outside_sqrt' 1 / (sqrt(mean) + eps)"""
    xf = o.cast(x.reshape(x.shape[0], -1), "float32")
    fac = rms_factor(o, xf, eps, eps_mode)
    return mhc_split(o, o.mm32(xf, fn) * fac, hc=hc, scale=scale, base=base, hc_eps=hc_eps, magnitude=magnitude, iters=iters)


def relu2_clamp(ops: Any, u: Any, c: float):
    """`relu(c * tanh(u / c))^2` in fp32, rounded once to `u`'s dtype."""
    v = ops.cast(u, "float32")
    r = ops.relu(c * ops.tanh(v / c) if c > 0 else v)                      # c 0: plain squared ReLU
    return ops.cast(r * r, ops.dtype_of(u))


def glu_act(o, g, u, act="silu", beta=0.0, linear_beta=0.0, limit=0.0):
    """the gated-MLP / expert activation between the up projections and the down projection, one body for every backend:
    swiglu | silu: silu(g) * u (limit > 0 or `swiglu_clamp@L`: silu(min(g, L)) * clamp(u, -L, L));
    situ: beta tanh(g / beta) sigmoid(g) * (u, or linear_beta tanh(u / linear_beta) when linear_beta > 0), fp32 math, g dtype out;
    geglu: gelu_tanh(g) * u (limit > 0: g and u limited as in swiglu), fp32 math, g dtype out;  relu2_clamp@C (non-gated, g unused): relu(C tanh(u / C))^2, fp32 math, u dtype out"""
    if act.startswith("relu2_clamp@"):
        return relu2_clamp(o, u, float(act.split("@")[1]))
    if act.startswith("swiglu_clamp@"):
        act, limit = "swiglu", float(act.split("@")[1])
    if act in ("situ", "geglu"):
        dt, g, u = o.dtype_of(g), o.cast(g, "float32"), o.cast(u, "float32")
        if act == "geglu":
            if limit:
                g, u = o.clip(g, float("-inf"), limit), o.clip(u, -limit, limit)
            return o.cast(o.gelu_tanh(g) * u, dt)
        a = beta * o.tanh(g / beta) * o.sigmoid(g)
        return o.cast(a * (linear_beta * o.tanh(u / linear_beta) if linear_beta > 0 else u), dt)
    if act not in ("swiglu", "silu"):
        raise ValueError(f"glu_act: unknown act {act!r}")
    if limit:
        g, u = o.clip(g, float("-inf"), limit), o.clip(u, -limit, limit)
    y = o.silu_mul(g, u) if hasattr(o, "silu_mul") else None             # one launch, one rounding
    return o.silu(g) * u if y is None else y


def rms_plain(o, x, eps):
    """x * rsqrt(mean(x^2) + eps), in x's dtype (the weightless RMS of the mixes / controllers)"""
    return x * rms_factor(o, x, eps)


def sigmoid_gate(o, x, g, round_sigmoid=False):
    """x * sigmoid(g) with the sigmoid in fp32; round_sigmoid: rounded to g's dtype before the product, else the product rounds once to x's dtype"""
    s = o.sigmoid(o.cast(g, "float32"))
    return x * o.cast(s, o.dtype_of(g)) if round_sigmoid else o.cast(o.cast(x, "float32") * s, o.dtype_of(x))


def loop_extrapolate(o, h, h1, omega):
    """h_R + omega (h_R - h_1), fp32 math, h dtype out"""
    h32 = o.cast(h, "float32")
    return o.cast(h32 + omega * (h32 - o.cast(h1, "float32")), o.dtype_of(h))


def loop_control(o, lin, cur, msg, eps, down, gain, forget):
    """(1 - tanh(F h)) cur + tanh(G h) msg, h = D [rms(cur); rms(msg)], fp32 math, cur dtype out; lin(x, w) = the backend's x @ w.T (any stored format)"""
    c32, m32 = o.cast(cur, "float32"), o.cast(msg, "float32")
    f = lambda x, w: o.cast(lin(x, w), "float32")
    h = f(o.concat([rms_plain(o, c32, eps), rms_plain(o, m32, eps)], -1), down)
    return o.cast((1.0 - o.tanh(f(h, forget))) * c32 + o.tanh(f(h, gain)) * m32, o.dtype_of(cur))


def head_norm_clip(o, x, heads, dim, mode, clip, scale=None):
    """per-head scale then L2 clip (`scale_l2clip`), L2 clip (`l2clip`; norm in fp32) or unweighted rms with eps = clip (`rms`, fp32 math); x [T, heads * dim] -> [T, heads, dim]"""
    x = x.reshape(x.shape[0], heads, dim)
    if mode in ("scale_l2clip", "l2clip"):
        if mode == "scale_l2clip" and scale is not None:
            x = x * scale
        xf = o.cast(x, "float32")
        return x * o.cast(o.clip(clip / (o.sqrt(o.ssum(xf * xf)) + 1e-6), 0.0, 1.0), o.dtype_of(x))      # norm and ratio in fp32
    if mode == "rms":
        y = o.cast(rms_plain(o, o.cast(x, "float32"), clip), o.dtype_of(x))
        return y if scale is None else y * scale
    raise ValueError(f"head_norm_clip mode {mode!r}")


def pos_scale(o, x, pos, alpha, floor):
    """global layers: x *= 1 + alpha ln(max(1, (pos + 1) / floor)); pos [T] ints"""
    tau = 1.0 + alpha * o.log(o.clamp_min(o.cast(pos + 1, "float32") / floor, 1.0))
    return x * tau[:, None, None]


def hc_gated_mix(o, lin, x, hc, eps, use_combine, norm, down, up, inject=None):
    """gated hyper-connection: grouped (1 + w) RMSNorm over D per stream, low-rank SiLU down / sigmoid up mix, optional 2 * sigmoid inject.
    x [T, hc, D] -> mixed [T, D] (and inj [T, hc] when use_combine); lin(x, w) = the backend's x @ w.T (any stored format)"""
    T, n, D = x.shape
    xf = o.cast(x, "float32")
    normed = rms_plain(o, xf, eps) * (1.0 + o.cast(norm.reshape(n, D), "float32"))
    nf = o.cast(normed.reshape(T, n * D), o.dtype_of(x))
    z = o.cast(lin(nf, down), "float32") / float(n)
    mix = o.cast(o.silu(z), o.dtype_of(x))
    up_g = o.sigmoid(o.cast(lin(mix, up), "float32")).reshape(T, n, D)
    mixed = o.cast(o.mean_axis(up_g * normed, 1), o.dtype_of(x))
    if not use_combine:
        return mixed
    return mixed, o.cast(2.0 * o.sigmoid(o.cast(lin(nf, inject), "float32") / float(n)), o.dtype_of(x))


def split_gate(x, n_head, head_dim):
    """gated attention: the q projection holds [q | gate] per head ([T, n_head * 2 * head_dim]) -> (q, gate) each [T, n_head * head_dim]"""
    xh = x.reshape(x.shape[0], n_head, 2 * head_dim)
    return xh[..., :head_dim].reshape(x.shape[0], -1), xh[..., head_dim:].reshape(x.shape[0], -1)


def conv_silu(o, ext, taps, T, conv_k, f32_silu=False):
    """depthwise causal conv of the last T rows of ext [.., T + K - 1, C] with taps [C, K], then silu (f32_silu: sigmoid in fp32, rounded to the conv dtype;
    "wide": the whole silu in fp32, one rounding, what the conv kernels do)"""
    y = sum(ext[..., j:j + T, :] * taps[:, j] for j in range(conv_k))
    if f32_silu == "wide":
        return o.cast(o.silu(o.cast(y, "float32")), o.dtype_of(y))
    return y * o.cast(o.sigmoid(o.cast(y, "float32")), o.dtype_of(y)) if f32_silu else o.silu(y)


def qk_l2norm(o, q, k, dk):
    """gated-delta / kda: L2 norm (eps 1e-6) of q and k over the last axis, q x dk^-0.5, in the input dtype"""
    return q * o.rsqrt(o.ssum(q * q) + 1e-6) * dk ** -0.5, k * o.rsqrt(o.ssum(k * k) + 1e-6)


def gdn_qkv(o, y, T, n_k, n_v, dk, dv, n_hh=1):
    """conv output rows y [T, n_k dk | n_k n_hh dk | n_v n_hh dv] -> q [T, n_v, dk], k [T, n_v, n_hh, dk], v [T, n_v, n_hh, dv] (fp32; key heads repeated
    to n_v; q / k L2-normed)"""
    f = lambda a: o.cast(a, "float32")
    rep = n_v // n_k
    q = f(o.repeat_heads(y[:, :n_k * dk].reshape(T, n_k, dk), rep, 1))
    k = f(o.repeat_heads(y[:, n_k * dk:n_k * dk * (1 + n_hh)].reshape(T, n_k, n_hh, dk), rep, 1))
    v = f(y[:, n_k * dk * (1 + n_hh):].reshape(T, n_v, n_hh, dv))
    q, k = qk_l2norm(o, q, k, dk)
    return q, k, v


def delta_rule(o, q, k, v, g, beta, S):
    """the gated (Deltaproduct) delta rule over T rows, fp32: per row S *= exp(g), then per extra head j S += k_j (beta_j (v_j - S^T k_j))^T, out = S^T q.
    q [T, H, dk], k [T, H, J, dk], v [T, H, J, dv], g [T, H] or [T, H, dk], beta [T, H, J], S [H, dk, dv] -> (out [T, H, dv], S).
    q None: the state update only (a replay), out None"""
    outs = []
    for t in range(k.shape[0]):
        d = o.exp(o.cast(g[t], "float32"))                                   # decay per head [H] (gdn) or per key channel [H, dk] (kda)
        S = S * (d[:, :, None] if d.ndim == 2 else d[:, None, None])
        for j in range(k.shape[2]):
            kj = k[t, :, j]
            delta = (v[t, :, j] - o.ssum(S * kj[:, :, None], 1)[:, 0]) * beta[t, :, j][:, None]
            S = S + kj[:, :, None] * delta[:, None, :]
        if q is not None:
            outs.append(o.ssum(S * q[t][:, :, None], 1)[:, 0])
    return (o.stack(outs, 0) if q is not None else None), S


def gated_rmsnorm(o, out, zz, norm, eps, gate_act="silu", gate_first=False):
    """out [T, H, dv] fp32 * rsqrt(mean(out^2) + eps) * norm ([dv] shared, or [H, dv]) * gate(zz) (silu | sigmoid); gate_first: the gate multiplies before the norm"""
    zz = o.cast(zz.reshape(out.shape), "float32")
    gate = o.sigmoid(zz) if gate_act == "sigmoid" else o.silu(zz)
    nw = o.cast(norm, "float32").reshape(-1, out.shape[-1])
    if gate_first:
        return rms_plain(o, out * gate, eps) * nw
    return rms_plain(o, out, eps) * nw * gate


def relbias(o, tab, pos, kpos, ext, glob, window):
    """relative-position bias of the bias + sink attention: tab [T, H, ext] looked up at dist = pos - kpos (zero outside [0, ext)), plus the mask of
    the keys a row cannot see (future, or beyond `window` unless glob). pos [T], kpos [S] -> (bias [T, H, S] fp32, masked [T, S] bool)"""
    dist = pos[:, None] - kpos[None, :]
    bias = o.take_along(o.cast(tab, "float32"), o.cast(o.clip(dist, 0, ext - 1), "int32")[:, None, :], -1)
    bias = o.where(((dist < 0) | (dist >= ext))[:, None, :], 0.0, bias)
    masked = dist < 0
    if not glob and window:
        masked = masked | (dist >= window)
    return bias, masked


def relbias_attend(o, q, K, V, tab, sinks, pos, kpos, ext, glob, window, scale):
    """exact GQA attention with a rel-bias table and a per-(row, head) sink logit (unscaled, zero value): q [T, H, hd], K / V [n_kv, S, hd]
    -> [T, H * hd] in V's dtype. Scores, bias and softmax in fp32."""
    T, H, hd = q.shape
    n_kv, S = K.shape[0], K.shape[1]
    bias, masked = relbias(o, tab, pos, kpos, ext, glob, window)
    qh = o.permute(q.reshape(T, n_kv, H // n_kv, hd), 1, 2, 0, 3)
    sc = o.cast(qh @ o.permute(K, 0, 2, 1)[:, None], "float32") * scale
    sc = o.permute(sc.reshape(H, T, S), 1, 0, 2) + bias
    sc = o.where(masked[:, None, :], float("-inf"), sc)
    p = o.softmax(o.concat([sc, o.cast(sinks, "float32")[:, :, None]], -1), -1)[..., :-1]
    out = o.permute(o.permute(o.cast(p, o.dtype_of(V)).reshape(T, n_kv, H // n_kv, S), 1, 2, 0, 3) @ V[:, None], 2, 0, 1, 3)
    return out.reshape(T, H * hd)


def rms_factor(ops: Any, xf: Any, eps: float = 1e-6, eps_mode: str = "inside"):
    """Compute reciprocal RMS scale factor for an fp32 tensor `xf` along the last axis."""
    ms = ops.mean_last(xf * xf)
    if eps_mode == "inside":
        return ops.rsqrt(ms + eps)
    if eps_mode == "outside_sqrt":
        return 1.0 / (ops.sqrt(ms) + eps)
    raise ValueError(f"eps_mode {eps_mode!r}")


def rms_layout(o, x, weight, norm, *, split=None, head_dim=None):
    """the layouts of the `rmsnorm` block around a backend's norm(x, weight | None): split = n normalises only the first n features (MLA latent |
    rope key), the tail passes through; a weight narrower than x norms each consecutive group of len(weight) features (per-head q / k norm);
    head_dim is the same grouping without a weight."""
    if split is not None:
        return o.concat([rms_layout(o, x[..., :split], weight, norm), x[..., split:]], -1)
    g = weight.shape[-1] if weight is not None else head_dim
    if g is None or x.shape[-1] == g:
        return norm(x, weight)
    return norm(x.reshape(*x.shape[:-1], -1, int(g)), weight).reshape(x.shape)


def embed_tail(rows, *, scale, norm, eps: float, embed_norm: bool, rms):
    """after the table gather of `embed`: scale, then the weighted norm (`norm`) or the weightless one (embed_norm); rms(rows, w)"""
    if scale != 1.0:
        rows = rows * float(scale)
    if norm is not None or (embed_norm and eps):
        rows = rms(rows, norm)
    return rows


def head_logits(ops: Any, y: Any, softcap: Any, mult: float = 1.0) -> Any:
    """the lm_head epilogue on any framework: output multiplier, then softcap * tanh(y / softcap)"""
    if mult != 1.0:
        y = y * float(mult)
    return softcap * ops.tanh(y / softcap) if softcap else y


def rms_weighted(ops: Any, x: Any, w: Any, eps: float, scale: float = 1.0) -> Any:
    """fp32 RMSNorm of x times the weight row w (None: unweighted), times scale"""
    y = rms_norm(ops, x, None, eps, cast_f32=True)
    y = y if w is None else y * w
    return y if scale == 1.0 else y * float(scale)


def rms_norm(
    ops: Any,
    x: Any,
    w: Any = None,
    eps: float = 1e-6,
    eps_mode: str = "inside",
    *,
    cast_f32: bool = True,
    mul_in_x_dtype: bool = True,
):
    """RMSNorm along the last axis.

    - When `w` is None: unweighted RMSNorm (`x * rms_factor(x, eps, eps_mode)`).
      If `cast_f32` is True and `x` is float16, accumulates in fp32 and casts back to `x`'s dtype.
    - When `w` is provided: accumulates in fp32, then multiplies by `w` either after casting back
      to `x`'s dtype (`mul_in_x_dtype=True`) or in fp32 before casting (`mul_in_x_dtype=False`).
    """
    dt = ops.dtype_of(x)
    if w is not None:
        xf = ops.cast(x, "float32") if cast_f32 else x
        h = xf * rms_factor(ops, xf, eps, eps_mode)
        if mul_in_x_dtype:
            return ops.cast(h, dt) * w
        return ops.cast(h * w, dt)
    if cast_f32 and dt == "float16":
        xf = ops.cast(x, "float32")
        return ops.cast(xf * rms_factor(ops, xf, eps, eps_mode), dt)
    return x * rms_factor(ops, x, eps, eps_mode)


def hc_gates(
    ops: Any,
    x: Any,
    *,
    hc: int,
    eps: float,
    hc_eps: float,
    fn: Any,
    base: Any,
    scale: Any,
    magnitude: float = 0.0,
    head: bool = False,
    eps_mode: str = "inside",
    mix_fn: Callable[[Any, Any], Any] | None = None,
):
    """Hyper-connection (non-Sinkhorn) pre/post gate mix: x [T, hc, D] -> (pre, post) or (pre, None) when head=True."""
    xf = ops.cast(x, "float32") if ops.dtype_of(x) == "float16" else x
    xr = rms_norm(ops, xf.reshape(xf.shape[0], -1), None, eps, eps_mode, cast_f32=True)
    mix = ops.mm32(xr, fn) if mix_fn is None else mix_fn(xr, fn)
    if head:
        return ops.sigmoid(mix * scale[0] + base) + hc_eps, None
    pre = ops.sigmoid(mix[:, :hc] * scale[0] + base[:hc]) + hc_eps
    post = magnitude * ops.sigmoid(mix[:, hc:] * scale[1] + base[hc:]) + hc_eps
    return pre, post


def stream_cast(o, x, dtype: str):
    """x as a residual-stream value of `dtype`: into fp16 it saturates at the fp16 range (an inf in the stream is NaN after the next norm)"""
    if dtype == "float16" and o.dtype_of(x) != "float16":
        x = o.clip(o.cast(x, "float32"), -65504.0, 65504.0)
    return o.cast(x, dtype)


def hc_post(o, x, post, out, comb=None, wd="float32"):
    """stream residual in `wd` math, cast back to the stream dtype: post * out + (comb None: x | mHC: sum_i comb[i, j] * x[i]); x [T, hc, D], post [T, hc] | [T, hc, 1], out [T, D], comb [T, hc, hc]"""
    f = lambda a: o.cast(a, wd)
    s = f(post if post.ndim == 3 else post[:, :, None]) * f(out)[:, None, :] + (f(x) if comb is None else (f(comb)[:, :, :, None] * f(x)[:, :, None, :]).sum(1))
    return stream_cast(o, s, o.dtype_of(x))


def layer_norm(ops: Any, x: Any, w: Any, b: Any, eps: float = 1e-6):
    """fp32 LayerNorm along the last axis, returning `x`'s dtype."""
    xf = ops.cast(x, "float32")
    mean = ops.mean_last(xf)
    diff = xf - mean
    var = ops.mean_last(diff * diff)
    return ops.cast(diff * ops.rsqrt(var + eps) * w + b, ops.dtype_of(x))


def gelu(ops: Any, x: Any, approximate: str = "none"):
    """GELU activation: 'none' (exact erf), 'tanh' (tanh approx), or 'quick' (x * sigmoid(1.702 * x))."""
    if approximate == "tanh":
        return ops.gelu_tanh(x)
    if approximate == "none":
        return 0.5 * x * (1.0 + ops.erf(x * _INV_SQRT2))
    if approximate == "quick":
        return x * ops.sigmoid(1.702 * x)
    raise ValueError(f"gelu: unknown approximate {approximate!r}")


def vision_acts(ops: Any) -> dict[str, Callable[[Any], Any]]:
    """Standard ViT activation dispatch table built once over `ops`."""
    return {
        "gelu_pytorch_tanh": lambda x: gelu(ops, x, "tanh"),
        "gelu": lambda x: gelu(ops, x, "tanh"),
        "gelu_exact": lambda x: gelu(ops, x, "none"),
        "quick_gelu": lambda x: gelu(ops, x, "quick"),
        "silu": ops.silu,
    }


def swiglu_clamped(ops: Any, g: Any, u: Any, act: Callable[[Any], Any], limit: float = 0.0, mode: str = "post"):
    """Gated activation `act(g) * u` with optional pre- or post-activation clamp `limit`."""
    if limit and mode == "pre":
        g = ops.clip(g, float("-inf"), limit)
    a = act(g)
    if limit:
        if mode == "post":
            a = ops.clip(a, float("-inf"), limit)
        u = ops.clip(u, -limit, limit)
    return a * u


def dispatch_sigmoid_gate(x: Any, g: Any, round_sigmoid: bool, *, fast: Callable[[Any, Any], Any] | None = None,
                          ok: Callable[[Any, Any], bool] | None = None, fast_rounded: bool = False,
                          fallback: Callable[[Any, Any, bool], Any]):
    """The one sigmoid_gate dispatcher: a fused kernel `fast(x, g)` (which implements round_sigmoid == fast_rounded only) when it applies (`ok(x, g)`), else `fallback(x, g, round_sigmoid)`"""
    if fast is not None and bool(round_sigmoid) == fast_rounded and (ok is None or ok(x, g)):
        return fast(x, g)
    return fallback(x, g, bool(round_sigmoid))


def make_sigmoid_gate(
    framework: str,
    *,
    compile_fn: Callable[[Callable[..., Any]], Callable[..., Any]] | None = None,
    min_elems: int = 1 << 20,
    fast: Callable[[Any, Any], Any] | None = None,
    ok: Callable[[Any, Any], bool] | None = None,
    fallback: Callable[[Any, Any, bool], Any] | None = None,
) -> Callable[..., Any]:
    """Build a backend `sigmoid_gate(x, g, round_sigmoid=False)`: `fast` / `ok` (see dispatch_sigmoid_gate), else `fallback` (default: the block_math body,
    through `compile_fn` for same-shape inputs of >= min_elems elements)."""
    compiled: dict[bool, Callable[..., Any]] = {}

    def _math(x: Any, g: Any, round_sigmoid: bool = False):
        ops = get_ops(framework)
        if compile_fn is not None and x.size >= min_elems and x.shape == g.shape:
            flag = bool(round_sigmoid)
            fn = compiled.get(flag)
            if fn is None:
                fn = compiled[flag] = compile_fn(lambda a, b, r=flag: sigmoid_gate(ops, a, b, r))
            return fn(x, g)
        return sigmoid_gate(ops, x, g, round_sigmoid)

    def _run(x: Any, g: Any, round_sigmoid: bool = False):
        return dispatch_sigmoid_gate(x, g, round_sigmoid, fast=fast, ok=ok, fallback=fallback or _math)

    _run.eager = lambda x, g, round_sigmoid=False: sigmoid_gate(get_ops(framework), x, g, round_sigmoid)
    _run.fused_cache = compiled
    return _run


def make_relu2_clamp(
    framework: str,
    *,
    compile_fn: Callable[[Callable[..., Any]], Callable[..., Any]] | None = None,
    can_compile: Callable[[Any], bool] | None = None,
) -> Callable[[Any, float], Any]:
    """Build a backend `relu2_clamp(u, c)` with optional compiled fast path."""
    compiled: dict[float, Callable[..., Any]] = {}

    def _run(u: Any, c: float):
        ops = get_ops(framework)
        if compile_fn is not None and (can_compile is None or can_compile(u)):
            fn = compiled.get(c)
            if fn is None:
                fn = compiled[c] = compile_fn(lambda a, cap=c: relu2_clamp(ops, a, cap))
            return fn(u)
        return relu2_clamp(ops, u, c)

    return _run


def rot_half(ops: Any, x: Any):
    """Rotate halves along the last axis: `[-x[..., h:], x[..., :h]]`."""
    h = x.shape[-1] // 2
    return ops.concat((-x[..., h:], x[..., :h]), axis=-1)


def rot_neox(ops: Any, x: Any, cos: Any, sin: Any):
    """NEOX half-split rotary: `x * cos + rot_half(x) * sin`."""
    return x * cos + rot_half(ops, x) * sin


def rot_pairs(ops: Any, x: Any, cos: Any, sin: Any):
    """Interleaved pair rotary: `(x1, x2) -> (-x2, x1)`."""
    p = x.reshape(*x.shape[:-1], -1, 2)
    return x * cos + ops.stack((-p[..., 1], p[..., 0]), axis=-1).reshape(x.shape) * sin


def rope_apply_pairs(ops: Any, x: Any, cos: Any, sin: Any):
    """Apply 2D pairwise RoPE `(a*cos - b*sin, a*sin + b*cos)` in fp32, returning `x`'s dtype."""
    xf = ops.cast(x, "float32").reshape(*x.shape[:-1], -1, 2)
    a, b = xf[..., 0], xf[..., 1]
    return ops.cast(ops.stack((a * cos - b * sin, a * sin + b * cos), axis=-1).reshape(x.shape), ops.dtype_of(x))


def patch_merger_encode_tail(ops: Any, feat: Any, brk_row: Any, end_row: Any, rows: int, cols: int, n_tokens: int):
    """Append BREAK rows to each image row (and END to the last row) and flatten to `[n_tokens, dim]`."""
    f = feat.reshape(rows, cols, -1)
    tail_rows = [brk_row] * (rows - 1) + [end_row]
    tail = ops.stack(tail_rows, axis=0).reshape(rows, 1, -1)
    out = ops.concat([f, tail], axis=1).reshape(rows * (cols + 1), -1)
    assert out.shape[0] == n_tokens, f"vision: {out.shape[0]} rows for {n_tokens} tokens"
    return out


def default_stream_for(graph) -> str:
    """Residual-stream dtype when the stream flag is unset: fp16 for every graph, bf16 for wide-residual graphs (stream_read: relu2 / 3 streams exceed fp16 headroom)."""
    return "bf16" if any(getattr(n, "block", "") == "stream_read" for n in getattr(graph, "nodes", ())) else "fp16"


def fir_rows(o, seq, w, bias):
    """depthwise causal conv of seq [.., k - 1 + T, D] (history first) with taps w [D, k] -> [.., T, D], as array ops"""
    T = seq.shape[-2] - w.shape[1] + 1
    y = sum(seq[..., j:j + T, :] * w[:, j] for j in range(w.shape[1]))
    return y if bias is None else y + bias


def gated_short_conv(o, linear, x, *, k, in_proj, conv, out_proj, conv_bias=None, states, fir=fir_rows, in_place=False, capture=None, mix=None, tap=None):
    """LFM2 gated short causal depthwise conv over N sessions, x [N * T, D] session-major: both products run once over all rows; `linear(x, weight)` is
    the backend's linear, fir(o, seq, w, bias) the conv launch. states: one state per session (None: no history kept) or the slot arena's; each
    history [k - 1, D] is a fixed-size state (graph/fixed_state: in_place = one buffer, written by every call, so a captured graph keeps pointing at it).
    capture(state, fn, arrays) declares the rows of a verify step for its rewind (spec/kda_rec).
    tap(state, seq [h + T, D], T, h): a prompt slice hands over the history at the prefix marks inside it.
    mix(bcx, hists, taps [D, k]) -> (c * y in the type of x, seq [N, k - 1 + T, D]): the gates, the histories and the conv in one launch, or None."""
    from . import fixed_state as FS
    bcx = linear(x, in_proj)
    N, D, h = len(states), bcx.shape[-1] // 3, int(k) - 1
    T, taps = bcx.shape[0] // N, conv.reshape(D, h + 1)
    hist = FS.load(o, states, "conv", (h, D), x, in_place) if h else None
    got = mix(bcx, hist, taps) if mix is not None and h and conv_bias is None else None
    if got is not None:
        cy, seq = got
    else:
        b, c, xv = bcx[..., :D], bcx[..., D:2 * D], bcx[..., 2 * D:]
        seq = (o.cast(b, "float32") * o.cast(xv, "float32")).reshape(N, T, D)
        if h:
            seq = o.concat([o.cast(FS.stacked(o, hist), "float32"), seq], 1)
        y = fir(o, seq, o.cast(taps, "float32"), None if conv_bias is None else o.cast(conv_bias.reshape(D), "float32"))
        cy = o.cast(c, "float32") * y.reshape(N * T, D)
    if h:
        if tap is not None and T > 1:
            for i, st in enumerate(states):
                tap(st, seq[i], T, h)
        FS.store(o, states, "conv", seq[:, -h:], in_place)
        if capture is not None:
            for i, st in enumerate(states):
                capture(st, lambda rows, keep, _before: {"conv": rows[0][keep:keep + h]}, (seq[i],))
    return linear(o.cast_like(cy, x), out_proj)


def hc_mixes(o, x, hc_fn, *, norm_eps):
    """mHC prompt mixes, reference: fp32 RMS norm over the flattened streams, then the mix matrix."""
    return o.rms32(x.reshape(*x.shape[:-2], -1), None, norm_eps) @ hc_fn.T


def tq_shell(tq, kpool, vpool, sink, ring, *, length, window, sink_n, kbits, vbits):
    """a TQKVCache of kernel module `tq` over the given arrays (rows layout), nothing written"""
    c = tq.TQKVCache(kbits, vbits, sink_n, window)
    kw, ks = kpool
    c.kq = (c.tiled(kw), ks)
    c.vq = tuple(vpool)
    c.offset = int(length)
    c.sk, c.sv = (sink[0], sink[1]) if sink is not None and sink_n > 0 else (None, None)
    c.rk, c.rv = (ring[0], ring[1]) if ring is not None and ring[0] is not None else (None, None)
    return c


def tq_decode(tq, q, *pools, scale, fused=True, **kw):
    """TurboQuant decode / verify over tq_shell(tq, *pools, **kw); fused = the module's decode kernel, else the score path every cache shares
    (engine/kv_window.TieredCache.attend)."""
    c = tq_shell(tq, *pools, **kw)
    return c._decode(q, scale) if fused else c.scored(q, scale)
