"""V1 kyojin-mac's gated-delta mixer on V2's `gdn` block (Qwen3.5 / Qwen3-Next family): the vendored V1 kernels, called the way kyojin-mac 1.9.8's
gdn_pf.install(prefill=True, dec=True) patch calls them (load_foreign installs it for every foreign pack), for a 16-bit stream:
  rows >= gdn_pf.MIN_T (64, and >= 3): gdn_pf.pre (conv + silu + q / k L2 norm + beta + g, ONE launch), core = linattn_delta on a neural-accelerator GPU (M5) else
          mlx_lm's step kernel (gated_delta_kernel), gdn_pf.gated_norm (gated RMS norm, ONE launch), out projection;
  rows <= 8 (V1 decode / verify rows): gdn_fuse.fused_step (conv, front end, step recurrence and gated norm in ONE launch) when gdn_fuse is on for that row
          count, else pre + step kernel + gated_norm;
  b | a: one GEMV over the concatenated rows (gdn_pf.proj_ba), weights in the stream dtype (V1 casts every bf16 tensor to the model dtype at load).
Anything V1 hands to the stock mlx-lm mixer (8 < rows < 64, fp32 stream, head dims != 128, conv kernel != 4, dt_bias not in the stream dtype after that cast, not
on the GPU) returns no kernel set: the caller runs its own path. State layout = V2's GPU path (conv history [3, C] in the stream dtype, S [1, Hv, Dv, Dk] fp32), so the
two paths hand the state to each other."""
from __future__ import annotations

from kyojin_core.graph.gdn_ops import rec_peek
from kyojin_core.graph.lazy_fold import _lazy_get
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.rec_rows import Stages
from kyojin_core.graph.weight_cache import cast_weight, joined


def _km(m):
    import importlib
    return importlib.import_module("kyojin_core.ext.mlx." + m)


def on_gpu() -> bool:
    import mlx.core as mx
    return mx.default_device() == mx.gpu


def _model_dtype(cache, w, dt):
    """V1 load_foreign: a bf16 tensor becomes the model dtype, any other dtype is kept (cached per tensor)"""
    import mlx.core as mx
    return cast_weight(get_ops("mlx"), cache, w, dt) if w.dtype == mx.bfloat16 else w


def _ba_weight(cache, x_dtype, b, a):
    """[b | a] rows as one weight (V1 keeps it in the stream dtype: one fp16 GEMV, no fp32 copy of x and half the weight bytes)"""
    import mlx.core as mx
    return joined(get_ops("mlx"), cache, b, a, dtype=None if a.dtype == b.dtype != mx.float32 else x_dtype)


def _ba(cache, x, b, a):
    """gdn_pf.proj_ba for two plain bias-free linears of one dtype / width: x @ [b | a].T on V1's [1, S, H] input, sliced -> (a, b) rows"""
    w = _ba_weight(cache, x.dtype, b, a)
    nb = b.shape[0]
    y = _km("norm_fold").product(_lazy_get(x, "norm"), w) if x.shape[0] == 1 else None          # a norm pending on x: inside this launch
    if y is None:
        y = (x[None] @ w.T)[0]
    return y[:, nb:], y[:, :nb]


def _ba_rows(cache, x, b, a):
    """_ba for N one-row sessions in ONE launch: x [N, H] -> (a, b) [N, nb]; row r bit-equal to _ba(x[r:r+1]) (the weight is broadcast over a
    batch axis, so MLX runs its batched M = 1 gemv instead of folding the rows into one M = N gemm)"""
    import mlx.core as mx
    w = _ba_weight(cache, x.dtype, b, a)
    N, H = x.shape
    nb = b.shape[0]
    y = (x[:, None, :] @ mx.broadcast_to(w.T, (N, H, w.shape[0])))[:, 0]
    return y[:, nb:], y[:, :nb]


BATCH_FUSE = True          # one gdn_fuse launch per gdn_fuse.MS_K sessions per layer (each on its own state arrays), instead of one per session


class V1Stages(Stages):
    """rows p = (mixed, z, a, b): one gdn_fuse launch for decode / verify rows, else gdn_pf.pre + the delta core + gdn_pf.gated_norm. `w`: the small
    weights in the stream dtype; `inv`: the o_proj input permutation the fused launch can write directly (V1 gdn_fuse_p: no Gather launch)"""

    def __init__(self, cache, *, cw, alog, dtb, nw, eps, sigmoid, a, b, inv=None):
        self.cache, self.w, self.nw, self.eps, self.sigmoid, self.ab, self.inv = cache, (cw, alog, dtb), nw, eps, sigmoid, (a, b), inv

    @staticmethod
    def fused(T):
        FU = _km("gdn_fuse")
        return FU.ENABLED and 1 <= T <= min(8, FU.MAX_ROWS)

    def gate_rows(self, be, x, N, *_):
        import mlx.core as mx
        a, b = self.ab
        if N > 1:
            _km("fired").fire("gdn_batch")
        if not (isinstance(a, mx.array) and isinstance(b, mx.array)):
            return be.linear(x, weight=a), be.linear(x, weight=b)
        T = x.shape[0] // N
        if N == 1:
            return _ba(self.cache, x, b, a)
        if T == 1 and BATCH_FUSE:                                 # one batched GEMV, bit-equal to the M = 1 call of each session; a plain [N, H] matmul is not
            return _ba_rows(self.cache, x, b, a)
        ab = [_ba(self.cache, x[r * T:(r + 1) * T], b, a) for r in range(N)]      # a feeds the decay gate of the recurrence: the row-identical result
        return tuple(mx.concatenate(t, axis=0) for t in zip(*ab))

    def one(self, p, hist, S, T, N, *, n_k, n_v, dv, **geo):
        if not self.fused(T):
            return None
        m, z, a, b = (t.reshape(N, T, -1) for t in p)
        y, cn, S = _km("gdn_fuse").fused_step(m, z.reshape(N, T, n_v, dv), a, b, hist.reshape(N, -1, m.shape[-1]), S, *self.w, self.nw, self.eps, n_k, n_v,
                                              inv=self.inv, qw4=self.sigmoid)
        return y.reshape(N * T, n_v * dv), cn if N > 1 else cn[0], S

    def gather(self, p, hists, Ss, T, **geo):
        """each session's state is read from / written to its own array (no view into a shared buffer that a snapshot would pin); the small conv histories
        are gathered. hists / Ss stacked: the pooled states of a compiled round, one launch over all sessions"""
        import mlx.core as mx
        if BATCH_FUSE and self.fused(T):
            return (hists if isinstance(Ss, mx.array) else mx.stack(hists, 0)), Ss

    def scatter(self, hist, S, hists, Ss):
        return hist, S

    def front(self, p, hist, rec, T, N, *, n_k, n_v, **geo):
        cw, alog, dtb = self.w
        q, k, v, cn, g, beta = _km("gdn_pf").pre(p[0][None], hist[None], cw, p[2][None], p[3][None], alog, dtb, n_k, n_v)
        return (q, k, v, g, beta), cn[0]

    def rule(self, seq, S, rec, T, N, **geo):
        def step(q, k, v, g, beta, S):
            from mlx_lm.models.gated_delta import gated_delta_kernel
            return gated_delta_kernel(q, k, v, g, beta, S, None)
        PF = _km("gdn_pf")
        return _km("linattn_delta").delta_scan(*seq, S, PF.MIN_T, step, PF.CORE)

    def norm(self, out, z, **geo):
        y = _km("gdn_pf").gated_norm(out.astype(z.dtype), z.reshape(out.shape), self.nw, self.eps, sigmoid_gate=self.sigmoid)
        return y.reshape(z.shape)

    def finish(self, be, y, w):
        return w.inner(y, permuted=True) if self.inv is not None else be.linear(y, weight=w)


def v1_stages(cache, x, states, T, *, n_k, n_v, dk, dv, conv_k, eps, a, b, conv, A_log, dt_bias, norm, o, gate_act="silu", **_):
    """the V1 kernel stages for N = len(states) sessions x T rows with the small weights in the stream dtype, None where V1 runs the stock mixer"""
    import mlx.core as mx
    dt, N = x.dtype, len(states)
    PF = _km("gdn_pf")
    if not (on_gpu() and dt in (mx.float16, mx.bfloat16) and (T <= 8 or (N == 1 and T >= PF.MIN_T > 0)) and dk == 128 and dv == 128 and conv_k == 4
            and n_v % n_k == 0 and norm.size == 128 and PF.NORM and gate_act in ("silu", "sigmoid")):
        return None
    if any(S is not None and S.dtype != mx.float32 for _, S in map(rec_peek, states)):
        return None
    dtb = _model_dtype(cache, dt_bias, dt)
    if dtb.dtype == mx.float32:
        # a GGUF pack keeps the 1-D F32 dt_bias: V1's kernels take it in the stream dtype (35B: GDN node 197 -> 81 us)
        dtb = cast_weight(get_ops("mlx"), cache, dt_bias, dt)
    if dtb.dtype != dt:                                          # V1 gate: dt_bias.dtype == inputs.dtype, else the stock mixer
        return None
    if isinstance(a, mx.array) and isinstance(b, mx.array):      # else a stored-format a / b (a GGUF q8_0 pack): their own linears
        a, b = _model_dtype(cache, a, dt), _model_dtype(cache, b, dt)
    inv = getattr(o, "_in_inv", None) if N == 1 and V1Stages.fused(T) and type(getattr(o, "inner", None)).__name__ == "ForeignLinear" else None
    return V1Stages(cache, cw=_model_dtype(cache, conv, dt).reshape(-1, conv_k, 1), alog=_model_dtype(cache, A_log, dt), dtb=dtb,      # cw: mlx-lm Conv1d [C, K, 1]
                    nw=_model_dtype(cache, norm, dt), eps=eps, sigmoid=gate_act == "sigmoid", a=a, b=b, inv=inv)
