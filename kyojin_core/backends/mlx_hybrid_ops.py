"""Hybrid-stack blocks (depth mix, loop control, short conv, head norm clip, gated conv, aux weight caches) over the MLXBackend handle `be` (MLX)."""
from kyojin_core.graph.conv_ring import conv_taps
from kyojin_core.graph.fixed_state import row
from kyojin_core.graph.loop_gates import LoopGateBlocks
from kyojin_core.graph.weight_cache import joined, widened
from kyojin_core.backends.mlx_dense_ops import to16


class MlxLoopGates(LoopGateBlocks):
    gate_limits, mix_limits = dict(norm=True), dict(step=32, states=16, queries=8)

    def gate_on(self, *ts):
        mx, io = self.xp, self.km("hybrid_ops_metal")
        return io.enabled() and mx.default_device() == mx.gpu and all(isinstance(t, mx.array) and t.dtype in io._OUT_CTYPE for t in ts)

    def mix_launch(self, states, q, eps):
        return self.km("depth_mix_metal").depth_mix_rows(states, q, states[0].shape[-1], eps)      # [T, nq, D] fp32

    def gate_launch(self, cur, msg, eps, down, gain, forget, norm):
        """rms + concat -> both products in one GEMV over [gain; forget] -> blend [+ rmsnorm]"""
        io = self.km("hybrid_ops_metal")
        gf_w = joined(self.OPS, self.__dict__.setdefault("_lc_gf", {}), gain, forget)      # [2 * D, rank]
        h = io.rms_cat_metal(cur, msg, eps, down.dtype) @ down.T
        gf = (h.astype(gf_w.dtype) if h.dtype != gf_w.dtype else h) @ gf_w.T
        if norm is None:
            return io.loop_gate_metal(cur, msg, gf)
        return io.loop_gate_rmsnorm_metal(cur, msg, gf, self._norm_weight(cur, norm[0], 0.0), norm[1], out_dtype=cur.dtype)

    def ctl_linear(self, x, w):
        mx = self.xp
        if not isinstance(w, mx.array):
            return self._linear(x, w).astype(mx.float32)
        if mx.default_device() == mx.gpu and w.dtype in (mx.bfloat16, mx.float16) and x.dtype != w.dtype:
            return (to16(self, x, w.dtype) @ w.T).astype(mx.float32)
        return x @ w.astype(mx.float32).T


def _conv_hist(be, state, x, k, off):
    """the stream's history `h{off}` [k - 1, C], made on its first call; None: a dtype the kernel does not read"""
    mx, C, hk, xk = be.xp, x.shape[1], f"h{off}", f"x{off}"
    if hk not in state:
        state[hk] = state["hist"][:, off:off + C] if "hist" in state else mx.zeros((k - 1, C), dtype=x.dtype)
    if getattr(state, "fixed", False) and xk not in state:
        state[xk] = mx.zeros((8, C), dtype=state[hk].dtype)
    return state[hk] if state[hk].dtype in be.km("hybrid_ops_metal")._OUT_CTYPE else None


def _conv_keep(be, state, x, new, off):
    """the next history, and the step's rows for a rewind"""
    mx, T = be.xp, x.shape[0]
    state[f"h{off}"] = new
    if getattr(state, "fixed", False) and 1 < T <= 8:
        xc = x.astype(new.dtype)
        state[f"x{off}"] = xc if T == 8 else mx.pad(xc, [(0, 8 - T), (0, 0)])


def _conv_ok(be, x, dyn, taps, k):
    mx, io = be.xp, be.km("hybrid_ops_metal")
    return (io.enabled() and mx.default_device() == mx.gpu and k > 1 and x.dtype in io._OUT_CTYPE and taps.dtype in io._OUT_CTYPE
            and (dyn is None or dyn.dtype in io._OUT_CTYPE))


def short_conv_batch(self, x, *dyn, k, channels, dynamic, off, heads, taps, states, rows):
    """graph/batch.run_batch hook: the short conv of N sessions x T rows, one launch per SC_SLOTS sessions, each history read from its own state.
    None: the per-session loop"""
    N, T, C, taps = len(states), int(rows), x.shape[1], conv_taps(taps, k, x.shape[1])
    d = dyn[0] if dynamic else None
    if N < 2 or x.shape[0] != N * T or not _conv_ok(self, x, d, taps, k):
        return None
    G, hist, ys = self.km("gpu_port_glue"), [_conv_hist(self, st, x, k, off) for st in states], []
    if any(h is None or h.dtype != hist[0].dtype for h in hist):
        return None
    for i in range(0, N, G.SC_SLOTS):
        n = min(G.SC_SLOTS, N - i)
        at = slice(i * T, (i + n) * T)
        y, new = G.short_conv(x[at], hist[i:i + n], taps, k=k, heads=heads, dyn=None if d is None else d[at])
        for j in range(n):
            _conv_keep(self, states[i + j], x[(i + j) * T:(i + j + 1) * T], row(new, j), off)
        ys.append(y)
    return ys[0] if len(ys) == 1 else self.xp.concatenate(ys, 0)


short_conv_batch.compile_safe = True                    # shape-static branches, no host reads


def conv_kernel(be, x, dyn, taps, state, *, k, off, heads, clip=None):
    """the Metal short conv on per-stream histories `h{off}` (a fixed state also keeps the step's rows `x{off}` for a rewind). clip = (dim, mode, clip)
    of the per-head clip its launch also runs"""
    hist = _conv_hist(be, state, x, k, off) if _conv_ok(be, x, dyn, taps, k) else None
    if hist is None:
        return None
    y, new = be.km("gpu_port_glue").short_conv(x, hist, taps, k=k, heads=heads, dyn=dyn, **(clip or {}))
    _conv_keep(be, state, x, new, off)
    return y


def gated_conv_mix(self, bcx, hists, taps):
    """block_math.gated_short_conv: the gates, the histories and the conv, one launch per SC_SLOTS sessions; None: the array form"""
    mx = self.xp
    half = (mx.bfloat16, mx.float16)
    if mx.default_device() != mx.gpu or bcx.ndim != 2 or bcx.size == 0 or bcx.dtype not in half or taps.dtype not in (*half, mx.float32) \
            or any(h.dtype != mx.float32 for h in hists):
        return None
    G, T = self.km("gpu_port_glue"), bcx.shape[0] // len(hists)
    got = [G.gated_conv(bcx[i * T:(i + G.SC_SLOTS) * T], hists[i:i + G.SC_SLOTS], taps) for i in range(0, len(hists), G.SC_SLOTS)]
    return got[0] if len(got) == 1 else tuple(mx.concatenate(p, 0) for p in zip(*got))


def plan_aux_caches(be, graph, weights):
    """Build the small derived weights before mx.compile traces a step (a trace cannot keep them): loop_control [gain; forget], kda [f_a; b; g_a] in the
    16-bit stream dtype, the fp32 bias of moe_route."""
    mx = be.xp
    if mx.default_device() != mx.gpu:
        return
    half = (mx.bfloat16, mx.float16)

    def dense(n, *names):
        """the node's weights when all of them are plain arrays, else None"""
        try:
            ws = [weights(n.weights[k]) for k in names]
        except Exception:                                              # noqa: BLE001  (absent, or stored in a form this pack cannot bind here)
            return None
        return ws if all(isinstance(w, mx.array) for w in ws) else None

    keep = lambda name: be.__dict__.setdefault(name, {})
    for n in graph.nodes:
        if n.block == "loop_control":
            ws = dense(n, "gain", "forget")
            if ws and ws[0].dtype == ws[1].dtype:
                joined(be.OPS, keep("_lc_gf"), *ws)
        elif n.block == "kda" and be.stream in half:
            ws = dense(n, "f_a", "b", "g_a")
            if ws:
                joined(be.OPS, keep("_kda_fbg_cache"), *ws, dtype=be.stream)
        elif n.block == "moe_route":
            ws = dense(n, "bias")
            if ws and ws[0].dtype in half:
                widened(be.OPS, ws[0], mx.float32)


def sparse_prefill_reference(be, q, window, pool, ids, sinks, *, scale):
    """Array-op sparse-window attention: per-row key ids into [window | pool] (< 0 = masked) plus the sink logit."""
    mx = be.xp
    H, T = q.shape[1], q.shape[2]
    kk = mx.concatenate([window[0], pool[0]], axis=0).astype(mx.float32)[mx.maximum(ids, 0)]
    sc = mx.einsum("htd,twd->htw", q[0].astype(mx.float32), kk) * scale
    sc = mx.where((ids >= 0)[None], sc, -mx.inf)
    sc = mx.concatenate([sc, mx.broadcast_to(sinks.astype(mx.float32)[:, None, None], (H, T, 1))], axis=-1)
    p = mx.softmax(sc, axis=-1)[..., :-1]
    return mx.einsum("htw,twd->htd", p, kk)[None].astype(q.dtype)
