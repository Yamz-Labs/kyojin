"""Metal kernels of `attn_gqa_bias_sink` (the block, its KV store and its reference math: graph/bias_sink.py)."""
import mlx.core as mx

from kyojin_core.engine.kernel_load import load_mlx_kernel as _km
from kyojin_core.graph.bias_sink import BiasSinkKern


def _one_dtype(av, tab, sinks):
    """tab and sinks as the kernel reads them: their stored dtype (exact widening in the kernel) when they share one, else fp32"""
    return (tab, sinks) if tab.dtype == sinks.dtype and tab.dtype in av.DT else (tab.astype(mx.float32), sinks.astype(mx.float32))


class MetalBiasSink(BiasSinkKern):
    def sessions_ready(self, q, k, v, tab, sinks, pos, kpos, ext):
        # MLX binds an input of fewer than 8 values as a constant, not a buffer: a store of 8 rows or more
        av = _km("attn_relbias_sink_vec")
        return k.shape[0] >= 8 and av.eligible(q[:1], k, v, *(t[:1] for t in _one_dtype(av, tab, sinks)), pos[:1], kpos, ext)

    def session_rows(self, q, ks, vs, tab, sinks, pos, kpos, ext, glob, window):
        av, (tab, sinks), out = _km("attn_relbias_sink_vec"), _one_dtype(_km("attn_relbias_sink_vec"), tab, sinks), []
        for i in range(0, len(ks), av.SESSIONS):
            at = slice(i, i + av.SESSIONS)
            out.append(av.attend_sessions(q[at], ks[at], vs[at], tab[at], sinks[at], pos[at], kpos[at], ext, glob, window))
        return out[0] if len(out) == 1 else mx.concatenate(out, 0)

    def short_rows(self, q, K, V, tab, sinks, pos, kpos, ext, glob, window):
        av = _km("attn_relbias_sink_vec")
        tab, sinks = _one_dtype(av, tab, sinks)
        return av.try_attend(q, K, V, tab, sinks, pos, kpos, ext, glob, window)

    def prompt_rows(self, q, K, V, tab, sinks, pos, kpos, window):
        af = _km("attn_flash_pf")                                                    # M5 neural accelerators
        if not af.enabled() or not af.supported(q, K, V, tab, sinks):
            return None
        return af.attend(q, K, V, pos, kpos, scale=q.shape[2] ** -0.5, tab=tab, sinks=sinks, window=window)

    def fused_sdpa(self) -> bool: return mx.default_device() == mx.gpu

    def sdpa_mask(self, tab, sinks, pos, kpos, ext, glob, window, dtype):
        io = _km("hybrid_ops_metal")
        if not io.enabled() or any(d not in io._OUT_CTYPE for d in (dtype, tab.dtype, sinks.dtype)):
            return None
        return io.relbias_mask_metal(tab, sinks, pos, kpos, n_head=tab.shape[1], ext=ext, glob=glob, window=window, out_dtype=dtype)
