"""MlxOps methods behind engine/fused_seams and engine/state_kinds: the tensor primitives and Metal kernel entries those neutral bodies call."""
from __future__ import annotations

import importlib
import types

import mlx.core as mx

from kyojin_core.graph.expert_pass import SwitchCall
from kyojin_core.graph.grouped_experts import run_rows


def _km(m):
    return importlib.import_module("kyojin_core.ext.mlx." + m)


class MlxFusedOps:
    # ---- primitives ---------------------------------------------------------------------------------------------------------------------

    def clear_cache(self) -> None:
        mx.clear_cache()

    def async_eval(self, *xs) -> None:
        mx.async_eval(*xs)

    def on_gpu(self) -> bool:
        return mx.default_device() == mx.gpu

    def put_rows(self, buf, rows, at, axis: int):
        """buf with `rows` (cast to its dtype) at the contiguous positions `at` along axis: a NEW array (functional)"""
        return mx.slice_update(buf, rows.astype(buf.dtype), at[:1].astype(mx.int32), (axis,))

    def append_rows(self, rows, bufs, axes, at, q, heads=0):
        """rows[s] [N * M, ..], M rows a session: row i written in place at row at[i] of bufs[s][i // M], one launch for as many sessions as it binds
        -> (the buffers behind it, q behind it; heads: q [N * M, heads * d] as [N, heads, M, d])"""
        ar, n = _km("append_rows"), len(bufs[0])
        M = q.shape[0] // n
        m, parts, out = ar.slots(len(rows)), [], [[] for _ in rows]
        for i in range(0, n, m):
            bs, cut = [b[i:i + m] for b in bufs], slice(i * M, (i + m) * M)
            parts.append(ar.append_rows([x[cut] for x in rows], bs, axes, at[cut], q[cut], heads) if n > m else ar.append_rows(rows, bs, axes, at, q, heads))
            for o, b in zip(out, bs):
                o += mx.depends(b, parts[-1])
        return out, parts[0] if len(parts) == 1 else mx.concatenate(parts, 0)

    def weighted_slots(self, y, w, dtype):
        """sum over k of y [T, k, H] * w [T, k] in one launch, or None. Multiply, reduce and cast are three behind each other: 22.8 against 10.7 us (8 x 8 x 2048)"""
        from kyojin_core.backends import mlx_moe_experts as ME
        return ME.weighted_sum_k(y, w, mx.float32 if dtype is None else dtype) if ME.wsum_ok(y, w) else None

    def gated_slots(self, y, w, shared, x, g):
        """a few rows: the sum above + sigmoid(x . g) * shared in one launch, or None"""
        from kyojin_core.backends import mlx_moe_experts as ME
        return ME.gated_sum_k(y, w, shared, x, g)

    def copy_row(self, dst, src, idx: int):
        """dst with row idx replaced by src's row idx"""
        return mx.slice_update(dst, mx.take(src, idx, axis=0), idx, (0,))

    def try_eval(self, x) -> bool:
        """evaluate x now; False where the caller's trace forbids it (inside mx.compile)"""
        try:
            mx.eval(x)
        except Exception:
            return False
        return True

    # ---- V1 decfuse / foreign MoE kernels -----------------------------------------------------------------------------------------------

    def fold_on(self) -> bool:
        return True

    def add_rms(self, x, r, w, eps: float):
        return _km("decfuse").add_rms(x, r, types.SimpleNamespace(weight=w, eps=eps))      # .weight / .eps: what it reads off an nn.RMSNorm

    def norm_add_rms(self, x, y, v, w, eps_y: float, eps_h: float):
        return _km("gpu_port_glue").norm_add_rmsnorm(x, y, v, w, eps_y, eps_h)

    def add_rms_moe(self, resid, y, scs, sgs, sh, T: int, K: int, H: int, w, eps: float):
        def _value():                                      # the combine on the stock ops (add_rms_moe's own fallback when its guards refuse the kernel)
            c = (y.astype(mx.float32).reshape(T, K, H) * scs.reshape(T, K, 1)).sum(1) + sgs.reshape(T, 1) * sh.astype(mx.float32)
            return c.astype(sh.dtype)
        pend = types.SimpleNamespace(y=y, scs=scs, sgs=sgs, sh=sh, T=T, K=K, H=H, lead=(T,), value=_value)
        return _km("decfuse").add_rms_moe(resid, pend, types.SimpleNamespace(weight=w, eps=eps))

    def gather_experts(self, sw, x, sel, T: int, K: int):
        """routed expert rows [T * K, H]"""
        FL = _km("foreign_linear")
        if hasattr(sw, "g") and hasattr(sw, "d") and sw.limit is None and T * K <= sw.slots_max and x.dtype == mx.float16:
            return run_rows(FL.SwitchRows(sw, T * K, fold=True), SwitchCall(x, sel if sel.dtype == mx.uint32 else sel.astype(mx.uint32), None, T, K))
        return sw(x, sel).reshape(T * K, int(x.shape[1]))

    def route_select(self, x, router, gate32, K: int):
        return _km("moe_router_select").route_gate(x, router, gate32, K)

    # ---- hybrid / depth-mix kernels -----------------------------------------------------------------------------------------------------

    def hybrid_on(self) -> bool:
        return bool(_km("hybrid_ops_metal").enabled())

    def head_clip(self, x, **kw):
        return _km("gpu_port_glue").head_clip(x, **kw)

    def depth_mix_rows(self, states, q, D: int, eps: float, **kw):
        return _km("depth_mix_metal").depth_mix_rows(states, q, D, eps, **kw)
