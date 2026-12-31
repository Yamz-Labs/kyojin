"""MLX kit of the shared TurboQuant KV (docs/TQ_COMMON.md; engine/tq_store holds the composition): tiled K words, the
Metal decode / write kernels and the mlx.fast attention calls.

KYOJIN_TQ=kbits:vbits:sink:window (--kv-mode tq, --tq-sink / --tq-window) turns every eligible `kv` state of the graph into a TqGqaKV or a FixedTqKV;
attn_gqa routes such a state here. Eligibility is on shapes only (backends/common.tq_kv_eligible): everything else keeps its unquantized state and is
listed by kv_format_notes."""
from __future__ import annotations

from functools import cache

from kyojin_core.engine import tq_store as S_

ENV = S_.ENV
eligible, fixed_ok = S_.eligible, S_.fixed_ok
graph_states = S_.graph_states


def tq_config(env=None) -> dict | None:
    return S_.config(env, (4, 5, 6), "the Metal kernels of ext/mlx/tq.py have the 4..6 bit plane layouts only")


class _Kit(S_.StoreKit):
    """the store kit of engine/tq_store on MLX (a FixedTqKV holds the arrays; a TQKVCache shell over them runs the decode kernels)"""
    ops, tiled_k, attends_new_row = "mlx", True, True

    def fmt(self, st):
        return tuple(st.cfg[n] for n in ("kbits", "vbits", "sink", "window"))

    def dequant(self, st, which, words, scales):
        """[B, H, N, W] words + [B, H, N] scales -> [B, H, N, D] in the ring's dtype"""
        from kyojin_core.ext.mlx.tq import tq_dequant
        D = st["rk"].shape[3]
        flat = tq_dequant(words.reshape(-1, words.shape[-1]), scales.reshape(-1), int(st.cfg[which + "bits"]), D, st["rk"].dtype)
        return flat.reshape(*scales.shape, D)

    def pool_prefix(self, st, n):
        return st.shell()._deq_rows(0, (n + 31) // 32 * 32)          # whole tiles; the shell is bound

    def pool_pair(self, c):
        return cache(c._deq_rows)                                    # one dequant graph for K and V

    def put_at(self, a, rows, start):
        import mlx.core as mx
        return mx.slice_update(a, rows, start.astype(mx.int32), (2,))

    def blocks_rows(self, q, k, v, allow, scale):
        from kyojin_core.ext.mlx import sdpa_len
        return sdpa_len.allow_rows(q, k, v, allow, scale)

    def block_scores(self, st, q, k, v, ok, scale):
        return self.sdpa_mask(q, k, v, ok[0][None, None, None, :], scale)

    def cache(self, cfg):
        from kyojin_core.ext.mlx.tq import TQKVCache
        return TQKVCache(**cfg)

    def row_write(self, *a):
        from kyojin_core.ext.mlx.tq import tq_row_write
        return tq_row_write(*a)                                      # rotate + quantize + ring / sink: one dispatch

    def put(self, st, name, x, at):
        import mlx.core as mx
        if name == "kw":                                             # K is tiled: row p -> tile p // 32, lane p % 32
            for i in range(x.shape[1]):
                p = at[i:i + 1]
                st[name] = mx.slice_update(st[name], x[None, :, i:i + 1, :, None], mx.concatenate([p // 32, mx.zeros_like(p), p % 32]), (2, 3, 4))
        elif name[0] == "r":                                         # ring slots may wrap: a scatter
            a = st[name][...]
            a[:, :, at] = x[None].astype(a.dtype)
            st[name] = a
        else:
            super().put(st, name, x, at)

    def compile(self, fn):
        import mlx.core as mx
        return mx.compile(fn)


KIT = _Kit()


class TqGqaKV(S_.GrowingStore):
    """Growing graph state holding one ext/mlx/tq.TQKVCache (B=1, n_kv heads)"""
    kit = KIT

    def __init__(self, spec: dict, cfg: dict, cache=None):
        super().__init__(spec, cfg, KIT.cache(cfg) if cache is None else cache)


class FixedTqKV(S_.FixedStore):
    """engine/tq_store.FixedStore in TQ_COMMON layout 2 (safe for mx.compile: the Stepper's compiled decode / verify programs): kw [1, H, capT / 32,
    D / 32 * kb, 32], vw [1, H, capT, D / 32 * vb], ks / vs [1, H, capT], sk / sv [1, H, NS, D], rk / rv [1, H, R, D], n int32 [1]"""

    def __init__(self, cap: int, spec: dict, cfg: dict):
        from kyojin_core.ext.mlx.tq import MARGIN
        super().__init__(KIT, cap, spec, cfg, MARGIN)
