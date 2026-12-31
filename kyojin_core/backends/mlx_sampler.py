"""MLX-specific sampling helpers for `kyojin_core.spec.sampler`.

Loaded lazily from `spec/sampler.py` only when an MLX code path executes so
`kyojin_core.spec.sampler` stays 100% backend-neutral and importable without mlx.
"""
from __future__ import annotations

import sys

import mlx.core as mx


def gpu_gumbel(sp) -> bool:
    """True when the Metal Gumbel-Max kernel can run here (spec/sampler._gpu_gumbel owns the seed rule)."""
    api = getattr(mx, "metal", None)
    avail = getattr(api, "is_available", None)
    return callable(avail) and bool(avail()) and "gpu" in str(mx.default_device()).lower()


def token(lg, pick):
    """[1] uint32 lazy Gumbel-Max token of the last row of `lg` (next key of the pick's stream), None when this request / row does not take the kernel"""
    if not pick.gumbel:
        return None
    try:
        from kyojin_core.ext.mlx import gumbel_sample as GS
        return GS.sample_1row(lg[-1:] if lg.ndim == 2 and int(lg.shape[0]) != 1 else lg, pick.sp, pick.next_key())
    except Exception:                                              # noqa: BLE001  (unsupported dtype / device: the uniform stream)
        return None


def target_row(logits, d, pick, at):
    """spec/sampler.target_row on the Gumbel-Max reject kernel (column 1 = the target draw at each row), None when the pick / shape does not take it"""
    M = len(at)
    if not getattr(pick, "gumbel", False):
        return None
    try:
        from kyojin_core.ext.mlx import gumbel_sample as GS
        rows = logits.reshape(-1, int(logits.shape[-1]))[:M]
        if rows.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            rows = rows.astype(mx.float32)
        ids, keys, n = [int(x) for x in d] + [0], pick.keys_for(at), GS.REJECT_ROWS
        out = [GS.reject(rows[i:i + n], ids[i:i + n], pick.sp, keys[i:i + n])[:, 1] for i in range(0, M, n)]      # more rows than one launch: the same keys,
        return out[0] if len(out) == 1 else mx.concatenate(out)                  # never another stream (a tree's width may follow the noise it was ranked with)
    except Exception:                                              # noqa: BLE001  (unsupported shape / device: the host rule)
        return None


# ---- draw primitives of engine/pick.py
OPS = "mlx"


def take(lg, ix):
    return lg if len(ix) == lg.shape[0] else lg[mx.array(ix)]


def keyed_draw(p, keys):
    """[n, V] probabilities, one (seed, counter) key per row -> [n] int32 tokens"""
    logp, k = mx.log(p), mx.array(keys, dtype=mx.uint32)
    return mx.stack([mx.random.categorical(logp[j], key=k[j]) for j in range(len(keys))]).astype(mx.int32)


def wave_sampler(sps: list):
    from functools import partial
    from kyojin_core.engine.pick import WaveSampler
    from kyojin_core.spec.sampler import target_probs
    return WaveSampler(sps, partial(target_probs, exact=False), sys.modules[__name__])
