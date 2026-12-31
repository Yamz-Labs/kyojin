"""Block-scaled activation / weight quantisation maths over an OpTable (graph/ops.py): FP8 E4M3 and FP4 E2M1 round trips, and the
widening of a block-scaled fp8 matrix. Fused one-launch kernels stay in the backends."""
from __future__ import annotations

from kyojin_core.weights.formats import E2M1

FP8_MAX = 448.0
FP4_MAX = 6.0


def e2m1_index(o, mag):
    """magnitude -> index of the nearest E2M1 value (vendor ties: down below 0.75, 1.75, 3.5)"""
    idx = o.cast(mag > 0.25, "int32")
    for t in (1.25, 2.5, 5.0):
        idx = idx + o.cast(mag > t, "int32")
    for t in (0.75, 1.75, 3.5):
        idx = idx + o.cast(mag >= t, "int32")
    return idx


def _e2m1_round(o, v, lut):
    return o.sign(v) * lut[e2m1_index(o, abs(v))]


def _blocks(o, x, block: int, floor: float):
    """(x as fp32 [..., n / block, block], per-block amax [..., n / block, 1] >= floor)"""
    n = x.shape[-1]
    if n % block:
        raise ValueError(f"last dim {n} not divisible by block {block}")
    xb = o.cast(x, "float32").reshape(*x.shape[:-1], n // block, block)
    return xb, o.clamp_min(o.amax(abs(xb), -1)[..., None], floor)


def _round_e2m1_scaled(o, x, xb, s):
    lut = o.to(o.asarray(E2M1, "float32"), o.device_of(x))
    r = o.fused("e2m1", lambda v, t: _e2m1_round(o, v, t))(o.clip(xb / s, -FP4_MAX, FP4_MAX), lut)
    return o.cast_like((r * s).reshape(x.shape), x)


def _scale(o, amax, max_value: float):
    # the constant stays a host scalar: uploading it as an array is a host-to-device copy on every call
    return o.fused(f"ue8m0_{max_value}", lambda a: o.pow2_ceil(a * (1.0 / max_value)))(amax)


def fp8_ue8m0(o, x, block: int = 32):
    """FP8 E4M3 round trip with power-of-two UE8M0 scales"""
    xb, amax = _blocks(o, x, block, 1e-4)
    s = _scale(o, amax, FP8_MAX)
    return o.cast_like((o.fp8_round(o.clip(xb / s, -FP8_MAX, FP8_MAX)) * s).reshape(x.shape), x)


def fp4_ue8m0(o, x, block: int = 32):
    """FP4 E2M1 round trip with power-of-two UE8M0 scales (indexer Q / K)"""
    xb, amax = _blocks(o, x, block, FP4_MAX * 2.0 ** -126)
    return _round_e2m1_scaled(o, x, xb, _scale(o, amax, FP4_MAX))


def fp4_e4m3(o, x, block: int = 16):
    """FP4 E2M1 round trip with E4M3 scales (compressed KV latents)"""
    xb, amax = _blocks(o, x, block, FP4_MAX * 2.0 ** -9)
    return _round_e2m1_scaled(o, x, xb, o.fp8_round(amax / FP4_MAX))


def block_scaled(w, scale, block: int = 128):
    """w [N, K] (already widened) times its block grid scale [N / block, K / block] -> [N, K]"""
    n, k = w.shape
    return (w.reshape(n // block, block, k // block, block) * scale.reshape(n // block, 1, k // block, 1)).reshape(n, k)
