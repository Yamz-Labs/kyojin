# SPDX-License-Identifier: MIT
"""Self-tuned Op registration for gathered DSA latent prefill and SWA+pool prefill.

Registers two Ops via `kyojin_core.tune.core.Op` without requiring torch or triton
at import time, so CPU contract tests work on any host while GPU runs can tune and
select between the gfx11 WMMA kernel (`rocm/kernels/dsa_lat_gather_pf`) and the
portable Triton kernels (`triton_dsa_gather`, `triton_swa_prefill`):
  - `dsa_lat_gather_pf`: variants `{"hip", "triton"}`, reference `"triton"`
  - `swa_prefill`:       variants `{"hip", "triton"}`, reference `"triton"`
"""
from __future__ import annotations

from kyojin_core.engine.kernel_select import stored_pick
from kyojin_core.tune.attn_op_specs import (  # noqa: F401
    DSA_LAT_GATHER_PF_VERSION,
    SWA_PREFILL_VERSION,
    dsa_hip_shape_supported,
    dsa_lat_gather_pf_key,
    dsa_triton_shape_supported,
    swa_hip_shape_supported,
    swa_prefill_key,
    swa_triton_shape_supported,
)
from kyojin_core.tune.core import Close, Op


def _hip_vs_triton(name: str, version, hip, triton, make_inputs, supports) -> Op:
    """the two Ops of this module: variants hip / triton, the Triton kernel is the reference"""
    return Op(name=name, version=version, variants={"hip": hip, "triton": triton}, reference="triton", check=Close(2e-3, 1e-2),
              make_inputs=make_inputs, supports=supports, margin=0.03)


# -------------------------------------------------------------------------------------- dsa_lat_gather_pf
def _hip_covers(H: int, D: int, d_c: int, device) -> bool:
    """the gfx11 WMMA kernel of this build and device takes the shape"""
    try:
        import torch
        if not (torch.cuda.is_available() and getattr(torch.version, "hip", None)):
            return False
        from kyojin_core.backends.rocm.kernels import dsa_lat_gather_pf as hk
        return hk.covers_shape(int(H), int(D), int(d_c), device)
    except Exception:  # noqa: BLE001
        return False


def _run_dsa_hip(q_hm, pool, idx, cnt, scale: float, d_c: int, sinks=None):
    from kyojin_core.backends.rocm.kernels import dsa_lat_gather_pf as hk
    o = hk.latent_attn(q_hm, pool, idx, cnt, scale, d_c, sinks)
    if o is None:
        raise RuntimeError("hip dsa_lat_gather_pf unavailable for key")
    return o.to(q_hm.dtype) if o.dtype != q_hm.dtype else o


def _run_dsa_triton(q_hm, pool, idx, cnt, scale: float, d_c: int, sinks=None):
    from kyojin_core.backends import triton_dsa_gather as G
    return G.latent_attn(q_hm, pool, idx, cnt, scale, d_c, sinks)


def make_dsa_lat_gather_pf_op(device="cuda", pool_len: int = 2048) -> Op:
    """Build the `dsa_lat_gather_pf` tune.core.Op (`hip` vs `triton`, reference=`triton`)."""
    def make_inputs(key):
        import torch

        H, D, d_c, tb, dt_s, has_sinks, K = key
        dt = getattr(torch, dt_s)
        step = max(8, -(-int(pool_len) // int(K)))     # one key out of every `step`: selected lists are scattered over a longer context (in a pool
        # the caches hold whole, the Triton kernel wins shapes it loses on real lists)
        N = step * int(K)
        g = torch.Generator(device="cpu").manual_seed(int(H) * 41 + int(D) + int(tb))
        q_hm = (torch.randn(int(H), int(tb), int(D), generator=g) * 0.5).to(device=device, dtype=dt).contiguous()
        pool = (torch.randn(N, int(D), generator=g) * 0.5).to(device=device, dtype=dt).contiguous()
        at = torch.randint(0, step, (1, K), generator=g, dtype=torch.int32).expand(int(tb), K)
        own = torch.rand(int(tb), K, generator=g) < 0.25             # neighbour rows share a bit over half of their keys, as captured lists do
        at = torch.where(own, torch.randint(0, step, (int(tb), K), generator=g, dtype=torch.int32), at)
        idx = (torch.arange(K, dtype=torch.int32) * step + at).to(device=device).contiguous()
        cnt = torch.full((int(tb),), K, dtype=torch.int32, device=device)
        sinks = torch.randn(int(H), generator=g).to(device=device) if has_sinks else None
        scale = float(D) ** -0.5
        return (q_hm, pool, idx, cnt, scale, int(d_c), sinks)

    def supports(variant: str, key) -> bool:
        H, D, d_c, _, dt_s, _, _ = key
        if dt_s not in ("float16", "bfloat16"):
            return False
        if variant == "triton":
            return dsa_triton_shape_supported(H, D, d_c)
        return variant == "hip" and dsa_hip_shape_supported(H, D, d_c) and _hip_covers(H, D, d_c, device)

    return _hip_vs_triton("dsa_lat_gather_pf", DSA_LAT_GATHER_PF_VERSION, _run_dsa_hip, _run_dsa_triton, make_inputs, supports)


# -------------------------------------------------------------------------------------- swa_prefill
def _run_swa_hip(q, keys, pool, p, kbase: int, W: int, ratio: int, scale: float, sinks, has_pool: bool):
    from kyojin_core.backends import triton_swa_prefill as tsp
    o = tsp._hip_swa(q, keys, pool, p, kbase, W, ratio, scale, sinks, has_pool)
    if o is None:
        raise RuntimeError("hip swa_prefill unavailable for key")
    return o


def _run_swa_triton(q, keys, pool, p, kbase: int, W: int, ratio: int, scale: float, sinks, has_pool: bool):
    from kyojin_core.backends import triton_swa_prefill as tsp
    return tsp._triton_swa(q, keys, pool, p, kbase, W, ratio, scale, sinks, has_pool, tsp.SWA_PREFILL)


def make_swa_prefill_op(device="cuda") -> Op:
    """Build the `swa_prefill` tune.core.Op (`hip` vs `triton`, reference=`triton`)."""
    def make_inputs(key):
        import torch

        H, hd, W, ratio, tb, dt_s, has_pool, has_sinks = key
        dt = getattr(torch, dt_s)
        r = int(ratio)
        n0 = max(int(W), r * 8) if (has_pool and r > 0) else int(W)
        tail = min(n0, int(W) - 1)
        g = torch.Generator(device="cpu").manual_seed(int(H) * 53 + int(hd) + int(tb))
        q = (torch.randn(int(tb), int(H), int(hd), generator=g) * 0.5).to(device=device, dtype=dt).contiguous()
        keys = (torch.randn(tail + int(tb), int(hd), generator=g) * 0.5).to(device=device, dtype=dt).contiguous()
        npool = (n0 + int(tb)) // r if (has_pool and r > 0) else 0
        pool = (torch.randn(npool, int(hd), generator=g) * 0.5).to(device=device, dtype=dt).contiguous() if npool > 0 else None
        p = (n0 + torch.arange(int(tb), dtype=torch.int64)).to(device=device)
        sinks = torch.randn(int(H), generator=g).to(device=device) if has_sinks else None
        scale = float(hd) ** -0.5
        return (q, keys, pool, p, n0 - tail, int(W), r, scale, sinks, bool(npool > 0))

    def supports(variant: str, key) -> bool:
        H, hd, _, _, _, dt_s, _, _ = key
        if dt_s not in ("float16", "bfloat16", "float32"):
            return False
        if variant == "triton":
            return swa_triton_shape_supported(H, hd)
        return variant == "hip" and swa_hip_shape_supported(H, hd, dt_s) and _hip_covers(H, hd, hd, device)

    return _hip_vs_triton("swa_prefill", SWA_PREFILL_VERSION, _run_swa_hip, _run_swa_triton, make_inputs, supports)


# -------------------------------------------------------------------------------------- caches & lookup helpers
DSA_LAT_GATHER_PF_OP = make_dsa_lat_gather_pf_op()
SWA_PREFILL_OP = make_swa_prefill_op()
_DSA_OPS: dict[str, Op] = {}
_SWA_OPS: dict[str, Op] = {}


def dsa_lat_gather_pf_stored(device, H: int, D: int, d_c: int, T: int, dtype, has_sinks: bool, keys: int) -> str | None:
    """Measured pick for `dsa_lat_gather_pf`, or None (unmeasured -> caller keeps default route)."""
    return stored_pick(_DSA_OPS, device, make_dsa_lat_gather_pf_op, dsa_lat_gather_pf_key(H, D, d_c, T, dtype, has_sinks, keys))


def swa_prefill_stored(device, H: int, hd: int, W: int, ratio: int, T: int, dtype, has_pool: bool, has_sinks: bool) -> str | None:
    """Measured pick for `swa_prefill`, or None (unmeasured -> caller keeps default route)."""
    return stored_pick(_SWA_OPS, device, make_swa_prefill_op, swa_prefill_key(H, hd, W, ratio, T, dtype, has_pool, has_sinks))
