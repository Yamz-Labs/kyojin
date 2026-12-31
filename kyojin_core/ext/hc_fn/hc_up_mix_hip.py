"""Hyper-connection prefill up projection + stream combine in one gfx11.5 WMMA kernel (hc_up_mix.hip, ported from the Kyojin V1
gr_g2s kernel): mixed = inv_hc * sum_h sigmoid(t @ up_h^T) * (x_h * rs_h * nw_h), g never written. fp16 operands, fp32 accumulate and
epilogue. Compiled with the ROCm SDK hipcc on first use (cached by source hash and shape defines), launched on torch's stream.
Shapes / devices it does not take: the hipBLASLt GEMM + Triton combine path."""
import ctypes, os
import torch
from kyojin_core.ext import jit

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hc_up_mix.hip")
_state = {}
HS = 4


def supported(device=None):
    return not _state.get("fail") and jit.device_supported(device)


def _load(dd, rank, device=None, nbuf=1, mw=4, ks=32):
    return jit.hip_kernel(_SRC, ["-ffp-contract=off", f"-DDD={dd}", f"-DRANK={rank}", f"-DNBUF={nbuf}", f"-DMW={mw}", f"-DKS={ks}"], "hc_up_mix", "hc_up_mix", device)


def tile_of(R):
    """(waves over the rows, K step), the same bits whatever the tile: a block no taller than the rows leaves room for the others on the card. gfx1151, us, weights not in
    the cache, the 128-row tile -> this: D 2048 rank 256 32 rows 49 -> 40, 64 rows 48 -> 42; D 3072 74 -> 61, 75 -> 67; D 2560 rank 320 45 -> 36, 43 -> 37; from 65
    rows on the tall tile wins"""
    return (1, 32) if R <= 32 else (2, 64) if R <= 64 else (4, 32)


def ok_site(up, x, hc):
    """ok() before the mix exists"""
    return up.dim() == 2 and x.dim() == 3 and ok(x.new_empty((x.shape[0], up.shape[1]), dtype=torch.float16), up, x, hc)


def ok(t, up, x, hc):
    """shape / dtype gate: t [R, RANK] fp16, up [HS * D, RANK] fp16, x [R, HS, D] fp16, all contiguous on a gfx11.5 device"""
    if hc != HS or not (t.is_cuda and supported(t.device)):
        return False
    if x.dim() != 3 or t.dim() != 2 or up.dim() != 2:
        return False
    R, _, D = x.shape
    rank = t.shape[1]
    return (t.dtype == up.dtype == x.dtype == torch.float16 and x.shape[1] == HS and t.shape[0] == R and R >= 1
            and up.shape == (HS * D, rank) and D % 32 == 0 and rank % 64 == 0
            and t.is_contiguous() and up.is_contiguous() and x.is_contiguous())


def hc_up_mix(t, up, x, rs, nw, inv_hc, nbuf=1, tile=None):
    """t fp16 [R, RANK], up fp16 [HS * D, RANK], x fp16 [R, HS, D], rs fp32 [R * HS] (per stream-row rms factor), nw fp32 [HS * D]
    (1 + norm weight) -> mixed fp16 [R, D]"""
    R, _, D = x.shape
    rank = t.shape[1]
    assert rs.dtype == torch.float32 and rs.is_contiguous() and rs.numel() == R * HS
    assert nw.dtype == torch.float32 and nw.is_contiguous() and nw.numel() == HS * D
    try:
        mw, ks = tile or tile_of(R)
        fn = _load(D, rank, x.device, nbuf, mw, ks)
        mixed = torch.empty((R, D), dtype=torch.float16, device=x.device)
        P = ctypes.c_void_p
        args = [P(t.data_ptr()), P(up.data_ptr()), P(x.data_ptr()), P(rs.data_ptr()), P(nw.data_ptr()), P(mixed.data_ptr()),
                ctypes.c_int(R), ctypes.c_float(inv_hc)]
        jit.launch("hip", fn, (D // 32, (R + 32 * mw - 1) // (32 * mw)), 64 * mw, args)
    except Exception:
        _state["fail"] = True
        raise
    return mixed
