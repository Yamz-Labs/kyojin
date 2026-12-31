"""Hyper-connection prefill down projection in one gfx11.5 WMMA kernel (hc_down.hip, ported from the Kyojin V1 gr_g1 kernel):
dm = normed @ [down; inject]^T with the epilogue t = silu(fp16(dm) / hc) (fp16) for the down rows and post = 2 sigmoid(fp16(dm) / hc)
(fp32) for the inject rows. Replaces the skinny hipBLASLt GEMM (N = rank + hc, K = hc * D: ~12 TFLOPS on gfx1151) plus the fp32 copy,
silu and sigmoid launches of the prefill gated mix. fp16 operands, fp32 accumulate. Compiled with the ROCm SDK hipcc on first use
(cached by source hash and shape defines), launched on torch's stream."""
import ctypes
import os

import torch

from kyojin_core.ext import jit

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hc_down.hip")
_state = {}
BN1 = 128


def _bm(R, rank):
    """BM1 grid plan: 64-row tiles when the column tiles (ceil(rank / BN1)) x row blocks still leave a block slot free
    (< 80 = 2 blocks per CU x 40 CUs, the occupancy NBUF=1 gives this kernel), else 32. Measured on gfx1151 at the Qwen4 shape
    (D 2048, hc 4, rank 256, fp16, norm launch right before: chain condition, pair batched): T <= 2496 -> 64-row tiles
    (T=1024 0.343 vs 0.444 ms, T=2048 0.93 vs 1.15, T=2304 1.08 vs 1.19), T >= 2560 -> 32-row tiles (T=2560 1.28 vs 1.45,
    T=4096 1.83 vs 1.99, T=8192 3.33 vs 3.40)."""
    return 64 if ((rank + BN1 - 1) // BN1) * ((R + 63) // 64) < 80 else 32


def tile(R, rank):
    """(rows, columns, K step, LDS buffers, stages in flight) of the launch: the same bits whatever the tile. Few rows leave most of the card idle and the serial
    chain of K stages decides: two stages in flight, then longer stages; from there on, blocks for every CU (gfx1151, K 8192 / rank 256 and 10240 / 320,
    before -> now: 64 rows 139 -> 103 and 143 -> 95 us, 256 rows 141 -> 104 and 148 -> 128, 512 rows 143 -> 133 and 200 -> 165)."""
    if R <= 128:
        return 32, 128, 64, 2, 2
    if R <= 512:
        return 64, 64, 128, 1, 1
    return _bm(R, rank), 128, 64, 1, 1


def supported(device=None):
    return not _state.get("fail") and jit.device_supported(device)


def _load(dd, hs, rank, plan, device=None, fuse=False):
    bm, bn, kst, nbuf, pf = plan
    # large R, NBUF=1 / PF=1 (single LDS buffer, next stage prefetched in registers): LDS 30 KB at BM1=64 -> 2 blocks per CU; in the chain
    # condition this beats the double-buffered 1 block per CU build at every measured T (T=2048 0.93 vs 1.18 ms, T=4096 1.83 vs 1.99)
    flags = ["-ffp-contract=off", f"-DDD={dd}", f"-DHS={hs}", f"-DRANK={rank}", f"-DBM1={bm}", f"-DBN1={bn}", f"-DKST={kst}", f"-DNBUF={nbuf}", f"-DPF={pf}",
             *(["-DFUSE_NORM=1"] if fuse else [])]
    return jit.hip_kernel(_SRC, flags, f"hc_down{'_sn' if fuse else ''}", "hc_down", device)


def _run(dd, hs, rank, x, proj, rs, nw):
    """one hc_down launch; `rs` / `nw` only with the FUSE_NORM build (x is then the raw stream)"""
    R, K = x.shape[0], dd * hs
    plan = tile(R, rank)
    bm, bn = plan[:2]
    try:
        fn = _load(dd, hs, rank, plan, x.device, fuse=rs is not None)
        t = torch.empty((R, rank), dtype=torch.float16, device=x.device)
        post = torch.empty((R, hs), dtype=torch.float32, device=x.device)
        P = ctypes.c_void_p
        args = [P(x.data_ptr()), P(proj.data_ptr()), P(t.data_ptr()), P(post.data_ptr()), ctypes.c_int(R), ctypes.c_int(K),
                P(0 if rs is None else rs.data_ptr()), P(0 if nw is None else nw.data_ptr())]
        jit.launch("hip", fn, ((rank + bn - 1) // bn, (R + bm - 1) // bm), 256, args)
    except Exception:
        _state["fail"] = True
        raise
    return t, post


def ok(normed, proj, hc, rank):
    """shape / dtype gate: normed [R, hc * D] fp16 contiguous, proj [rank + hc, hc * D] fp16 contiguous ([down; inject]), on a gfx11.5 device"""
    if not (normed.is_cuda and supported(normed.device)) or normed.dim() != 2 or proj.dim() != 2:
        return False
    R, K = normed.shape
    return (normed.dtype == proj.dtype == torch.float16 and R >= 1 and 1 <= hc <= 16 and K % hc == 0 and K % 128 == 0
            and proj.shape == (rank + hc, K) and rank >= 1 and normed.is_contiguous() and proj.is_contiguous()
            and normed.data_ptr() % 16 == 0 and proj.data_ptr() % 16 == 0)


def hc_down(normed, proj, hc, rank):
    """normed fp16 [R, hc * D], proj fp16 [rank + hc, hc * D] -> (t fp16 [R, rank], post fp32 [R, hc])"""
    return _run(normed.shape[1] // hc, hc, rank, normed, proj, None, None)


def ok_stream(x, proj, hc, rank):
    """shape / dtype gate of the FUSE_NORM path: x is the raw fp16 stream [R, hc, D] contiguous, proj [rank + hc, hc * D] fp16"""
    if not (x.is_cuda and supported(x.device)) or x.dim() != 3 or proj.dim() != 2:
        return False
    R, hs, D = x.shape
    K = hs * D
    return (x.dtype == proj.dtype == torch.float16 and R >= 1 and hs == hc and 1 <= hc <= 16 and D % 16 == 0 and K % 128 == 0
            and proj.shape == (rank + hc, K) and rank >= 1 and x.is_contiguous() and proj.is_contiguous()
            and x.data_ptr() % 16 == 0 and proj.data_ptr() % 16 == 0)


def hc_down_stream(x, proj, hc, rank, rs, nw):
    """x fp16 stream [R, hc, D], proj fp16 [rank + hc, hc * D], rs fp32 per (row, stream) rms factor [R * hc], nw fp32 1 + norm weight [hc * D]
    -> (t fp16 [R, rank], post fp32 [R, hc]): the normed operand is built in-kernel (FUSE_NORM), no nf buffer"""
    R, hs, D = x.shape
    K = hs * D
    assert rs.dtype == torch.float32 and rs.is_contiguous() and rs.numel() == R * hs
    assert nw.dtype == torch.float32 and nw.is_contiguous() and nw.numel() == K
    return _run(D, hs, rank, x, proj, rs, nw)
