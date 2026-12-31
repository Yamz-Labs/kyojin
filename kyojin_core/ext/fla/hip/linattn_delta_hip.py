"""Kyojin linear-attention prefill op on ROCm gfx11.5: chunked gated delta rule (scalar per-row decay) in one launch per layer
(linattn_delta.hip, one block per value head, state kept in registers; math in the kernel header).

Contract (B = 1): qn, kn [1, T, H, 128] bf16 contiguous (l2-normalised); v a [1, T, HV, 128] bf16 view with unit column stride and any
token pitch (e.g. the conv output row); g [1, T, HV] fp32 natural-log decay (not cumulated); beta [1, T, HV]; initial_state
[1, HV, 128, 128] fp32 or None. Returns (o [1, T, HV, 128] bf16, final_state or None). ckpt: None, a dict or a list of <= 8 dicts
{"s": fp32 [1, HV, 128, 128] contiguous, "chunk": n}: the state after row 64 n is written to ck["s"] and ck["ok"] set.
steps > 1 (gated DeltaProduct): kn, g, beta [1, T steps, ...] on the step axis (T steps in row order), v [1, T, HV, steps, V], V a multiple of 16, every width takes() accepts.
qn / kn (both) and v may be fp16; o_dtype fp32 keeps o unrounded.

Kill flag EXL3_GDN_HF=0: callers then run the Triton chain. The fp32 WMMA operands are rounded to f16 (state rel err vs fp64 ~3.5e-4; assumes
|state|, |v| < 65504)."""
import ctypes
import os

import torch

from kyojin_core.ext import jit
from . import HipOp, ckpt_done, ckpt_list, ckpt_slots, ptr

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "linattn_delta.hip")
_KERNEL = "linattn_delta"
_NCK = 8
OP = HipOp("linattn_delta")


class _Ckpt(ctypes.Structure):
    _fields_ = [("s", ctypes.c_void_p * _NCK), ("row", ctypes.c_int * _NCK)]


def enabled(device):
    return os.environ.get("EXL3_GDN_HF", "1") != "0" and OP.ready(device)


def takes(device, dk, dv, steps=1):
    """head widths of the kernel: DH key columns, value columns by waves of 16 (2 dv lanes, plus helpers(), one workgroup of at most 1024); a chunk of 16 rows fits shared memory"""
    return dk == 128 and dv % 16 == 0 and 16 <= dv <= 512 and _shared_bytes(steps, dv) <= 1 << 16 and enabled(device)    # size-ok: DH, the key tile the kernel is written for


def _shared_bytes(steps, dv):
    """sizeof(Stage) of the kernel"""
    C = 16 * steps
    return 2 * (136 * (C + 16) + 128 * (C + 8) + C * (C + 16) + 256 * steps + dv * C) + 4 * (256 * steps + 4 * C)


BLOCK_WAVES = 8                  # at the kernel's ~250 VGPRs a WGP still holds two blocks of 8 waves (16 waves): past that a launch of more heads than WGPs takes a second turn


def helpers(steps, dv):
    """waves beside the dv / 16 state waves that make a chunk's own products (KYO_HW): one a product at most, as far as BLOCK_WAVES leaves room"""
    return max(0, min(2 * steps + steps * (steps - 1) // 2, BLOCK_WAVES - dv // 16))


def _load(device, steps=1, dv=128, qf=False, vf=False, of=False):
    opts = [f"-DKYO_NH={steps}", f"-DKYO_DV={dv}", f"-DKYO_QF={int(qf)}", f"-DKYO_VF={int(vf)}", f"-DKYO_OF={int(of)}", f"-DKYO_HW={helpers(steps, dv)}"]
    return jit.hip_kernel(_SRC, opts, "linattn_delta", _KERNEL, device, cache=jit.CACHE + "/hip")


def delta_ok(v, qn, kn, g, beta, initial_state):
    """shape / dtype / layout gate of chunk_delta (no side effect)"""
    if not enabled(v.device):
        return False
    if qn.dim() != 4 or v.dim() != 4:
        return False
    B, T, H, K = qn.shape
    HV, V = v.shape[2], v.shape[3]
    bf = torch.bfloat16
    return (B == 1 and K == 128 and V == 128 and H >= 1 and HV % H == 0 and T >= 1 and v.shape[:2] == (1, T)
            and qn.dtype == kn.dtype == v.dtype == bf and qn.is_contiguous() and kn.is_contiguous() and kn.shape == qn.shape
            and v.stride(3) == 1 and v.stride(2) == V and v.stride(1) >= HV * V
            and tuple(g.shape) == (1, T, HV) and g.dtype == torch.float32 and tuple(beta.shape) == (1, T, HV)
            and (initial_state is None or (initial_state.dtype == torch.float32 and tuple(initial_state.shape) == (1, HV, K, V))))


def chunk_delta(v, qn, kn, g, beta, scale, initial_state, output_final_state, ckpt=None, steps=1, o_dtype=torch.bfloat16):
    """see the module doc"""
    _, T, H, K = qn.shape
    HV, V = v.shape[2], v.shape[-1]
    fn = _load(v.device, steps, V, qn.dtype == torch.float16, v.dtype == torch.float16, o_dtype == torch.float32)
    g = g.contiguous()
    beta = beta.float().contiguous()
    st = (torch.zeros(1, HV, K, V, device=v.device, dtype=torch.float32) if initial_state is None
          else initial_state.contiguous().clone())          # read as the entry state, overwritten with the final one
    o = torch.empty(1, T, HV, V, device=v.device, dtype=o_dtype)
    cks = [c for c in ckpt_list(ckpt) if 0 < 64 * c["chunk"] <= T]
    ckarg = _Ckpt()
    for i, (addr, chunk) in enumerate(ckpt_slots(cks, _NCK, st.shape)):
        ckarg.s[i], ckarg.row[i] = addr, 64 * chunk if addr else -1
    args = [ptr(qn), ptr(kn), ptr(v), ctypes.c_int(v.stride(1)), ptr(g), ptr(beta), ptr(st), ptr(o), ctypes.c_int(T * steps), ctypes.c_int(H), ctypes.c_int(HV),
            ctypes.c_float(scale), ckarg]
    jit.launch("hip", fn, (HV, 1), 2 * V + 32 * helpers(steps, V), args, device=v.device)
    ckpt_done(cks)
    return o, (st if output_final_state else None)
