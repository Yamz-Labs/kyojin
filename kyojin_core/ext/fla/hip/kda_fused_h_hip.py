# Loader for the hand-written HIP fused KDA state loop (kda_fused_h.hip). Compiles a gfx code object with the
# ROCm SDK hipcc on first use (cached by source hash) and launches it through torch's own libamdhip64 via
# hipModuleLaunchKernel on the current torch stream: no extension rebuild, no second HIP runtime.

import ctypes, os, threading
import torch
from kyojin_core.ext import jit
from . import HipOp, ckpt_done, ckpt_list, ckpt_slots, ptr

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kda_fused_h.hip")
_prebuilt = set()
OP = HipOp("kda_fused_h")


def _flags(defs):
    return ["-ffp-contract=off"] + [x if x.startswith("-") else f"-D{x}" for x in defs.split()]


def _compile(defs, arch):
    # hsaco path for these defines; needs no GPU
    return jit.hipcc(_SRC, _flags(defs), "kda_fused_h", arch, cache="~/.cache/exllamav3")


_CK = ("CK4=1", "CK8=1")


def _siblings(defs):
    """The builds that differ from `defs` only in the checkpoint-slot count (2 slots: none, 4: CK4, 8: CK8)."""
    base = " ".join(t for t in defs.split() if t not in _CK)
    return [d for d in [base] + [f"{base} {t}".strip() for t in _CK] if d.split() != defs.split()]


def _precompile_siblings(defs, arch):
    # The number of checkpoint rows of a request picks the build. A prefill chunk and a short prompt tail use different
    # ones, so the first re-sent prompt would run hipcc (about 2.5 s) inside its own time to first token. Build the
    # others now, off the request path; a failure is not an error (the build then happens on first use as before).
    def run():
        for d in _siblings(defs):
            try:
                _compile(d, arch)
            except Exception:  # noqa: BLE001
                return
    threading.Thread(target=run, name="kda-fused-h-precompile", daemon=True).start()


def _load(defs="", device=None):
    # defs: extra -D defines (timing experiments only, e.g. "ABL=4"); one module per (device, defines): the split runs this kernel on the
    # front gfx1201 and the main gfx1151 in one process, each device with its own arch build. The first load of a build prebuilds its siblings.
    dev = jit.device_index(device)
    fn = jit.hip_kernel(_SRC, _flags(defs), "kda_fused_h", "kda_fused_h_o", dev, cache="~/.cache/exllamav3")
    base = " ".join(t for t in defs.split() if t not in _CK)
    if (dev, base) not in _prebuilt:
        _prebuilt.add((dev, base))
        _precompile_siblings(defs, jit.device_arch(dev))
    return fn


def split_defs(defs=""):
    """build defines of the served kernel (explicit `defs` win). EXL3_KDA_PF_SPLIT (read per call, default 2, V1's served GLM build):
    2 = spill-free build (0 VGPR spills vs 462): sched barriers (SB), opaque lane indices (OPQ), pinned WMMA accumulators (OPV), uniform
        o-store base (ADR), no LSR, plus PH1=4 PF=1 next-chunk register prefetch. Bitwise-identical to defs="".
        Microbench T=4096 HV=64 (gfx1151): 8.70 -> 5.40 ms (-38 %).
    1 = BRL (branchless f2bf, single basic block) + UNI (wave-uniform rows). Bitwise-identical to defs="" (T=4096: 10.98 -> 8.62 ms/layer).
    0 = the plain build."""
    if defs:
        return defs
    pf = os.environ.get("EXL3_KDA_PF_SPLIT", "2")
    if pf == "2":
        return "BRL=1 UNI=1 OPQ=15 OPV=11 SB=15 ADR=1 PH1=4 PF=1 -mllvm -disable-lsr"
    if pf == "1":
        return "BRL=1 UNI=1"
    return ""


def fused_ok(q, k, v, beta, Akk, Aqk, h0):
    """dtype / layout gate of chunk_kda_fwd_h_fused_hip (a gfx11.5 WMMA kernel)"""
    return (OP.ready(q.device) and q.shape[-1] == v.shape[-1] == 128 and all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in (q, k, v, beta, Akk, Aqk))
            and (h0 is None or h0.is_contiguous()))


def chunk_kda_fwd_h_fused_hip(q, k, v, gk, beta, Akk, Aqk, scale, initial_state=None, output_final_state=False,
                              defs="", ckpt=None):
    """Same contract as fla.state.kda_fused_state: returns (o, final_state).
    ckpt: optional dict {"s": fp32 [B, HV, K, V] contiguous, "chunk": n}; the kernel also writes the state after
    chunk n - 1 (row 64 n) to ckpt["s"] and sets ckpt["ok"] (EXL3_MIDCHUNK_CKPT=2)."""
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[-1]
    assert K == 128 and V == 128 and HV % H == 0
    assert q.dtype == k.dtype == v.dtype == beta.dtype == Akk.dtype == Aqk.dtype == torch.bfloat16 and gk.dtype == torch.float32
    for t in (q, k, v, gk, beta, Akk, Aqk):
        assert t.is_contiguous()
    defs = split_defs(defs)
    # ckpt: one dict or a list of up to 2 (EXL3_PF_NO_TAIL adds the prompt's last full page); up to 4 with the CK4 build, up to 8 with the CK8 build
    # (EXL3_NC2_CKPT4: an 8192-row chunk carries 3 interior checkpoints + the last full page)
    cks = ckpt_list(ckpt)
    nslot = 8 if len(cks) > 4 else 4 if len(cks) > 2 else 2
    if nslot == 4:
        defs = (defs + " CK4=1").strip()
    elif nslot == 8:    # size-ok: slot layout, not a weight size
        defs = (defs + " CK8=1").strip()
    fn = _load(defs, q.device)
    o = torch.empty_like(v)
    final_state = k.new_empty(B, HV, K, V, dtype=torch.float32) if output_final_state else None
    h0 = initial_state
    if h0 is not None:
        assert h0.dtype == torch.float32 and h0.is_contiguous()
    args = [ptr(q), ptr(k), ptr(v), ptr(gk), ptr(beta), ptr(Akk), ptr(Aqk), ptr(o), ptr(h0), ptr(final_state), ctypes.c_float(scale), ctypes.c_int(T),
            ctypes.c_int(H), ctypes.c_int(HV)]
    cks = [c for c in cks if 0 < c["chunk"] <= (T + 63) // 64]
    for addr, chunk in ckpt_slots(cks, nslot, (B, HV, K, V)):
        args += [ctypes.c_void_p(addr), ctypes.c_int(chunk)]
    jit.launch("hip", fn, (B * HV, 1), 288 if "PFW=" in defs and "PFW=0" not in defs else 256, args)
    ckpt_done(cks)
    return o, final_state


