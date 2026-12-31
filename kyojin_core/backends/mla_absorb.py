"""MLA absorb weights W_UK / W_UV: ONE entry per layer, shared by attn_kernels.AttnKernels.attn_mla and torch_ref.TorchRef.attn_mla (same
dict `_kvb_cache`, same key, so a super() fallback of the kernels backend reuses the kernels' entry).

Entry = (kb_t, vb_t, *sources) with kb_t = W_UK^T [H, nope, R] and vb_t = W_UV^T [H, R, vd], the layouts the decode / verify bmm reads;
every other use is a transpose view (k_b [H, R, nope], v_b [H, vd, R]). The sources stay referenced so their ids remain valid keys.

Stored dtype sdt: fp16 for fp32 activations when the backend asks for it (f16=True: AttnKernels;
fp32 copies are read whole at every token, GLM 2 x 33.5 MB per layer, fp16 halves that traffic); else the activation dtype (TorchRef
on its own: exact).

Copies: when the source is already on q's device in sdt, NO derived copy: kb_t / vb_t are strided views of the source (combined kv_b:
kb_t = w[:, :nope] with a contiguous inner dim, vb_t = w[:, nope:].transpose(1, 2); split: k_b / v_b transposed).
Only a dtype change (fp32 source + the fp16 policy) or a device move makes a derived copy: ONE contiguous copy per weight, and then the source
is held twice (source + derived) unless it is released: source_and_derived() lists those entries (tools/census_model.py flag
"mla_source_and_derived").

Release: when the derived entry is a dtype copy on the source's device, the source tensor OBJECT is
re-pointed at the derived storage (`src.data = view`), in its own shape, so the fp32 / bf16 bytes are freed for every holder at once (the
weights cache, this entry) and its id stays a valid key. Every consumer of k_b / v_b / kv_b reads the entry, never the source: the decode /
verify bmm (kb_t / vb_t), the prefill einsums, the many-row MHA prefill, the allow-flash pass and the TorchRef fallback of the kernels backend
(same cache, same policy) all get (k_b, v_b, kb_t, vb_t) from absorb_weights. Split k_b / v_b: the derived copies keep today's contiguous
layout and the source becomes their transposed view (the compute is unchanged). Combined kv_b: the two halves cannot be one view of two
copies, so the copy is made ONCE in the source layout and kb_t / vb_t are views of it, the layout a source already in the stored dtype gets.
After a release the source is in the stored dtype: a later call wanting another dtype from it (an exact fp32 TorchRef sharing the weights)
gets values rounded to it; released_from() tells what the source was. Device moves never release.
The exact path (f16=False) makes no copy, so it never releases."""
from __future__ import annotations

import os
import weakref

import torch

from kyojin_core import settings
from kyojin_core.graph import block_exp as _BX
from kyojin_core.graph.mla_state import split_kv_b

_RELEASED_ATTR = "_kyojin_mla_released_from"                       # set on a released source: its dtype before the release


def released_from(t):
    """the dtype a released source had before absorb_weights re-pointed it at its derived copy; None if it was never released"""
    return getattr(t, _RELEASED_ATTR, None)


def _release(src, view_of_derived) -> bool:
    """re-point the source tensor object at a view of the derived storage (same shape): its own bytes are freed once nothing else holds them.
    A source that is a view is refused: `.data =` does not drop its _base, which keeps the whole source storage alive (the Hy4 GGUF dequant
    reshape: walked bytes went down, torch_allocated did not); it stays a reported source + derived pair."""
    if tuple(view_of_derived.shape) != tuple(src.shape) or view_of_derived.device != src.device or src._base is not None:
        return False
    old = src.dtype
    src.data = view_of_derived
    setattr(src, _RELEASED_ATTR, old)
    return True


def _copy(t, sdt):
    out = torch.empty(tuple(t.shape), dtype=sdt, device=t.device)
    out.copy_(t)
    return out


def _resident(t, sdt):
    """t (a view of the source, on the right device) in sdt: t itself when it already has sdt; else ONE contiguous copy"""
    return t if t.dtype == sdt else _copy(t, sdt)


def absorb_weights(cache: dict, q, H: int, R: int, nope: int, k_b, v_b, kv_b, f16: bool = True):
    """(k_b, v_b, kb_t, vb_t) of one MLA layer from its single cache entry (created on first use). k_b None = combined HF kv_b
    [H * (nope + vd), R]; else split k_b [H, R, nope], v_b [H, vd, R]. f16: the backend's absorb policy (see the module doc)."""
    sdt = torch.float16 if f16 and q.dtype == torch.float32 else q.dtype
    if k_b is None:
        key = ("mla_kvb", id(kv_b), sdt, str(q.device))
        if key not in cache:
            w = kv_b.to(q.device)
            k0, v0, kb_t, vb_t = split_kv_b(w, H, R, nope)
            if w is kv_b and w.dtype != sdt:                                                 # ONE copy in the source layout, views of it
                c = _copy(w, sdt)
                _, _, kb_t, vb_t = split_kv_b(c, H, R, nope)
                _q8_register(kb_t, k0, allow_lossy=f16), _q8_register(vb_t, v0, allow_lossy=f16)
                _release(kv_b, c)
            else:
                kb_t, vb_t = _resident(kb_t, sdt), _resident(vb_t, sdt)
                _q8_register(kb_t, k0, allow_lossy=f16), _q8_register(vb_t, v0, allow_lossy=f16)
            cache[key] = (kb_t, vb_t, kv_b)
    else:
        key = ("mla_split_kvb", id(k_b), id(v_b), sdt, str(q.device))
        if key not in cache:
            kb_t = _resident(k_b.to(q.device).transpose(1, 2), sdt)
            vb_t = _resident(v_b.to(q.device).transpose(1, 2), sdt)
            _q8_register(kb_t, k_b, allow_lossy=f16), _q8_register(vb_t, v_b, allow_lossy=f16)
            for src, der in ((k_b, kb_t), (v_b, vb_t)):
                if torch.is_tensor(src) and src.device == q.device and src.dtype != sdt and der.dtype == sdt:
                    _release(src, der.transpose(1, 2))
            cache[key] = (kb_t, vb_t, k_b, v_b)
    kb_t, vb_t = cache[key][:2]
    return kb_t.transpose(1, 2), vb_t.transpose(1, 2), kb_t, vb_t


try:                                                                             # Triton is absent on Mac / CPU hosts
    from . import caps as _caps
    from . import small_m_triton as _sm
except ImportError:
    _caps = None
    _sm = None


_Q8 = {}                                                                         # id(bmm weight) -> (weakref to it, lossless Q8_0 blocks); dropped with the weight


def _q8_of(w):
    ent = _Q8.get(id(w))
    return ent[1] if ent is not None and ent[0]() is w else None


def _q8_card_limits(dev) -> tuple:
    """Block-exponent limits for `dev`, matching device_dense._w12_limits (ROCm default on; CUDA opt-in via KYOJIN_DENSE_BITS)."""
    from kyojin_core.backends import torch_tables
    table = torch_tables.ROCM if _caps.of(dev).hip_mm else torch_tables.CUDA
    on = table.block_exp
    if on[0] or os.environ.get("KYOJIN_DENSE_BITS") not in ("8", "12"):
        return on
    return table.block_exp_opt


def _q8_allow_lossy(der) -> bool:
    """Allow standard (lossy) Q8_0 packing of non-Q8_0 MLA absorb weights when enabled by card policy or explicit env opt-in.
    KYOJIN_MLA_ABSORB_Q8=0 always disables; KYOJIN_DENSE_BITS=16 always keeps exact fp16; KYOJIN_MLA_ABSORB_Q8=1 opts in on any card."""
    flag = settings.mla_absorb_q8()
    if flag == "0":
        return False
    bits = _BX.bits(der, der.dtype)
    if bits == 16:
        return False
    if flag == "1":
        return True
    return bool(_q8_card_limits(der.device)[0]) and bits == 8


def _q8_fits(der) -> bool:
    """Check VRAM headroom (graph/block_exp.fits) before allocating lossy Q8_0 MLA absorb blocks."""
    from types import SimpleNamespace
    from kyojin_core.weights import residency
    try:
        total = int(torch.cuda.mem_get_info(der.device)[1])
        owed = max(0, int(residency.PACK_DEVICE_BYTES or 0) - int(torch.cuda.memory_allocated(der.device)))
        used = total - int(_caps.alloc_free_bytes(der.device)) + owed
    except Exception:
        return False
    flat = SimpleNamespace(shape=(int(der.shape[0]) * int(der.shape[2]), int(der.shape[1])))
    return _BX.fits(used, total, flat, 0, headroom=_BX.keep_free(total))


def _q8_register(der, src_nk, *, allow_lossy: bool = False):
    """an fp16 or bf16 absorb weight der [B, K, N] on an accelerator -> Q8_0 blocks of 32 along K (~0.53 x the 16-bit bytes) for the few-row bmm.
    fp16: exact round-trip always passes; lossy=True when allow_lossy=True and card policy/env enables 8-bit MLA absorb (with headroom).
    bf16: only registers when lossy=True (exactness mode f16=False stays exact bf16; q8_blocks(lossy=False) only verifies fp16 round-trip).
    Skipped during graph capture to avoid allocations and host syncs."""
    if (_sm is None or not torch.is_tensor(src_nk) or der.dtype not in (torch.float16, torch.bfloat16) or der.dim() != 3 or not _caps.on_accel(der.device)
            or _caps.capturing() or src_nk.shape[-1] % 32 or tuple(src_nk.shape) != (der.shape[0], der.shape[2], der.shape[1])):
        return
    lossy = bool(allow_lossy) and _q8_allow_lossy(der)
    if der.dtype == torch.bfloat16 and not lossy:
        return
    if lossy and not _q8_fits(der):
        return
    qs = _sm.q8_blocks(src_nk.to(der.device), lossy=lossy)
    if qs is not None:
        k = id(der)
        _Q8[k] = (weakref.ref(der, lambda _r, k=k: _Q8.pop(k, None)), qs)


def bmm_abs(x, w):
    """x @ w for an absorb weight w (the entry's kb_t / vb_t): same dtype -> plain bmm; fp32 x on an fp16 copy
    -> fp16 bmm, fp32 result; few-row decode on accel uses registered Q8_0 blocks or small_m_triton (fp16/bf16); any other mismatch -> w converted for this op only"""
    if _sm is not None and x.dim() == 3 and _caps.on_accel(x.device) and x.shape[1] <= _sm.MAX_M:
        fp_pair = w.dtype == torch.float16 and x.dtype in (torch.float16, torch.float32)
        bf_pair = w.dtype == torch.bfloat16 and x.dtype == torch.bfloat16
        if fp_pair or bf_pair:
            q8 = _q8_of(w)
            if q8 is not None:                                                   # Q8_0 blocks of w: ~half the bytes
                return _sm.bmm_small_m_q8(x, *q8)
            if fp_pair:
                r = _sm.bmm_small_m(x if x.dtype == torch.float16 else x.half(), w)      # decode / verify (M <= 16): stream the weight once instead of a 128x128 GEMM tile
                return r if x.dtype == torch.float16 else r.float()
            return _sm.bmm_small_m(x, w)
    if w.dtype == x.dtype:
        return torch.bmm(x, w)
    if x.dtype == torch.float32 and w.dtype == torch.float16:
        return torch.bmm(x.half(), w).float()
    return torch.bmm(x, w.to(x.dtype))


def einsum_abs(eq, w, x):
    """torch.einsum(eq, w, x) for an absorb weight w (k_b / v_b of the entry): the many-row (T > 16) absorbed MLA prefill einsums: fp32 x on an fp16 copy -> the einsum in fp16
    (fp32 accumulate), fp32 result, the numerics of bmm_abs (no weight-sized fp32 widening per call); else widening of w"""
    if w.dtype != x.dtype and x.dtype == torch.float32 and w.dtype == torch.float16:
        return torch.einsum(eq, w, x.half()).float()
    return torch.einsum(eq, w.to(x.dtype), x)


def _storage(t):
    return (t.untyped_storage().data_ptr(), str(t.device))


def source_and_derived(cache) -> list[dict]:
    """entries of a `_kvb_cache` whose kb_t / vb_t are NOT views of their sources: per entry the derived bytes, the source bytes (tensor
    sources only) and why (dtype change / device move). Empty when every layer runs on views of its source."""
    out = []
    for key, ent in (cache or {}).items():
        if not (isinstance(key, tuple) and key and key[0] in ("mla_kvb", "mla_split_kvb")):
            continue
        derived, srcs = ent[:2], [s for s in ent[2:] if torch.is_tensor(s)]
        src_st = {_storage(s) for s in srcs}
        own = {_storage(t): t for t in derived if _storage(t) not in src_st}
        if not own:
            continue
        sd = {s.dtype for s in srcs}
        dev = {str(s.device) for s in srcs}
        why = "dtype" if any(t.dtype not in sd for t in derived) else ("device" if any(str(t.device) not in dev for t in derived) else "layout")
        out.append({"key": key[0], "derived_bytes": int(sum(t.untyped_storage().nbytes() for t in own.values())),
                    "source_bytes": int(sum(s.untyped_storage().nbytes() for s in srcs)), "derived_dtype": str(derived[0].dtype).replace("torch.", ""),
                    "source_dtype": sorted(str(d).replace("torch.", "") for d in sd), "why": why})
    return out
