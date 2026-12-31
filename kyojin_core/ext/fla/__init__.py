"""
Forward-only chunked linear-attention recurrences (equal-length sequences, 64-row chunks) for long prefills, derived from
flash-linear-attention v0.5.2 (https://github.com/fla-org/flash-linear-attention, MIT license: see LICENSE): the gated delta rule
and KDA. blocks.py: shared helpers; cumsum.py -> intra.py (WY form) -> state.py (sequential) -> output.py. hip/: ROCm kernels.

Inputs are `[B, T, H, K]` / `[B, T, HV, V]`.
"""
from __future__ import annotations
import torch

from . import gdn_pf as _gdn_pf
from .cumsum import chunk_local_cumsum
from .delta_loop import delta_fused, fused_pays
from .intra import gdn_intra, kda_intra, kda_wy
from .state import fwd_state, kda_fused_state
from .output import gdn_output, kda_output
from .utils import IS_NVIDIA

CHUNK = 64


# 1 / ln(2) as fla defines it (best fp32 approximation); gates are pre-scaled so the kernels use exp2
RCP_LN2 = 1.4426950216


def _fused_rows(q, v):
    """one sequence whose v rows are plain or strided views (delta_loop.fused_pays has the shapes)"""
    return q.shape[0] == 1 and v.stride(3) == 1 and v.stride(2) == v.shape[3] and \
        fused_pays(q.shape[1], v.shape[2], q.shape[3], v.shape[3], torch.cuda.get_device_properties(q.device).multi_processor_count, not IS_NVIDIA)


def _gdn_chain(q, k, v, g, beta, scale, initial_state, output_final_state, o_dtype=None):
    """on l2-normalised q, k; g is the raw log decay; o in o_dtype (default: v's): one state-and-output launch (delta_fused) where it fills the card, else
    cumsum -> WY (w, u) -> state -> output"""
    g = chunk_local_cumsum(g, chunk_size = CHUNK, scale = RCP_LN2)
    if _fused_rows(q, v):
        return delta_fused(q, k, v, g, beta, scale, initial_state, output_final_state, o_dtype)
    w, u, _ = gdn_intra(k, v, g, beta)
    h, v_new, final_state = fwd_state(k, w, u, g = g, initial_state = initial_state, output_final_state = output_final_state)
    return gdn_output(q, k, v_new, h, g, scale, o_dtype = o_dtype), final_state


def _kda_chain(q, k, v, g, beta, scale, initial_state, output_final_state, g_cumsum=False, ckpt=None):
    """the same for a per-channel decay g [B, T, HV, K]; g_cumsum: g already holds chunk_local_cumsum(g, 64, RCP_LN2) (ext/gdn_fn/kda_gate)"""
    if not g_cumsum:
        g = chunk_local_cumsum(g, chunk_size = CHUNK, scale = RCP_LN2)
    # From 512 rows (K <= 128) the state loop also computes w, u, kg and the output, so none of w, u, kg, h, v_new goes through
    # DRAM; on ROCm gfx11.5 that loop is a hand-written HIP kernel (hip/kda_fused_h.hip, bitwise equal, ~2.3x faster). Shorter
    # prompts keep the three-kernel chain: the one-program-per-head fused loop is ~0.14 ms slower there (T=255 sweep).
    fused = q.shape[-1] <= 128 and q.shape[1] >= 512
    Aqk, Akk = kda_intra(q, k, g, beta, scale, pinned = fused)
    if fused:
        from .hip import kda_fused_h_hip as KH
        done = KH.OP.run(KH.chunk_kda_fwd_h_fused_hip, q, k, v, g, beta, Akk, Aqk, scale, initial_state, output_final_state,
                         ckpt = ckpt) if KH.fused_ok(q, k, v, beta, Akk, Aqk, initial_state) else None
        return done or kda_fused_state(q, k, v, g, beta, Akk, Aqk, scale, initial_state = initial_state, output_final_state = output_final_state)
    w, u, kg = kda_wy(k, v, beta, Akk, g)
    h, v_new, final_state = fwd_state(kg, w, u, gk = g, initial_state = initial_state, output_final_state = output_final_state)
    return kda_output(q, v_new, g, Aqk, h, scale), final_state


def chunk_delta_rule(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False, ckpt=None, o_dtype=None, g_cumsum=False):
    """
    Chunked gated delta rule of a prefill, q and k l2-normalised here.

    q, k: [B, T, H, K], K <= 256; v: [B, T, HV, V] (HV a multiple of H); g: log-space decay [B, T, HV] (gated delta net) or [B, T, HV, K] (KDA);
    beta: [B, T, HV] post-sigmoid; initial_state: [B, HV, K, V] fp32 or None.
    Returns (o [B, T, HV, V] in q's dtype, final_state [B, HV, K, V] fp32 or None). ckpt: state side-writes of the HIP kernels (sets ckpt["ok"]).
    Scalar decay: q, k, v may be (strided) views of the conv output, plain token-pitch bf16 / fp16 slices are read with no copies, where the
    HIP linear-attention op can take over (bf16, K = V = 128) and o_dtype (Triton chain) keeps o in that dtype (e.g. fp32); anything else is made contiguous.
    """
    (B, T, H, K), HV, per_channel = q.shape, v.shape[2], g.dim() == 4
    assert q.shape == k.shape and K <= 256 and HV % H == 0, f"q {tuple(q.shape)} k {tuple(k.shape)} v {tuple(v.shape)}"
    assert g.shape == ((B, T, HV, K) if per_channel else (B, T, HV)) and beta.shape == (B, T, HV), f"g {tuple(g.shape)} beta {tuple(beta.shape)}"
    assert initial_state is None or initial_state.dtype == torch.float32
    views = not per_channel and _gdn_pf.strided_ok(q) and _gdn_pf.strided_ok(k) and q.dtype in (torch.bfloat16, torch.float16)
    if not views:
        q, k, v, o_dtype = q.contiguous(), k.contiguous(), v.contiguous(), None
    g, beta, S = g.contiguous(), beta.contiguous(), None if initial_state is None else initial_state.contiguous()
    scale = K ** -0.5 if scale is None else scale
    with torch.cuda.device(q.device.index):
        q, k = _gdn_pf.l2norm_strided(q), _gdn_pf.l2norm_strided(k)
        if per_channel:
            o, final_state = _kda_chain(q, k, v, g, beta, scale, S, output_final_state, g_cumsum, ckpt)
        else:
            if views:
                # ROCm gfx11.5: one launch (hip/linattn_delta.hip, kill EXL3_GDN_HF=0) replaces kkt_solve + the chunk kernel, incl. the prefix-cache
                # checkpoint side-write; takes the raw log decay (its own chunk cumsum)
                from .hip import linattn_delta_hip as LD
                done = LD.OP.run(LD.chunk_delta, v, q, k, g, beta, scale, S, output_final_state, ckpt = ckpt) if LD.delta_ok(v, q, k, g, beta, S) else None
                if done is not None:
                    return done
                v = v if _gdn_pf.strided_ok(v) else v.contiguous()
            o, final_state = _gdn_chain(q, k, v, g, beta, scale, S, output_final_state, o_dtype = o_dtype)
        return o.to(o_dtype or q.dtype), final_state


def _heads(row, n_k, dk, dv):
    """conv rows [1, T, q | k | v] -> their views [1, T, heads, d]"""
    T, C = row.shape[1:]
    return [t.view(1, T, -1, d) for t, d in zip(torch.split(row, [n_k * dk, n_k * dk, C - 2 * n_k * dk], dim = -1), (dk, dk, dv))]


def chunk_layer_sessions(row, g, beta, S, seqs, *, n_k, dk, dv, o_dtype=None):
    """conv rows [1, T, q | k | v] of several sequences laid end to end (delta_loop.delta_fused `seqs`), one launch a stage: S [N, HV, K, V] fp32, g / beta [1, T, HV]
    with zeros between the sequences -> (o [1, T, HV, V], the states asked for)"""
    q, k, v = _heads(row, n_k, dk, dv)
    with torch.cuda.device(row.device.index):
        q, k = _gdn_pf.l2norm_strided(q), _gdn_pf.l2norm_strided(k)
        return delta_fused(q, k, v, chunk_local_cumsum(g, chunk_size = CHUNK, scale = RCP_LN2), beta, dk ** -0.5, S, True, o_dtype, seqs = seqs)


def chunk_layer_rows(row, g, beta, S, *, n_k, dk, dv, save=True, **kw):
    """one sequence's conv rows [1, T, q | k | v] through chunk_delta_rule from its state S [HV, K, V] (any float dtype: the kernels run on fp32, rounded
    back; None = zeros), advanced in place when `save` -> o [1, T, HV, V]"""
    q, k, v = _heads(row, n_k, dk, dv)
    o, new = chunk_delta_rule(q, k, v, g, beta, initial_state = None if S is None else S[None].float(), output_final_state = save, **kw)
    if save and S is not None:
        S.copy_(new[0])
    return o


__all__ = ["chunk_delta_rule", "chunk_layer_rows", "chunk_layer_sessions"]
