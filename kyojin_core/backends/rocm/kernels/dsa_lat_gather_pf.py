# SPDX-License-Identifier: MIT
"""Gathered absorbed MLA prefill attention on the gfx11 WMMA units (dsa_lat_gather_pf.hip): each query row attends only its selected latent keys,
all heads of the row share them (one key tile read per 16 keys, fp32 scores, fp16 P). Same contract as triton_dsa_gather.latent_attn.
"""
from __future__ import annotations

import math

import torch

from kyojin_core.tune.attn_op_specs import dsa_hip_shape_supported

from . import bind, launch, sized_lib

_LIBS = {}


def _lib(dc: int, p: int):
    """the library of one (latent, rope) width, built on first use; None (said once) when it cannot be built here"""
    if (dc, p) not in _LIBS:
        lib = None
        try:
            lib = sized_lib("libdsa_lat_gather_pf.so", "", "dsa_lat_size", dict(DC=dc, P=p), ("DC", "P"))
            bind(lib, dsa_lat_launch="PPPPPPIIIIFP", dsa_lat_launch_s="PPPPPPIIIIFILLLLP", dsa_lat_launch_kv="PPPPPPIIIILLFP")
        except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as e:
            print(f"[kyojin] latent gather {dc} + {p}: Triton path ({type(e).__name__}: {str(e)[:160]})", flush=True)
        _LIBS[dc, p] = lib
    return _LIBS[dc, p]


def covers_shape(H: int, D: int, d_c: int, device) -> bool:
    """a shape the kernel takes (dsa_hip_shape_supported), a HIP device, the library of the geometry loads"""
    if torch.device(device).type != "cuda" or not getattr(torch.version, "hip", None):
        return False
    return dsa_hip_shape_supported(H, D, d_c) and _lib(int(d_c), int(D - d_c)) is not None


def covers(q_hm, d_c: int) -> bool:
    return covers_shape(q_hm.shape[0], q_hm.shape[2], d_c, q_hm.device)


def f16(x):
    """x in fp16 (bf16 / fp32 values clamped to the fp16 range)"""
    return x if x.dtype == torch.float16 else x.float().clamp(-65504.0, 65504.0).half()


def latent_attn(q_hm, pool, idx, cnt, scale: float, d_c: int, sinks=None):
    """q_hm [H, T, D] , pool [N, D] (D = d_c + P), idx [T, K] int32 ascending, cnt [T] int32, sinks [H] or None
    -> [H, T, d_c] fp16 (None when not covered)"""
    if not covers(q_hm, d_c):
        return None
    H, T, D = q_hm.shape
    q16, p16 = f16(q_hm).contiguous(), f16(pool).contiguous()
    idx, cnt = idx.to(torch.int32).contiguous(), cnt.to(torch.int32).contiguous()
    sk = sinks.float().contiguous() if sinks is not None else None
    out = torch.empty((H, T, d_c), dtype=torch.float16, device=q_hm.device)
    launch(_lib(d_c, D - d_c).dsa_lat_launch, q16, p16, idx, cnt, sk, out, T, idx.shape[1], H, D - d_c, float(scale) * math.log2(math.e))
    return out


def kv_attn(q, K, V, idx, cnt, scale: float):
    """keys and values read where the store has them: q [T, H, D] fp16, K / V [n_kv, cap, D] fp16 (one layout), idx / cnt as latent_attn -> [T, H, D] fp16"""
    T, H, D = q.shape
    out = torch.empty((T, H, D), dtype=torch.float16, device=q.device)
    launch(_lib(D, D).dsa_lat_launch_kv, q.contiguous(), K, V, idx, cnt, out, T, idx.shape[1], H, K.shape[0], K.stride(1), K.stride(0), float(scale) * math.log2(math.e))
    return out


def _view_ok(x) -> bool:
    return x.dim() == 3 and x.stride(-1) == 1 and x.data_ptr() % 16 == 0 and x.stride(0) % 8 == 0 and x.stride(1) % 8 == 0


def latent_attn_into(q, pool, idx, cnt, scale: float, sinks, out) -> bool:
    """strided MQA form, value = key (P = 0): q [H, T, D] and out [H, T, D] views (last dim contiguous, e.g. [T, H, D].transpose(0, 1)),
    both fp16 or both bf16 (converted in the kernel), pool [N, D] fp16, idx [T, K] int32 ascending, cnt [T] int32, sinks [H] or None.
    Returns False (nothing written) when not covered."""
    H, T, D = q.shape
    if not covers_shape(H, D, D, q.device):
        return False
    if (q.dtype not in (torch.float16, torch.bfloat16) or out.dtype != q.dtype or tuple(out.shape) != (H, T, D)
            or pool.dtype != torch.float16 or pool.shape[-1] != D or not pool.is_contiguous() or not (_view_ok(q) and _view_ok(out))):
        return False
    idx, cnt = idx.to(torch.int32).contiguous(), cnt.to(torch.int32).contiguous()
    sk = sinks.float().contiguous() if sinks is not None else None
    launch(_lib(D, 0).dsa_lat_launch_s, q, pool, idx, cnt, sk, out, T, idx.shape[1], H, 0, float(scale) * math.log2(math.e), int(q.dtype == torch.bfloat16),
           q.stride(0), q.stride(1), out.stride(0), out.stride(1))
    return True
