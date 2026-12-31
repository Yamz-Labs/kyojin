# SPDX-License-Identifier: MIT
"""Torch implementation of TurboQuant KV ops (lazy-reexported by kyojin_core.kv.tq_torch)."""
from __future__ import annotations

import torch

from kyojin_core.engine.tq_cache import TQPool
from kyojin_core.engine.tq_store import fmt_table
from kyojin_core.graph.ops import get_ops
from kyojin_core.kv import tq_format as F
from kyojin_core.kv.tq_torch import _PLANE, _READ_ELEMS, code_index


def _i32(words):
    """uint32 / int32 words -> int32 view (torch has no full uint32 arithmetic)."""
    return words.view(torch.int32) if words.dtype == torch.uint32 else words.to(torch.int32) if words.dtype != torch.int32 else words


def _cb(dim, bits, device):
    return fmt_table("torch", "codebook", dim, bits, device=device)


def _mid(dim, bits, device):
    return fmt_table("torch", "midpoints", dim, bits, device=device)


def rot_matrix(dim, device):
    return fmt_table("torch", "rotation", dim, device=device)


def unpack_codes(words, bits, dim):
    """words [.., D/32*bits] (uint32 / int32) -> codes int64 [.., D]"""
    w = _i32(words)                                     # int32 is enough: every shift is masked, so the sign bits never reach a code
    d = torch.arange(dim, device=w.device)
    ia, sa, ib, sb = code_index(d, bits)
    ma, ls, mb = _PLANE[bits]
    code = ((w.index_select(-1, ia) >> sa) & ma) << ls
    if ib is not None:
        code = code | ((w.index_select(-1, ib) >> sb) & mb)
    return code


def tq_read(words, scale, *, bits, dim, dtype=None):
    """-> fp16 [.., D] rotated domain, bit-exact with tq_format.tq_dequant (fp32 multiply, one rounding)."""
    cb = _cb(dim, bits, words.device)
    sc = scale.to(torch.float32)
    wf, sf = words.reshape(-1, words.shape[-1]), sc.reshape(-1)
    out = torch.empty(wf.shape[0], dim, dtype=torch.float16, device=words.device)
    step = max(1, _READ_ELEMS // dim)                   # bounded temporaries (int64 index + fp32 product) whatever the chunk size
    for i in range(0, wf.shape[0], step):
        code = unpack_codes(wf[i:i + step], bits, dim).to(torch.int64)
        out[i:i + step] = (cb[code] * sf[i:i + step, None]).to(torch.float16)
    out = out.reshape(*words.shape[:-1], dim)
    return out if dtype in (None, torch.float16) else out.to(dtype)


def tq_write(y, *, bits):
    """y fp32 [N, D] rotated -> (words uint32 [N, D/32*bits], scale fp16 [N])"""
    y = y.to(torch.float32).contiguous()
    n, dim = y.shape
    assert F.supported(dim, bits), (dim, bits)
    cb, mid = _cb(dim, bits, y.device), _mid(dim, bits, y.device)
    nrm = (y * y).sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
    code = torch.searchsorted(mid, (y / nrm).contiguous(), right=False)         # number of midpoints strictly below
    cn = (cb[code] ** 2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
    c = code.reshape(n, dim // 32, 32)
    parts = []
    rem = bits
    for w in (8, 4, 2, 1):
        if bits & w:
            rem -= w
            vpw = 32 // w
            f = ((c >> rem) & ((1 << w) - 1)).reshape(n, dim // 32, w, vpw)
            sh = torch.arange(vpw, device=y.device, dtype=torch.int64) * w
            parts.append((f << sh).sum(-1))                                     # < 2^32, exact in int64
    words = torch.cat(parts, dim=-1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).reshape(n, dim // 32 * bits)
    return words.view(torch.uint32), (nrm / cn)[:, 0].to(torch.float16)


class TQKVCache(TQPool):
    """engine/tq_cache.TQPool on torch: every pool in rows, the codec above, the Triton / native decode kernels where they take the shape"""
    o = get_ops("torch")
    tiled_k = False
    PF_MIN = 64
    quantize = staticmethod(lambda rows, bits: tq_write(rows, bits=bits))
    dequant = staticmethod(lambda words, scale, bits, dim, dtype: tq_read(words, scale, bits=bits, dim=dim, dtype=dtype))

    def __init__(self, kbits: int = 6, vbits: int = 6, sink: int = 4, window: int = 256, margin: int = 80, f32: bool = True):
        super().__init__(kbits, vbits, sink, window, margin, f32)

    def kernel_ok(self, queries) -> bool:
        from kyojin_core.backends.torch_kv import tq_attn as K
        return K.attn_ok(queries, self.kq, self.rk, window=self.window, kbits=self.kbits, vbits=self.vbits)

    def launch(self, queries, scale, L, rows, info, new=None):
        """the device-length kernels: they index raw pointers (contiguous fp16 rows) and read the ring at slot = position % rows"""
        from kyojin_core.backends.torch_kv import tq_attn as K
        sk, sv, rk, rv = (x.half().contiguous() for x in rows)
        return K.attend(queries, self.kq, self.vq, (sk, sv), tuple(x.roll(L % x.shape[2], 2) for x in (rk, rv)), info[:1], scale=scale,
                        window=self.window, sink_n=self.sink, kbits=self.kbits, vbits=self.vbits)
