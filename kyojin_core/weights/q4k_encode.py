# SPDX-License-Identifier: MIT
"""Q4_K blocks (decoder: weights/pack_ops._q4_k) of a dense matrix, in torch ops on its device: one min / max pass per 32 values, no search."""
from __future__ import annotations

from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.pack_ops import decode_ggml_rows


def encode(xp, w):
    """fp32 [rows, K], K % 256 == 0 -> uint8 [rows, K / 256 * 144]"""
    rows, K = w.shape
    b = w.reshape(-1, 8, 32)
    mn = (-b.amin(-1)).clamp_min(0.0)
    sc = ((b.amax(-1) + mn) / 15.0).clamp_min(0.0)
    f16 = lambda t: t.to(xp.float16)  # noqa: E731
    d, dm = f16(sc.amax(-1) / 63.0), f16(mn.amax(-1) / 63.0)
    df, dmf = d.float()[:, None], dm.float()[:, None]
    ls = xp.where(df > 0, xp.round(sc / df.clamp_min(1e-30)), 0.0).clamp(0, 63)
    lm = xp.where(dmf > 0, xp.round(mn / dmf.clamp_min(1e-30)), 0.0).clamp(0, 63)
    step = (df * ls)[..., None]
    q = xp.where(step > 0, xp.round((b + (dmf * lm)[..., None]) / step.clamp_min(1e-30)), 0.0).clamp(0, 15).to(xp.uint8)
    ls, lm = ls.to(xp.uint8), lm.to(xp.uint8)
    q = q.reshape(-1, 4, 2, 32)
    out = xp.empty((b.shape[0], 144), dtype=xp.uint8, device=w.device)
    out[:, 0:4] = xp.stack([d, dm], 1).view(xp.uint8)
    out[:, 4:8] = ls[:, :4] | ((ls[:, 4:] >> 4) << 6)
    out[:, 8:12] = lm[:, :4] | ((lm[:, 4:] >> 4) << 6)
    out[:, 12:16] = (ls[:, 4:] & 15) | ((lm[:, 4:] & 15) << 4)
    out[:, 16:] = (q[:, :, 0] | (q[:, :, 1] << 4)).reshape(-1, 128)
    return out.reshape(rows, K // 256 * 144)


def encode_rows(xp, w, chunk: int = 16384):
    """(packed uint8 [V, row bytes], |w - copy| [V], |w| [V]) of a 16-bit [V, K] matrix, by chunks (no fp32 copy of the whole)"""
    V, K = w.shape
    out = xp.empty((V, K // 256 * 144), dtype=xp.uint8, device=w.device)
    en, wn = (xp.empty(V, dtype=xp.float32, device=w.device) for _ in range(2))
    for a in range(0, V, chunk):
        f = w[a:a + chunk].float()
        p = encode(xp, f)
        out[a:a + chunk] = p
        en[a:a + chunk] = (decode_ggml_rows(get_ops("torch"), p, "q4_k").reshape(f.shape) - f).norm(dim=1)
        wn[a:a + chunk] = f.norm(dim=1)
    return out, en, wn
