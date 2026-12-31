# SPDX-License-Identifier: MIT
"""Block N2 of the decoder skeleton: hyper-connection streams (hc copies of the residual). Fires on the keys `hyper_connection.{count, epsilon,
magnitude[, sinkhorn_iterations]}` and the tensors `hc_{attn,ffn}_{fn,base,scale}`, `output_hc_{fn,base,scale}`; no architecture name appears here.

Per sub-layer (attention, ffn), on the stream h [B, L, hc, D]:
  mixes   = rms(flatten(h)) @ fn.T                       (no norm weight; f32)
  pre     = sigmoid(mixes[:hc] * scale[0] + base[:hc]) + eps
  post    = magnitude * sigmoid(mixes[hc:2hc] * scale[1] + base[hc:2hc])  (+ eps in the identity form when `post_eps`: M:5414-5415)
  comb    identity form (fn has 2 hc rows): none, the residual passes as is
          Sinkhorn form (fn has (2 + hc) hc rows): softmax rows + eps, then column / row normalisation `iters` times
  x       = sum_i pre_i h_i            -> the sub-layer (its own norm, attention / ffn) -> y
  h'      = post_j y + sum_i comb_ij h_i   (identity: h_j + post_j y)
Head (top): pre = sigmoid(mixes * scale + base) + eps, out = sum_i pre_i h_i.
The op order is the one of the served references (mlx-vlm deepseek_v4 hyper_connection / deepseek_v41 language for the Sinkhorn form, hy_v4
hyper_connection for the identity form), so the tests compare with array_equal.
"""
from __future__ import annotations


import mlx.core as mx

from . import hc_fuse_pf as HF
def _around(state, x, sub):
    return sub(x), state

KEYS = {"hyper_connection.count", "hyper_connection.epsilon", "hyper_connection.magnitude", "hyper_connection.sinkhorn_iterations"}


def mixes(h, fn, norm_eps):
    return mx.fast.rms_norm(h.flatten(-2).astype(mx.float32), None, norm_eps) @ fn.T


def split(m, scale, base, hc, eps, magnitude, iters=0, post_eps=False):
    """-> pre [.., hc], post [.., hc], comb [.., hc, hc] or None (identity form)."""
    m, scale, base = m.astype(mx.float32), scale.astype(mx.float32), base.astype(mx.float32)
    pre = mx.sigmoid(m[..., :hc] * scale[0] + base[:hc]) + eps
    post = magnitude * mx.sigmoid(m[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
    if m.shape[-1] == 2 * hc:
        return pre, (post + eps if post_eps else post), None
    comb = m[..., 2 * hc:].reshape(*m.shape[:-1], hc, hc) * scale[2] + base[2 * hc:].reshape(hc, hc)
    comb = mx.softmax(comb, axis=-1, precise=True) + eps
    comb = comb / (comb.sum(axis=-2, keepdims=True) + eps)
    for _ in range(max(iters - 1, 0)):
        comb = comb / (comb.sum(axis=-1, keepdims=True) + eps)
        comb = comb / (comb.sum(axis=-2, keepdims=True) + eps)
    return pre, post, comb


def collapse(h, pre):
    return (pre[..., None].astype(mx.float32) * h.astype(mx.float32)).sum(axis=2).astype(h.dtype)


def expand(y, h, post, comb=None):
    """y [B, L, D] sub-layer output, h [B, L, hc, D] the stream before the sub-layer -> the new stream."""
    if comb is None:
        return (h.astype(mx.float32) + post[..., None] * y[:, :, None, :].astype(mx.float32)).astype(h.dtype)
    mixed = (comb[..., None] * h.astype(mx.float32)[..., None, :]).sum(axis=2)
    return (post[..., None] * y.astype(mx.float32)[:, :, None, :] + mixed).astype(y.dtype)


def embed(x, hc):
    """[B, L, D] embeddings -> [B, L, hc, D] stream (each copy = the embedding)."""
    return mx.broadcast_to(x[:, :, None, :], (x.shape[0], x.shape[1], hc, x.shape[2]))


def head(h, fn, base, scale, eps, norm_eps):
    y = h.astype(mx.float32)
    m = mx.fast.rms_norm(y.flatten(-2), None, norm_eps) @ fn.T
    pre = mx.sigmoid(m * scale + base) + eps
    return (pre[..., None] * y).sum(axis=2).astype(h.dtype)


class HcStream:
    """One sub-layer's hyper-connection: weights fn / base / scale and the file's count / eps / magnitude / iterations."""

    def __init__(self, fn, base, scale, hc, eps, magnitude, norm_eps, iters=0, post_eps=False):
        self.fn, self.base, self.scale = fn, base, scale
        self.hc, self.eps, self.magnitude, self.norm_eps, self.iters, self.post_eps = hc, eps, magnitude, norm_eps, iters, post_eps

    def __call__(self, h, sub):
        """h [B, L, hc, D], sub: [B, L, D] -> [B, L, D] (norm + attention / ffn) -> the new stream."""
        if HF.ok(self, h):                                              # hc_fuse_pf: mix + collapse in one launch, expand in one (prompt chunks, identity form)
            x, post = HF.pre(self, h)
            y, (h, post) = _around((h, post), x, sub)
            return HF.expand(y, h, post)
        pre, post, comb = split(mixes(h, self.fn, self.norm_eps), self.scale, self.base, self.hc, self.eps, self.magnitude, self.iters, self.post_eps)
        y, (h, post, comb) = _around((h, post, comb), collapse(h, pre), sub)   # step_compile split point (a plain call outside a split trace)
        return expand(y, h, post, comb)


MAX_ROWS = 16                                                  # decode / short verify rows; prompt chunks keep the stock ops
