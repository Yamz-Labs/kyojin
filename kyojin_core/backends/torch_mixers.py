# SPDX-License-Identifier: MIT
"""Torch block compositions (CUDA / ROCm) over a backend `be` (be.linear / be.T are the only primitives): gated MLP, MoE expert loop,
gated GQA and NoPE-MLA attention mixers, gated short conv. Written once; a backend only supplies the linear and its kernels."""
from __future__ import annotations

import torch

from kyojin_core.backends import caps
from kyojin_core.backends.fmt_kind import is_exl3
from kyojin_core.backends.head_ops import wide_glu
from kyojin_core.graph import block_math as _BM
from kyojin_core.graph.exl3_block import twin16
from kyojin_core.graph.expert_pass import OneExpertPass, routed_rows
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.shared_blocks import GatedMlp
from kyojin_core.spec.state_iface import tap_put, tap_take


class HalfMlp(GatedMlp):
    """dense_mlp on fp16 rows, and the routed experts as one dense MLP per selected expert"""

    def _mlp_rows(self, x):
        h16 = getattr(self, "_half", None)
        return x if x.dtype == torch.float16 else h16(x) if h16 else x.to(torch.float16)      # one cast for both projections

    def _mlp_act(self, g, u, act, beta, linear_beta, limit, ws, dtype):
        if act not in ("silu", "swiglu", "geglu"):
            raise NotImplementedError(act)
        return wide_glu(g, u, act, dtype, lambda _: True, limit=limit)

    def _mlp_whole(self, x, act, limit, ws):
        """dense 16-bit weights under decode rows: gate, up and the activation in one launch, the down product in a second one"""
        f = getattr(self, "rows_products", None)
        if f is None or act not in ("silu", "swiglu") or limit or ws[0] is None:
            return super()._mlp_whole(x, act, limit, ws)
        rows = x.reshape(-1, x.shape[-1])
        h = f(rows, [ws[0]], [torch.float16], ups=[ws[1]])
        y = None if h is None else f(h[0], [ws[2]], [torch.bfloat16 if ws[2].fmt == "bf16" else torch.float16])          # what the product of that weight returns
        return super()._mlp_whole(x, act, limit, ws) if y is None else y[0].view(*x.shape[:-1], -1)

    def experts_loop(self, x, sel, w, *, act, n_expert, expert=None, gate=None, up=None, down=None, limit=0.0):
        def one(e, rows):
            g, u, d = expert(e) if expert is not None else (gate[e], up[e], down[e])
            return self.dense_mlp(rows.unsqueeze(0), act=act, gate=g, up=u, down=d, limit=limit)[0].float()
        return OneExpertPass(get_ops("torch"), n_expert, one).run(*routed_rows(x, sel, w, "experts_loop")).view(*x.shape)


def attn_gqa_gated(be, x, *, q, k, v, o, q_norm, k_norm, rope, n_head, n_kv, head_dim, scale, norm_eps, norm_bias=0.0, position=0):
    """Qwen3.5 full-attention mixer (prefill, no cache, x [B, T, D] fp16): q|gate interleaved per head, q / k head-norm + partial rope in the served fused
    rope kernel (`rope` = served RoPE object built from the config rope settings), causal GQA sdpa, o = attn * sigmoid(gate), o_proj"""
    B, T, _ = x.shape
    qg = be.linear(x, weight=q).view(B, T, n_head, 2 * head_dim)
    qh, g = torch.chunk(qg, 2, dim=-1)
    qh = qh.contiguous()
    g = g.reshape(B, T, n_head * head_dim)
    kh = be.linear(x, weight=k).view(B, T, n_kv, head_dim)
    vh = be.linear(x, weight=v).view(B, T, n_kv, head_dim)
    qh, kh = rope.apply(qh, kh, position, None, None, True, be.T(q_norm), be.T(k_norm), norm_eps, norm_bias, None)
    a = torch.nn.functional.scaled_dot_product_attention(qh.transpose(1, 2), kh.transpose(1, 2), vh.transpose(1, 2), is_causal=True, scale=scale,
                                                         enable_gqa=True)
    a = a.transpose(1, 2).reshape(B, T, n_head * head_dim)
    a = (a.float() * torch.sigmoid(g.float())).to(torch.half)
    return be.linear(a, weight=o)


def attn_mla_nope(be, x, *, q_a, q_a_norm, q_b, kv_a, kv_a_norm, kv_b, o, heads, nope, vdim, scale, eps):
    """GLM 5.3 NoPE MLA mixer (qk_rope_head_dim = 0), prefill without cache, x [B, T, D] fp16. Dense causal attention = the DSA result while T <= index_topk
    (the indexer selects every key then); the indexer / sparse path (T > index_topk) is not in this block."""
    B, T, _ = x.shape
    qa = _BM.rms_norm(get_ops("torch"), be.linear(x, weight=q_a), be.T(q_a_norm).float(), eps, mul_in_x_dtype=False).to(torch.half)
    q = be.linear(qa, weight=q_b).view(B, T, heads, nope)
    ckv = _BM.rms_norm(get_ops("torch"), be.linear(x, weight=kv_a), be.T(kv_a_norm).float(), eps, mul_in_x_dtype=False).to(torch.half)
    kv = be.linear(ckv, weight=kv_b).view(B, T, heads, nope + vdim)
    k, v = kv[..., :nope], kv[..., nope:]
    a = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True, scale=scale)
    return be.linear(a.transpose(1, 2).reshape(B, T, heads * vdim), weight=o)


def _fir_rows(o, seq, w, bias):
    """block_math.fir_rows; one row = one product and one sum. A grouped conv1d costs 4140 us against 1334 at 2048 rows x 2048 channels on ROCm, 370 against 442 on CUDA"""
    if seq.shape[-2] != w.shape[1]:
        return _BM.fir_rows(o, seq, w, bias)
    y = (seq * w.T).sum(-2, keepdim=True)
    return y if bias is None else y + bias


def _tap_tail(state, seq, T, h):
    """the history [h, D] after each prefix mark inside a prompt slice (seq = the history before it, then its T rows)"""
    if isinstance(state, dict) and not caps.capturing():
        state["_tap_ok"] = 1
        for m, r in tap_take(state, T):
            tap_put(state, m, {"conv": seq[r:r + h].clone()})


def gated_short_conv(be, x, *, state=None, **kw):
    return gated_short_conv_batch(be, x, states=[state], rows=x.shape[0], **kw)


def gated_short_conv_batch(be, x, *, in_proj, conv, conv_bias=None, rows, **kw):
    """graph/block_math.gated_short_conv over N sessions with the histories written in place: a captured step keeps pointing at them. EXL3
    projections read fp16 rows, any other stored format the rows as they come"""
    load = lambda w: w if w is None or torch.is_tensor(w) else be.T(w)
    conv, conv_bias = (None if w is None else load(w).to(x.device) for w in (conv, conv_bias))
    y = _BM.gated_short_conv(get_ops("torch"), lambda a, w: be.linear(a, weight=w), half_memo(be, x) if is_exl3(in_proj) else x, in_proj=in_proj, conv=conv,
                             conv_bias=conv_bias, fir=_fir_rows, in_place=True, tap=_tap_tail, **kw)
    return y.to(x.dtype)


gated_short_conv_batch.arena = True


def half_memo(be, x):
    """x -> fp16; the twin its producer wrote, else the cast of the last fp32 input is reused while it is the same unmodified tensor (q / k / v read one x). Memo = be._hm (weakref, version, y)"""
    if x.dtype == torch.float16:
        return x.to(torch.float16)
    t = twin16(x)
    if t is not None:
        return t
    m = getattr(be, "_hm", None)
    if m is not None and m[1] == x._version:
        src = m[0]()
        # the source itself, or a view of the same elements (a stateful node gets its session's rows x[lo:hi]: a new tensor object
        # over the same storage; views share the version counter, so an in-place write to either still misses)
        if src is x or (src is not None and src.data_ptr() == x.data_ptr() and src.shape == x.shape and src.stride() == x.stride()
                        and src.dtype == x.dtype):
            return m[2]
    import weakref
    y = x.to(torch.float16)
    be._hm = (weakref.ref(x), x._version, y)
    return y
