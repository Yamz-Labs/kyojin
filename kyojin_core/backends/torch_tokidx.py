"""torch key store of graph/tokidx.select: the score / selection kernels of the DSA token indexer."""
from __future__ import annotations

import torch

from kyojin_core.backends import torch_key_attn_rows as KR
from kyojin_core.backends.tokidx_scores import token_scores_ok, tokidx_scores_torch
from kyojin_core.graph import tokidx as _TI
from kyojin_core.graph.mla_ops import gather_dec_ok
from kyojin_core.graph.qsa_allow import KeyAllow

_HIP = torch.version.hip is not None


def tokidx_scores_dec_fp16(q, ik16, w, pos, ipos):
    """decode-row scores [1, N] fp32 from fp16 keys: relu(fp16(q) @ ik16^T) (fp16 GEMM, fp16 output) * w summed fp32, -inf where invisible
    (the same expression as tokidx_scores_torch with half operands; approximate, the fp32 chain stays the reference)."""
    s = torch.matmul(q.to(torch.float16), ik16.t())
    if s.is_cuda and s.dim() == 3 and w.dtype == torch.float32 and ipos.dtype in (torch.int32, torch.int64):
        # the ONE epilogue source (portable_idx_score_post_core, also the Metal route): keys are in position order, so "ipos <= pos" == "index < lim"
        from kyojin_core.ext import portable_glue as _pg
        lim = torch.searchsorted(ipos.contiguous(), pos.reshape(-1).to(ipos.dtype), right=True).to(torch.int32)
        out = _pg.try_portable_idx_score_post(s.contiguous(), w.contiguous(), lim.contiguous(), 0, True)
        if out is not None:
            return out
    sc = (torch.relu(s).float() * w[:, :, None]).sum(1)
    return sc.masked_fill(~(ipos[None, :] <= pos[:, None]), float("-inf"))


def _core_topk(sc, K):
    from kyojin_core.ext import portable_glue as _pg
    return _pg.try_portable_tok_topk(sc, K)


def _sorted_topk(sc, K):
    """HIP decode / verify rows: unique-key top-K; else the stable descending sort (the same ids in the same order)"""
    if _HIP and gather_dec_ok(sc.shape[1], sc.shape[0]):
        from kyojin_core.backends import tokidx_stream as _TS
        return _TS.topk_ids(sc, K)
    return torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :K]


class GrowKeys(_TI.KeyStore):
    """{ik [N, d] fp32, ipos [N]}, grown in place (graph/tokidx.append_keys); fp16 decode operands on HIP"""

    def few_rows(self, o, states, q, k, w, pos, K):
        """two launches for the decode / verify rows of 1..8 sessions (backends/torch_key_attn_rows): keys written and scored, then ranked"""
        T = q.shape[0] // len(states)
        if T > KR.ONE_SESSION or any(st.get("ik") is None or st["ik"].shape[0] + T <= K for st in states) or not KR.ranks(q, pos):
            return None
        live, rows = [], []
        for i, st in enumerate(states):
            n = _TI.reserve_keys(o, st, T, k, pos)
            k16 = _TI.keys16(o, st, fresh=T) if _HIP else None
            live.append(n + T)
            rows += [(st["ik"], k16, st["ipos"], n + t, t) for t in range(T)]
        ids = KR.rank(q, k, w, pos, rows, max(live), K)
        return [KeyAllow.of_ids(ids[i * T:(i + 1) * T], n) for i, n in enumerate(live)]

    def append(self, o, state, k, pos):
        if "ik" not in state:                                    # spec/state_iface.TokenIndexKeys rewinds / compacts these rows
            state["ik"], state["ipos"] = k[:0], pos[:0]
        _TI.append_keys(o, state, k, pos)
        return state["ik"].shape[0]

    def rows(self, state):
        return state["ik"], state["ipos"]

    def stream(self, state, q, w, pos, K):
        """the exact streaming top-K kernels (tokidx_stream) where they apply"""
        ik, ipos = self.rows(state)
        if not token_scores_ok(q, ik):
            return None
        from kyojin_core.backends import tokidx_stream as ST
        ids = ST.pick_rows(q, ik, w, pos, ipos, K)
        return ST.topk_rows(q, ik, w, pos, ipos, K) if ids is None else ids

    def operand(self, o, state, N, flat):
        ik, ipos = self.rows(state)
        return (_TI.keys16(o, state) if ik.is_cuda and _HIP else ik), ipos

    def scores(self, q, w, keys, pos):
        return (tokidx_scores_dec_fp16 if keys[0].dtype == torch.float16 else tokidx_scores_torch)(q, keys[0], w, pos, keys[1])

    def topk(self, sc, K):
        return _TI.best_keys(sc, int(K), _core_topk, _sorted_topk)

    def visible(self, o, keys, idx, pos):
        return keys[1][idx] <= pos[:, None]

    def listed(self, idx):
        """the kernel's int32 lists: a hidden key scores -inf and is not in them"""
        return idx.dtype == torch.int32

    def compact(self, q, N, K, streamed):
        """every kernel over selected keys reads ids; an attention without one makes its own mask"""
        return q.is_cuda


KEYS = GrowKeys()
