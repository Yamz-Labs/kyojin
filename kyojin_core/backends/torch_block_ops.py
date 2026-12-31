"""Torch primitives of the hc / QSA / PLE graph blocks (graph/{ple_block,qsa_block,qsa_allow}) on one device: the torch op table plus the in-place
buffers and the kernel launches of a static step. `be` (the torch backend) is only needed by the rotary ops, which go through its `rope_heads` kernel."""
from __future__ import annotations

import math

import torch

from kyojin_core.backends.torch_graph_ops import TorchOps
from kyojin_core.graph.kpool_plan import static_rope, static_shape
from kyojin_core.graph.qsa_block import ArrayQsaOps


class TorchBlockOps(ArrayQsaOps, TorchOps):
    def __init__(self, device, be=None):
        self.device, self.be = torch.device(device), be

    def traced(self):
        return self.device.type == "cuda" and self.stream_capturing()

    # ---- QSA indexer: kernel launches on static buffers
    def q_norm(self, q, w, eps):
        """query rows [rows, n_head, hd] -> fp32 rms(q) * (1 + w) in one portable launch, None when the ext has none"""
        from kyojin_core.ext import portable_glue as _pg
        out = _pg.try_portable_qsa_qnorm(q.reshape(-1, q.shape[2]), w, eps)
        return None if out is None else out.reshape(q.shape)

    def row_positions(self, pos, state, T):
        """the engine's device positions, else the state's counter"""
        if torch.is_tensor(pos) and pos.is_cuda and pos.numel() >= T:
            return pos.reshape(-1)[:T].to(device=self.device, dtype=torch.long)
        return torch.arange(int(state["n"]), int(state["n"]) + T, dtype=torch.long, device=self.device)

    def step_ready(self, state, x, T, hd, r, rope_dim):
        """one row, or <= 8 verify rows with the rewind record `_trec`, in the shapes of the capture-safe kernels (CUDA, powers of two)"""
        if not (T == 1 or (T <= 8 and "_trec" in state and state["_trec"].shape[0] >= T)) or not (
                self.device.type == "cuda" and x.dtype != torch.float64 and static_shape(hd, r) and static_rope(rope_dim, hd)):
            return False
        try:
            from kyojin_core.backends import kpool_triton  # noqa: F401
        except ImportError:
            return False
        return True

    def batch_ready(self, states, x, pos, T, hd, r, rope_dim):
        return T == 1 and torch.is_tensor(pos) and pos.is_cuda and pos.numel() == len(states) and self.step_ready(states[0], x, 1, hd, r, rope_dim)

    def fold_rows(self, state, k_raw, k_norm, pos, *, r, hd, rope_dim, rope_base, eps):
        """in place on the buffers a captured graph holds; the ring after each row but the last goes to the rewind record"""
        from kyojin_core.backends.kpool_triton import qsa_update_step
        T = k_raw.shape[0]
        for t in range(T):
            qsa_update_step(k_raw[t:t + 1], k_norm, state["tail_k"], state["blk_k"], pos[t:t + 1], r, rope_dim, rope_base, eps)
            if t < T - 1:
                state["_trec"][t].copy_(state["tail_k"])

    def fold_sessions(self, be, states, k_raw, k_norm, pos, **kw):
        """one launch over the sessions' own rings and blocks; a capture no eager step of them came before: a launch a session"""
        from kyojin_core.backends.kpool_triton import qsa_update_step
        from kyojin_core.backends.torch_static_store import session_table
        cols = [[st[n] for st in states] for n in ("tail_k", "blk_k")]
        if all(t.dtype == torch.float32 and t.is_contiguous() for ts in cols for t in ts):
            (tail, blk), tab = session_table(cols, k_raw.device)
            if tab is not None:
                qsa_update_step(k_raw, k_norm, tail, blk, pos, kw["r"], kw["rope_dim"], kw["rope_base"], kw["eps"], sess=tab)
                return True
        for i, st in enumerate(states):
            self.fold_rows(st, k_raw[i:i + 1], k_norm, pos[i:i + 1], **kw)
        return True

    def fused_scores(self, qn, blk, cc, hd):
        """one fused pass (fp16 dots, fp32 accumulation, mask folded in)"""
        try:
            from kyojin_core.backends import triton_qsa_score as _qs
        except ImportError:                         # no triton (CPU / Mac)
            return None
        return _qs.scores(qn, blk, cc[:, 0], 1.0 / math.sqrt(hd)) if _qs.enabled(qn, blk) else None

    def top_blocks(self, sc, n, single=False):
        """single: one launch first (torch.topk order, ties to the lower id)"""
        if single and n > 0:
            from kyojin_core.ext import portable_glue as _pg
            hit = _pg.try_portable_topn(sc, n)                       # None outside its contract
            if hit is not None:
                return hit[1], hit[2]
        from kyojin_core.backends.kpool_pf import topn as _topn
        return _topn(sc, n)[1:]

    def pick_blocks(self, states, qn, pos, r, hd, n):
        from kyojin_core.backends import triton_qsa_select as QS
        from kyojin_core.backends.torch_static_store import session_table
        from kyojin_core.graph.qsa_allow import PoolRows
        blks, tab = [st["blk_k"] for st in states], None
        if n <= 0 or not QS.serves(blks, hd):
            return None
        blk = blks[0]
        if len(blks) > 1:
            (blk,), tab = session_table([blks], qn.device)
            if tab is None:
                return None
        top, ok = QS.select(self.cast(qn, "float32"), blk, pos, r, max(b.shape[0] for b in blks), n, tab)
        return PoolRows(top, ok, pos, r, True).rows()

    def step_allow(self, top, valid, pos, r, S, P):
        from kyojin_core.graph.qsa_allow import PoolRows
        return PoolRows(top, valid, pos, r, True)

    def rope_at(self, x, positions, dims, base):
        """neox rotary of one head per row, x [rows, hd]"""
        return self.be.rope_heads(x, positions, dims=dims, base=base, head_dim=x.shape[-1], mode="neox")

    def rope_q(self, q, positions, dims, base):
        """neox rotary of [rows, n_head, hd] at one position per row"""
        rows, _, hd = q.shape
        return self.be.rope_heads(q.reshape(rows, -1), positions, dims=dims, base=base, head_dim=hd, mode="neox").reshape(q.shape)
