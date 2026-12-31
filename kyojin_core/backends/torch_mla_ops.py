"""torch / Triton table of the static latent store step (graph/mla_state.store_decode): growth, row writes (fp16 or q8), the two absorb bmm and
the capture-safe decode / verify kernels of kpool_triton. One instance per attn_mla call; latent layout [T, H, .]."""
from __future__ import annotations

import torch

from kyojin_core.backends.mla_absorb import bmm_abs
from kyojin_core.backends.torch_graph_ops import TorchOps
from kyojin_core.graph.mla_forward import StepAsk
from kyojin_core.graph.mla_state import grow_latent, window_room
from kyojin_core.graph.poshint import host_pos
from kyojin_core.graph.qsa_allow import sparse_parts


def _joined(parts):
    """torch.cat(parts, 0); pieces that already lie behind one another in one buffer are that buffer's view (no copy launch, capture-safe)"""
    a = parts[0]
    step, at = a.shape[0] * a.stride(0), a.storage_offset()
    if a.stride(0) > 0 and all(p.shape == a.shape and p.stride() == a.stride() and p.storage_offset() == at + i * step
                               and p.untyped_storage().data_ptr() == a.untyped_storage().data_ptr() for i, p in enumerate(parts)):
        return a.as_strided((a.shape[0] * len(parts), *a.shape[1:]), a.stride(), at)
    return torch.cat(parts, 0)


class _StoreAsk(StepAsk):
    """the step launch of one session over its store, not made yet (join_latents)"""
    __slots__ = ("state", "allow")

    def __init__(self, launch, kind, qa, q_pe, state, pa, allow, sinks, scale, window):
        super().__init__(launch, kind, qa, q_pe, state["k"], pa, None, sinks, scale, window)
        self.state, self.allow = state, allow

    def run(self):
        return self.launch(self.kind, self.qa, self.q_pe, self.state, self.at, self.allow, self.sinks, self.scale, self.window)

    def key(self):
        return (self.kind, self.scale, self.window, None if self.sinks is None else self.sinks.data_ptr(), self.kv.shape[-1], self.kv.dtype,
                self.qa.dtype, self.qa.shape[0], "ks" in self.state, "base" in self.state)


class MlaStoreOps(TorchOps):
    short_rows = 16                  # rows of a verify step: the absorb products as one streamed bmm; more = prompt rows
    join_rows = 8               # rows one joined step launch takes: its split-K partials (~1 MB a row) stay in the last-level cache

    def __init__(self, kva, R, P, rope_base, kb_t, vb_t, qlat=None):
        super().__init__()
        self.kva, self.R, self.P, self.rope_base, self.kb_t, self.vb_t, self.qlat = kva, R, P, rope_base, kb_t, vb_t, qlat

    def capturing(self):
        return super().capturing(self.kva)

    def positions(self, allow, pos, T, n):
        """the rows' device positions: the selections' own, else `pos`, else (one row, host positions) the next store row"""
        if allow is not None:
            return torch.cat([a.pos.reshape(-1) for a in allow], 0) if isinstance(allow, list) else allow.pos.reshape(-1)
        if T == 1 and not (torch.is_tensor(pos) and pos.is_cuda):
            return torch.tensor([int(n)], dtype=torch.long, device=self.kva.device)
        return pos.reshape(-1)[:T]

    def last_pos(self, pa): return host_pos(pa, -1)

    def store_grow(self, state, extra):
        if "_swin" in state:
            window_room(self, state, int(state["n"]), int(state["n"]) + int(extra))
            return
        from kyojin_core.engine.graph_decode_inputs import latent_bound
        from kyojin_core.spec.state_iface import prefill_end
        need = max(int(state["n"]) + int(extra), prefill_end())               # a prompt past the plan: one grow to its end
        grow_latent(self, state, extra, latent_bound(need, state.get("max_ctx"), 1))

    def store_write(self, state, pa):
        if "ks" in state:
            from kyojin_core.backends.kpool_triton import mla_kv_write_q8
            mla_kv_write_q8(self.kva, pa, state["k"], state["ks"], self.R, self.P, self.rope_base)
        else:
            from kyojin_core.backends.kpool_triton import mla_kv_write_pos_multi
            mla_kv_write_pos_multi(self.kva, pa, state["k"], self.R, self.P, self.rope_base, base=state.get("base"))

    def absorb_q(self, q_nope):
        if self.qlat is not None:
            return self.qlat
        x = q_nope[0, :, None, :] if q_nope.shape[0] == 1 else q_nope.transpose(0, 1).contiguous()
        return bmm_abs(x, self.kb_t).transpose(0, 1)

    def absorb(self, o_lat, v_b=None):
        """o_lat [T, H, R] @ W_UV -> [1, H, T, vd] (the layout of graph/mla_forward.rows_out)"""
        return bmm_abs(o_lat.transpose(0, 1).contiguous(), self.vb_t)[None]

    def join_q(self, qa, q_pe):
        return qa.contiguous() if self.P == 0 else torch.cat([qa, q_pe], -1).contiguous()

    def decode_kernel(self, kind, qa, q_pe, state, pa, allow, sinks, scale, window):
        """a step's attention over its store; a session of mla_sessions (qlat) hands the launch back, join_latents makes those of all sessions"""
        if self.qlat is not None and qa.shape[0] <= self.short_rows:   # longer rows are not handed back as latents
            return _StoreAsk(self._decode, kind, qa, q_pe, state, pa, allow, sinks, scale, window)
        return self._decode(kind, qa, q_pe, state, pa, allow, sinks, scale, window)

    def join_latents(self, parts):
        """the latent outputs of the sessions [rows, H, R] as one [N * rows, H, R]: their step launches joined over up to join_rows rows' stores each"""
        if len(parts) > 1 and all(isinstance(p, _StoreAsk) for p in parts) and len({p.key() for p in parts}) == 1:
            n = max(1, self.join_rows // parts[0].qa.shape[0])        # sessions a launch
            if n > 1:
                out = []
                for i in range(0, len(parts), n):
                    group = parts[i:i + n]
                    y = self._decode_sessions(group) if len(group) > 1 else None
                    out += [p.run() for p in group] if y is None else [y]
                return out[0] if len(out) == 1 else torch.cat(out, 0)
        return torch.cat([p.run() if isinstance(p, StepAsk) else p for p in parts], 0)

    def _decode_sessions(self, asks):
        from kyojin_core.backends import kpool_triton as KT
        a, M = asks[0], asks[0].qa.shape[0]
        if KT._wmma(a.qa) is None:                                  # before any copy: no kernel here joins the stores
            return None
        sel = None
        if a.kind == "sparse":
            got = [sparse_parts(self, x.allow, M) for x in asks]
            if any(g is None for g in got) or len({(g[3], g[4], g[0].shape[1]) for g in got}) != 1:
                return None
            sel = (_joined([g[0] for g in got]), _joined([g[1] for g in got]), got[0][3], got[0][4])
        q = _joined([x.qa for x in asks])
        if self.P:
            q = torch.cat([q, _joined([x.q_pe for x in asks]).to(q.dtype)], -1)
        return KT.mla_decode_rows(q.contiguous(), [x.state["k"] for x in asks], [x.state.get("ks") for x in asks],
                                  [x.state.get("base") if a.kind == "window" else None for x in asks], _joined([x.at.reshape(-1)[:M] for x in asks]),
                                  a.scale, a.sinks, self.R, window=int(a.window) if a.kind == "window" else 0, sel=sel, rows_each=M)

    def _decode(self, kind, qa, q_pe, state, pa, allow, sinks, scale, window):
        from kyojin_core.backends import kpool_triton as KT
        qq, k, R = self.join_q(qa, q_pe), state["k"], self.R
        if kind == "window":
            if "base" in state:                                    # read in the graph: the host moves it between launches
                pa = pa - state["base"]
            return KT.mla_window_decode(qq, k, pa, int(window), scale, sinks, da=R)
        if kind == "full":
            return KT.mla_full_decode(qq, k, pa, scale, sinks, da=R, ks=state.get("ks"))
        tp, vp, _, kp, stail = sparse_parts(self, allow, qa.shape[0])
        return KT.mla_sparse_decode(qq, k, tp, vp, pa, kp, stail, scale, sinks, da=R, ks=state.get("ks"))
