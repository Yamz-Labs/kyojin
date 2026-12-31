# SPDX-License-Identifier: MIT
"""Torch kernels of the static (preallocated, position-indexed) fp16 GQA KV store {kk, vv, n}: in-place writes, split-K / CK / SDPA attention. The attn_gqa
bodies over it (and the TurboQuant / packed store dispatch) are graph/gqa_block, the allocation is kv/qc_static.ensure_store."""
from __future__ import annotations

import numpy as np
import torch

from kyojin_core.backends import attn_tiled, caps as _caps
from kyojin_core.backends.torch_sdpa_prefill import gqa_sdpa, masked_prefill_sdpa
from kyojin_core.graph.exl3_block import in_dtype, widened
from kyojin_core.graph.gqa_block import Kern
from kyojin_core.graph.key_attn import attend_selected
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.qsa_allow import KeyAllow, PoolRows, sparse_parts

_O = get_ops("torch")


def gqa_reference(be, q, k_new, v_new, pos, allow, **kw):
    """windowed / sink layers: the fp32 reference over its own growing cache"""
    return be._tref().attn_gqa(q.float(), k_new.float(), v_new.float(), pos, allow, **kw)


def arena_table(A):
    """session_table of the rows of an arena step: the padding store the addresses are relative to (any distance), the address rows, and which of them each session of the
    step reads (int32; None: the one row given), so no launch gathers them"""
    base = StoreBase(A.t["pad"], 1 << 48)
    return ((base, base), A.t["tab"], A.slots.contiguous()) if A.at is None else ((base, base), A.t["tab"][A.at:A.at + 1], None)


def _arena_rows(be, q, k_new, v_new, pos, A, allow=None, *, n_head, n_kv, head_dim, window, rows):
    """slot arena: one KV write + one split-K decode launch for all rows, each row's store through the slot table (its pages of a packed pool, or its fp16 address row).
    window > 0: a row sees its last `window` positions, whether its session's store is still the live one (row = position) or already the ring"""
    dims = dict(n_head=n_head, n_kv=n_kv, head_dim=head_dim)
    if "_fmt" in A.t:
        from kyojin_core.kv import qc_static as QC
        return QC.attend_arena(A, q, k_new, v_new, pos, rows=rows, **dims)      # packed stores are never windowed (check_graph)
    if isinstance(allow, KeyAllow):                                   # an indexer's selection (fp16 address rows only: SlotArena._alloc), no window
        from kyojin_core.backends import torch_key_attn_rows as KR
        R = q.shape[0]
        y = KR.attend_slots(q.reshape(R, n_head, head_dim), allow.ids, A.t["pad"], A.t["tab"] if A.at is None else A.t["tab"][A.at:A.at + 1],
                            A.slots.contiguous() if A.at is None else None, head_dim ** -0.5, n_kv=n_kv, new=(k_new, v_new), pos=pos)
        return be.gqa_static_kern.out(y.reshape(R, n_head * head_dim), q)
    from kyojin_core.backends.attn_kernels import triton_gqa
    stores, tab, slots = arena_table(A)
    y = triton_gqa.attn_decode_sessions(q, k_new, v_new, pos.reshape(-1).long(), stores, tab, A.max_kv, **dims, window=int(window), rows=rows, slots=slots,
                                        query_pos=getattr(be, "_query_pos", None))
    return be.gqa_static_kern.out(y, q) if hasattr(be, "gqa_static_kern") else y


class StaticKern(Kern):
    """torch kernel set of graph/gqa_block.fixed_store over the {kk, vv, n} store [n_kv, cap, hd] (fp16, written in place)"""
    window = 0
    packed, row_cap = True, 65536               # the store may be packed (KYOJIN_KV_BITS); longest store graph/gqa_block._decode_rows takes (one launch a row)
    # ROCm: a verify row runs the one-row decode kernel, so it is bit-identical to the plain decode row. The multi-row split-K kernel differs from it by up
    # to 1e-6 (cap 2048 n_kv 4 9.5e-7, cap 16384 n_kv 8 2.4e-7) and flipped argmaxes in the served spec arm; cost 29.6 -> 47.6 us x T a layer (cap 2048,
    # group 4). CUDA keeps the multi-row kernel (unmeasured there).
    exact_rows = _caps.build().exact_verify_rows
    splitk_rows = _caps.build().splitk_rows
    tiled, lower_right = False, None            # prompt rows: fp32 key tiles where the device asks for them; the lower-right bias (None: its flag)

    @staticmethod
    def one_session(be, q, k_new, v_new, pos, state, **dims):
        """several rows of one session: the launch of N sessions with N = 1, as the window layers take (it reads the keys fewer times than the rows' own
        kernel); None = not such rows"""
        return sessions_row(be, q, k_new, v_new, pos, window=0, states=[state], rows=q.shape[0], least=1, **dims)

    def __init__(self, be, state, n0: int, T: int, pos, n_head: int, n_kv: int, head_dim: int, splitk: bool | None = None):
        self.be, self.state, self.n0, self.need = be, state, n0, n0 + T
        super().__init__(_O, n_kv, head_dim)
        self.n_head = n_head
        self.pos, self.splitk, self.small, self.pv = pos, False, False, None
        if splitk is not None:
            self.splitk = splitk
        elif _caps.tile_width(head_dim):            # split-K decode kernel; many prompt rows outside a captured graph take the flash-style prompt kernel
            from kyojin_core.attn_dispatch import prefill_flash
            from kyojin_core.backends.cuda.graph_decode import in_mix_graph
            self.splitk = not (prefill_flash(T) and not _caps.capturing() and not in_mix_graph())

    out = staticmethod(lambda y, q: widened(y))
    is_prompt = staticmethod(lambda T: T > 1)
    causal_ok = staticmethod(lambda T, off: True)
    offset = staticmethod(lambda state, pos: int(state.get("n", 0)))

    def rows(self, state, cap):
        """eager decode step: attend over the filled rows only, no mask over the empty capacity"""
        return self.n0 + 1 if not _caps.capturing() and self.n0 + 1 < cap else cap

    def write(self, state, k, v, pos):
        K, V = state["kk"], state["vv"]
        kn, vn = k[0].half(), v[0].half()
        T, n0, need = kn.shape[1], self.n0, self.need
        at = None
        if self.splitk:
            self.small = T <= self.splitk_rows and torch.is_tensor(pos) and pos.numel() == T          # decode / spec verify: rows land at the DEVICE positions
            # a captured prefill slice (MixGraphDecode) too: the host n0 would be baked into the graph
            if self.small or (torch.is_tensor(pos) and pos.numel() == T and _caps.capturing()):
                at = pos.reshape(-1).to(device=kn.device, dtype=torch.long)
        elif T == 1:
            at = pos.reshape(1)
        self.pv = torch.arange(n0, need, device=kn.device) if at is None else at
        if at is None:
            K[:, n0:need].copy_(kn); V[:, n0:need].copy_(vn)
        else:
            K.index_copy_(1, at, kn); V.index_copy_(1, at, vn)
        return K[None], V[None]

    @staticmethod
    def at(pos, n0: int, need: int, like):
        """the rows' positions on the device: the given ones, else the host count"""
        if torch.is_tensor(pos) and pos.is_cuda:
            return pos
        return torch.arange(n0, need, dtype=torch.long, device=like.device)

    @staticmethod
    def one_row(q, k_new, v_new, p, state, n_head, n_kv, head_dim):
        from kyojin_core.backends.triton_gqa import attn_decode_static
        return attn_decode_static(q, k_new, v_new, p, state["kk"], state["vv"], n_head, n_kv, head_dim, fold=True)

    def block_top(self, q, k_new, v_new, top, valid, pos, k: int, tail):
        """rows written at their positions, each attending to its top-K pool blocks"""
        from kyojin_core.backends.kpool_triton import gqa_sparse_decode
        from kyojin_core.backends.triton_row_ops import kv_write
        T, H, D, K, V = q.shape[0], self.n_head, self.head_dim, self.state["kk"], self.state["vv"]
        kv_write(k_new, v_new, pos, K, V)
        o = torch.empty((1, H * D), dtype=q.dtype, device=q.device) if T == 1 else None     # one row: written in place (a reshape view would cost a copy in the batch executor)
        a = gqa_sparse_decode(q.reshape(T, H, D), K, V, top, valid, pos, k, tail, self.scale, out=None if o is None else o.view(1, H, D))
        return a if o is None else o

    def key_row(self, q, k_new, v_new, allow):
        from kyojin_core.backends.tokidx_static import attend_decode
        return attend_decode(q, k_new, v_new, self.pos, allow, self.state["kk"], self.state["vv"], n_head=self.n_head, n_kv=self.n_kv, head_dim=self.head_dim)

    def selected(self, q, K, V, allow):
        """rows q [T, H, D] already written, under a selection: the gather kernel that covers it, else a dense mask"""
        T, need, dims, live = q.shape[0], self.need, (self.n_head, self.n_kv, self.head_dim), not _caps.capturing()
        from kyojin_core.backends import attn_kernels as AK, torch_key_attn_rows as KR
        ids = getattr(allow, "ids", None)
        if ids is not None and T <= KR.ONE_SESSION and KR.attends(q, [K], [V], ids.shape[1]):    # verify rows, eager or captured: the ids address the store, whatever its live length
            return KR.attend(q, ids, [(K, V, K.stride(1), K.stride(0))] * T, self.scale, n_kv=self.n_kv)
        if not live and hasattr(allow, "valid"):
            raise RuntimeError(f"attn_gqa: {T} rows over selected keys are captured by the key-attention kernels only")       # capture_into: this width stays eager
        if live and T > 16:
            a = self._selected_prompt(q, K, V, allow, dims)
            if a is not None:
                return a
        if live and 2 <= T <= 16 and hasattr(allow, "valid"):           # verify rows: O(T * K), not a dense [T, N] mask
            a = attend_selected(self.o, q, K[:, :need].permute(1, 0, 2), V[:, :need].permute(1, 0, 2), allow, self.scale)
            if a is not None:
                return a
        F, qh = torch.nn.functional, q.transpose(0, 1).half()
        m = allow.to_dense_mask(need, q.device) if hasattr(allow, "to_dense_mask") else allow.to(device=q.device, dtype=torch.bool)
        if T == 1 and m.dim() == 2:
            idx = m[0].nonzero(as_tuple=False).squeeze(-1)
            a = F.scaled_dot_product_attention(qh[None], K[:, idx][None], V[:, idx][None], enable_gqa=True)[0]
        elif live and T > 16 and (a := AK._gqa_ck_prefill(qh, K, V, need, *dims, mask=m)) is not None:
            pass
        elif attn_tiled.enabled(q.device) or self.n_head * T * need * 2 > (256 << 20):  # SDPA with a mask materialises [H, T, N] scores: tile when they exceed 256 MB
            a = attn_tiled.gqa_attn_tiled(qh, K, V, need, mask=m)
        else:
            a = gqa_sdpa(qh[None], K[None, :, :need], V[None, :, :need], m)[0]
        return a.transpose(0, 1)

    def _selected_prompt(self, q, K, V, allow, dims):
        """the gathered prompt kernels: block top-K, padded row ids (RowIndexAllow: no `valid`), the token top-K keys of every row; None = not covered"""
        from kyojin_core.backends import triton_qsa_prefill as _qpf
        T, need = q.shape[0], self.need
        if hasattr(allow, "top_b"):
            from kyojin_core.backends import triton_qsa_op as _qop
            from kyojin_core.backends.rocm.kernels import qsa_pf_wmma
            shape = (*dims, allow.r, allow.block_topk)
            variant = _qop.choose_variant(q.device, T, need, *shape, triton_ok=_qpf.covers((T, dims[0] * dims[2]), *dims, K, V, allow),
                                          hip_ok=qsa_pf_wmma.covers(*dims, K, q.device) and _qop.hip_shape_ok(T, *shape))
            if variant == "hip":
                return qsa_pf_wmma.prefill(q.half().contiguous(), K, V, allow.token_rows(), self.scale)
            return _qpf.prefill(q, K, V, allow, self.scale) if variant == "triton" else None
        if not hasattr(allow, "idx"):
            return None
        if not hasattr(allow, "valid"):
            from kyojin_core.backends.rocm.kernels import qsa_pf_wmma
            return qsa_pf_wmma.prefill(q.half().contiguous(), K, V, allow, self.scale) if qsa_pf_wmma.covers(*dims, K, q.device) else None
        if int(getattr(allow, "n", -1)) != need or int(allow.shape[0]) != T:
            return None
        from kyojin_core.backends import torch_key_attn_rows as _kr
        if _kr.prompts(q, K, V, self.n_kv, need):
            return _kr.prompt(q, K, V, allow, need, self.scale)
        from kyojin_core.backends.rocm.kernels import gqa_token_gather as _tg
        if T >= 64 and need < _tg.DENSE_KEYS * allow.shape[1]:
            return None
        return _tg.prefill(q.half(), K, V, allow, need, self.scale) if _tg.covers(*dims, K, q.device) else None

    def early(self, q, K, V, pos, allow):
        return self._splitk(q, K[0], V[0]) if self.splitk and _caps.on_accel(q) else None

    def tree_rows(self, q, K, V, tree):
        """the split-K kernel of the verify rows, under the ancestor words of a draft tree"""
        return StaticKern._splitk(self, q, K, V, tree.words())

    def _splitk(self, q, K, V, words=None):
        n_head, n_kv, hd, T = self.n_head, self.n_kv, self.head_dim, q.shape[2]
        grp = n_head // n_kv
        qg = q[0].half().reshape(n_kv, grp, T, hd).permute(0, 2, 1, 3).reshape(n_kv, T * grp, hd)       # rows (t, g)
        from kyojin_core.backends.triton_gqa import attn_static_splitk
        new = self.small or words is not None
        a = attn_static_splitk(qg, K, V, self.pv, grp, CH=512 if new else max(512, K.shape[1] // 8), tree=words, new_rows=new)
        return a.reshape(n_kv, T, grp, hd).permute(0, 2, 1, 3).reshape(1, n_head, T, hd)

    def sdpa(self, q, K, V, mask):
        F = torch.nn.functional
        qh = q[0]
        if mask is None or torch.is_tensor(mask):          # one decode row: kv heads as batch, the q group as rows (no GQA expansion)
            n_kv, hd = self.n_kv, self.head_dim
            a = F.scaled_dot_product_attention(qh.reshape(n_kv, self.n_head // n_kv, hd), K[0], V[0], attn_mask=None if mask is None else mask[0, 0])
            return a.reshape(1, self.n_head, 1, hd)
        K, V = self.state["kk"], self.state["vv"]           # prompt rows: the kernels read the whole store by stride
        return self._prompt(qh, K, V)[None]

    def _prompt(self, qh, K, V):
        """rows n0 .. need - 1 over keys [0, need): attn_kernels.gqa_prompt, key tiles, else SDPA"""
        F = torch.nn.functional
        if not _caps.capturing():
            from kyojin_core.backends.attn_kernels import gqa_prompt
            a = gqa_prompt(qh, K, V, self.need)
            if a is not None:
                return a
        if self.tiled and attn_tiled.enabled(qh.device):
            return attn_tiled.gqa_attn_tiled(qh, K, V, self.need, qpos=self.pv)
        if self.n0 == 0:
            return F.scaled_dot_product_attention(qh[None], K[None, :, :self.need], V[None, :, :self.need], is_causal=True, enable_gqa=True)[0]
        return masked_prefill_sdpa(qh, K, V, self.n0, lr=self.lower_right)


class StoreBase:
    """the tensor a kernel reaches the stores of several sessions from; ptr_range = the bytes up to the end of the farthest one. The AMD build reads a range
    under 2 GiB as a buffer (decode of 8 sessions: 0.16 ms) and a longer one by global addresses (0.68 ms); told less than the truth it reads wrong rows."""

    def __init__(self, t, reach):
        self.t, self.reach = t, int(reach)

    def __getattr__(self, name):
        return getattr(self.t, name)

    def ptr_range(self):
        return self.reach


_TABLES, _PINNED = {}, set()                     # the address tables of sets of stores, each a pure function of its key; those a captured graph reads


def address_table(dev, rows):
    """int64 device table of `rows` (nested tuples of host ints), cached by its content. A capture only takes a table an eager step made (it records the host
    copy of a new one without running it: every new capture key runs eagerly first) and keeps it for good. None = not made yet"""
    key, cap = (dev, rows), _caps.capturing()
    tab = _TABLES.get(key)
    if tab is None:
        if cap:
            return None
        if len(_TABLES) - len(_PINNED) >= 4096:
            for k in [k for k in _TABLES if k not in _PINNED]:
                del _TABLES[k]
        tab = _TABLES[key] = _O.send(np.asarray(rows, np.int64), dev)       # queued: a blocking copy here drains the card once per new set of stores
    if cap:
        _PINNED.add(key)
    return tab


def session_table(cols, dev, *extra):
    """cols: for each buffer of a state, the N sessions' tensors (one dtype per buffer) -> (the StoreBase of each buffer: its first tensor in memory, int64 [N, cols + extra] =
    the elements from it to each session's own, never negative and on whole 16 bytes (the kernels read vectors there), then the host ints of `extra`; None:
    address_table, or a store off the 16 bytes: the per-session loop)"""
    bases, offs, whole = [], [], True
    for ts in cols:
        at = [t.data_ptr() for t in ts]
        whole = whole and not any(a % 16 for a in at)
        lo = min(at)
        bases.append(StoreBase(ts[at.index(lo)], max(a + t.numel() * t.element_size() for a, t in zip(at, ts)) - lo))
        offs.append([(a - lo) // ts[0].element_size() for a in at])
    return bases, address_table(dev, tuple(zip(*offs, *extra))) if whole else None


def _selected_sessions(be, q, k_new, v_new, pos, allow, states, n_head, n_kv, head_dim, T: int = 1):
    """T decode / verify rows of each session over the keys its indexer listed (KeyAllow.ids [T, K]), all in the launches of one session; None = the
    per-session loop. One row is written inside the attention launch; more are written first, all sessions in one launch (a row reads the ones before it)"""
    from kyojin_core.backends import torch_key_attn_rows as KR
    N, ks, vs = len(states), [s.get("kk") for s in states], [s.get("vv") for s in states]
    if (N < 2 or not isinstance(allow, (list, tuple)) or len(allow) != N or any(getattr(a, "ids", None) is None for a in allow)
            or any(k is None or "_kvfmt" in s or s.get("_ring") or int(s.get("n", 0)) + T > k.shape[1] for k, s in zip(ks, states))
            or len({a.ids.shape for a in allow}) != 1 or allow[0].ids.shape[0] != T or q.shape[0] != N * T
            or not torch.is_tensor(pos) or not pos.is_cuda or pos.numel() != N * T
            or not KR.attends(q.reshape(N * T, n_head, head_dim), ks, vs, allow[0].ids.shape[1])):
        return None
    new = (k_new, v_new)
    if T > 1:
        (K, V), tab = session_table([ks, vs], q.device, [k.shape[1] for k in ks])
        if tab is None:
            return None
        from kyojin_core.backends.triton_gqa import _kv_write_sessions
        kn, vn = (t if t.dim() == 2 and t.stride(1) == 1 else t.reshape(N * T, n_kv * head_dim).contiguous() for t in new)
        _kv_write_sessions[(N * n_kv, T)](kn, vn, pos.reshape(-1).long().contiguous(), K, V, tab, T, kn.stride(0), vn.stride(0), D=head_dim, SESS=n_kv, num_warps=4)
        new = None
    y = KR.attend(q.reshape(N * T, n_head, head_dim), [i for a in allow for i in a.ids], [(k, v, k.stride(1), k.stride(0)) for k, v in zip(ks, vs) for _ in range(T)],
                  head_dim ** -0.5, n_kv=n_kv, new=new, pos=pos)
    if not _caps.capturing():                       # a captured step: the graph's driver advances n per replay
        for s in states:
            s["n"] = int(s.get("n", 0)) + T
    return be.gqa_static_kern.out(y.reshape(N * T, n_head * head_dim), q)


def _pooled_sessions(be, q, k_new, v_new, pos, allow, states, n_head, n_kv, head_dim):
    """one decode row of each session over the pool blocks its indexer kept (PoolRows): the store write, the split and the merge of a row, each one launch for
    all the sessions; the per-session loop's bits. None = that loop"""
    N, live = len(states), not _caps.capturing()
    ks, vs = ([s.get(n) for s in states] for n in ("kk", "vv"))
    if (N < 2 or len(allow) != N or not _caps.tile_width(head_dim) or n_head % n_kv or q.shape[0] != N or not torch.is_tensor(pos) or not pos.is_cuda
            or pos.numel() != N or any(k is None or "_kvfmt" in s or s.get("_ring") for k, s in zip(ks, states))
            or any(t.dtype != torch.float16 or t.dim() != 3 or not t.is_contiguous() for t in (*ks, *vs))
            or live and any(int(s.get("n", 0)) >= k.shape[1] for k, s in zip(ks, states))):         # a store to grow (the host's own count: no read of the card)
        return None
    sel = sparse_parts(be.gqa_ops, allow, N)
    if sel is None:
        return None
    (K, V), tab = session_table([ks, vs], q.device, [k.shape[1] for k in ks])
    if tab is None:
        return None
    from kyojin_core.backends.kpool_triton import gqa_sparse_decode
    from kyojin_core.backends.triton_gqa import _kv_write_sessions
    top, valid, at, k, tail = sel
    at = at.long().contiguous()
    _kv_write_sessions[(N * n_kv, 1)](k_new.contiguous(), v_new.contiguous(), at, K, V, tab, 1, n_kv * head_dim, n_kv * head_dim, D=head_dim, SESS=n_kv, num_warps=4)
    y = gqa_sparse_decode(q.reshape(N, n_head, head_dim), K, V, top, valid, at, k, tail, head_dim ** -0.5, sess=tab, n_kv=n_kv)
    if live:
        for s in states:
            s["n"] = int(s.get("n", 0)) + 1
    return be.gqa_static_kern.out(y.reshape(N, n_head * head_dim), q)


def _packed_sessions(q, k_new, v_new, pos, states, T, n_head, n_kv, head_dim):
    """T decode / verify rows of each session over its own packed store, in the launches of one session; None = the per-session loop"""
    from kyojin_core.kv import qc_static as QC
    if len({s["_kvfmt"] for s in states}) > 1 or any(s.get("_kvwin") is not None or int(s.get("n", 0)) + T > s["kk"].shape[1] for s in states):
        return None
    y = QC.attend_sessions(states, q, k_new, v_new, pos, n_head=n_head, n_kv=n_kv, head_dim=head_dim, rows=T)
    if y is not None and not _caps.capturing():
        for s in states:
            s["n"] = int(s.get("n", 0)) + T
    return y


def sessions_row(be, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, states, rows, least=2):
    """attn_gqa for the decode / verify rows (as many each) of N >= `least` sessions over their own fp16 or packed stores (full layers, live window rows, rings) in one launch; None = the
    per-session loop: other rows or stores, a store to allocate or grow, a capture no eager step of these stores came before"""
    from kyojin_core.graph.arena import ArenaStates
    if isinstance(states, ArenaStates):                             # SlotArena.why_not let causal rows without sinks or selected keys in
        return _arena_rows(be, q, k_new, v_new, pos, states, allow, n_head=n_head, n_kv=n_kv, head_dim=head_dim, window=window, rows=int(rows))
    N, T = len(states), rows if isinstance(rows, int) else 0
    if isinstance(allow, list) and all(a is None for a in allow):       # an indexer's answer per session: every key kept
        allow = None
    if isinstance(allow, (list, tuple)) and not window and sinks is None and rows == 1 and all(isinstance(a, PoolRows) for a in allow):
        return _pooled_sessions(be, q, k_new, v_new, pos, allow, states, n_head, n_kv, head_dim)
    if allow is not None and not window and sinks is None and T:
        return _selected_sessions(be, q, k_new, v_new, pos, allow, states, n_head, n_kv, head_dim, T)
    if (N < least or not 1 <= T <= StaticKern.splitk_rows or allow is not None or sinks is not None or not _caps.tile_width(head_dim) or n_head % n_kv
            or q.shape[0] != N * T or not torch.is_tensor(pos) or not pos.is_cuda or pos.numel() != N * T or q.dtype == torch.float64):
        return None
    from kyojin_core.backends.attn_kernels import forced_impl, triton_gqa
    if triton_gqa is None or forced_impl() == "torch":
        return None
    if not window and all("_kvfmt" in s for s in states):
        return _packed_sessions(q, k_new, v_new, pos, states, T, n_head, n_kv, head_dim)
    cap = ring = 0
    for s in states:
        K = s.get("kk")
        if K is None or "_kvfmt" in s or K.dtype != torch.float16 or K.dim() != 3:
            return None
        n, r = K.shape[1], s.get("_ring")
        if (window and not r and n > window) or (not r and int(s.get("n", 0)) + T > n):     # a store no longer than the window: a row sees all its keys
            return None
        cap, ring = max(cap, n), ring or r
    if T > 1 and cap // 512 * N * T * n_head * head_dim * 4 > 256 << 20:      # the partials of every key chunk (a store of any length: the arena step has no cap either)
        return None
    (K, V), tab = session_table([[s[n] for s in states] for n in ("kk", "vv")], q.device, [s["kk"].shape[1] for s in states])
    if tab is None:
        return None
    y = triton_gqa.attn_decode_sessions(q, k_new, v_new, pos.reshape(-1).long(), (K, V), tab, cap, n_head, n_kv, head_dim, window if ring else 0, rows=T,
                                        query_pos=getattr(be, "_query_pos", None))
    if not _caps.capturing():                       # a captured step: the graph's driver advances n per replay
        for s in states:
            s["n"] = int(s.get("n", 0)) + T
    return be.gqa_static_kern.out(y, q)


class RowsKern(StaticKern):
    """the same store under a backend whose stream keeps q's dtype: split-K for decode / verify rows and captured slices, the prompt kernels for the rest"""
    tiled, lower_right = True, None if _caps.build().prefill_lower_right else False

    packed = False                              # the packed store is taken before this class (kv/qc_static.QcAttnMixin)

    def __init__(self, be, state, n0, T, pos, n_head, n_kv, head_dim):
        super().__init__(be, state, n0, T, pos, n_head, n_kv, head_dim, splitk=T <= self.splitk_rows or _caps.capturing())

    out = staticmethod(lambda y, q: in_dtype(y, q.dtype))

    def _splitk(self, q, K, V):
        self.small = q.shape[2] <= self.splitk_rows
        return super()._splitk(q, K, V)

    def sdpa(self, q, K, V, mask):
        try:
            return super().sdpa(q, K, V, mask)
        except (RuntimeError, TypeError):                   # no SDPA with native GQA for this shape / build
            return self._splitk(q, self.state["kk"], self.state["vv"])
