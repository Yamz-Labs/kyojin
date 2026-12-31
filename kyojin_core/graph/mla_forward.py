# SPDX-License-Identifier: MIT
"""Absorbed-MLA forward composition (route per row count, state layout and mask form), written over an OpTable `o`: the graph primitives plus the
backend's MLA kernels (see backends/mlx_mla.py). Arrays are only sliced, reshaped and combined by operators here; no framework import."""
from __future__ import annotations

from kyojin_core.graph.mla_block import mla_attend
from kyojin_core.graph.mla_ops import fit_cols, gather_dec_ok, round_up
from kyojin_core.graph.qsa_allow import row_ids
from kyojin_core.kv import window_policy as WP

LOG2E = 1.4426950408889634
_KERNEL_DTYPES = ("float16", "bfloat16", "float32")


def rows_out(x, T):
    """[1, H, T, d] -> [T, H * d]"""
    return x.squeeze(0).swapaxes(0, 1).reshape(T, -1)


def _kernel_ok(o, qa, kv, kv_lora, rope_dim) -> bool:
    return o.gpu() and o.latent_takes(kv_lora, rope_dim) and o.dtype_of(qa) in _KERNEL_DTYPES and o.dtype_of(kv) in _KERNEL_DTYPES


def _join_blocks(o, y, lse, y2, lse2):
    """two softmax outputs over disjoint key blocks, each normalized with its base-2 log-sum-exp, as one"""
    tot = o.logaddexp2(lse, lse2)
    fin = o.where(tot > float("-inf"), tot, o.zeros_like(tot))
    return y * o.exp2(lse - fin)[..., None] + y2 * o.exp2(lse2 - fin)[..., None], tot


def heads_prefill(o, s, sinks, window=0):
    """Full causal prompt rows (window > 0: each row over its last `window` keys, on a table whose heads_window says so) in the NON-absorbed form -> [T, H * vd]: the S latent rows are decompressed, `o.heads_block` rows at a time (0 = all), into
    per-head keys lat @ k_b (the roped tail is shared by the heads) and per-head values lat @ v_b^T, then one causal flash launch per block. (nope + rope +
    vd) multiply-adds per key and head instead of the absorbed (2 R + rope) plus the W_UV product: 512 against 1088 at nope 192, rope 64, vd 256, R 512.
    Same math as the absorbed form; another fp16 rounding order (K / V rounded per head instead of q absorbed).
    The table's part: heads_ok(s), heads_dtype(s), heads_query(s, dt), heads_weight(w [H, R, d], dt), heads_up(lat, weight), and
    heads_attend(q, k, kpe, v, n0, b0, sinks, scale) -> (y [T, H, vd], lse [T, H]) over keys b0 .., or (y, None) from a kernel that joins the sink itself."""
    dt, S = o.heads_dtype(s), s.S
    q, wk, wv = o.heads_query(s, dt), o.heads_weight(s.k_b, dt), o.heads_weight(s.v_b.swapaxes(-1, -2), dt)
    y = lse = None
    first, kw = (WP.first_key(S - s.T, s.T, window), {"window": int(window)}) if window else (0, {})
    step = o.heads_block or S
    for b0 in range(first, S, step):
        lat = o.cast(s.lat[b0:b0 + step], dt)
        yb, lb = o.heads_attend(q, o.heads_up(lat, wk), o.cast(s.kpe[b0:b0 + step], dt), o.heads_up(lat, wv), S - s.T, b0, sinks, s.scale, **kw)
        y, lse = (yb, lb) if y is None else _join_blocks(o, y, lse, yb, lb)
    if lse is not None and sinks is not None:
        y = y * o.exp2(lse - o.logaddexp2(lse, o.broadcast(o.cast(sinks, "float32")[None] * LOG2E, lse.shape)))[..., None]
    return o.cast(y, s.v_b.dtype if s.out_dtype is None else s.out_dtype).reshape(s.T, -1)


def sdpa_prefill(o, qa, q_pe, lat_all, kpe_all, off: int, sinks, scale: float):
    """qa [1, H, T, kv_lora], q_pe [1, H, T, rope] (roped), lat_all / kpe_all [S, .] with S = off + T (the queries are the last T rows) ->
    [1, H, T, kv_lora]. Query tiles of 128 rows, each over all S keys with a bool causal mask [tile, S]: one score size
    per chunk (the allocator reuses it; keys cut at each tile end were 2x slower and left one cached buffer per size), [H, tile, S] fp16 at most."""
    dt = lat_all.dtype
    T = qa.shape[2]
    q = o.concat([o.cast(qa, dt), o.cast(q_pe, dt)], -1) if q_pe.shape[-1] else o.cast(qa, dt)
    k = (o.concat([lat_all, o.cast(kpe_all, dt)], -1) if kpe_all.shape[-1] else lat_all)[None, None]
    v = lat_all[None, None]
    sk = None if sinks is None else o.cast(sinks, dt)
    kj = o.arange(0, off + T)[None, :]
    out = []
    for q0 in range(0, T, 128):
        q1 = min(T, q0 + 128)
        m = kj <= o.arange(off + q0, off + q1)[:, None]
        out.append(o.sdpa_sinks(q[:, :, q0:q1], k, v, m, scale, sk))
        if q1 < T:
            o.tile_eval(out[-1])
    return out[0] if len(out) == 1 else o.concat(out, 2)


def gather_prefill(o, qa, q_pe, src, ids, sinks, scale, v_b, kernel_only=False, q_nope=None, k_b=None):
    """Prompt rows over per-row key lists (ids [1, T, W] int32 slots, -1 = none; src [S, R + P] = the store's rows, the queries are the last T): the fused flash kernel when it takes the shapes
    (fp16), else the gather reference when the [T, W, 512] fp32 gather is small. None = the caller runs the dense masked attention. q_nope + k_b given and f16_absorb: the
    kernel path computes qa (lazy `qa` then never evaluated) and o_lat @ v_b^T in fp16, output cast back to v_b's dtype."""
    T = qa.shape[2]
    rows = o.cast(src, "float16")[None, None]
    h16 = q_nope is not None and o.f16_absorb(k_b, v_b)
    qa16 = o.absorb16(q_nope, k_b) if h16 else o.cast(qa, "float16")
    sk = None if sinks is None else o.cast(sinks, "float32")
    o_lat = o.flash_pf(qa16, o.cast(q_pe, "float16"), rows, ids, scale, sk)
    if o_lat is not None:
        if h16:
            return rows_out(o.cast(o.absorb16(o_lat, v_b), v_b.dtype), T)
    elif not kernel_only and T * ids.shape[2] * 512 * 4 <= (1 << 31):
        o_lat = o.flash_ref(o.cast(qa, "float32"), o.cast(q_pe, "float32"), o.cast(src, "float32")[None, None], ids, scale, sk)
    else:
        return None
    return rows_out(o.absorb(o_lat, v_b), T)


def mla_dense(o, qa, q_pe, lat_all, kpe_all, qpos, kpos, window, allow, sinks, scale, v_b):
    """masked fp32 attention of qa [1, H, T, R] over the keys at positions kpos [K] for query positions qpos [T] (causal, window, allow over those K
    keys), then W_UV -> [T, H * vd]. Long prompts go in `o.dense_tile` query rows so the scores are [1, H, tile, K], not [1, H, T, K]
    (128K x 8192 chunk x 64 heads = 256 GiB)."""
    T = qa.shape[2]
    each = getattr(o, "absorb_each_tile", False)          # W_UV per tile (bounded latent transient) | once over all rows (one GEMM: MLX)
    tile = o.dense_tile(T, qa.shape[1], lat_all.shape[0])
    chunks = []
    for q0 in range(0, T, tile):
        q1 = min(T, q0 + tile)
        qi = qpos[q0:q1][:, None]
        vis = kpos[None, :] <= qi
        if window:
            vis = vis & (qi - kpos[None, :] < window)
        if allow is not None:                                                # [T | 1, K] (any leading axes): one row serves every query
            vis = vis & (allow[..., q0:q1, :] if allow.ndim > 1 and allow.shape[-2] != 1 else allow)
        o_lat = mla_attend(o, qa[:, :, q0:q1], q_pe[:, :, q0:q1], lat_all, kpe_all, vis, sinks, scale)
        chunks.append(o.absorb(o_lat, v_b) if each else o_lat)
        if tile < T:
            o.tile_eval(chunks[-1])
    x = o.concat(chunks, 2) if len(chunks) > 1 else chunks[0]
    return rows_out(x if each else o.absorb(x, v_b), T)


def _split_q(o, q, n_head, rope_dim):
    """q [T, n_head * (nope + rope_dim)] or [T, n_head, nope + rope_dim] -> (q_nope, q_pe) [1, H, T, .], nope"""
    T = q.shape[0]
    nope = (q.shape[2] if q.ndim == 3 else q.shape[1] // n_head) - rope_dim
    qh = o.permute(q.reshape(1, T, n_head, nope + rope_dim), 0, 2, 1, 3)
    return qh[..., :nope], qh[..., nope:], nope


def latent_step(o, s, kind, sel, sinks, window):
    """a decode / verify step over the store's key buffer: the matrix-unit kernel (position-written buffers), else the vector kernel; None = shapes not covered"""
    kv, P, dt = s.kv, s.P, o.dtype_of
    if kv is None or not _kernel_ok(o, s.qa, kv, s.qa.shape[-1], P) or (not s.fixed and (not P or "bfloat16" in (dt(s.qa), dt(kv)))):
        return None
    qa, q_pe, kv4 = s.qa, s.q_pe, kv[None, None]
    if kind == "mask":
        m = fit_cols(o, o.cast(sel.reshape(1, 1, s.T, -1), "bool_"), kv.shape[0])
        return o.decode_kernel("mask", qa, q_pe, kv4, s.at, m, sinks, s.scale, 0)
    if s.fixed:
        if dt(kv) != "float32" and (qa.dtype != kv.dtype or q_pe.dtype != kv.dtype):
            qa, q_pe = o.cast(qa, kv.dtype), o.cast(q_pe, kv.dtype)           # k_b may be bf16 while the stream / KV is fp16: align to the buffer so the matrix-unit kernel is not skipped
        o_lat = o.decode_nax(qa, q_pe, kv4, s.at, sinks, s.scale, int(window or 0), s.S)
        if o_lat is not None:
            return o_lat
    return o.decode_kernel("full", qa, q_pe, kv4, s.at, None, sinks, s.scale, int(window or 0))


class Latent:
    """the latent output [T, H, R] of one session's step, before W_UV"""
    __slots__ = ("o",)

    def __init__(self, o):
        self.o = o


class StepAsk:
    """the step launch one session of mla_sessions asks for, not made: the table joins those of all sessions in one (join_latents)"""
    __slots__ = ("kind", "qa", "q_pe", "kv", "at", "sel", "sinks", "scale", "window", "launch")

    def __init__(self, launch, kind, qa, q_pe, kv, at, sel, sinks, scale, window):
        self.launch, self.kind, self.qa, self.q_pe, self.kv, self.at = launch, kind, qa, q_pe, kv, at
        self.sel, self.sinks, self.scale, self.window = sel, sinks, scale, window

    def key(self):
        """what the sessions of one launch share (their capacities and lengths differ)"""
        return self.kind, self.scale, self.window, self.sinks is None, self.kv.shape[-1], self.kv.dtype, self.qa.dtype, self.sel.shape[-1] if self.kind == "ids" else None

    def run(self):
        """the launch of this session alone"""
        return self.launch(self.kind, self.qa, self.q_pe, self.kv, self.at, self.sel, self.sinks, self.scale, self.window)


def latent_out(o, o_lat, v_b, T, defer):
    return Latent(o_lat) if defer and T <= o.short_rows else rows_out(o.absorb(o_lat, v_b), T)


class MlaStep:
    """The rows of one absorbed-MLA call once their keys are in the store (the store's `put` fills the second group): what every route reads.
    q_nope / q_pe [1, H, T, .] (q_pe roped), k_b [H, R, nope], v_b [H, vd, R]."""
    reads_blocks = False             # this store's kernels take an indexer selection (PoolRows) as it is
    fixed = False                    # keys live in a position-written buffer: the list / matrix-unit step kernels read it
    ck = None                        # [S, R + P] the live rows a prompt kernel over a selection reads
    rows = None                      # [S, R + P] the live rows as one array (None: no kernel reads this store)
    kv = None                        # the buffer the step kernels read (>= S rows), `at` its first query position
    out_dtype = None                 # dtype of the dense route's result (None = as computed)
    kva = None                       # [T, R + P] the call's key rows [latent | roped k_pe] when they arrive as one array
    defer = False                    # one session of mla_sessions: a step's latent output is handed back, W_UV runs once for all sessions

    def __init__(self, o, q_nope, q_pe, k_b, v_b, scale):
        self.o, self.q_nope, self.q_pe, self.k_b, self.v_b, self.scale = o, q_nope, q_pe, k_b, v_b, scale
        self.T, self.P, self._qa = q_nope.shape[2], q_pe.shape[-1], None

    @property
    def S(self):
        return self.lat.shape[0]

    @property
    def qa(self):
        """the absorbed query, built by the first route that reads it"""
        if self._qa is None:
            self._qa = self.o.absorb(self.q_nope, self.k_b)
        return self._qa

    def finish(self, o_lat):
        """a kernel's latent output -> W_UV -> [T, H * vd]"""
        return latent_out(self.o, o_lat, self.v_b, self.T, self.defer)

    def dense(self, window, sel):
        """(qa, q_pe, lat, kpe, qpos, kpos, sel) of the masked dense route. `dense_keys(step, window, sel)` is the store's function: it takes the step
        instead of closing over it, a cycle would keep the call's query, key lists and masks alive until a gc pass (324 MiB per 6K-row layer)"""
        return (self.qa, self.q_pe, *self.dense_keys(self, window, sel))


def row_mask(o, sel, T, S):
    """a row selection (a mask [T | 1, K] or [K], or an object that builds one) as a mask [T, S], keys past K invisible; None = not a mask of these rows"""
    m = sel.to_dense_mask(S) if hasattr(sel, "to_dense_mask") else sel
    m = m.reshape(-1, m.shape[-1])
    if m.shape[0] not in (1, T) or o.dtype_of(m) not in ("bool", "bool_", "uint8"):
        return None
    return o.broadcast(fit_cols(o, m, S), (T, S))


class ListKernel:
    """The launches of select_prefill over per-row key lists; a table hands one over per call (`list_kernel(s, sinks)`, None = no kernel for the shape).
    Everything but `attend` has a form in primitives here; a card overrides what it launches in one pass."""
    pad = 1                          # the list width is a multiple of this

    def __init__(self, o, dtype="float16"):
        self.o, self.dtype = o, dtype

    def cast(self, x):
        """x in the kernel's dtype"""
        return self.o.cast(x, self.dtype)

    def absorb_q(self, s):
        """the head-major query [H, T, R + P] in one launch, None = the table's product"""

    def absorb_v(self, s, o_lat):
        """[H, T, R] -> W_UV -> [T, H * vd] in one launch, None = the table's product"""

    def visible(self, m, n: int, T: int, ref):
        """[T, n + T]: the causal keys of rows n .. n + T - 1, AND the mask m; or what the card's `count` and `place` read instead"""
        o = self.o
        vis = o.arange_like(n + T, ref)[None, :] <= (o.arange_like(T, ref) + n)[:, None]
        return vis if m is None else vis & (m[:, :n + T] != 0)

    def count(self, rows, n: int):
        """visible keys per row, int32 [T]"""
        return self.o.cast(self.o.cast(rows, "int32").sum(1), "int32")

    def place(self, rows, cnt, n: int, W: int):
        """the visible keys of each row, ascending, -1 padded: int32 [T, W]"""
        return row_ids(self.o, rows, W)

    def lists(self, rows, n: int):
        """(ids, cnt) of the visible keys, W = the longest list: count, then place (one host read, no sort)"""
        cnt = self.count(rows, n)
        return self.place(rows, cnt, n, round_up(max(int(cnt.max()), 1), self.pad)), cnt

    def attend(self, q, pool, ids, cnt, scale: float, R: int, sinks):
        """softmax(scale * q . pool[ids]) @ pool[ids][.., :R]: q [H, T, R + P], pool [S, R + P] -> [H, T, R]"""
        raise NotImplementedError


def select_prefill(o, s, sel, sinks):
    """Prompt rows over a key selection -> [T, H * vd], None = not covered. The keys: the causal ones AND `sel`, a mask or a selection that carries its lists
    (key_lists). With a kernel over key lists (list_kernel) each row reads its own keys; else the table's flash pass under the mask (select_attend). The
    absorb products are GEMMs in the kernel's dtype (the lazy qa is then never evaluated). The table's part: select_ok(kind, s, sinks, window),
    list_kernel(s, sinks), f16_absorb(k_b, v_b), absorb16(x, w), and for a table with a mask pass rows_dtype(s) and
    select_attend(s, q, sel, sinks) -> o_lat [1, H, T, R]"""
    blocks, T = hasattr(sel, "key_lists"), s.T
    k = o.list_kernel(s, sinks)
    if sel is not None and not (blocks and k is not None):
        sel = row_mask(o, sel, T, s.S)
        if sel is None:
            return None
    h16 = o.f16_absorb(s.k_b, s.v_b)
    if k is None:
        dt = o.rows_dtype(s)
        o_lat = o.select_attend(s, o.absorb16(o.cast(s.q_nope, dt), s.k_b) if h16 else o.cast(s.qa, dt), sel, sinks)
        if o_lat is None:
            return None
    else:
        q = k.absorb_q(s)
        if q is None:
            q = (o.absorb16(k.cast(s.q_nope), s.k_b) if h16 else k.cast(s.qa))[0]
            q = o.contiguous(o.concat([q, k.cast(s.q_pe)[0]], -1) if s.P else q)
        n = s.S - T
        ids, cnt = sel.key_lists() if blocks else k.lists(k.visible(sel, n, T, s.ck), n)
        o_lat = k.attend(q, o.contiguous(k.cast(s.ck)), ids, cnt, s.scale, s.lat.shape[-1], sinks)
        out = k.absorb_v(s, o_lat)
        if out is not None:
            return out
        o_lat = o_lat[None]
    if not h16:
        return s.finish(o_lat)
    return rows_out(o.cast(o.absorb16(o_lat, s.v_b), s.v_b.dtype if s.out_dtype is None else s.out_dtype), T)


def mla_rows(o, s, allow=None, *, window=0, masked=False, sinks=None):
    """THE route choice of absorbed MLA, for every store and backend -> [T, H * vd]. In order: the card's own prompt kernel, the selected /
    windowed keys, the un-absorbed per-head form (many rows), the latent kernels, the masked dense attention. The table's launches (None = not covered):
      prompt_kernel(kind, s, sel, sinks, window) -> [T, H * vd]      a card's own many-row kernel, W_UV product included
      select_ok(kind, s, sinks, window), launches of select_prefill  many rows over a key selection
      heads_ok(s) and the launches of heads_prefill                  many rows, K / V decompressed per head
      latent_rows(kind, s, sel, sinks, window, short) -> o_lat       absorbed form over the latent rows
    kind: "mask" (row selection `sel`) | "window" | "full"; short: at most `o.short_rows` rows (a decode / verify step)."""
    T, S = s.T, s.S
    short = T <= o.short_rows
    sel, lists = allow if masked else None, None
    if hasattr(allow, "key_lists") and not s.reads_blocks:                    # the indexer's key lists; the mask only for a route that reads it
        lists = allow.key_lists()[0][None]
        if s.fixed and short and _kernel_ok(o, s.qa, s.kv, s.qa.shape[-1], s.P):
            return s.finish(o.decode_kernel("ids", s.qa, s.q_pe, s.kv[None, None], s.at, lists, sinks, s.scale, int(window or 0)))   # O(top_k) keys, not O(S)
        if not short and o.select_ok("mask", s, sinks, window):
            return select_prefill(o, s, allow, sinks)
        sel = allow.to_dense_mask(S) if masked else None
    kind = "mask" if sel is not None else "window" if window else "full"
    out = None if short else o.prompt_kernel(kind, s, sel, sinks, window)
    if out is None and not short and o.select_ok(kind, s, sinks, window):
        out = select_prefill(o, s, sel, sinks)
    if out is not None:
        return out
    if kind == "window" and not short and o.heads_window(s, window):
        return heads_prefill(o, s, sinks, window)
    if s.rows is not None and (s.P or not (s.fixed or short)):
        ids = None
        if window and not masked and not short:                               # windowed layers: the row's window slots as its key list (same kernel)
            ids = o.window_ids(T, S, int(window))
        elif lists is not None and sel is not None and not window and (not short or gather_dec_ok(S, T)):
            ids = lists                                                       # indexer layers: the <= top_k selected keys of each row, not all S
        if ids is not None:
            out = gather_prefill(o, s.qa, s.q_pe, s.rows, ids, sinks, s.scale, s.v_b, kernel_only=bool(window),
                                 q_nope=None if short else s.q_nope, k_b=s.k_b)
            if out is not None:
                return out
    if kind == "full" and not short and o.heads_ok(s):
        return heads_prefill(o, s, sinks)
    o_lat = o.latent_rows(kind, s, sel, sinks, window, short)
    if o_lat is not None:
        return s.finish(o_lat)
    qa, q_pe, lat, kpe, qpos, kpos, sel = s.dense(window, sel)
    out = mla_dense(o, qa, q_pe, lat, kpe, qpos, kpos, window, sel, sinks, s.scale, s.v_b)
    return out if s.out_dtype is None else o.cast(out, s.out_dtype)


def mla_graph(o, q, kva, pos, allow=None, *, n_head, kv_lora, rope_dim, window, rope_base, masked=False, k_b, v_b, sinks=None, state, traditional=True, rope_q=True, rope_k=True, state_only=False, **_ignored):
    """rope what arrives un-roped at the store's position, write the key rows, then mla_rows (a store whose own kernel served the step hands back its
    latent output). The table's `qlat`: the absorbed query mla_sessions computed for all sessions. state_only: only the key rows are wanted, -> None."""
    defer, direct = getattr(o, "qlat", None) is not None, getattr(state, "direct_step", None)
    if direct is not None and (y := direct(o, q, kva, kv_lora, rope_dim, pos, allow, window, sinks)) is not None:
        return latent_out(o, y, v_b, q.shape[0], defer)
    at = state.start(pos)
    q_nope, q_pe, nope = _split_q(o, q, n_head, rope_dim)
    lat, kpe = kva[:, :kv_lora], kva[:, kv_lora:kv_lora + rope_dim]
    if rope_dim and rope_q:                                                  # NoPE MLA (rope_dim 0): nothing to rotate
        q_pe = o.rope_at(q_pe, rope_dim, traditional, rope_base, at)
    if rope_dim and rope_k:
        kpe = o.rope_at(kpe.reshape(1, 1, -1, rope_dim), rope_dim, traditional, rope_base, at)[0, 0]
    s = MlaStep(o, q_nope, q_pe, k_b, v_b, (nope + rope_dim) ** -0.5)
    s.q, s.sel, s.window, s.sinks, s.defer = q, allow, window, sinks, defer
    s.kva = kva if not (rope_dim and rope_k) and kva.shape[-1] == kv_lora + rope_dim else None
    o_lat = state.put(o, s, lat, kpe, pos)
    if state_only:
        return None
    if o_lat is not None:
        return s.finish(o_lat)
    return mla_rows(o, s, allow, window=window, masked=masked, sinks=sinks)


def mla_sessions(o, be, call, q_nope, args, states, rows: int):
    """a decode / verify step of N sessions x `rows` rows, row-stacked: the absorbed query of all rows is ONE product, each session runs its own attention
    on its own state (call(*its args, state=, qlat=)), the latent outputs go through W_UV in ONE product: both weights are read once per step
    (Strix Hy4 4u: the per-session products were ~26 ms / step = 16.5 %). q_nope [N * rows, H, nope]; args = (q, kva, pos, allow) of all rows."""
    N, M = len(states), rows
    of = lambda x, r: (x[r * M:(r + 1) * M] if getattr(x, "ndim", 0) > 0 and x.shape[0] == N * M
                       else x[r] if isinstance(x, list) and len(x) == N else x)                  # graph/batch.run_batch's per-session slicing
    qlat, pos, prev, res = o.absorb_q(q_nope), args[2], getattr(be, "_cur_pos", None), []
    try:
        for r in range(N):
            if getattr(pos, "ndim", 0) > 0 and pos.shape[0] == N * M:
                be._cur_pos = of(pos, r)
            res.append(call(*(of(a, r) for a in args), state=states[r], qlat=qlat[r * M:(r + 1) * M]))
    finally:
        be._cur_pos = prev
    at = [i for i, x in enumerate(res) if isinstance(x, Latent)]
    if at:
        parts, join = [res[i].o for i in at], getattr(o, "join_latents", None)
        lat = join(parts) if join is not None else o.concat(parts, 0) if len(at) > 1 else parts[0]
        out = rows_out(o.absorb(lat), len(at) * M)
        if len(at) == N:
            return out
        for k, i in enumerate(at):
            res[i] = out[k * M:(k + 1) * M]
    return o.concat(res, 0)
