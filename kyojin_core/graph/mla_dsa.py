# SPDX-License-Identifier: MIT
"""MLA-DSA attention block (catalog `attn_mla_dsa`: low-rank Q, shared KV head, window ring + compressed pool + two-level indexer top-k, sinks,
grouped o_a / o_b), written ONCE over an OpTable `o`. No framework import.

`DsaLayer` is the exact composition of one layer; `DsaBlock` the block entry (positions, CED routing, batched prefill). A backend supplies the
table (projections, norms, fake-quant, rotary, ring and array primitives), its one-launch attention of decode / verify rows (`step_*`) and of joined
sessions (graph/mla_dsa_rows), and may override the `_fast_q` / `_attend` / `_finish` / `_row_kit` hooks of `DsaLayer` with fused
kernels; each override falls back to the composition here.

A compiled step (`cache.live`, one dict of program arrays per layer) runs the same layer with `cache.offset` as an int32 array: nothing may branch on
a position, the pool and key stores are read at their capacity (rows not visible yet are cut by `lens`) and written in place at a traced row."""
from __future__ import annotations

from functools import cached_property

from kyojin_core.backends.yarn_bounds import yarn_ramp
from kyojin_core.engine import ced as CED
from kyojin_core.graph import block_select as BS
from kyojin_core.graph.mla_block import (compress_chunk, fused_decode_ok, pad_count, ring_read, ring_write, short_index, slice_rows, trivial_index, verify_flags,
                                         window_base)
from kyojin_core.graph.mla_dsa_rows import JoinedRow, WaitingRow, attend_joined, score_waiting
from kyojin_core.graph.qsa_allow import row_ids
from kyojin_core.graph.sparse_mla import rotate
from kyojin_core.kv.mla_dsa_plan import build_index_cos_sin_np, lookup_or_store_index_table, parse_mla_dsa_layer_config
from kyojin_core.weights import fake_quant as FQ

INDEX_SCORE_TILE = 4096
INDEX_SCORE_TILE_MIN_ELEMS = 1 << 26
ATTN_KEYS = ("q_a", "q_a_norm", "q_b", "kv", "kv_a_norm", "sinks", "o_a", "o_b", "compressor_kv", "compressor_gate", "compressor_norm", "indexer_k",
             "indexer_k_norm", "indexer_proj", "indexer_q_b")


# ------------------------------------------------------------------ selection and attention maths
def index_scores(o, q, index_k, weights, compress_lens=None, candidates=None, tile: int = INDEX_SCORE_TILE, min_elems: int = INDEX_SCORE_TILE_MIN_ELEMS):
    """q [b, s, H, d], index_k [b, n, d], weights [b, s, H] -> [b, s, n]: sum_h relu(q . k) * w; keys at or past compress_lens [s, 1] and keys
    outside `candidates` are -inf. Long key sets are scored in `tile`-bounded slices."""
    n_keys = index_k.shape[1]
    width = n_keys
    if n_keys > tile and q.shape[1] * q.shape[2] * n_keys > min_elems:
        width = -(-n_keys // -(-n_keys // tile))
    whole = width >= n_keys

    def one(start, stop):
        keys = index_k if whole else index_k[:, start:stop]
        sc = o.einsum("bsnd,btd->bsnt", q, keys)
        sc = (o.relu(sc) * weights[..., None]).sum(2)
        if compress_lens is not None:
            positions = o.arange(start, stop)
            sc = o.where(positions[None, :] < compress_lens, sc, float("-inf"))
        if candidates is not None:
            cand = candidates if whole else candidates[..., start:stop]
            sc = o.where(cand, sc, float("-inf"))
        return sc

    if whole:
        return one(0, n_keys)
    return o.concat([one(s, min(s + width, n_keys)) for s in range(0, n_keys, width)], -1)


def select_candidate_blocks(o, logits, compress_lens, topk_blocks: int, block_size: int):
    """bool mask [.., n] of the `topk_blocks` best blocks by block-max score; the block holding the newest key is always kept.
    compress_lens: int, or [.., s, 1] per query row"""
    width = logits.shape[-1]
    scores = BS.block_maxima(o, logits, block_size)
    num_blocks = scores.shape[-1]
    last = (compress_lens - 1) // block_size
    if hasattr(compress_lens, "shape"):
        flat = last.reshape(-1)
        match = (o.arange(0, num_blocks).reshape(1, -1) == flat[:, None]).reshape((*compress_lens.shape[:-1], num_blocks))
    else:
        match = o.arange(0, num_blocks) == last
    pinned = o.where(match, float("inf"), scores)
    rank = o.argsort(o.argsort(-pinned, -1), -1)
    keep = (rank < min(topk_blocks, num_blocks)) & (scores > float("-inf"))
    return o.repeat_heads(keep, block_size, -1)[..., :width]


def candidate_ids(o, masks, k: int, block_size: int):
    """kept block ids [T, k] (-1 padded) of a block-granular candidate mask [T, Tc]: read once in the source layer so no consumer has to"""
    flag = masks[:, ::block_size]
    return o.concat([row_ids(o, flag[a:a + 1024], k) for a in range(0, flag.shape[0], 1024)], 0)


def hand_off_ids(cache, ids, start: int, seqlen: int, n_keys: int) -> None:
    cache.cand_ids = (ids, start, seqlen, n_keys)


def handed_ids(cache, start: int, seqlen: int, n_keys: int):
    """the ids the source layer of THIS chunk left on the cache (None when it left none or they belong to another chunk)"""
    e = getattr(cache, "cand_ids", None)
    return e[0] if e is not None and e[1:] == (start, seqlen, n_keys) else None


def topk_ids(o, scores, compress_lens, topk: int):
    """ids of the best `topk` keys per row, ascending, -1 for those past compress_lens"""
    idxs = o.cast(o.sort(o.argsort(-scores, -1)[..., :topk], -1), "int32")
    return o.cast(o.where(idxs < compress_lens, idxs, -1), "int32")


class ExactRows:
    """row kit of the indexer, the exact form: q [B, T, H, d], index_k [B, n, d], weights [B, T, H], lens [T, 1].
    scores(cand) -> scores; select(scores) -> (ids [B, T, k], candidate mask | None, kept block ids | None); in_blocks(ids) -> ids, scoring only those blocks
    (None: the kit's consumers read the mask).
    A backend's kit keeps these decisions and replaces launches: scores, block_scores, columns, top, top_and_mask, top_and_ids."""
    can_wait = staticmethod(lambda cache: False)              # its scores can join the other sessions' launch (WaitingRow)
    columns = None                                            # best ascending columns of the gathered scores (sc, k), None = the table's stable order
    ids_min_keys = 0                                          # fewer keys: the source hands its mask

    def __init__(self, layer, q, index_k, weights, lens, n: int):
        self.layer, self.q, self.index_k, self.weights, self.lens, self.n = layer, q, index_k, weights, lens, n
        self.k = min(layer.idx_topk, n)

    @property
    def rows(self) -> int:
        """rows that can read block ids: one session's"""
        return self.q.shape[1] if self.q.shape[0] == 1 else 0

    @property
    def mask_rows(self) -> int:
        """up to this many rows the mask costs less than the ids"""
        return self.layer.o.short_rows

    def hands_ids(self) -> bool:
        """the source hands kept block ids instead of a mask: its consumers find k keys in them and they are a small part of the keys"""
        kept = self.layer.cand_topk_blocks * self.layer.cand_block_size
        return self.in_blocks is not None and self.rows > self.mask_rows and kept >= self.k and self.n >= max(self.ids_min_keys, BS.SPAN_MIN * kept)

    def seen(self, idxs):
        o = self.layer.o
        return o.cast(o.where(idxs < self.lens, idxs, -1), "int32")[None]

    def scores(self, cand):
        o = self.layer.o
        return index_scores(o, self.q, o.dense(self.index_k), self.weights, self.lens, cand)

    def block_scores(self, width: int):
        """(score(ids of the rows, t0) -> [r, width] the scores of `index_scores` for the keys of those blocks, rows per launch)"""
        a, o = self.layer, self.layer.o
        bs, w = a.cand_block_size, self.weights[0]
        kb = BS.key_blocks(o, o.dense(self.index_k)[0], bs)

        def score(kept, t0):
            r = kept.shape[0]
            keys = kb[o.clamp_min(kept, 0)].reshape(r, -1, kb.shape[-1])
            sc = (o.relu(o.einsum("snd,std->snt", self.q[0, t0:t0 + r], keys)) * w[t0:t0 + r][..., None]).sum(1)
            return o.where(BS.positions(o, kept, bs) < self.lens[t0:t0 + r], sc, float("-inf"))
        return score, max(1, INDEX_SCORE_TILE_MIN_ELEMS // (self.q.shape[2] * width))

    def in_blocks(self, ids):
        """ids [T, K] of the source"""
        bs = self.layer.cand_block_size
        score, block = self.block_scores(ids.shape[1] * bs)
        return self.seen(BS.consumer_topk(self.layer.o, score, ids, self.k, bs, self.columns, block=block))

    def top(self, scores):
        return topk_ids(self.layer.o, scores, self.lens, self.k)

    def top_and_mask(self, scores):
        a = self.layer
        return self.top(scores), select_candidate_blocks(a.o, scores, self.lens, a.cand_topk_blocks, a.cand_block_size)

    def top_and_ids(self, scores):
        a, bs = self.layer, self.layer.cand_block_size
        return self.top(scores), BS.pick_blocks(a.o, BS.block_maxima(a.o, scores[0], bs), self.lens[:, 0], a.cand_topk_blocks, bs, True)

    def select(self, scores):
        if not self.layer.is_cand_src:
            return self.top(scores), None, None
        if self.hands_ids():
            idxs, ids = self.top_and_ids(scores)
            return idxs, None, ids
        return *self.top_and_mask(scores), None


def apply_score_mask(o, scores, mask):
    """mask: None, bool (True = attend) or an additive bias"""
    if mask is None:
        return scores
    if o.dtype_of(mask) == "bool":
        return o.where(mask, scores, o.finfo_min(scores.dtype))
    return scores + o.cast(mask, scores.dtype)


def sparse_pooled_attention(o, q, local_kv, pooled, topk, local_mask, pooled_mask, scale, sinks):
    """one softmax over (window rows, the selected pooled rows, sink): q [B, H, L, D], local_kv [B, 1, W, D], pooled [B, P, D] | None with
    topk [B, L, k] ids (-1 rows are hidden by pooled_mask), sinks [H] | None"""
    q_scaled = q * scale
    local_scores = apply_score_mask(o, q_scaled @ local_kv.swapaxes(-1, -2), local_mask)
    normalizer = o.logsumexp(local_scores, -1)[..., None]
    pooled_sq = pooled_scores = None
    if pooled is not None:
        B, _, D = pooled.shape
        L, k = topk.shape[1:]
        pooled_sq = o.gather(pooled, o.where(topk < 0, pooled.shape[1] - 1, topk).reshape(-1), 1).reshape(B, L, k, D)
        pooled_scores = apply_score_mask(o, o.permute(o.permute(q_scaled, 0, 2, 1, 3) @ pooled_sq.swapaxes(-1, -2), 0, 2, 1, 3), pooled_mask)
        normalizer = o.logaddexp(normalizer, o.logsumexp(pooled_scores, -1)[..., None])
    if sinks is not None:
        normalizer = o.logaddexp(normalizer, sinks[None, :, None, None])
    out = o.exp(local_scores - normalizer) @ local_kv
    if pooled is not None:
        w = o.permute(o.exp(pooled_scores - normalizer), 0, 2, 1, 3)
        out = out + o.permute(w @ pooled_sq, 0, 2, 1, 3)
    return o.cast(out, q.dtype)


def window_mask(o, base: int, start_pos: int, seqlen: int, window: int):
    """[1, 1, T, Tw]: window row j (position base + j) is visible to query i (start_pos + i) when at or before it and inside the window"""
    positions = o.arange(base, start_pos + seqlen)
    queries = o.arange(start_pos, start_pos + seqlen)
    valid = (positions[None, :] <= queries[:, None]) & (positions[None, :] > queries[:, None] - window)
    return valid[None, None]


def out_proj(o, w: dict, out):
    """grouped o_a -> [G, T] merge -> o_b on the regrouped attention output [B, G, T, D']"""
    out = o.group_proj(out, w["o_a"])
    return o.lin_fq8(o.permute(out, 0, 2, 1, 3).flatten(-2), w["o_b"])


class Deferred:
    """the attention output of one row before o_a / o_b (batched steps apply them to the rows of all sessions at once)"""
    def __init__(self, out):
        self.out = out


def dense_pair(o, w1, w2):
    """two dense projections of one input as ONE fp32 matrix -> (matrix, rows of w1), None when they are not a matching 2-D dense pair. A fp32
    activation times a stored fp16 weight promotes it on every call; promoted once, the pair is one GEMM with the same bits."""
    if not (o.is_tensor(w1) and o.is_tensor(w2)) or w1.ndim != 2 or w2.ndim != 2 or w1.shape[1] != w2.shape[1]:
        return None
    cat = o.concat([o.cast(w1, "float32"), o.cast(w2, "float32")], 0)
    o.materialize(cat)
    return cat, int(w1.shape[0])


def regroup(o, out, T: int, groups: int):
    """attention rows [T, H, D] (inverse rope applied) -> [1, G, T, D'] of the grouped output projection"""
    return out.reshape(1, groups, 1, -1) if T == 1 else o.permute(out.reshape(T, groups, -1), 1, 0, 2)[None]


# ------------------------------------------------------------------ the table
class DsaTable:
    """What the block asks of an array library beyond graph/ops.OpTable, written over that table: mix in before it. A backend supplies `lin`
    (its weight GEMM) and overrides a method only where it has a fused kernel for it."""
    device = None                    # where the index tables and rope periods live (None: the library's default)
    has_ced = False
    step_max_ids = 0                 # longest id list of the one-launch window + pool attention; 0 = none, decode rows run the composition
    joins_rows = False               # attend_rows takes several rows per session (verify passes of several sessions, graph/mla_dsa_rows)
    half_dtypes = property(lambda self: (self.dtype("float16"), self.dtype("bfloat16")))

    def exact_rows(self): return False
    def lin_fq8(self, x, w): return self.lin(self.fq8(x), w)
    def rms(self, x, w, eps): return self.rmsnorm(x, w, eps)
    def fq4_keys(self, x): return FQ.fp4_ue8m0(self, x)
    def fq4_pool(self, x): return FQ.fp4_e4m3(self, x)
    # the same round trips with the stored form of the rows, (codes, scales), when the kernel gives it; None: the store packs and checks them itself
    def fq4_keys_packed(self, x): return self.fq4_keys(x), None
    def fq4_pool_packed(self, x): return self.fq4_pool(x), None
    def half(self, x): return self.cast(x, "float16")
    def dense(self, pool): return pool.dense() if hasattr(pool, "codes") else pool
    def write_row(self, buf, row, at):
        """buf [1, C, ..] with `row` [1, 1, ..] at row at[0]"""
        buf = self.alias(buf)
        buf[:, at] = self.cast(row, buf.dtype)
        return buf

    def make_rope(self, dims, base, scaling): return self.pair_rope(dims, base, self.device, scaling)

    @cached_property
    def index_tables(self): return {}

    def index_cos_sin(self, length: int, rope_dim: int, theta: float, yarn: tuple):
        """cos / sin [length, rope_dim / 2] of the index positions, views of tables kept on the device (power-of-two capacity, 2 latest per family)"""
        def build(n, dims, base, y):
            return tuple(self.put(t, self.device) for t in build_index_cos_sin_np(n, dims, base, y, yarn_ramp))
        cos, sin = lookup_or_store_index_table(self.index_tables, length, rope_dim, theta, yarn, build)
        return cos[:length], sin[:length]

    def rotary(self, x, cos, sin, rope_dim: int):
        """the last rope_dim features rotated in consecutive pairs, in fp32"""
        n = x.shape[-1] - rope_dim
        rot = self.cast(rotate(self, self.cast(x[..., n:], "float32"), cos, sin, pairs=True), x.dtype)
        return self.concat([x[..., :n], rot], -1) if n else rot

    def group_proj(self, out, w):
        """out [B, G, T, K] -> [B, G, T, O]: a grouped weight object, or a [G, O, K] / [G * O, K] array"""
        if not self.is_tensor(w):
            return w(out)
        return self.einsum("bgtk,gok->bgto", out, w if w.ndim == 3 else w.reshape(out.shape[1], -1, out.shape[-1]))

    def sdpa_sinks(self, q, k, v, mask, scale, sinks):
        """window-only rows: one key / value array k = v"""
        q32, k32, s32 = (self.cast(t, "float32") for t in (q, k, sinks))
        return self.cast(sparse_pooled_attention(self, q32, k32, None, None, mask, None, scale, s32), q.dtype)


# ------------------------------------------------------------------ one layer
def _lent(cache):
    """{layer: program arrays} of a cache inside a compiled step, else None (a duck-typed cache never is)"""
    return getattr(cache, "live", None)


class DsaLayer:
    _join = False                    # inside a batched step: an index row may be left to the sessions' launch

    def __init__(self, o, cfg: dict, layer_idx: int, weights: dict):
        self.o = o
        lc = parse_mla_dsa_layer_config(cfg, layer_idx)
        for name in ("layer_idx", "compress_ratio", "is_kv_source", "is_index_source", "n_heads", "head_dim", "o_groups", "scale", "window_size",
                     "rope_dim", "eps", "compress_theta", "yarn", "idx_n_heads", "idx_head_dim", "idx_topk", "idx_scale", "cand_src",
                     "is_cand_src", "uses_cand", "cand_topk_blocks", "cand_block_size"):
            setattr(self, name, getattr(lc, name))
        self.rope = o.make_rope(lc.rope_dim, lc.compress_theta, lc.scaling) if lc.compress_ratio else o.make_rope(lc.rope_dim, lc.rope_theta, None)
        self.w = weights
        pair = dense_pair(o, weights.get("compressor_kv"), weights.get("compressor_gate")) if self.compress_ratio > 1 else None
        self._comp32, self._comp32_kv_out = pair if pair is not None else (None, 0)

    # -------------------------------------------------- projections
    def compressor_inputs(self, x):
        """compressor projections of a row block: ratio 1 -> kv; else (kv, score) fp32 (one GEMM over the pre-promoted pair when there is one)"""
        o = self.o
        if self.compress_ratio == 1:
            return o.lin(x, self.w["compressor_kv"])
        xf = o.cast(x, "float32")
        if self._comp32 is not None:
            both = o.lin(xf, self._comp32)
            return both[..., :self._comp32_kv_out], both[..., self._comp32_kv_out:]
        return o.lin(xf, self.w["compressor_kv"]), o.lin(xf, self.w["compressor_gate"])

    # -------------------------------------------------- positions, the stores of a compiled step
    def _live(self, cache):
        """the program arrays of this layer inside a compiled step, else None"""
        live = _lent(cache)
        return live.get(self.layer_idx) if live else None

    def _span(self, start_pos, a: int, b: int):
        """positions start_pos + a .. start_pos + b - 1 (start_pos: int, or a traced int32)"""
        return self.o.arange(a, b) + start_pos

    def _closing(self, live: dict, seqlen: int) -> list:
        """the call's rows that close their group. Static in a trace: `live["closes"]` carries the bit mask in its length, so mx.compile keeps one
        program per phase and a call that closes nothing publishes nothing, as the eager step"""
        if "closes" not in live:
            return list(range(seqlen))                                                  # ratio 1: every row
        mask = live["closes"].shape[0] - 1                                             # bits of rows of this call only
        return [t for t in range(mask.bit_length()) if mask >> t & 1]

    def _put_rows(self, live: dict, names: tuple, values: tuple, start_pos, rows: list) -> None:
        """latent row k (the group that token `rows[k]` of the call closed) into its slot of the stores `names` [1, capacity, ..]"""
        o = self.o
        pos = self._span(start_pos, 0, rows[-1] + 1)
        for k, t in enumerate(rows):
            slot = pos[t:t + 1] // self.compress_ratio
            for name, v in zip(names, values):
                live[name] = o.write_row(live[name], v[:, k:k + 1], slot)

    # -------------------------------------------------- window ring, compressed pool, index keys
    def _window_part(self, x, start_pos: int, cache, kv_pre=None):
        """the new KV rows (roped, fp8) written to the ring -> the [B, Tw, D] rows this call attends over (history + new)"""
        o = self.o
        batch, seqlen, win = x.shape[0], x.shape[1], self.window_size
        kv = kv_pre if kv_pre is not None else o.rms(o.lin(o.fq8(x), self.w["kv"]), self.w["kv_a_norm"], self.eps)
        kv = o.fq8(self.rope(kv[:, None], start_pos).reshape(batch, seqlen, self.head_dim))
        buf = cache.window[self.layer_idx]
        buf = o.zeros((batch, win, self.head_dim), kv.dtype) if buf is None else o.alias(buf)
        if self._live(cache) is not None:           # fixed shapes: the win - 1 slots behind start_pos in position order (the mask hides the unwritten)
            part = o.concat([o.gather(buf, self._span(start_pos, 1 - win, 0) % win, 1), kv], 1)
            buf[:, self._span(start_pos, 0, seqlen) % win] = o.cast(kv, buf.dtype)
            cache.window[self.layer_idx] = buf
            return part
        base = window_base(start_pos, win, getattr(cache, "_ced_nohist", False))   # CED tail: the ring holds nothing valid before start_pos
        part = o.concat([ring_read(o, buf, batch, base, start_pos, win), kv], 1) if start_pos and base < start_pos else kv
        cache.window[self.layer_idx] = ring_write(o, buf, batch, kv[:, -min(seqlen, win):], start_pos + seqlen, win)
        return part

    def _window_mask(self, start_pos: int, seqlen: int, cache):
        if self._live(cache) is not None:
            keys, queries = self._span(start_pos, 1 - self.window_size, seqlen), self._span(start_pos, 0, seqlen)[:, None]
            return ((keys[None, :] >= 0) & (keys[None, :] <= queries) & (keys[None, :] > queries - self.window_size))[None, None]
        base = window_base(start_pos, self.window_size, getattr(cache, "_ced_nohist", False))
        return window_mask(self.o, base, start_pos, seqlen, self.window_size)

    def _compress(self, x, start_pos: int, cache, comp_kv_pre=None):
        o, ratio, i = self.o, self.compress_ratio, self.layer_idx
        inputs = comp_kv_pre if comp_kv_pre is not None else self.compressor_inputs(x)
        if ratio == 1:
            return o.rms(o.cast(inputs, x.dtype), self.w["compressor_norm"], self.eps)
        batch, seqlen = x.shape[0], x.shape[1]
        kv, score = inputs
        if 2 <= seqlen <= 8:
            cache._verify_comp_kv[i] = kv
            cache._verify_comp_sc[i] = score

        def init():
            shape = (batch, ratio, self.head_dim)
            return o.zeros(shape, o.float32), o.full(shape, float("-inf"), o.float32)
        if self._live(cache) is not None:
            pooled = self._compress_traced(kv, score, start_pos, cache)
            return None if pooled is None else o.rms(o.cast(pooled, x.dtype), self.w["compressor_norm"], self.eps)
        pooled, cache.kv_state[i], cache.score_state[i] = compress_chunk(o, cache.kv_state[i], cache.score_state[i], kv, score, start_pos, ratio, init)
        return None if pooled is None else o.rms(o.cast(pooled, x.dtype), self.w["compressor_norm"], self.eps)

    def _compress_traced(self, kv, score, start_pos, cache):
        """every token takes its slot of the open group; -> the pooled rows of the groups this call closes [1, n, D], None when there is none"""
        o, ratio, i = self.o, self.compress_ratio, self.layer_idx
        live = self._live(cache)
        if "vkv" in live and kv.shape[1] >= 2:          # the verify record of DsaLayer._compress leaves the program with it
            live["vkv"], live["vsc"] = kv, score
        kv, score = o.cast(kv, o.float32), o.cast(score, o.float32)
        st_kv, st_sc, out, closing = o.alias(cache.kv_state[i]), o.alias(cache.score_state[i]), [], self._closing(live, kv.shape[1])
        pos = self._span(start_pos, 0, kv.shape[1])
        for t in range(kv.shape[1]):
            slot = pos[t:t + 1] % ratio
            st_kv[:, slot], st_sc[:, slot] = kv[:, t:t + 1], score[:, t:t + 1]
            if t in closing:
                out.append(o.ssum(st_kv * o.softmax(st_sc, 1), 1))              # keeps the axis: [1, 1, D]
            st_kv, st_sc = o.alias(st_kv), o.alias(st_sc)
        cache.kv_state[i], cache.score_state[i] = st_kv, st_sc
        return o.concat(out, 1) if out else None

    def _index_rope(self, x, positions, length: int):
        """rotary of x [B, n, d] at absolute `positions` [n] from the index tables"""
        cos, sin = self.o.index_cos_sin(length, self.rope_dim, self.compress_theta, self.yarn)
        return self.o.rotary(x, cos[positions][None, :, :], sin[positions][None, :, :], self.rope_dim)

    def _publish_index_keys(self, latent, start_pos, cache):
        """index keys of the compressed `latent` (first entry at position start_pos // ratio) into the key pool of this KV source"""
        o, ratio, n_lat = self.o, self.compress_ratio, latent.shape[1]
        live = self._live(cache)
        rows = None if live is None else self._closing(live, n_lat)
        positions, length = self._group_positions(live, start_pos, n_lat, rows)
        k = o.rms(o.lin(latent, self.w["indexer_k"]), self.w["indexer_k_norm"], self.eps)
        k, packed = o.fq4_keys_packed(self._index_rope(k, positions, length))
        if live is not None:
            cache.put_keys(self.layer_idx, live, o.cast(k, latent.dtype), lambda names, values: self._put_rows(live, names, values, start_pos, rows))
            return
        cache.append_index_keys(self.layer_idx, o.cast(k, latent.dtype) if latent.dtype in o.half_dtypes else k, packed)

    def _group_positions(self, live, start_pos, n_lat: int, rows=None):
        """(position of each latent row: its group's first, the length of the index tables that covers them). Traced: latent row t is token
        start_pos + rows[t], and the length is the store's capacity in positions (static, and it grows with the store)"""
        ratio = self.compress_ratio
        if live is not None:
            return (self.o.asarray(rows, "int32") + start_pos) // ratio * ratio, live["p0"].shape[1] * ratio
        base = start_pos // ratio
        return (base + self.o.arange(0, n_lat)) * ratio, max((base + n_lat - 1) * ratio + 1, start_pos + n_lat + 1)

    def _publish_pool(self, latent, start_pos, cache, dtype):
        o, ratio, n_lat = self.o, self.compress_ratio, int(latent.shape[1])
        live = self._live(cache)
        rows = None if live is None else self._closing(live, n_lat)
        positions, length = self._group_positions(live, start_pos, n_lat, rows)
        kv, packed = o.fq4_pool_packed(self._index_rope(latent, positions, length))
        if live is not None:
            cache.put_pool(self.layer_idx, live, o.cast(kv, dtype), lambda names, values: self._put_rows(live, names, values, start_pos, rows))
            return
        cache.append_compressed(self.layer_idx, o.cast(kv, dtype), packed)

    # -------------------------------------------------- indexer
    def _lens(self, start_pos: int, seqlen: int):
        """[T, 1] compressed rows visible to each query row"""
        return (self._span(start_pos, 1, seqlen + 1) // self.compress_ratio)[:, None]

    def _trivial_selection(self, batch: int, seqlen: int, start_pos: int, n: int, cache):
        """every visible compressed row is selected: no scoring"""
        o = self.o
        if self.is_cand_src:
            if seqlen == 1:
                cm = o.full((batch, 1, n), True, o.bool_)
            else:
                blk_start = (o.arange(0, n) // self.cand_block_size) * self.cand_block_size
                keep = blk_start[None, :] < self._lens(start_pos, seqlen)
                cm = keep[None] if batch == 1 else o.broadcast(keep[None], (batch, seqlen, n))
            cache.candidates = cm
            cache.cand_ids = None
        ids = o.arange(0, n)[None, None, :]
        if seqlen > 1:
            ids = o.cast(o.where(ids < self._lens(start_pos, seqlen)[None, :, :], ids, -1), "int32")
        return ids if batch == 1 else o.broadcast(ids, (batch, seqlen, n))

    def _handed_ids(self, cache, start_pos: int, seqlen: int):
        return handed_ids(cache, start_pos, seqlen, (start_pos + seqlen) // self.compress_ratio) if self.uses_cand else None

    def index_shape(self, cache, start_pos: int, seqlen: int):
        """what short_index / trivial_index read of these rows"""
        return ((start_pos + seqlen) // self.compress_ratio, self.idx_topk, self.is_cand_src, self.cand_topk_blocks * self.cand_block_size, self.uses_cand,
                self._handed_ids(cache, start_pos, seqlen) is not None)

    def _run_indexer(self, x, qr, latent, start_pos, cache, idx_pre=None):
        batch, seqlen = x.shape[0], x.shape[1]
        if self.is_kv_source:
            if latent is not None:
                self._publish_index_keys(latent, start_pos, cache)
            live = self._live(cache)
            cache.index_k = cache.live_keys(live) if live is not None else cache.keys_view(self.layer_idx) or cache.keys[self.layer_idx]
        if _lent(cache):                                  # every row is scored at the key capacity: `lens` leaves all visible keys when they are few
            return self._score_select(x, qr, start_pos, cache, idx_pre=idx_pre)
        shape = self.index_shape(cache, start_pos, seqlen)
        if trivial_index(*shape):
            return self._trivial_selection(batch, seqlen, start_pos, shape[0], cache)
        return self._score_select(x, qr, start_pos, cache, idx_pre=idx_pre)

    def _index_query(self, qr, batch: int, seqlen: int, idx_pre):
        if idx_pre is not None:
            return idx_pre[0]
        return self.o.lin_fq8(qr, self.w["indexer_q_b"]).reshape(batch, seqlen, self.idx_n_heads, self.idx_head_dim)

    def _index_weights(self, x, idx_pre):
        return idx_pre[1] if idx_pre is not None else self.o.lin(x, self.w["indexer_proj"]) * self.idx_scale

    def _rope_index_query(self, q, start_pos: int, seqlen: int):
        o = self.o
        cos, sin = o.index_cos_sin(start_pos + seqlen, self.rope_dim, self.compress_theta, self.yarn)
        rows = self._span(start_pos, 0, seqlen)
        return o.fq4_keys(o.rotary(q, cos[rows][None, :, None, :], sin[rows][None, :, None, :], self.rope_dim))

    def _row_kit(self, q, index_k, weights, start_pos: int, seqlen: int, cache):
        """hook: the kernels that score and select these rows"""
        return ExactRows(self, q, index_k, weights, self._lens(start_pos, seqlen), index_k.shape[1])

    def _index_query_traced(self, q, start_pos, seqlen: int, cap: int):
        """`_rope_index_query` at a traced position: the table rows are gathered (cap keys cover start_pos + seqlen)"""
        o = self.o
        cos, sin = o.index_cos_sin(cap * self.compress_ratio, self.rope_dim, self.compress_theta, self.yarn)
        rows = self._span(start_pos, 0, seqlen)
        return o.fq4_keys(o.rotary(q, cos[rows][None, :, None, :], sin[rows][None, :, None, :], self.rope_dim))

    def _row_kit_traced(self, q, index_k, weights, start_pos, seqlen: int):
        return ExactRows(self, q, index_k, weights, self._lens(start_pos, seqlen), index_k.shape[1])

    def _score_select(self, x, qr, start_pos, cache, idx_pre=None):
        """score -> publish the candidates (source layer) -> top-k. A consumer layer scores only what the source of this pass kept: its block ids when the
        kit reads them, else its mask"""
        batch, seqlen, live = x.shape[0], x.shape[1], bool(_lent(cache))
        n = cache.index_k.shape[1] if live else (start_pos + seqlen) // self.compress_ratio
        if live:
            q = self._index_query_traced(self._index_query(qr, batch, seqlen, idx_pre), start_pos, seqlen, n)
            kit = self._row_kit_traced(q, cache.index_k, self._index_weights(x, idx_pre), start_pos, seqlen)
        else:
            q = self._rope_index_query(self._index_query(qr, batch, seqlen, idx_pre), start_pos, seqlen)
            kit = self._row_kit(q, cache.index_k[:batch, :n], self._index_weights(x, idx_pre), start_pos, seqlen, cache)
        cand = cache.candidates if self.uses_cand else None
        if self._join and kit.can_wait(cache):
            return WaitingRow(kit, cache, None if cand is None else cand.reshape(-1))
        if live:                                        # block ids or mask is a choice on the key count: a compiled step always takes the mask
            if not self.is_cand_src:
                return kit.top(kit.scores(cand))
            idxs, cache.candidates = kit.top_and_mask(kit.scores(cand))
            return idxs
        ids = self._handed_ids(cache, start_pos, seqlen)
        if kit.in_blocks is not None and ids is not None:
            return kit.in_blocks(ids)
        idxs, mask, ids = kit.select(kit.scores(cand))
        if self.is_cand_src:
            cache.candidates, cache.cand_ids = mask, None
            if ids is not None:
                hand_off_ids(cache, ids, start_pos, seqlen, n)
        return idxs

    # -------------------------------------------------- compressed part
    def _no_selection(self, x):
        o, batch, seqlen = self.o, x.shape[0], x.shape[1]
        return o.zeros((batch, 0, self.head_dim), x.dtype), o.zeros((batch, seqlen, 0), o.int32)

    def _compress_part(self, x, qr, start_pos, cache, idx_pre=None, comp_kv_pre=None):
        """-> (pooled rows visible so far, [B, T, k] selected ids)"""
        i = self.layer_idx
        batch, seqlen = x.shape[0], x.shape[1]
        latent = None
        if self.is_kv_source:
            latent = self._compress(x, start_pos, cache, comp_kv_pre=comp_kv_pre)
            if latent is not None:
                self._publish_pool(latent, start_pos, cache, x.dtype)
            live = self._live(cache)
            cache.compress_kv = cache.live_pool(live) if live is not None else cache.compress_view(i) or cache.compress[i]
        if _lent(cache):
            pool = cache.compress_kv                    # the whole capacity: the ids pick the visible rows
        else:
            n = (start_pos + seqlen) // self.compress_ratio
            if n == 0 or cache.compress_kv is None:
                return self._no_selection(x)
            pool = cache.compress_kv[:batch, :n]
        if self.is_index_source:
            cache.topk_idxs = self._run_indexer(x, qr, latent, start_pos, cache, idx_pre=idx_pre)
        if cache.topk_idxs is None:
            return self._no_selection(x)
        return pool, cache.topk_idxs

    def publish_shared(self, x, start_pos, cache):
        """the compressed KV and the index keys of the rows `x`: all that later chunks read of a CED midpoint"""
        latent = self._compress(x, start_pos, cache)
        if latent is not None:
            self._publish_pool(latent, start_pos, cache, x.dtype)
            if self.is_index_source:
                self._publish_index_keys(latent, start_pos, cache)

    def _compress_part_ced(self, x_full, x, qr, s0, start_pos, cache):
        """CED midpoint: the compressed KV and the index keys from ALL rows of the chunk (`x_full`, from s0), the indexer scores from the
        tail rows (`x` / `qr`, from start_pos = the tail start)"""
        i = self.layer_idx
        self.publish_shared(x_full, s0, cache)
        cache.compress_kv = cache.compress_view(i) or cache.compress[i]
        n = (start_pos + x.shape[1]) // self.compress_ratio
        if n == 0 or cache.compress_kv is None:
            return self._no_selection(x)
        pool = cache.compress_kv[:x.shape[0], :n]
        cache.topk_idxs = self._run_indexer(x, qr, None, start_pos, cache)
        return pool, cache.topk_idxs

    # -------------------------------------------------- forward
    def _fast_q(self, qr, start_pos: int):
        return None

    def step_inputs(self, x, qr, q_raw, cache, comp_res, join=False, **pre):
        """-> ((ring, pool, ids padded to top-k) the one-launch attention of decode / verify rows reads | None: the composition runs, comp_res).
        join: a row of a batched step (called outside __call__): the pass flags are set here and its ids may be a WaitingRow"""
        o, i, start_pos = self.o, self.layer_idx, cache.offset
        batch, seqlen = x.shape[0], x.shape[1]
        end = self.compress_ratio if _lent(cache) else start_pos + seqlen    # traced: an empty pool is all -1 ids, never a branch
        if not o.step_max_ids or not fused_decode_ok(batch, seqlen, self.compress_ratio, self.head_dim, x.dtype in o.half_dtypes, end, o.on_gpu()):
            return None, comp_res
        shape, ring = (1, self.window_size, self.head_dim), cache.window[i]
        if ring is None:
            ring = cache.window[i] = o.zeros(shape, x.dtype)
        if ring.shape != shape or ring.dtype != x.dtype or not o.step_ok(q_raw, ring, self.n_heads):
            return None, comp_res
        if comp_res is None:
            if join:
                verify_flags(cache, i, start_pos, seqlen, batch)
            self._join = join
            try:
                comp_res = self._compress_part(x, qr, start_pos, cache, **pre)
            finally:
                self._join = False
        pool, ids = comp_res
        k = int(ids.shape[-1])
        if not (pool.shape[1] > 0 and k <= o.step_max_ids and q_raw.dtype == ring.dtype and pool.dtype == ring.dtype):
            return None, (pool, ids.alone() if isinstance(ids, WaitingRow) else ids)
        pad = pad_count(k, self.idx_topk, o.step_max_ids)
        if pad:
            ids = o.concat([ids, o.full((*ids.shape[:-1], pad), -1, ids.dtype)], -1)
        return (ring, pool, ids), comp_res

    def _step(self, x, qr, q_raw, kv_pre, cache, defer_out, comp_res, **pre):
        """(output | None, comp_res) of decode / verify rows on the table's one-launch attention"""
        o, i = self.o, self.layer_idx
        got, comp_res = self.step_inputs(x, qr, q_raw, cache, comp_res, **pre)
        if got is None:
            return None, comp_res
        kv = kv_pre if kv_pre is not None else o.rms(o.lin_fq8(x, self.w["kv"]), self.w["kv_a_norm"], self.eps)
        out, rings = o.step_attend(self, q_raw, kv, *got, cache.offset)
        cache.put_rings(i, rings)
        return self.emit(regroup(o, out, x.shape[1], self.o_groups), defer_out), comp_res

    def _q_rope(self, q_raw, start_pos: int, batch: int, seqlen: int):
        q = self.o.permute(q_raw.reshape(batch, seqlen, self.n_heads, self.head_dim), 0, 2, 1, 3)
        return self.rope(q, start_pos)

    def _attend(self, q, window_kv, pool, idxs, start_pos: int, cache, defer_out: bool):
        """attention over the window rows and, on a compressed layer, the selected pool rows"""
        o, seqlen = self.o, q.shape[2]
        tile = getattr(o, "attend_tile", 0)
        if not tile or seqlen <= tile:
            return self._attend_rows(q, window_kv, pool, idxs, self._window_mask(start_pos, seqlen, cache))
        # long prompt rows in query tiles: each tile scores only the window rows it can see (dense scores stay [B, H, tile, tile + W])
        W = self.window_size
        base = window_base(start_pos, W, getattr(cache, "_ced_nohist", False))
        outs = []
        for a in range(0, seqlen, tile):
            b, first = min(a + tile, seqlen), max(base, start_pos + a - W + 1)
            outs.append(self._attend_rows(q[:, :, a:b], window_kv[:, first - base:start_pos + b - base], pool, None if idxs is None else idxs[:, a:b],
                                          window_mask(o, first, start_pos + a, b - a, W)))
        return o.concat(outs, 2)

    def _attend_rows(self, q, window_kv, pool, idxs, mask):
        o, sinks = self.o, self.w["sinks"]
        if pool is not None and pool.shape[1]:
            out = sparse_pooled_attention(o, o.cast(q, "float32"), o.cast(window_kv[:, None], "float32"), o.cast(o.dense(pool), "float32"), idxs, mask,
                                          (idxs != -1)[:, None], self.scale, o.cast(sinks, "float32"))
            return o.cast(out, q.dtype)
        kv = o.cast(window_kv[:, None], q.dtype)
        return o.sdpa_sinks(q, kv, kv, mask, self.scale, o.cast(sinks, q.dtype))

    def _finish(self, out, start_pos: int, batch: int, seqlen: int, defer_out: bool):
        out = self.rope(out, start_pos, inverse=True)
        out = self.o.permute(out.reshape(batch, self.o_groups, -1, seqlen, self.head_dim), 0, 1, 3, 2, 4).flatten(-2)
        return self.emit(out, defer_out)

    def emit(self, out, defer_out: bool):
        return Deferred(out) if defer_out else out_proj(self.o, self.w, out)

    def __call__(self, x, cache, ced_full=None, pre=None, defer_out: bool = False, comp_pre=None, idx_pre=None, comp_kv_pre=None):
        """x [B, T, D] at position cache.offset. ced_full = (x_full, s0) at a CED midpoint: `x` is then the tail rows of `x_full`.
        pre = (qr, q_raw, kv) rows of a batched projection; comp_pre = (pool, idxs) already computed for this row (the compressor
        state has advanced: not run again)."""
        o = self.o
        start_pos = cache.offset
        batch, seqlen = x.shape[0], x.shape[1]
        if comp_pre is None and not _lent(cache):                                   # compiled: the host does it (program_end); else set when the row's compressor ran (step_inputs)
            verify_flags(cache, self.layer_idx, start_pos, seqlen, batch)
        q = None
        if pre is not None:
            qr, q_raw, kv_pre = pre
        else:
            qr = o.rms(o.lin_fq8(x, self.w["q_a"]), self.w["q_a_norm"], self.eps)
            q = self._fast_q(qr, start_pos)
            q_raw = o.lin_fq8(qr, self.w["q_b"]) if q is None else qr             # qr stands in when q is ready (never read)
            kv_pre = None
        comp_res = comp_pre
        if ced_full is not None and self.compress_ratio:
            comp_res = self._compress_part_ced(ced_full[0], x, qr, ced_full[1], start_pos, cache)
        out, comp_res = self._step(x, qr, q_raw, kv_pre, cache, defer_out, comp_res, idx_pre=idx_pre, comp_kv_pre=comp_kv_pre)
        if out is not None:
            return out
        if q is None:
            q = self._q_rope(q_raw, start_pos, batch, seqlen)
        window_kv = self._window_part(x, start_pos, cache, kv_pre=kv_pre)
        pool = idxs = None
        if self.compress_ratio:
            pool, idxs = comp_res if comp_res is not None else self._compress_part(x, qr, start_pos, cache, idx_pre=idx_pre, comp_kv_pre=comp_kv_pre)
        out = self._attend(q, window_kv, pool, idxs, start_pos, cache, defer_out)
        return self._finish(out, start_pos, batch, seqlen, defer_out)


# ------------------------------------------------------------------ block entry
class DsaBlock:
    """`attn_mla_dsa` of one sequence; `dsa_ops` = the table, `dsa_layer` = the DsaLayer class of the backend."""
    dsa_ops = None
    dsa_layer = DsaLayer

    def attn_mla_dsa(self, x, pos, **kw):
        y = self._attn_mla_dsa(x, pos, **kw)
        st = kw.get("state")
        if st is not None and st.layer == st.cache.n_layers - 1:      # last layer of the pass: its consumers have all run
            st.cache.reset_handoff()
        return y

    def _ensure_attn(self, st, kw: dict) -> None:
        if st.attn is None:
            st.attn = self.dsa_layer(self.dsa_ops, st.spec["mla_dsa"], st.layer, {k: kw.get(k) for k in ATTN_KEYS})

    def _attn_mla_dsa(self, x, pos, *, state=None, **kw):
        o, st = self.dsa_ops, state
        self._ensure_attn(st, kw)
        T, cache = x.shape[0], st.cache
        live = (_lent(cache) or {}).get(st.layer)
        if live is not None:                                         # a compiled step: a few rows, past any CED cut; the host moves st.n
            i, group = st.layer, "ckv" in live
            if cache.trace_at is None:                          # one traced position for all layers of the sequence: they share their tables
                cache.trace_at = live["at"]
            cache.offset, cache.window[i] = cache.trace_at, live["win"]
            if group:
                cache.kv_state[i], cache.score_state[i] = live["ckv"], live["csc"]
            y = st.attn(o.half(x)[None], cache).squeeze(0)
            live["win"] = cache.window[i]
            if group:
                live["ckv"], live["csc"] = cache.kv_state[i], cache.score_state[i]
            return o.cast(y, x.dtype)
        lay = CED.plan(st.spec["mla_dsa"]) if o.has_ced else None
        if lay is not None:
            y = self._attn_mla_dsa_ced(st, x, T, cache, lay)
            if y is not None:
                return y
        cache.offset = st.n
        y = st.attn(o.half(x)[None], cache).squeeze(0)               # a view: an integer index is a gather launch on Metal
        st.n += T
        return o.cast(y, x.dtype)

    def _attn_mla_dsa_ced(self, st, x, T, cache, lay):
        """CED prefill routing (cascaded encoder / decoder). None = run the exact path."""
        o = self.dsa_ops
        i = st.layer
        if getattr(self, "_multi_lane", False):          # several lanes in one row block the caller cannot re-slice to a tail per lane
            if i in (0, lay.mid):
                CED.clear(cache)
            return None
        gcut = not getattr(self, "_ced_ragged", False)   # ragged forward: this lane cuts its own segment, no stream-wide cut
        if i < lay.mid:
            if i == 0:
                CED.clear(cache, gcut)                   # a new pass: no cut is live before its midpoint
            return None
        if i == lay.mid:
            CED.clear(cache, gcut)
            tail = CED.tail_rows(lay)
            if T <= tail or getattr(cache, "_ced_off", False):
                return None
            if getattr(self, "_ced_half", False):        # the next chunk rewrites the decoder half: this one ends here
                st.attn.publish_shared(o.half(x)[None], st.n, cache)
                raise CED.HalfRead
            ctx = CED.start(cache, T, st.n, tail, gcut)
            xf = o.half(x)[None]
            y = self._run_cut(st, cache, ctx.s_t, xf[:, -tail:], ced_full=(xf, ctx.s0))
            st.n += T
            return o.cast(y, x.dtype)
        ctx = getattr(cache, "_ced", None)
        if ctx is None or T != ctx.tail:
            return None
        if st.n != ctx.s0:
            raise RuntimeError(f"CED: layer {i} at position {st.n}, the chunk started at {ctx.s0}")
        y = self._run_cut(st, cache, ctx.s_t, o.half(x)[None])
        st.n += ctx.n
        return o.cast(y, x.dtype)

    @staticmethod
    def _run_cut(st, cache, offset, rows, **kw):
        cache.offset = offset
        cache._ced_nohist = True
        try:
            return st.attn(rows, cache, **kw).squeeze(0)
        finally:
            cache._ced_nohist = False

    # -------------------------------------------------- batched sessions
    def _project_rows(self, a, x3):
        """(qr, q_raw, kv) of the rows [1, N, D]: the row-wise projections read their weights once for all sessions"""
        o = self.dsa_ops
        qr = o.rms(o.lin_fq8(x3, a.w["q_a"]), a.w["q_a_norm"], a.eps)
        return qr, o.lin_fq8(qr, a.w["q_b"]), o.rms(o.lin_fq8(x3, a.w["kv"]), a.w["kv_a_norm"], a.eps)

    def _index_rows(self, a, qr, x3, N: int):
        o = self.dsa_ops
        return o.lin_fq8(qr, a.w["indexer_q_b"]).reshape(1, N, a.idx_n_heads, a.idx_head_dim), o.lin(x3, a.w["indexer_proj"]) * a.idx_scale

    @staticmethod
    def _comp_rows(a, x3):
        return a.compressor_inputs(x3) if a.compress_ratio and a.is_kv_source else None

    def _finish_rows(self, states, outs, x):
        """rows [N, D]: deferred rows share one o_a / o_b launch; a session off that path already holds its final row"""
        o = self.dsa_ops
        if all(isinstance(r, Deferred) for r in outs):
            y = out_proj(o, states[0].attn.w, o.concat([r.out for r in outs], 2)).squeeze(0)
        else:
            y = o.concat([(out_proj(o, st.attn.w, r.out) if isinstance(r, Deferred) else r).squeeze(0) for st, r in zip(states, outs)], 0)
        return o.cast(y, x.dtype)

    def attn_mla_dsa_batch(self, x, pos, *, states, rows: int = 1, **kw):
        """graph/batch.run_batch hook: N sessions x `rows` rows, row-stacked. None = not applicable (the caller loops over the sessions)."""
        y = self._attn_mla_dsa_batch(x, pos, states=states, rows=rows, **kw) if len(states) > 1 else None
        if y is not None:
            for st in states:
                if st.layer == st.cache.n_layers - 1:
                    st.cache.reset_handoff()
        return y

    join_min = 0                     # one-row sessions from which their index projections and attention rows are joined

    def _batch_ok(self, states, x, rows: int) -> bool:
        """hook: these sessions' rows may share their projections"""
        return True

    def _groups(self, n: int) -> list:
        """hook: [(first, end)] sessions of one projection launch (one-row sessions)"""
        return [(0, n)]

    def _attn_mla_dsa_batch(self, x, pos, *, states, rows: int = 1, **kw):
        o = self.dsa_ops
        if rows > 1 and o.exact_rows() or x.shape[0] != len(states) * rows or any(_lent(st.cache) for st in states):
            return None
        for st in states:
            self._ensure_attn(st, kw)
        xh, i = o.half(x), states[0].layer
        if not self._batch_ok(states, xh, rows):
            return None
        lay = CED.plan(states[0].spec["mla_dsa"]) if o.has_ced else None
        if lay is not None:
            if i == lay.mid and rows > CED.tail_rows(lay) or i > lay.mid and any(getattr(st.cache, "_ced", None) is not None for st in states):
                return None
            if i == 0 or i == lay.mid:
                for st in states:
                    CED.clear(st.cache)
        ys = [self._session_rows(x[a * rows:b * rows], xh[a * rows:b * rows], states[a:b], rows)
              for a, b in (self._groups(len(states)) if rows == 1 else [(0, len(states))])]
        return ys[0] if len(ys) == 1 else o.concat(ys, 0)

    def _session_rows(self, x, xh, states, rows: int):
        """the row-wise projections run once over the rows of all sessions, the stateful cache part per session; one-row sessions that take the
        one-launch attention share it, the others run the layer body"""
        o, a0, N = self.dsa_ops, states[0].attn, len(states)
        x3 = xh[None]                                                             # the rows read as one sequence by the row-wise projections
        proj, idx = self._project_rows(a0, x3), None
        joins = rows == 1 and N >= self.join_min
        shares = joins or rows > 1 and o.joins_rows                      # these sessions' attention rows take one launch
        if a0.compress_ratio and a0.is_index_source and (joins or rows > 1) and not all(
                short_index(*st.attn.index_shape(st.cache, st.n, rows)) for st in states):
            idx = self._index_rows(a0, proj[0], x3, N * rows)
        comp = self._comp_rows(a0, x3)
        outs, joined = [None] * N, []

        def alone(k, st, comp_pre=None, **pre):
            outs[k] = st.attn(x3[:, k * rows:(k + 1) * rows], st.cache, pre=slice_rows(proj, k * rows, (k + 1) * rows), defer_out=True,
                              comp_pre=comp_pre, **pre)

        for k, st in enumerate(states):
            lo, hi = k * rows, (k + 1) * rows
            st.cache.offset = st.n
            st.n += rows
            pre, got, comp_res = dict(idx_pre=slice_rows(idx, lo, hi), comp_kv_pre=slice_rows(comp, lo, hi)), None, None
            if shares and o.step_max_ids:
                got, comp_res = st.attn.step_inputs(x3[:, lo:hi], proj[0][:, lo:hi], proj[1][:, lo:hi], st.cache, None, join=True, **pre)
            if got is None:
                alone(k, st, comp_res, **pre)
            else:
                joined.append(JoinedRow(k, st, *got))
        waiting = [r for r in joined if isinstance(r.ids, WaitingRow)]
        if waiting:
            score_waiting(o, [r.ids for r in waiting])
            for r in waiting:
                r.ids = r.ids.ids
        if len(joined) == 1 or len({int(r.ids.shape[-1]) for r in joined}) > 1:       # one row, or lists of different lengths
            for r in joined:
                alone(r.place, r.st, (r.pool, r.ids))
        elif joined:
            out = attend_joined(o, a0, joined, proj[1], proj[2], rows)
            if len(joined) == N:
                outs = [Deferred(regroup(o, out, N * rows, a0.o_groups))]
            else:
                for i, r in enumerate(joined):
                    outs[r.place] = Deferred(regroup(o, out[i] if rows == 1 else out[i * rows:(i + 1) * rows], rows, a0.o_groups))
        return self._finish_rows(states, outs, x)
