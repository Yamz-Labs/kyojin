# SPDX-License-Identifier: MIT
"""Two-pass GQA attention over a fixed-shape KV store (one decode row over the first n keys, block-sparse rows, token-gathered prompt rows),
written once: routing, threadgroup geometry, argument checks and row chunking. A backend passes `kit`: o (OpTable), contiguous(x) and
two_pass(kind, inputs, template, Hk, ty, groups, nb, Q, D, dtype) (its kernels), plus its device table."""
from __future__ import annotations

import math

from kyojin_core.kv.dense_plan import bind, floats


HEAD_DIMS = (64, 128, 256)


def group_ok(H: int, K: int, D: int, tg_bytes: int, hpt: int = 1) -> bool:
    """a whole number of query heads per kv head, itself a whole number of `hpt`, whose partials fit the threadgroup memory"""
    return K > 0 and H % K == 0 and H // K % hpt == 0 and H // K * (D + 2) * 4 <= tg_bytes


def store_ok(o, q, k, v, tg_bytes: int) -> bool:
    """what every route reads: q [B, Hq, T, D], k / v [B or 1, Hk, S, D] of the same float dtype and head dim, a whole number of query heads
    per kv head whose partials fit the threadgroup memory"""
    d = bind(".HTD .KSD ..SD", q, k, v)
    return d is not None and group_ok(d["H"], d["K"], d["D"], tg_bytes) and floats(q, k, v)


def rows_ok(o, q, k, v, tg_bytes: int, hpt: int) -> bool:
    """a prompt chunk (T >= 2) of one sequence over one shared store, head dim 64 / 128 / 256, a whole group of `hpt` query heads"""
    return (store_ok(o, q, k, v, tg_bytes) and q.shape[0] == k.shape[0] == v.shape[0] == 1 and q.shape[2] >= 2
            and q.shape[3] in HEAD_DIMS and (q.shape[1] // k.shape[1]) % hpt == 0)


def decode_ok(o, q, k, v, tg_bytes: int, min_keys: int) -> bool:
    """one query row, head dim 64 / 128 / 256, a buffer of min_keys keys at least"""
    return (store_ok(o, q, k, v, tg_bytes) and q.shape[2] == 1 and q.shape[3] in HEAD_DIMS and k.shape[2] >= min_keys
            and k.shape[0] == v.shape[0] == q.shape[0])


def block_rows_worth(q, k, allow, min_keys: int) -> bool:
    """a block-top-k rows descriptor the gathered kernel takes: the dense context much wider (8x) than the selected key budget (K blocks * r
    keys); an 8K context (S ~ 8.1K, budget 2048) is still faster dense"""
    if k.shape[2] < min_keys:
        return False
    T, S = q.shape[2], k.shape[2]
    top = getattr(allow, "top_b", None)
    if top is None or allow.S is None or allow.S < 8 * int(top.shape[1]) * int(allow.r):
        return False
    return top.ndim == 2 and top.shape[0] == T and 1 <= allow.r <= 64 and allow.S == S


def heads_per_group(G: int, D: int, hpt: int, tg_bytes: int) -> int:
    """query heads per simdgroup: a divisor of the group whose partial exchange fits the threadgroup memory"""
    while hpt > 1 and (G % hpt or G * hpt * (D + 2) * 4 > tg_bytes):
        hpt -= 1
    return hpt


def key_blocks(groups: int, target: int, lo: int, hi: int) -> int:
    """key blocks of pass 1: about `target` over the `groups` = B * Hk * G query heads, a power of two in [lo, hi]"""
    return int(min(hi, max(lo, 2 ** round(math.log2(target / max(1, groups))))))


def row_param(o, x, B: int):
    """[B] int32 row metadata from a scalar / [1] / [B] array or python int."""
    a = (x if o.is_tensor(x) else o.asarray([x], "int32")).reshape(-1)
    a = o.cast(a, "int32")
    if a.shape[0] == 1 and B != 1:
        a = o.concat([a] * B, 0)
    if a.shape[0] != B:
        raise ValueError(f"sdpa_blocks: row metadata has {a.shape[0]} values for {B} rows")
    return a


def _int32(kit, x):
    return kit.contiguous(kit.o.cast(x, "int32"))


def row_chunks(kit, q, row_chunk: int, nb: int, inputs, ty: int, template, Hk: int, kind: str):
    """A prompt chunk q [1, Hq, T, D] through two_pass `row_chunk` query rows at a time (partials <= 64 MB); inputs(a, tc) = the kernel's inputs
    after q for rows [a, a + tc). -> [1, Hq, T, D]"""
    _, Hq, T, D = q.shape
    qr = kit.contiguous(q.squeeze(0).swapaxes(0, 1))              # [T, Hq, D]
    row_chunk = max(1, min(int(row_chunk), (64 << 20) // max(1, Hq * nb * D * 4)))
    outs = []
    for a in range(0, T, row_chunk):
        tc = min(row_chunk, T - a)
        qc = kit.contiguous(qr[a:a + tc].reshape(tc, Hq, 1, D))
        out = kit.two_pass(kind, [qc] + inputs(a, tc), template, Hk, ty, ty * tc, nb, tc * Hq, D, q.dtype)
        outs.append(out.reshape(tc, Hq, D))
    out = outs[0] if len(outs) == 1 else kit.o.concat(outs, 0)
    return out.swapaxes(0, 1)[None]


def row_pass(kit, kind: str, q, inputs, extra, Hk: int, nb: int, hpt: int, **merge):
    """one query row per batch entry q [B, Hq, 1, D] through the launch pair `kind` (inputs after q, `extra` template constants, `merge` options of the
    second pass) -> [B, Hq, 1, D]"""
    B, Hq, _, D = q.shape
    G = Hq // Hk
    out = kit.two_pass(kind, [kit.contiguous(q), *inputs], [("D", D), ("G", G), ("HPT", hpt), ("NB", nb), ("HK", Hk), *extra, ("T_", q.dtype)],
                       Hk, G, G * B, nb, B * Hq, D, q.dtype, **merge)
    return out.reshape(B, Hq, 1, D)


def decode(kit, q, k, v, scale: float, n, nb: int, hpt: int, window: int = 0, **merge):
    """softmax(q K[:n]^T * scale) V[:n] for q [B, Hq, 1, D], k / v [B, Hk, S, D], n an int32 array of one element (1 <= n <= S); window > 0: the last `window` of
    those keys, the only ones read"""
    o = kit.o
    return row_pass(kit, "p1", q, [k, v, o.cast(n.reshape(1), "int32"), o.asarray([scale], "float32")], [("WIN", int(window))], k.shape[1], nb, hpt, **merge)


def sessions(kit, q, ks: list, vs: list, scale: float, nb: int, hpt: int, *, lens=None, window: int = 0, blk_ids=None, meta=None, block_size: int = 0):
    """`decode` / `decode_blocks` over S stores [1, Hk, CAP, D] of one shape and dtype in one launch pair (`kit.slots` stores bound, the unused slots repeat
    the first): q [S, Hq, 1, D], and lens [S] live key counts (window > 0: each row reads the last `window` of them), or blk_ids [S, B_sel] + meta [S, 3] = (S_MAX, cc, qe) per row. Row i has the bits of the
    one-store call on ks[i] for the same nb / hpt."""
    S, k0, o = len(ks), ks[0], kit.o
    if not (1 <= S <= kit.slots and len(vs) == S and k0.shape[0] == 1 and all(a.shape == k0.shape and a.dtype == k0.dtype == q.dtype for a in (*ks, *vs))
            and bind("SHTD .KCD", q, k0, S=S, T=1) and q.shape[1] % k0.shape[1] == 0):
        raise ValueError(f"sessions: q [S, Hq, 1, D] and 1..{kit.slots} stores [1, Hk, CAP, D] of its dtype and one shape")
    stores, sc = [a for x in (ks, vs) for a in (*x, *[x[0]] * (kit.slots - S))], o.asarray([scale], "float32")
    cap = ("CAP", k0.shape[2])
    if blk_ids is None:
        return row_pass(kit, "p1_len", q, [*stores, o.cast(lens.reshape(S), "int32"), sc], [cap, ("WIN", int(window))], k0.shape[1], nb, hpt)
    if not bind("SB SM", blk_ids, meta, S=S, M=3) or blk_ids.shape[1] < 1:
        raise ValueError("sessions: blk_ids [S, B_sel >= 1] and meta [S, 3]")
    return row_pass(kit, "p1_blk", q, [*stores, _int32(kit, blk_ids), _int32(kit, meta), sc],
                    [cap, ("BSEL", int(blk_ids.shape[1])), ("R", int(block_size))], k0.shape[1], nb, hpt)


def decode_blocks(kit, q, k, v, scale: float, blk_ids, cc, qe, block_size: int, nb: int, hpt: int):
    """Block-sparse decode attention for one query row (or B rows sharing one K/V store when the K/V batch is 1): attends to `blk_ids` (B_sel
    blocks of `block_size` keys) + tail [cc * block_size, qe), or all [0, qe) when cc <= B_sel. Same values as masked SDPA over the expanded
    dense bool mask up to fp32 accumulation order."""
    B, _, T, _ = q.shape
    if T != 1:
        raise ValueError("sdpa_blocks: one query row per batch entry; use sdpa_blocks_rows for a prompt chunk")
    o = kit.o
    blk_ids = _int32(kit, blk_ids.reshape(-1))
    bsel = int(blk_ids.shape[0]) // B
    cc, qe = row_param(o, cc, B), row_param(o, qe, B)
    kshare = 1 if (k.shape[0] == 1 and B != 1) else 0
    if k.shape[0] not in (1, B) or v.shape[0] not in (1, B):
        raise ValueError(f"sdpa_blocks: K/V batch {k.shape[0]}/{v.shape[0]} does not match q batch {B}")
    return row_pass(kit, "p1_blk", q, [k, v, blk_ids, cc, qe, o.asarray([scale], "float32")],
                    [("BSEL", bsel), ("R", int(block_size)), ("KSHARE", kshare)], k.shape[1], nb, hpt)


def prefill_blocks(kit, q, k, v, scale: float, blk_ids, cc, qe, block_size: int, nb: int, hpt: int, row_chunk: int):
    """Gathered block-top-k prefill over one shared store: q [1, Hq, T, D], k / v [1, Hk, S, D], blk_ids [T, B_sel] block ids per query row,
    cc / qe [T] completed-block count and position + 1. Rows with cc <= B_sel attend [0, qe); the others attend the B_sel selected blocks and
    the tail [cc * block_size, qe)."""
    B, _, T, D = q.shape
    if B != 1 or q.ndim != 4 or k.shape[0] != 1 or v.shape[0] != 1:
        raise ValueError("sdpa_blocks_rows: q [1, Hq, T, D] and one shared K/V [1, Hk, S, D]")
    Hk, o = k.shape[1], kit.o
    G = q.shape[1] // Hk
    blk_ids = _int32(kit, blk_ids)
    if blk_ids.ndim != 2 or blk_ids.shape[0] != T:
        raise ValueError(f"sdpa_blocks_rows: blk_ids must be [T, B_sel], got {blk_ids.shape}")
    bsel = int(blk_ids.shape[1])
    cc, qe, sc = row_param(o, cc, T), row_param(o, qe, T), o.asarray([scale], "float32")

    def inputs(a, tc):
        return [k, v, kit.contiguous(blk_ids[a:a + tc].reshape(-1)), cc[a:a + tc], qe[a:a + tc], sc]

    return row_chunks(kit, q, row_chunk, nb, inputs, G,
                      [("D", D), ("G", G), ("HPT", hpt), ("NB", nb), ("HK", Hk), ("BSEL", bsel), ("R", int(block_size)), ("T_", q.dtype), ("KSHARE", 1)], Hk, "p1_blk")


def prefill_tokens(kit, q, k, v, scale: float, idx, ok, nb: int, hpt: int, row_chunk: int):
    """Token-gathered prefill over one shared store: idx [T, K] int32 key ids per query row, ok [T, K] bool (the key is visible). Each row reads
    its K keys in place; same pass-1 / pass-2 math and key order as the framework's 2-pass vector kernel. -> [1, Hq, T, D]"""
    _, Hq, _, D = q.shape
    Hk, o = k.shape[1], kit.o
    G = Hq // Hk
    while G % hpt:
        hpt -= 1
    ids = _int32(kit, idx)
    okm = kit.contiguous(o.cast(ok, "uint8"))
    ksel = int(ids.shape[1])
    sc = o.asarray([scale], "float32")

    def inputs(a, tc):
        return [k, v, kit.contiguous(ids[a:a + tc].reshape(-1)), kit.contiguous(okm[a:a + tc].reshape(-1)), sc]

    return row_chunks(kit, q, row_chunk, nb, inputs, G // hpt,
                      [("D", D), ("G", G), ("HPT", hpt), ("NB", nb), ("HK", Hk), ("KSEL", ksel), ("T_", q.dtype)], Hk, "p1_tok")


class Routes:
    """The routes over a backend's two-pass kernels: `kit` (o, contiguous, two_pass) and `dev`, its device table, read at call time (ENABLE,
    HPT, TOK_BLOCKS, SIMD_TARGET, NB_MIN, NB_MAX, MIN_KEYS, _TG_BYTES)."""

    def __init__(self, kit, dev):
        self.kit, self.dev = kit, dev

    def hpt(self, G: int, D: int, hpt: int | None = None) -> int:
        """twice the table's heads for narrow heads (D <= 64): a K / V row of 128 bytes costs less to read than to visit once per pair of heads"""
        wide = 2 * self.dev.HPT
        return heads_per_group(G, D, hpt or (wide if D <= 64 and G % wide == 0 else self.dev.HPT), self.dev._TG_BYTES)

    def nblocks(self, B: int, Hk: int, G: int) -> int:
        return key_blocks(B * Hk * G, self.dev.SIMD_TARGET, self.dev.NB_MIN, self.dev.NB_MAX)

    def _rows_ok(self, q, k, v) -> bool:
        return self.dev.ENABLE and rows_ok(self.kit.o, q, k, v, self.dev._TG_BYTES, self.dev.HPT)

    def supported(self, q, k, v) -> bool:
        return decode_ok(self.kit.o, q, k, v, self.dev._TG_BYTES, self.dev.MIN_KEYS)

    def routes(self, q, k, v) -> bool:
        """the decode attention of a fixed-shape store takes these kernels: ENABLE, a supported call, an even GQA group (hpt 2; odd groups unmeasured)"""
        return self.dev.ENABLE and self.supported(q, k, v) and (q.shape[1] // k.shape[1]) % self.dev.HPT == 0

    def routes_rows(self, q, k, v, allow) -> bool:
        """prompt-chunk block-sparse attention: rows_ok + block_rows_worth (no TurboQuant / window / sinks)"""
        return self._rows_ok(q, k, v) and block_rows_worth(q, k, allow, self.dev.MIN_KEYS)

    def routes_tokens(self, q, k, v, idx) -> bool:
        """DSA token top-K prompt rows: the shared store (T > 8), idx [T, K] key ids"""
        return self._rows_ok(q, k, v) and idx.ndim == 2 and idx.shape[0] == q.shape[2] and int(idx.shape[1]) >= 1024

    def decode(self, q, k, v, scale: float, n, nb: int | None = None, hpt: int | None = None, window: int = 0, **merge):
        """the stock sdpa over K[:, :, :n] up to the fp32 accumulation order"""
        Hk, G = k.shape[1], q.shape[1] // k.shape[1]
        return decode(self.kit, q, k, v, scale, n, nb or self.nblocks(q.shape[0], Hk, G), self.hpt(G, q.shape[3], hpt), window, **merge)

    def blocks(self, q, k, v, scale: float, blk_ids, cc, qe, block_size: int, nb: int | None = None, hpt: int | None = None):
        Hk, G = k.shape[1], q.shape[1] // k.shape[1]
        return decode_blocks(self.kit, q, k, v, scale, blk_ids, cc, qe, block_size, nb or self.nblocks(q.shape[0], Hk, G), self.hpt(G, q.shape[3], hpt))

    def sessions_ok(self, n_head: int, n_kv: int, head_dim: int) -> bool:
        return self.dev.ENABLE and head_dim in HEAD_DIMS and group_ok(n_head, n_kv, head_dim, self.dev._TG_BYTES, self.dev.HPT)

    def sessions(self, q, ks, vs, scale: float, **rows):
        """the key split of the one-store call (B = 1), so every session keeps its bits"""
        Hk = ks[0].shape[1]
        G = q.shape[1] // Hk
        return sessions(self.kit, q, ks, vs, scale, self.nblocks(1, Hk, G), self.hpt(G, q.shape[3]), **rows)

    def blocks_rows(self, q, k, v, scale: float, blk_ids, cc, qe, block_size: int, nb: int | None = None, hpt: int | None = None,
                    row_chunk: int = 128):
        Hk, G = k.shape[1], q.shape[1] // k.shape[1]
        nb = max(32, int(nb or self.nblocks(min(q.shape[2], row_chunk), Hk, G)))
        return prefill_blocks(self.kit, q, k, v, scale, blk_ids, cc, qe, block_size, nb, self.hpt(G, q.shape[3], hpt), row_chunk)

    def allow_rows(self, q, k, v, allow, scale: float):
        """a prompt chunk under a block-rows descriptor (graph/qsa_allow.BlockRows) through blocks_rows, None when it is not routed"""
        return self.blocks_rows(q, k, v, scale, allow.top_b, allow.cc, allow.q_ends, allow.r) if self.routes_rows(q, k, v, allow) else None

    def tokens_rows(self, q, k, v, scale: float, idx, ok, nb: int | None = None, hpt: int | None = None, row_chunk: int = 128):
        """bit-identical to mx.fast.scaled_dot_product_attention over the gathered K / V for K >= 1024 keys"""
        return prefill_tokens(self.kit, q, k, v, scale, idx, ok, int(nb or self.dev.TOK_BLOCKS), hpt or self.dev.HPT, row_chunk)
