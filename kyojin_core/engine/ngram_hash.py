# SPDX-License-Identifier: MIT
"""Backend-neutral pure-NumPy n-gram hashing and prefetch helpers for Engram and PLE blocks.

Zero torch / mlx imports."""
from __future__ import annotations

from typing import Any

import numpy as np


_U64_MASK = (1 << 64) - 1


def _engram_hash_core(
    full: np.ndarray,
    n_prev: int,
    t_cnt: int,
    tm: np.ndarray,
    pad: int,
    *,
    ngram: int,
    heads: int,
    mult: Any,
    primes: Any,
    offs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy rolling XOR n-gram hash returning `(ids [T, (ngram - 1) * heads], dead_cur [T])`."""
    tm_len = int(tm.shape[0])
    oob = (full < 0) | (full >= tm_len)
    comp = np.where(oob, -1, tm[np.clip(full, 0, tm_len - 1)])
    dead_cur = comp[n_prev:] == -1
    ng = int(ngram)
    nh = int(heads)
    n_cols = (ng - 1) * nh
    ids = np.empty((t_cnt, n_cols), dtype=np.int64)
    mu = [np.uint64(int(m) & _U64_MASK) for m in mult]
    pr_arr = np.asarray([int(p) & _U64_MASK for p in primes], dtype=np.uint64)
    of_arr = np.asarray([int(o) for o in offs], dtype=np.int64)
    tk0 = np.where(dead_cur, pad, comp[n_prev:]).astype(np.uint64)
    rolling = tk0 * mu[0]
    idx_base = np.arange(n_prev, n_prev + t_cnt, dtype=np.int64)
    for o in range(1, ng):
        pos_o = idx_base - o
        valid_o = pos_o >= 0
        c_o = np.where(valid_o, comp[np.maximum(pos_o, 0)], -1)
        tk_o = np.where(c_o == -1, pad, c_o).astype(np.uint64)
        rolling = np.bitwise_xor(rolling, tk_o * mu[o])
        c0 = (o - 1) * nh
        ids[:, c0:c0 + nh] = (rolling[:, None] % pr_arr[None, c0:c0 + nh]).astype(np.int64) + of_arr[None, c0:c0 + nh]
    return ids, dead_cur


ENGRAM_HP = ("ngram", "heads", "mult", "primes", "offs", "token_map", "pad_id")


def engram_peek_ids(state: Any, chunks: Any, hp: dict[str, Any]) -> list[np.ndarray]:
    """Row ids of each upcoming token chunk, in order, for a read-ahead: `state` is read, never advanced."""
    tmp = {k: state[k] for k in ("toks", "tokens", "_tm_np", "_tm_id") if k in state} if state else {}
    kw = {k: hp[k] for k in ENGRAM_HP}
    return [engram_compute_ids(ch, tmp, **kw)[0] for ch in chunks]


def engram_compute_ids(
    tok_in: Any,
    state: dict[str, Any],
    *,
    ngram: int,
    heads: int,
    mult: Any,
    primes: Any,
    offs: Any,
    token_map: Any,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute hashed Engram row ids `[T, (ngram - 1) * heads]` and float32 validity mask `[T, 1]` over dict `state`."""
    ctx_len = int(ngram) - 1
    tm_np = state.get("_tm_np")
    if tm_np is None or state.get("_tm_id") != id(token_map):
        tm_np = np.asarray(token_map, dtype=np.int64)
        state["_tm_np"] = tm_np
        state["_tm_id"] = id(token_map)
    pad = int(tm_np[int(pad_id)])
    if "toks" in state:
        prev = state["toks"]
    elif "tokens" in state:
        prev = np.asarray(state["tokens"][-ctx_len:], dtype=np.int64) if ctx_len > 0 else np.empty(0, dtype=np.int64)
    else:
        prev = np.empty(0, dtype=np.int64)
    tok_arr = np.asarray(tok_in, dtype=np.int64).reshape(-1)
    hist = np.concatenate([prev, tok_arr]) if prev.size else tok_arr
    state["toks"] = hist[-ctx_len:].copy() if ctx_len > 0 else np.empty(0, dtype=np.int64)
    state["_hist"] = hist  # prev + this pass: lets EngramStatic.rewind keep the first rows of a verify pass
    ids_out, dead = _engram_hash_core(
        hist, int(prev.size), int(tok_arr.size), tm_np, pad,
        ngram=ngram, heads=heads, mult=mult, primes=primes, offs=offs,
    )
    valid_out = (~dead).astype(np.float32)[:, None]
    return ids_out, valid_out


def ple_ids_np(
    hist: np.ndarray,
    T: int,
    *,
    ngram_size: int,
    heads_per_ngram: int,
    eos: int,
    mult: np.ndarray,
    sizes: np.ndarray,
    offs: np.ndarray,
) -> np.ndarray:
    """Global row ids `[..., T, (ngram_size - 1) * heads_per_ngram]` for the last `T` tokens of `hist` [..., L] (one history or a table of them).
    N-grams reset at `eos`, xor of `token * multiplier`, modulo per-head vocab, plus head offset."""
    L = hist.shape[-1]
    pos = np.arange(L, dtype=np.int64)
    prev = np.full(hist.shape, -1, dtype=np.int64)
    np.maximum.accumulate(np.where(hist == eos, pos, -1)[..., :-1], axis=-1, out=prev[..., 1:])
    seg = pos - (prev + 1)
    sh = [hist]
    for k in range(1, int(ngram_size)):
        sh.append(np.where((seg >= k) & (pos - k >= 0), hist[..., np.maximum(pos - k, 0)], eos))
    blocks, mixed = [], sh[0] * mult[0]
    for ng in range(2, int(ngram_size) + 1):
        a = (ng - 2) * int(heads_per_ngram)
        b = a + int(heads_per_ngram)
        mixed = np.bitwise_xor(mixed, sh[ng - 1] * mult[ng - 1])
        blocks.append(mixed[..., -T:, None] % sizes[a:b] + offs[a:b])
    return np.concatenate(blocks, -1)


PLE_HP = ("ngram_size", "heads_per_ngram", "eos", "mult", "sizes", "offs")


def _ple_move(state: Any, tok: Any, hp: dict[str, Any]) -> tuple[np.ndarray, int]:
    """THE token history of a PLE state on every backend (`toks`: host tail, `ntok`: rows read), moved past the new tokens -> (the context rows then `tok`, len(tok))"""
    from kyojin_core.graph.hc_swa_ops import ple_tail
    hist, toks = ple_tail(state.get("toks"), tok, int(hp["ngram_size"]) - 1, hp["eos"])
    T = hist.size - (int(hp["ngram_size"]) - 1)
    state["toks"], state["ntok"] = toks, int(state.get("ntok", 0)) + T
    return hist, T


def ple_advance(state: Any, tok: Any, hp: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """a PLE state moved past `tok` -> (the row ids of its tokens [T, n_heads], the hashed history = the context rows then `tok`)"""
    hist, T = _ple_move(state, tok, hp)
    return ple_ids_np(hist, T, **{k: hp[k] for k in PLE_HP}), hist


def ple_advance_many(states: list, toks: list, hp: dict[str, Any]) -> np.ndarray:
    """ple_advance of N states of one `hp`, as many tokens each, hashed at once -> row ids [N, T, n_heads]"""
    hists, Ts = zip(*[_ple_move(st, t, hp) for st, t in zip(states, toks)])
    return ple_ids_np(np.stack(hists), Ts[0], **{k: hp[k] for k in PLE_HP})


def ple_drop(state: Any, snap: Any, keep: int) -> int | None:
    """rows a rewind to `keep` rows past `snap` takes off the token tail; None = the tail does not hold that point"""
    if "ntok" not in state or "ntok" not in snap:
        return None
    drop = int(state["ntok"]) - (int(snap["ntok"]) + int(keep))
    return drop if 0 <= drop <= len(state["toks"]) else None


def ple_cut(state: Any, drop: int) -> None:
    if drop:
        state["toks"], state["ntok"] = state["toks"][:len(state["toks"]) - drop].copy(), int(state["ntok"]) - drop


def ple_peek_ids(state: Any, chunks: Any, hp: dict[str, Any]) -> list[np.ndarray]:
    """Flat row ids of each upcoming token chunk, in order, for a read-ahead: what the PLE block will ask for; `state` is read, never advanced."""
    tmp = {"toks": state.get("toks")} if state else {}
    return [ple_advance(tmp, ch, hp)[0].reshape(-1) for ch in chunks]
