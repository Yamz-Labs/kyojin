# SPDX-License-Identifier: MIT
"""DS4.1 Engram row mapping (numpy only, mlx is not needed here). The rows themselves are read by `weights.rowtable.SsdRowTable`.

Every token position reads the 24 rows (3 n-gram sizes x 8 heads) of each Engram layer; the row ids depend only on the token ids:
    compressed = token_map[token]          (tokens that normalise alike share an id; 99092 ids)
    window     = compressed ids at pos, pos-1, pos-2, pos-3 (pad id before the start)
    hash_n     = (xor of window[k] * mult[layer][k], k <= n)  %  prime[layer][n-1][head]   + offset of that (n, head) bucket range
`RowMap` is a numpy copy of that arithmetic."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------------------------------------------------- config + hashing
DEAD = -1          # history entry of the `cut` token: no n-gram spans it (compressed ids are >= 0)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def _next_prime(start: int, seen: set) -> int:
    c = start + 1
    while not _is_prime(c) or c in seen:
        c += 1
    return c


@dataclass(frozen=True)
class EngramSpec:
    layer_ids: tuple
    num_embeddings: tuple
    max_ngram_size: int
    vocab_size: int
    n_heads: int
    head_dim: int
    pad_token_id: int
    compressed_vocab_size: int

    @classmethod
    def from_config(cls, cfg: dict) -> "EngramSpec | None":
        """cfg: the pack config.json (or its text_config). None when the model has no Engram layer."""
        t = cfg.get("text_config", cfg)
        if not t.get("engram_layer_ids"):
            return None
        return cls(tuple(t["engram_layer_ids"]), tuple(t["engram_num_embeddings"]), int(t["engram_max_ngram_size"]), int(t["engram_vocab_size"]),
                   int(t["engram_n_heads"]), int(t["engram_head_dim"]), int(t["engram_pad_token_id"]), int(t["engram_compressed_vocab_size"]))

    @property
    def n_cols(self) -> int:
        return (self.max_ngram_size - 1) * self.n_heads

    def primes(self) -> list:
        """[layer][ngram size - 2][head]: one run of primes above vocab_size per (layer, ngram), never reused (as the reference)."""
        out, seen = [], set()
        for _ in self.layer_ids:
            per = []
            for _ in range(self.max_ngram_size - 1):
                cur, sizes = self.vocab_size - 1, []
                for _ in range(self.n_heads):
                    cur = _next_prime(cur, seen)
                    seen.add(cur)
                    sizes.append(cur)
                per.append(sizes)
            out.append(per)
        return out

    def multipliers(self) -> np.ndarray:
        """[layer, max_ngram] odd int64 (numpy PCG64 stream seeded 10007 * layer id), bounded so token * multiplier fits int64."""
        bound = max(1, (np.iinfo(np.int64).max // self.compressed_vocab_size) // 2)
        rows = [np.random.default_rng(10007 * lid).integers(low=0, high=bound, size=(self.max_ngram_size,), dtype=np.int64) * 2 + 1 for lid in self.layer_ids]
        return np.stack(rows)


class RowMap:
    """Token ids -> Engram table rows [positions, n_layers, n_cols] int64 (same values as mlx-vlm NgramHashState and the box NgramHasher).
    `history` carries the compressed ids of the earlier positions between calls (prefill chunks, decode steps).
    `cut`: the token id look-back ends at (the image placeholder, graph.spec.ImageRule.cut): from it on an n-gram reads the pad id."""

    cut = None                                                # class default: a RowMap restored from a checkpoint written without it

    def __init__(self, spec: EngramSpec, token_map, cut: int | None = None):
        self.spec, self.cut = spec, cut
        self.token_map = np.asarray(token_map, dtype=np.int64)
        assert int(self.token_map.max()) + 1 == spec.compressed_vocab_size, (int(self.token_map.max()) + 1, spec.compressed_vocab_size)
        self.pad = int(self.token_map[spec.pad_token_id])
        pr = spec.primes()
        self.primes = np.array(pr, dtype=np.int64)                                    # [nl, ng-1, nh]
        flat = [[p for per in layer for p in per] for layer in pr]
        self.offsets = np.array([np.concatenate([[0], np.cumsum(f[:-1])]) for f in flat], dtype=np.int64)    # [nl, n_cols]
        self.mult = spec.multipliers()                                               # [nl, ng]
        self.history = np.zeros(0, dtype=np.int64)

    def reset(self) -> None:
        self.history = np.zeros(0, dtype=np.int64)

    def compress(self, token_ids) -> np.ndarray:
        """token ids -> their `history` entries"""
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        out = self.token_map[ids]
        return out if self.cut is None else np.where(ids == self.cut, DEAD, out)

    def peek(self, token_ids) -> np.ndarray:
        """Rows `__call__` would return for `token_ids`, without advancing the history (read-ahead of the next prefill chunk)."""
        keep = self.history
        try:
            return self(token_ids)
        finally:
            self.history = keep

    def __call__(self, token_ids, start_pos: int | None = None) -> np.ndarray:
        """Rows for the positions of `token_ids` (1-D, appended to the history; `start_pos` must equal the history length when given)."""
        if start_pos is not None:
            assert start_pos == len(self.history), (start_pos, len(self.history))
        start = len(self.history)
        self.history = np.concatenate([self.history, self.compress(token_ids)])
        pos = np.arange(start, len(self.history))
        ng = self.spec.max_ngram_size
        toks, dead = [], np.zeros(pos.shape, dtype=bool)
        for s in range(ng):
            t = self.history[np.maximum(pos - s, 0)]
            dead |= (pos - s < 0) | (t == DEAD)                                       # past the start or the cut: pad from here back
            toks.append(np.where(dead, self.pad, t))
        toks = np.stack(toks, axis=-1)                                                # [L, ng]
        prod = toks[:, None, :] * self.mult[None]                                     # [L, nl, ng], no overflow by construction
        rolling, hashes = prod[..., 0], []
        for i in range(1, ng):
            rolling = np.bitwise_xor(rolling, prod[..., i])
            hashes.append(rolling[..., None] % self.primes[:, i - 1][None])
        return np.concatenate(hashes, axis=-1) + self.offsets[None]


# ----------------------------------------------------------------------------------------------------------------- merged index
