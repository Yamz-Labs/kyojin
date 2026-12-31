# SPDX-License-Identifier: MIT
"""The drafter of a sampled request ranks its candidates with the noise the target will draw with (sampler.Pick.foresee), as far as each is worth
(DraftTrust, learned on the tokens the target drew). It changes which rows are read, never what is emitted."""
from __future__ import annotations

import numpy as np

__all__ = ["foresee", "foreseen", "DraftTrust", "learn"]


def foresee(xp, table, K: int, noise, temp: float, ab):
    """one session's table [S, K + K * K] of select_edges (xp: torch or numpy), re-ranked by the draw the target WILL make. The noise of a text position is fixed
    before any pass reads it (sampler.Pick: the target emits argmax p / noise), so a drafter that knows it need not guess the draw, only p. noise [S, K]: the
    Exp(1) noise of each candidate at its position, temp: the request's temperature, ab: what DraftTrust says each side is worth.
    -> [S, K + K * K + K * K + K]: the re-ranked table, then the drafter's own probabilities and -temp log noise (`learn` reads them; `foreseen` splits).
    Ranks only: what is emitted stays the target's own draw, whatever the tree holds"""
    S, a, b = table.shape[0], float(ab[0]), float(ab[1])
    r = -float(temp) * xp.log(xp.clip(noise, 1e-20, None))
    w = a * xp.log(xp.clip(table[:, K:], 1e-9, None)).reshape(S, K, K) + b * r[:, None]
    w = xp.exp(w - xp.amax(w, -1)[..., None])
    return xp.concatenate([table[:, :K], (w / w.sum(-1)[..., None]).reshape(S, -1), table[:, K:], r], -1)


def foreseen(out, K: int) -> tuple:
    """a table [.., S, width] as it came back -> (the table a tree reads, what `learn` reads | None where nothing was re-ranked)"""
    w = K * (K + 1)
    return (out, None) if out.shape[-1] == w else (out[..., :w], out[..., w:])


class DraftTrust:
    """what a drafter's probability q and the target's noise e are each worth in telling the draw: P(candidate k is drawn) = softmax(a log q_k - b temp log e_k).
    A drafter's law is the target's up to an error, so neither is taken whole; how much of each is learned, one head at a time, from the positions the target
    has drawn: one Newton step each, from a = 1, b = 0.5. It orders the candidates of a draft and nothing else"""
    MEMORY = 2048                  # positions the fit remembers: older ones fade, so it follows the text
    LIMIT = 4.0

    def __init__(self):
        self.ab, self.H, self.n = np.array([1.0, 0.5]), np.eye(2), 0

    def see(self, x, y: int) -> None:
        """x [2, K]: (log q, -temp log e) of the candidates of one position, y: the candidate the target drew"""
        w = self.ab @ x
        p = np.exp(w - w.max())
        p /= p.sum()
        mean = x @ p
        if self.n >= self.MEMORY:                                  # fades towards the identity, never below it
            self.H = np.eye(2) + (self.H - np.eye(2)) * (1 - 1 / self.MEMORY)
        self.H += (x * p) @ x.T - np.outer(mean, mean)
        self.n += 1
        self.ab = np.clip(self.ab + np.linalg.solve(self.H, x[:, y] - mean), 0.0, self.LIMIT)


def learn(trust: DraftTrust, ids, aux, drawn) -> None:
    """ids [S, K] the candidates of a re-ranked draft, aux [S, K * K + K] of `foresee`, drawn: the tokens the target drew from the draft's first position on.
    Each position is read after the candidate drawn before it, and the walk ends at a token no candidate holds"""
    K, x = ids.shape[1], 0
    for d, tok in enumerate(drawn[:len(ids)]):
        hit = np.flatnonzero(ids[d] == int(tok))
        if not len(hit):
            return
        at = np.stack([np.log(np.maximum(aux[d, K * x:K * x + K], 1e-9)), aux[d, K * K:]]).astype(np.float64)
        if not np.isfinite(at).all():
            return
        x = int(hit[0])
        trust.see(at, x)
