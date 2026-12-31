# SPDX-License-Identifier: MIT
"""THE draft tree of every drafter: candidate continuations of one token, flattened to the rows of one verify pass.

A DraftTree IS its row tokens (a list: row 0 = the last emitted token, then the candidates, a parent always before its children), so it travels wherever
a chain [last] + drafts does; `parent` gives each row's parent row, `depth` its distance to row 0. One pass reads the rows under the parent mask
(graph/tree_rows.py), `walk` follows the target's own token from row 0 down, and the rows of that path are the ones the KV keeps
(state_iface.pick_rows, then the rewind of every verify round). Greedy text is the plain text whatever the tree holds: a wrong tree only costs rows.

Sources, any mix of: the drafted chain, a `Lattice` (the candidates of each drafted position, block and MTP heads; a head that scores a token given the
one before it gives every edge), `chains` (whole continuations: the copy index). Rows are chosen by the product of their probabilities, best first. How many
rows a round reads is the policy's choice among `widths`, priced by the measured pass (spec/policy.SpecController.tree_rows). No array library here."""
from __future__ import annotations

import heapq
import math

import numpy as np

from kyojin_core import settings

MAX_ROWS = 32                    # rows of one tree: the device kernels read a row's ancestors as one 32-bit word
WIDTHS = (8, 12, 16, 24, 32)      # the pass widths a tree is cut to: each one is a traced program
TOP = 4                          # candidates a head reports per drafted position
KIDS = 8                         # children of one row that are ranked at all
CHAIN_P = 0.7                    # a drafted token whose drafter gives no probability


def _log(p) -> float:
    return math.log(min(1.0, max(float(p), 1e-9)))


class Lattice:
    """the candidates of every drafted position: ids[d] = the tokens of position d, p[d][a] = their probabilities after candidate a of position d - 1.
    One row in p[d] = the head does not look at the token before (or only knows them after its own chain)."""

    def __init__(self, ids, p):
        self.ids, self.p, self._kids = ids, p, {}

    @staticmethod
    def of(x) -> "Lattice":
        """x: a Lattice, or [(token, probability), ..] per position"""
        return x if isinstance(x, Lattice) else Lattice([[t for t, _ in lev] for lev in x], [[[p for _, p in lev]] for lev in x])

    def __len__(self) -> int:
        return len(self.ids)

    def upto(self, depth: int) -> "Lattice":
        return self if depth >= len(self) else Lattice(self.ids[:depth], self.p[:depth])

    def kids(self, d: int, a: int) -> list:
        """[(log probability, token, rank)] at position d after candidate a of the one before, best first"""
        if d >= len(self):
            return []
        a = a if len(self.p[d]) > 1 else 0
        got = self._kids.get((d, a))
        if got is None:
            row = np.asarray(self.p[d][a], np.float64)
            got = self._kids[d, a] = [(_log(row[k]), int(self.ids[d][k]), int(k)) for k in np.argsort(-row, kind="stable")[:KIDS]]
        return got

    def along(self, toks) -> list:
        """the probability of each token of `toks` after the ones before it (CHAIN_P: not a candidate)"""
        out, a = [], 0
        for d, tok in enumerate(toks):
            hit = next((k for k in self.kids(d, a) if k[1] == tok), None)
            out.append(CHAIN_P if hit is None else math.exp(hit[0]))
            a = 0 if hit is None else hit[2]
        return out

    def chain(self) -> tuple:
        """(tokens, probabilities) of the best next token after each other: what the head drafts"""
        toks, ps, a = [], [], 0
        for d in range(len(self)):
            row = self.p[d][a if len(self.p[d]) > 1 else 0]
            a = int(np.argmax(row))
            toks.append(int(self.ids[d][a]))
            ps.append(float(row[a]))
        return toks, ps


class DraftTree(list):
    """row tokens, `parent` (row 0: -1), `score` (log probability of the path; a pad row: -inf)"""

    def __init__(self, root: int):
        super().__init__([int(root)])
        self.parent, self.score, self.depth = [-1], [0.0], [0]
        self._kid = {}                                       # (parent row, token) -> row

    # ---- building
    def add(self, parent: int, tok: int, score: float) -> int:
        """the row of `tok` under `parent`: a token already there keeps its row and the better score"""
        tok = int(tok)
        r = self._kid.get((parent, tok))
        if r is None:
            r = self._kid[parent, tok] = len(self)
            self.append(tok)
            self.parent.append(parent)
            self.score.append(score)
            self.depth.append(self.depth[parent] + 1)
        elif score > self.score[r]:
            self.score[r] = score
        return r

    def add_chain(self, toks, probs=None) -> list:
        """toks under row 0, one below the other -> their rows"""
        r, s, rows = 0, 0.0, []
        for i, t in enumerate(toks):
            s += _log(1.0 if probs is None else probs[i])
            r = self.add(r, t, s)
            rows.append(r)
        return rows

    def grow(self, lat, n: int) -> list:
        """the n most probable paths of a Lattice, best first -> their scores in that order: rows 0 .. i of a tree grown from its root alone are the
        best tree of i + 1 rows, whatever i"""
        lat, out, heap, order = Lattice.of(lat), [], [], 0

        def push(base, parent, d, kids, k):
            nonlocal order
            if k < len(kids):
                order += 1
                heapq.heappush(heap, (-(base + kids[k][0]), order, base, parent, d, kids, k))
        push(0.0, 0, 0, lat.kids(0, 0), 0)
        while heap and len(out) < n:
            neg, _, base, parent, d, kids, k = heapq.heappop(heap)
            _, tok, rank = kids[k]
            r = self.add(parent, tok, -neg)
            out.append(-neg)
            push(base, parent, d, kids, k + 1)
            if d + 1 < len(lat):
                push(-neg, r, d + 1, lat.kids(d + 1, rank), 0)
        return out

    def cut(self, rows: int, keep=()) -> "DraftTree":
        """the `rows` best rows (row 0 and `keep` always), depth first with the best child first: the likeliest path is then rows 0 .. d, which the KV
        keeps without moving a row"""
        kept = {0, *keep}
        for r in sorted(range(1, len(self)), key=lambda r: (-self.score[r], r)):
            if len(kept) >= rows:
                break
            if self.parent[r] in kept:                       # a path never scores above its prefix, ties keep creation order: the parent came first
                kept.add(r)
        kids = {}
        for r in sorted(kept - {0}):
            kids.setdefault(self.parent[r], []).append(r)
        first = set(keep)
        out, stack = DraftTree(self[0]), [(0, 0)]
        while stack:
            r, under = stack.pop()
            at = out.add(under, self[r], self.score[r]) if r else 0
            for k in sorted(kids.get(r, ()), key=lambda k: (k in first, self.score[k], -k)):     # pushed worst first: the best child is popped next
                stack.append((k, at))
        return out

    def pad(self, rows: int) -> "DraftTree":
        """up to `rows` rows (one traced program per width): a pad row repeats row 0 below it and is never walked"""
        while len(self) < rows:
            self.append(self[0])
            self.parent.append(0)
            self.score.append(float("-inf"))
            self.depth.append(1)
        return self

    # ---- reading
    @property
    def linear(self) -> bool:
        """one text: a chain needs no parent mask"""
        return self.parent == list(range(-1, len(self) - 1))

    @property
    def drafted(self) -> int:
        """candidate rows (pads excluded)"""
        return sum(s > float("-inf") for s in self.score) - 1

    @property
    def levels(self) -> int:
        """the longest run of drafts one pass may accept"""
        return max(d for d, s in zip(self.depth, self.score) if s > float("-inf"))

    def ancestors(self) -> np.ndarray:
        """bool [T, T]: row j is on the path of row i (itself included)"""
        m = np.eye(len(self), dtype=bool)
        for i, p in enumerate(self.parent):
            if p >= 0:
                m[i] |= m[p]
        return m

    def walk(self, target) -> list:
        """target[r] = the target's token after row r -> the accepted path [0, r1, ..]; the token after its last row is the round's own token"""
        path = [0]
        while (r := self._kid.get((path[-1], int(target[path[-1]])))) is not None:
            path.append(r)
        return path


def shape(toks) -> np.ndarray:
    """int64 [3, T]: the token, the parent row and the depth of every row of a pass, a DraftTree or one text; a row no walk takes (a pad) has token -1"""
    if isinstance(toks, DraftTree):
        return np.array([[t if s > float("-inf") else -1 for t, s in zip(toks, toks.score)], [max(p, 0) for p in toks.parent], toks.depth], np.int64)
    r = np.arange(len(toks))
    return np.stack([np.asarray(toks, np.int64), np.maximum(r - 1, 0), r])


def read(rows, score) -> DraftTree:
    """the DraftTree of a device-built one (glue_ops.draft_tree): rows [token | -1, parent, depth, token to feed], score = the probabilities of the paths"""
    t = DraftTree(rows[3][0])
    for r in range(1, len(score)):
        if rows[0][r] >= 0:
            t.add(rows[1][r], rows[0][r], _log(score[r]))
    return t.pad(len(score))


def build(root: int, chain=(), levels=(), chains=(), rows: int = 16) -> DraftTree:
    """the tree of one round: `chain` whole, then the best of `levels` and `chains` [(tokens, probabilities)] up to `rows` rows. A chain that fills
    the pass alone stays a chain."""
    rows = min(int(rows), MAX_ROWS)
    chain, lat = [int(t) for t in chain][:rows - 1], Lattice.of(levels)
    t = DraftTree(root)
    keep = t.add_chain(chain, lat.along(chain))
    t.grow(lat, rows - 1)
    for toks, ps in chains:
        t.add_chain(toks, ps)
    return t.cut(rows, keep)


def width() -> int:
    """the most rows a round's tree may take (KYOJIN_SPEC_TREE), 0 = chains"""
    n = min(int(settings.get("KYOJIN_SPEC_TREE") or 0), MAX_ROWS)
    return n if n > 2 else 0


def widths(most: int) -> tuple:
    """the pass widths up to `most` rows"""
    return tuple(w for w in WIDTHS if w < most) + (most,)


def sample(toks) -> DraftTree:
    """a tree of len(toks) rows for a timed or warm-up pass: half of them one text, the others beside its first token"""
    t, n = DraftTree(toks[0]), max(1, len(toks) // 2)
    t.add_chain(toks[1:n + 1])
    for x in toks[n + 1:]:
        t.add(0, x, float("-inf"))
    return t.pad(len(toks))


def tops(head) -> int:
    """candidates a head or drafter reports beside each drafted token, 0 = none: only where a lone run said its target reads trees (tell)"""
    return TOP if getattr(head, "reads_tree", False) and width() else 0


def tell(drafter, reads: bool) -> None:
    """a lone run to its drafter (and the head under it): its verify passes can read a draft tree"""
    for x in (drafter, getattr(drafter, "head", None)):
        if x is not None and getattr(x, "reads_tree", False) != reads:
            x.reads_tree = reads


def levels_of(rows) -> list:
    """host rows [token, probability] * TOP, each [steps] -> [(token, probability), ..] per drafted position"""
    return [[(int(rows[i][d]), rows[i + 1][d]) for i in range(0, len(rows), 2)] for d in range(len(rows[0]) if rows else 0)]


def widen(sources, root: int, chain, rows: int, *, left: int | None = None, choose=None, ran=None, width=None):
    """`chain` (what the round's policy drafted) as the tree of its alternatives; `chain` itself when no source has any.
    A source: tree_sources(depth) -> (Lattice | levels, chains) of this round's draft.
    choose(gain, most, own): the policy's pass width out of `widths(most)`, gain[i] = the probability that the i-th best row is kept, own[i] = that of the
    chain's i-th token; 0 = the chain is the better pass. The tree is then the best one of that many rows, up to `left` tokens deep: the chain is only
    its likeliest path, it may be cut or go deeper.
    choose None: the chain stays whole, no row is deeper, and the tree takes `rows` rows.
    ran: the round's tree when its pass is already running (engine/verify_ahead.launch_tree): it is the answer wherever a tree could be, and `choose` hears its width.
    width(n[, most]) -> the rows a chain [a tree] of n rows is verified at (GraphSpec.verify_width: a program that is not there yet runs as a wider one): the tree fills them,
    and one text that has no pass of its own is read as a tree."""
    n = len(chain)
    if not n or (choose is None and rows <= n + 1):
        return chain
    depth = n if choose is None else max(n, int(left or n))
    lat, chains = Lattice([], []), []
    for s in sources:
        got = getattr(s, "tree_sources", None)
        if got is not None:
            lv, ch = got(depth)
            lat, chains = lat if len(lat) else Lattice.of(lv), chains + list(ch)
    if choose is None:
        t = build(root, chain, lat.upto(n), [(c[:n], p) for c, p in chains], rows)
        return t.pad(rows) if len(t) > n + 1 else chain
    if not len(lat) or lat.kids(0, 0)[0][1] != chain[0]:           # nothing to widen, or the round copies another text
        return chain
    t = DraftTree(root)
    gain = [math.exp(x) for x in t.grow(lat.upto(depth), min(rows, MAX_ROWS) - 1)]
    own = list(np.cumprod(lat.along(chain)))
    if ran is not None:
        choose(gain, rows, own, ran=len(ran))
        return ran
    w = choose(gain, rows, own)
    if not w:
        return chain
    if width is not None and (wide := width(w, rows)) != w:
        choose(gain, rows, own, ran=wide)
        w = wide
    t = t.cut(w)
    return list(t[1:]) if t.linear and (width is None or width(len(t)) == len(t)) else t.pad(w)
