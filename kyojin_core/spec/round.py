"""ONE speculation round loop for every model and machine (spec 3.4).
round = draft (plugin) -> verify rows (one target step over [next_tok] + drafts) -> accept (greedy longest match; the target's own token follows the last accepted draft) -> commit / trim the cache -> emit.
The target is whatever the graph runner provides (SpecTarget): it never knows which drafter ran.
Greedy only: sampled requests take the plain step (the caller decides). Same tokens as plain greedy up to numeric near-ties of the verify rows."""
from dataclasses import dataclass, field
from typing import List, Optional, Protocol, Sequence, Tuple

from .adapt import PolicyDepth
from .drafters import Drafter
from .tree import DraftTree


class SpecTarget(Protocol):
    def spec_verify(self, req, tokens: Sequence[int]) -> Tuple[List[int], object]:
        """run tokens (= [next_tok] + drafts) as len(tokens) rows; return (argmax token after each row, handle for commit)"""
    def spec_commit(self, req, handle, n_keep: int) -> None:
        """keep the first n_keep rows' cache entries, trim the rest"""


@dataclass
class RoundResult:
    emitted: List[int]
    drafted: int
    accepted: int


@dataclass
class SpecState:
    drafter: Drafter
    adapt: PolicyDepth = field(default_factory=PolicyDepth)
    greedy: bool = True            # sampled requests (temperature > 0) never draft (Mac contract: depth 0, plain step, reply timings.spec says so)
    stale: bool = False            # the drafter context is not at the cache position (e.g. a prefix snapshot made by a sampled request): plain until re-synced
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    plain_rows: int = 0

    sampled_ok: bool = False       # the runner can hand the verify rows' logits back (runner.spec_sampling): a sampled request may speculate too (rejection by comparison, see run_batch)

    def book(self, drafted: int, accepted: int) -> None:
        self.rounds += 1; self.drafted += drafted; self.accepted += accepted

    def eligible(self) -> bool:
        return (self.greedy or self.sampled_ok) and not self.stale


def truncate_at_stop(emitted, stop_ids):
    """cut a round's emitted tokens at the first stop id (kept, as the plain loop emits it); returns (tokens, stopped). The cache holds the later rows too: the request ends, so the caller
    must trim any end-of-request snapshot to the cut (prefix cache end-of-prompt cut) instead of reusing the verified tail."""
    for i, t in enumerate(emitted):
        if t in stop_ids:
            return list(emitted[:i + 1]), True
    return list(emitted), False


def pushed_keep(push, reasons, on_stop):
    """run_batch keep= for sessions that take tokens one by one: push(i, tok) -> finish reason or None (kept in reasons[i]); the row keeps tokens through the finishing one, then on_stop(i)"""
    def keep(i, em):
        for n, tok in enumerate(em, 1):
            reasons[i] = push(i, tok)
            if reasons[i]:
                on_stop(i)
                return em[:n]
        return em
    return keep


def accepted(drafts, target) -> int:
    """the one greedy acceptance rule: the number of leading drafts equal to the target's token after the row before them
    (target[i] = the verify pass's token after row i; row 0 is the last emitted token)"""
    n = 0
    while n < len(drafts) and drafts[n] == target[n]:
        n += 1
    return n


class BatchedVerify(Protocol):
    """the existing Mac protocol shape (Backend.spec_verify_bc): rows of several requests verified in ONE target step"""
    def spec_verify_bc(self, bc, token_lists: Sequence[Sequence[int]]):
        """-> object with .argmax: list (per row) of the argmax token after each of that row's tokens, and .commit(accepted: list[int]) keeping accepted[i] + 1 positions of row i"""


def plan_depths(items, conc):
    """The draft depth of each row of items [(req, SpecState, next_tok, room, ctx_len)] (asks every row's adaptive-depth policy once)."""
    return [st.adapt.next_depth(room=room - 1, ctx_len=ctx, concurrency=conc) if st.eligible() else 0 for req, st, nxt, room, ctx in items]


def walk(d, am):
    """the one acceptance walk of a verified row -> (accepted drafts, emitted tokens)"""
    k = accepted(d, am)
    return k, list(d[:k]) + [am[k]]


def run_batch(backend, bc, items, concurrency=None, depths=None, sample=None, drafts=None, keep=None):
    """items = [(req, SpecState, next_tok, room, ctx_len)] in the row order of bc. One verify step for every row that drafted; rows with no draft ride along with [next_tok] only (a plain step).
    Returns [RoundResult] per row (a row with no draft returns the plain token with drafted = 0).
    sample = None (greedy: the target's token after a row is its argmax) or an object with tokens(v, token_lists, i) -> [the target's token after each row of request i, drawn by its sampler].
    drafts[i] may be a DraftTree (spec/tree.py; its row 0 = next_tok): the round keeps its best path, `drafted` is then its depth. Its target tokens are the argmax or one plain draw per row, the rows of one depth with the same noise.
    drafts = the rows' drafts when the caller's policy already drafted them (a controller with its own draft rule); depths are then ignored.
      drafts = "device": the backend drafts on its device inside spec_verify_bc and extends each row of token_lists in place with the drafts it
      read back in its one host sync (drafts + target tokens together): the round adds no host sync. A row's drafted count is then what it holds.
    keep = None or keep(i, emitted) -> the emitted tokens row i keeps (a stop token inside the accepted run ends it there): the commit then keeps
      exactly those positions (len(kept) per row, the state as plain decode leaves it at a stop) and the row pushes / returns the kept tokens.
    The verify handle's commit runs before the drafters see the emitted tokens (an MLX commit feeds the kept rows' taps to the head first).
    SAMPLING: the drafts are proposals with one possible token each (a head's argmax, a lookup copy), so the exact speculative-sampling rule for such a proposal is "draw the target's own sample at every row with the
    plain sampler and accept the draft while it equals the draw": acceptance probability = p(draft); the first mismatch emits the draw itself, which is p conditioned on != draft = the residual distribution; after
    full acceptance the last draw is the bonus token. The emitted stream has exactly the distribution of plain sampling (and with the plain key sequence consumed row by row, it IS the plain stream)."""
    conc = concurrency or len(items)
    device = isinstance(drafts, str) and drafts == "device"
    if device:
        depths = [0] * len(items)
        drafts = [[] for _ in items]
    elif drafts is not None:
        depths = [0] * len(items)
        drafts = [d if isinstance(d, DraftTree) else list(d) for d in drafts]
    else:
        if depths is None:                                # the engine may have planned them already (plan_depths), to choose between a spec round and a pipelined plain step
            depths = plan_depths(items, conc)
        depths = list(depths)
        drafts = [[] for _ in items]
    for i, ((req, st, nxt, room, ctx), dp) in enumerate(zip(items, depths)):
        if dp >= 1:
            drafts[i] = list(st.drafter.propose(dp))
    toks = [d if isinstance(d, DraftTree) else [it[2]] + d for it, d in zip(items, drafts)]
    asked = [d.levels if isinstance(d, DraftTree) else len(d) for d in drafts]
    v = backend.spec_verify_bc(bc, toks)
    drafts = [list(t[1:]) for t in toks]                  # the runner may pad / shorten rows IN PLACE (one verify window for the batch): the verified drafts are what the rows hold now
    if device:
        asked = [len(d) for d in drafts]
    for it, n in zip(items, asked):
        if not n:
            it[1].plain_rows += 1
    acc, ems, paths = [], [], [None] * len(toks)
    for i, d in enumerate(drafts):
        am = sample.tokens(v, toks, i) if sample is not None else v.argmax[i]
        if isinstance(toks[i], DraftTree):                # the target's own token after each row, argmax or draw
            paths[i] = path = toks[i].walk(am)
            k, em = len(path) - 1, [toks[i][r] for r in path[1:]] + [am[path[-1]]]
        else:
            k, em = walk(d, am)
        acc.append(k)
        ems.append(em)
    if keep is not None:
        ems = [list(keep(i, em)) for i, em in enumerate(ems)]
        cm = [len(em) - 1 for em in ems]
    else:
        cm = acc
    v.commit(cm, paths) if any(p is not None for p in paths) else v.commit(cm)
    drew = sample if sample is not None else getattr(v, "draws", None)
    if hasattr(drew, "took"):                             # the draws of the positions the text went over are spent, the later ones serve the next round
        for i, em in enumerate(ems):
            drew.took(i, len(em))
    out = []
    for (req, st, nxt, room, ctx), k, em, n in zip(items, acc, ems, asked):
        st.drafter.push(em)
        if n:
            kk = min(k, n)
            st.adapt.update(kk, n); st.book(n, kk)
        out.append(RoundResult(em, n, min(k, n)))
    return out
