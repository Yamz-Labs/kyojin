"""THE verify / accept / rewind round of every backend (VerifyRound: the object spec.round.run_batch drives), and its two row sources over batched
graph sessions: DeviceVerify (one draft pass and one verify graph per round) and PlainVerify (the plain round of the same graphs). SessionVerify is the
source of every session that owns its state (a stepper, a lane of steppers, a graph session decoder); time_rounds prices its rounds. Array ops come
from the OpTable; the batched graphs, the device buffers and the round loop belong to the caller (backends/lane_store_torch)."""
from __future__ import annotations

import time
from itertools import accumulate

from kyojin_core.graph.token_guard import token_argmax
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.engine.verify_ahead import before
from kyojin_core.graph.ops import get_ops, ops_of
from kyojin_core.graph.tree_rows import rows_for
from kyojin_core.kv import own_rows
from kyojin_core.spec import state_iface as SI
from kyojin_core.spec.arm import median_pass
from kyojin_core.spec.batch_spec import ranked
from kyojin_core.spec.sampler import SampledRows, draws_tree, pick_window
from kyojin_core.spec.state_iface import head_pick
from kyojin_core.spec.tree import DraftTree, width


def rewind_rows(states, snaps, keep: int, rows: int, replay=None, *, path=None, n0: int = 0):
    """THE rewind: `states` := before the pass (`snaps`) + its first `keep` rows of `rows` -> (replayed, replay()'s value | None). In place when every
    slot kind can (they are told the row count: the multi-row kernels record rows 0 .. rows - 2 only, the last row is the live buffer), else the
    snapshot back and replay() reads the kept rows again. replay None = the snapshots are light, a refusal raises. path: the `keep` rows are these ones of the pass that started at row n0 (a draft tree), not its first"""
    if (path is None or SI.pick_rows(states, n0, path, rows)) and SI.rewind_states(states, snaps, keep, rows=rows):
        own_rows.kept(states, keep)
        return False, None
    if replay is None:
        raise RuntimeError("spec round: a state slot cannot rewind in place (every kind must: light snapshots, nothing to replay from)")
    SI.restore_states(states, snaps)
    return True, replay()


class VerifyRound:
    """One verify round over the rows of several lanes: pad the rows to one width, snapshot, ONE pass, then commit(accepted) keeps accepted + 1 rows per
    lane (rewind_rows) and hands the kept rows' taps over, before the drafters see the emitted tokens. A row source gives:
      lane_states(i) / positions()   the state dict of lane i, every lane's position before the pass
      run_rows(rows)                 the pass -> (target token after every row per lane | None, logits per lane | None, taps per lane | None)
      replay(i, toks, p0)            reads toks again at p0 after a restore -> their taps | None; None = this source never replays
      seek(i, n)                     lane i now holds n rows
      feed(i, taps, toks)            the kept rows of lane i: its head, its text
    width(n): the row count a round of n rows runs at. A pad row holds its lane's first token: it is verified, never accepted (run_batch reads the
    unpadded drafts). device_drafts: run_rows drafts too and extends the rows in place. light: the kinds' snapshots without device clones.
    t_verify / t_commit / t_fed: clock() at the verify start / after the rewinds / after the taps (the draft / verify / feed split)."""
    light = True
    device_drafts = False
    tree_rows = 0                                                  # the rows of a draft tree this pass takes (0: chains only)
    ragged = False                                                 # the pass takes lanes of unequal length and writes the longest one's rows in every state
    wrote = None                                                   # rows the pass wrote in every lane's state when that is not the length of its rows
    replay = None
    draws = None                                                   # sampler.SampledRows when the pass draws its sampled rows itself (run_batch spends what the text took)
    clock = staticmethod(time.perf_counter)

    def width(self, n: int) -> int:
        return n

    def tally(self, what: str) -> None:
        """one lane "rewinds" / "replays" """

    def seek(self, i: int, n: int) -> None:
        """positions kept by the caller: nothing to move"""

    def lane_snap(self, i: int):
        """the states of lane i before the pass"""
        return SI.snapshot_states(self.lane_states(i), light=self.light)

    def spec_verify_bc(self, bc, token_lists):
        self.bc, self.t_verify = bc, self.clock()
        R = max(len(t) for t in token_lists)
        if not any(isinstance(t, DraftTree) for t in token_lists):      # a tree is already cut to its pass width (its pass may be running)
            R = self.width(R)
        if self.ragged and R == max(len(t) for t in token_lists) and not any(isinstance(t, DraftTree) for t in token_lists):
            self.rows, self.wrote = [list(t) for t in token_lists], R
        else:
            self.rows = [t.pad(R) if isinstance(t, DraftTree) else list(t) + [t[0]] * (R - len(t)) for t in token_lists]
            self.wrote = None
        self.n0s = self.positions()
        self.snaps = [self.lane_snap(i) for i in range(len(self.rows))] if R > 1 or self.device_drafts else None
        self.argmax, self.logits, self.taps = self.run_rows(self.rows)
        if self.wrote is not None:                 # a ragged pass may take a wider grid than its longest row (graph/flat_rows.grid_width)
            self.wrote = max(self.wrote, self.positions()[0] - self.n0s[0])
        if self.device_drafts:
            for t, row in zip(token_lists, self.rows):
                t[:] = row
        return self

    def commit(self, acc, paths=None) -> None:
        """paths[i]: the accepted path of a draft tree (its rows, row 0 first); None = the first rows"""
        kept, texts = [], []
        for i, row in enumerate(self.rows):
            n0, keep = self.n0s[i], int(acc[i]) + 1
            tp = self.taps[i] if self.taps is not None else None
            path = list(paths[i][:keep]) if paths is not None and paths[i] is not None else list(range(keep))
            moved, text = path != list(range(keep)), [row[r] for r in path]
            wrote = self.wrote or len(row)
            if keep < wrote:
                self.tally("rewinds")

                def again():
                    self.tally("replays")
                    self.seek(i, n0)
                    return self.replay(i, text, n0)
                replayed, again_taps = rewind_rows(self.lane_states(i), self.snaps[i], keep, wrote, again if self.replay is not None else None,
                                                   path=path if moved else None, n0=n0)
                if replayed:
                    tp, moved = again_taps, False
            self.seek(i, n0 + keep)
            if tp is not None and moved:
                o = ops_of(tp)
                tp = o.gather(tp, o.send_long(path, o.device_of(tp)))
            kept.append(tp[:keep] if tp is not None else None)
            texts.append(text)
        self.snaps = None
        self.t_commit = self.clock()
        for i, text in enumerate(texts):
            self.feed(i, kept[i], text)
        self.t_fed = self.clock()


class SessionVerify(VerifyRound):
    """The rows of sessions that own their state, in the order of `lanes` (objects with .st: .ex.state, .n = the rows held, .drop_caps(); and .fed: the
    row tokens of the session, None = the caller keeps them). run(lanes, rows, greedy) -> (per lane: target tokens | logits, per lane taps | None) is the
    ONE pass; again(lane, kept rows) -> taps | None reads rows a state could not rewind, None = every slot rewinds in place (light snapshots, a refusal
    raises). keep(i, kept taps | None, n0) before the drafters see the emitted tokens, its value stays in `last`. width(n): the pass width of n rows,
    tree_width(n, most) of a draft tree the policy wants n rows wide (None: as asked).
    tally: stats[count + "rewinds" / "replays"] += 1."""

    def __init__(self, run, again=None, *, lanes=(), greedy: bool = True, keep=None, width=None, light: bool = True, stats=None, count: str | None = None,
                 tree_width=None):
        self.run, self.again, self.lanes, self.greedy, self.keep, self.tree_width = run, again, lanes, greedy, keep, tree_width
        self.light, self.stats, self.count, self.last = light, stats, count, None
        if width is not None:
            self.width = width
        if again is None:
            self.replay = None

    tree_of = None                                                 # the session whose pass reads a draft tree

    @property
    def tree_rows(self) -> int:
        return rows_for(width(), self.tree_of.ex, int(self.tree_of.n)) if self.tree_of is not None else 0

    def launched(self, tok: int):
        """the DraftTree under `tok` whose pass already runs at this very row (engine/verify_ahead.TreeAhead), else None"""
        a = next(iter(getattr(self.tree_of, "tree_ahead", None) or ()), None)
        t = a.read() if a is not None and self.greedy and a.n == self.tree_of.n else None
        return t if t is not None and t[0] == int(tok) else None

    def forget(self) -> None:
        """the round verifies something else: a launched tree pass has not happened"""
        drop_tree = getattr(self.lanes[0].st, "drop_tree", None)
        if drop_tree is not None:
            drop_tree()

    def lane_states(self, i):
        """the states of lane i, made current first: a compiled round of several lanes keeps them packed in its own arrays (Rounds.flush_lane)"""
        st = self.lanes[i].st
        if (flush := getattr(getattr(st, "o", None), "flush_lane", None)) is not None:
            flush(st)
        return st.ex.state

    def lane_snap(self, i):
        st = self.lanes[i].st
        held = before(st)                                              # launched behind the drafts: its own snapshot
        held = next((x.snaps for x in getattr(st, "tree_ahead", ())), held)
        return super().lane_snap(i) if held is None else held

    def positions(self):
        return [ln.st.n for ln in self.lanes]

    def run_rows(self, rows):
        res, taps = self.run(self.lanes, rows, self.greedy)
        return (res, None, taps) if self.greedy else (None, res, taps)

    def tally(self, what):
        if self.count:
            self.stats[self.count + what] += 1

    def seek(self, i, n):
        self.lanes[i].st.n = n

    def replay(self, i, toks, p0):
        return self.again(self.lanes[i], toks)

    def feed(self, i, taps, toks):
        ln = self.lanes[i]
        ln.st.drop_caps()                                              # recurrent-block captures live for their verify pass only
        if ln.fed is not None:
            ln.fed.extend(toks)
        if self.keep is not None:
            self.last = self.keep(i, taps, self.n0s[i])


def lone_verifier(lane, rows_pass, replay, *, pick=None, step: bool = False, follow=None, **kw) -> SessionVerify:
    """the verify round of ONE sequence [last, drafts], whatever decodes it (a graph decoder, a stepper engine):
      rows_pass(toks, greedy) -> (the argmax of every row, or its logits, taps | None)
      replay(toks) -> taps | None: reads kept rows again after a restore; None = every rewind is in place
      pick   a sampled verify: the target row it implies (accepted(d, row) = n, row[n] = its draw; one draw per row of a tree) stands for the argmax
      follow(toks, target, taps)   queues what comes next behind a sampled pass whose target row is drawn on the device and not read yet
      step   a one-row sampled step (a picker that cannot draft: penalties): the pick draws the row, nothing is fed"""
    def run(lanes, rows, greedy):
        # no pick: the argmax when `greedy`, else the caller reads the logits itself and names its own window (stepper_spec._verifier)
        with head_pick(greedy if pick is None else pick_window([pick])):
            out, taps = rows_pass(rows[0], greedy and pick is None)
        if step:
            return [[int(pick(out[-1]))]], None
        if pick is not None:
            out = ver.draws.round([out], rows, None if follow is None or taps is None else lambda target: follow(rows[0], target, taps))[0]
        return [out], None if taps is None else [taps]
    ver = SessionVerify(run, None if replay is None else lambda _lane, toks: replay(toks), lanes=[lane], **kw)
    ver.tree_of = lane.st if draws_tree(pick) and not step else None
    ver.draws = SampledRows([pick]) if pick is not None and not step else None
    return ver


def time_rounds(verifier, widths, text, sync, clock, *, draft=None, after=None, rows_kept=None, warm=None, reps: int = 5, on_oom=None, shape=None) -> dict:
    """{T: (verify seconds, draft seconds)} per width T: one real round of T rows (verifier()'s pass, commit, tap feed) and draft(T - 1) before it, the
    median of `reps` rounds after warm(T) untimed ones (1: the trace; a graph's captures). The rows are the warm text's own tokens, a different window
    each round: a row repeated T times routes every row of an MoE to the same experts and prices the round 4-13 % under a real one (Mac ds41 depth 3:
    37.8 ms modelled, 42.9 real), and the fastest pass would still be the luckiest expert set. rows_kept: rows a round keeps (None: all of them);
    after(rows): what follows a round. shape(tokens): the rows as something else than one text (tree.sample). on_oom(): a width that does not fit ends the pricing, the narrower ones stay (None: the error goes up)."""
    at, out = [0], {}

    def once(T):
        toks = [int(text[(at[0] + j) % len(text)]) for j in range(T)]
        at[0] += T + 7
        ver = verifier()
        sync()
        t0 = clock()
        if T > 1 and draft is not None:
            draft(T - 1)
            sync()
        t1 = clock()
        ver.spec_verify_bc(None, [toks if shape is None else shape(toks)])
        ver.commit([(rows_kept or T) - 1])
        sync()
        dt = clock() - t1
        if after is not None:
            after(toks)
        return dt, t1 - t0
    for T in widths:
        try:
            out[T] = median_pass(lambda: once(T), warm=warm(T) if warm is not None else 1, reps=reps)
        except Exception as e:
            if on_oom is None or "out of memory" not in str(e).lower():
                raise
            del e
            on_oom()
            break
    return out


class _GraphRows(VerifyRound):
    """rows of N graph sessions (`execs`), item j = batch row bc.rows[j]; bc.ks = the drafts the round verified per batch row. clone: the head
    keeps a copy of the taps (False: it copies them itself)"""

    def lane_states(self, i):
        return self.execs[self.bc.rows[i]].state

    def positions(self):
        return [self.bc.p0s[r] for r in self.bc.rows]

    def _pass_taps(self, graph):
        """every row's taps of the pass that just ran, in a tensor of its own"""
        out = graph.outputs()
        return get_ops("torch").concat([out[nm] for nm in self.tap_names], -1)

    def _outputs(self, graph, at, ks, hn=None):
        """the taps of the pass that just ran, one entry per item: rows at[r] .. at[r] + ks[r]. A row keeps its shape, as on the one-session path: parallel
        streams ([rows, hc, D]) are not rows"""
        hn = self._pass_taps(graph) if hn is None else hn
        return [hn[at[r]:at[r] + ks[r] + 1] for r in self.bc.rows]

    def feed(self, i, taps, toks):
        dr = self.bc.drafters[self.bc.rows[i]] if self.bc.drafters is not None else None
        if dr is None:
            return
        try:
            dr.feed(taps.detach().clone() if self.clone else taps)
        except Exception as e:                                    # noqa: BLE001
            if "out of memory" not in str(e).lower():
                raise
            # fed after every state was committed: the round's rows and tokens stand, this lane loses its drafter (the store drops it)
            self.unfed = getattr(self, "unfed", set()) | {self.bc.rows[i]}


class DeviceVerify(_GraphRows):
    """run_batch(drafts="device"): draft ONE pass over the rows that get drafts on the device (bd.run(pend) -> [N, depth]), verify ONE graph over each
    row's own ks[r] drafts (verify(ks) -> (graph, rows it runs a session, takes ks): spec/batch_spec.VerifyGraphs.get), the greedy argmax and the
    sampled rows' (n, next) resolved on the device, then ONE host sync for the drafts and the target tokens together."""
    device_drafts = True

    def __init__(self, execs, bd, verify, last, hl, taps, clone=True):
        self.execs, self.bd, self.verify, self.last, self.hl, self.tap_names, self.clone = execs, bd, verify, last, hl, list(taps), clone

    @staticmethod
    def _counts(bc, made: list) -> list:
        """the drafts to verify per batch row. After the draft, plan() reads [] as "no probabilities" (None asks how many to make)"""
        if bc.plan is None:
            return made
        return [min(int(k), m) for k, m in zip(bc.plan([] if bc.ps is None else bc.ps), made)]

    def run_rows(self, rows):
        from kyojin_core.spec.sampler import may_draft, target_row
        bc, o = self.bc, get_ops("torch")
        N = len(bc.p0s)
        dd = self._drafts(bc, N)                                      # [N, depth] device
        made = self.made or [int(dd.shape[1])] * N
        ks = self._counts(bc, made)
        bc.ks = ks
        bv, M, flat = self.verify(ks)
        self.wrote = M                                                # rows every state took, a session's drafts or not
        dd = dd[:, :M - 1]
        self.hl.copy_(o.asarray([[t] for t in bc.last], "int64"))
        self.last.copy_(self.hl, non_blocking=True)
        toks = o.concat([self.last, dd], 1)
        from kyojin_core.graph.head_screen import max_rows
        # greedy, min-p and top-k lanes read the top of each row only: the output head may be screened. One lane that needs the full law, unknown
        # pickers, a pass wider than max_rows() (whose head stays full), or a one-row pass (the plain round's program) keep the full head without changing the key
        total = sum(k + 1 for k in ks) if flat else N * M
        with head_pick(pick_window(bc.picks) if bc.picked and M > 1 and total <= max_rows() else False):
            L = bv.run(toks, bc.p0s, ks=ks) if flat else bv.run(toks, bc.p0s)
        at = list(accumulate((k + 1 for k in ks), initial=0))[:N] if flat else [r * M for r in range(N)]     # the first row of every session in the pass
        greedy = any(bc.picks[r] is None for r in bc.rows)
        parts, n = [dd.reshape(-1)], N * (M - 1)
        if greedy:                                                    # argmax only when a row is greedy
            parts.append(token_argmax(L).reshape(-1))
        n_am = n
        n += int(L.shape[0]) if greedy else 0
        rows_of, late = {}, {}
        self.draws = SampledRows([None if ks[r] == 0 and not may_draft(bc.picks[r]) else bc.picks[r] for r in bc.rows])
        for r in bc.rows:
            rows_of[r] = n_am + at[r]
            if hasattr(bc.picks[r], "verify") or (bc.picks[r] is not None and ks[r] == 0 and not may_draft(bc.picks[r])):
                rows_of[r] = None
            elif bc.picks[r] is not None:                             # a sampled row as the target row it implies
                bits = []
                parts.append(target_row(L[at[r]:at[r] + ks[r] + 1], dd[r, :ks[r]], bc.picks[r], bits))
                if bits:
                    late[r] = bits[0]
                rows_of[r], n = n, n + ks[r] + 1
        parts += [bit.reshape(1) for bit, _ in late.values()]
        flat = o.concat([o.cast(x, "int64") for x in parts])
        read = get_runtime("torch").read_later(flat)                  # its copy goes before what follows
        hn = self._pass_taps(bv)
        self._draft_behind(bc, hn, at, dd, ks, flat, rows_of)
        host = read()                                                 # the one host sync of the round
        for r, short in zip(late, host[len(host) - len(late):]):
            if short:                                                 # a shortlist fell short of top_p: that row again, from the exact law
                host[rows_of[r]:rows_of[r] + ks[r] + 1] = late[r][1]().tolist()
        am = []
        for row, r in zip(rows, bc.rows):
            row[1:] = host[r * (M - 1):r * (M - 1) + ks[r]]
            if rows_of[r] is None:
                p = bc.picks[r]
                am.append(p.verify(L[at[r]:at[r] + ks[r] + 1], row[1:ks[r] + 1]) if hasattr(p, "verify") else [int(p(L[at[r]]))])
            else:
                am.append(host[rows_of[r]:rows_of[r] + ks[r] + 1])
        return am, None, self._outputs(bv, at, ks, hn)

    def _draft_behind(self, bc, hn, at, dd, ks, flat, rows_of) -> None:
        """the next round's draft queued behind this pass (head.draft_behind_many), for the lanes whose target tokens are on the device and whose
        drafter is in step. Only speed: out of device memory, nothing is kept and the next round drafts as usual"""
        from kyojin_core.spec.sampler import may_draft
        drs = bc.drafters or ()
        if any(d is not None and rows_of.get(r) is None and may_draft(bc.picks[r]) for r, d in enumerate(drs)):
            return                                                      # a lane drawn on the host (a grammar) drafts too: one pass without it would be made again
        lanes = [r for r, d in enumerate(drs) if d is not None and rows_of.get(r) is not None]
        head = getattr(drs[lanes[0]], "head", None) if lanes else None
        behind = getattr(head, "draft_behind_many", None)
        if behind is None or len(lanes) < 2 or any(getattr(drs[r], "head", None) is not head for r in lanes):
            return
        try:
            sts = [drs[r].state for r in lanes]                        # reading it feeds what is queued
            step = [i for i, (r, st) in enumerate(zip(lanes, sts)) if int(st.n_ctx) == len(drs[r].ids) - 1]
            lanes = [lanes[i] for i in step]
            o = get_ops("torch")
            rows = dd if lanes == list(range(int(dd.shape[0]))) else o.gather(dd, o.send_long(lanes, o.device_of(dd)))
            behind([sts[i] for i in step], hn, [at[r] for r in lanes], rows, flat, [rows_of[r] for r in lanes], [ks[r] for r in lanes])
        except Exception as e:                                          # noqa: BLE001
            if "out of memory" not in str(e).lower():
                raise

    def _drafts(self, bc, N: int):
        """the drafts [N, depth] of the round; self.made = how many of them each batch row has (None: all). A row that gets none is not drafted when the
        draft pass takes any subset of the rows (bd.SUBSET), its pending pairs wait for the round that drafts it again"""
        first = None if bc.plan is None else [int(k) for k in bc.plan(None)]
        who = list(range(N)) if first is None else [r for r, k in enumerate(first) if k > 0]
        bc.ps, self.made = None, None
        o = get_ops("torch")
        if not who:
            self.made = [0] * N
            return o.zeros((N, 0), "int64", self.last)
        kw = {"depth": max(first[r] for r in who)} if first is not None and getattr(self.bd, "DEPTH", False) else {}
        drs, every = bc.drafters or [None] * N, len(who) == N or not getattr(self.bd, "SUBSET", False)
        with ranked([drs[r] for r in who], [bc.picks[r] for r in who]):       # sampled lanes: ranked with the noise their rows below are drawn with
            dd = self.bd.run(bc.pend, **kw) if every else self.bd.run([bc.pend[r] for r in who], who, **kw)
        ps = getattr(self.bd, "last_ps", None)
        if every:
            bc.ps = ps
        else:
            bc.ps = None if ps is None else [ps[who.index(r)] if r in who else [] for r in range(N)]
            take = [who.index(r) if r in who else 0 for r in range(N)]
            dd = o.gather(dd, o.send_long(take, o.device_of(dd)))
        if first is not None:
            self.made = [min(k, int(dd.shape[1])) for k in first]
        return dd


class PlainVerify(_GraphRows):
    """run_batch(drafts=[[]...]) for the plain round of the same batched graphs: ONE rows=1 graph step over every row (bp.run(last, p0s)), the token
    after each row = its argmax, or choose(rows) -> one token per batch row (the server's seeded sampled draw); no draft, nothing to rewind."""

    def __init__(self, execs, bp, taps, choose=None, clone=True):
        self.execs, self.bp, self.tap_names, self.choose, self.clone = execs, bp, list(taps), choose, clone

    def run_rows(self, rows):
        bc = self.bc
        N = len(bc.p0s)
        lr = self.bp.run(list(bc.last), bc.p0s).reshape(N, -1)
        am = self.choose([lr[i] for i in range(N)]) if self.choose is not None else token_argmax(lr).tolist()
        bc.ks = [0] * N
        return [[int(am[r])] for r in bc.rows], None, self._outputs(self.bp, range(N), bc.ks)
