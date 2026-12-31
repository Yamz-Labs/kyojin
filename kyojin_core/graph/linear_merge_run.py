"""Sibling-linear merge, written once for every backend: linears that read one input run as one launch.

`bind` is the plan loop (which members of a sibling set share a launch), `StackGroup` the output hand-off (the first member launches the group, the
others take their parked output), `serve` the lookup of a call. What may join and what a launch is stay with the backend, as a `SiblingPort`.
Sibling sets and pure grouping rules: graph/linear_merge_plan.
"""
from __future__ import annotations

import math
import sys
import weakref

from kyojin_core.graph.linear_merge_plan import FQ_MAX_MEMBERS, FQ_MIN_N, FQ_ROW_EXACT, ROLES, ROLES_GDN, bucket, chunks, fq_member_order, member_key, resolve, sibling_sets
from kyojin_core.graph.ops import SameObject  # noqa: F401


class StackGroup:
    """Members whose weight rows are one stacked slab: an output is a column slice of the stack's output. `rounds` = members launched by each
    round the first member opens (a prefix of the stack per application). Subclass: sig_of(x), stats (dict)."""
    every = weakref.WeakSet()                                         # for drop_all (shared graph capture pool)

    def __init__(self, keys, widths, entry, rounds=None):
        self.keys, self.widths = list(keys), list(widths)
        self.entry = entry                                            # the stacked weight (a graph/stored_matrix.StoredMatrix where rounds are prefixes)
        self.offsets = [sum(widths[:i]) for i in range(len(widths))]
        self.rounds = list(rounds) if rounds else [len(self.keys)]    # in step order (graph node order)
        self._pre = {n: (entry if n == len(self.keys) else entry.span(0, self.offsets[n - 1] + self.widths[n - 1])) for n in set(self.rounds)}
        self.solo = {}                                                # key -> the member's own entry (row views of the stack), set by the plan
        self._park, self._sig, self._x, self._cur, self._n = {}, None, None, 0, 0
        self.every.add(self)

    @classmethod
    def drop_all(cls):
        """drop parked sibling outputs and held inputs so they cannot outlive a captured pass in a shared graph pool"""
        for one in cls.every:
            one._park, one._sig, one._x = {}, None, None

    def serves(self, x) -> bool:
        """this group serves calls on x (else its members run alone)"""
        return True

    def held(self, x):
        """what is kept of the input while outputs are parked (its storage alive: the address in the signature cannot be reused)"""
        return x

    def columns(self, full, n):
        """the outputs of the first n members"""
        return [full[..., lo:lo + w] for lo, w in zip(self.offsets[:n], self.widths)]

    def drop(self, key, x):
        """the member served itself on x: its parked output is not kept"""
        if self._park and self._sig == self.sig_of(x):
            self._park.pop(key, None)

    def _resync(self, n_taken):
        """the round that just ran took `n_taken` members: continue after the first planned round of that size (none: keep the cursor)"""
        for i, n in enumerate(self.rounds):
            if n == n_taken:
                self._cur = (i + 1) % len(self.rounds)
                return

    def take(self, key, x2, run):
        """output [1, N_member] of the member `key` for x2 [1, K]; `run(entry, x2) -> [1, N_entry]` launches a GEMV.
        The first member opens a round (one launch of the stack prefix this application takes, the other members' slices parked under x2's
        signature); a later member takes its parked slice when called on that same x2, else (outside the launched prefix, or the same weights
        applied to another input) it runs alone on its own rows and leaves the round open: a stray call never relaunches the stack for one slice."""
        sig = self.sig_of(x2)
        if self._sig == sig and key in self._park:
            y = self._park.pop(key)
            if not self._park:
                self._sig = self._x = None
            return y
        if key != self.keys[0] and key in self.solo:
            if self._sig == sig and self.keys.index(key) >= self._n:      # same x as the open round, past its prefix: planned too short
                self._resync(len(self.keys))
            self.stats["solo"] = self.stats.get("solo", 0) + 1
            return run(self.solo[key], x2)
        if self._park:
            self.stats["miss"] += len(self._park)
            self._resync(self._n - len(self._park))                   # planned too long: realign on what it really served
        n = self.rounds[self._cur]
        self._cur = (self._cur + 1) % len(self.rounds)
        self._park, self._sig, self._x, self._n = {}, None, None, n
        full = run(self._pre[n], x2)
        self.stats["launches"] += 1
        self.stats["saved"] += n - 1
        mine = None
        for k, y in zip(self.keys, self.columns(full, n)):
            if k == key:
                mine = y
            else:
                self._park[k] = y
        if self._park:
            self._sig, self._x = sig, self.held(x2)
        return mine


class OutputsGroup(StackGroup):
    """Members launched together that keep their own weights: the launch gives one output per member."""

    def __init__(self, keys, entry=None):
        super().__init__(keys, [0] * len(keys), entry)

    def columns(self, full, n):
        return full


class _Refused(Exception):
    """a launch the served kernels do not take"""


class LaunchGroup(OutputsGroup):
    """One launch of the EXL3 members `ops` over one shared input, whatever the kernel: the first member called with x launches all of them and
    parks the other outputs. A refused launch dissolves the group (each member runs alone from then on).
    kernel: takes(rows), ready(rows) (False: it would allocate, which a graph capture forbids), launch(x2 [rows, K] fp16, rows) -> [rows, N] per member."""

    def __init__(self, ops, kernel, o, stats):
        super().__init__([id(p) for p in ops])
        self.ops, self.kernel, self.o, self.stats, self.broken = list(ops), kernel, o, stats, None

    def sig_of(self, x):
        return self.o.input_sig(x)

    def held(self, x):
        return self.o.held_input(x)

    def serves(self, x) -> bool:
        rows = math.prod(x.shape[:-1])
        return self.broken is None and self.kernel.takes(rows) and (self.kernel.ready(rows) or not self.o.stream_capturing())

    def _launch(self, _, x):
        o = self.o
        x2 = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
        x2 = o.contiguous(x2 if o.is_dtype(x2, "float16") else o.cast(x2, "float16"))
        try:
            return self.kernel.launch(x2, int(x2.shape[0]))
        except Exception as e:                                    # served ext without the entry / shape refused
            self.broken = repr(e)
            raise _Refused from e

    def take(self, op, x, st=None):
        """op's rows [rows, N] fp16 for x, None when the member runs alone (rows the kernel does not take, refused launch)"""
        if not self.serves(x):
            return None
        n = self.stats["launches"]
        try:
            y = super().take(id(op), x, self._launch)
        except _Refused:
            self.stats["errors"] += 1
            print(f"[linear-merge] launch refused, {len(self.ops)} linears run alone: {self.broken}", file=sys.stderr, flush=True)
            for p in self.ops:
                if getattr(p, "group", None) is self:
                    p.group = None
            return None
        if st is not None:
            st["kernel"] += self.stats["launches"] - n
        return y

    def output(self, op, x):
        """take() in the shape and dtype of x"""
        y = self.take(op, x)
        return None if y is None else self.o.cast(y.reshape(*x.shape[:-1], -1), x.dtype)


def serve(table, key, x, run):
    """the output of the member `key` when its group in `table` takes x, else None (the member runs alone)"""
    g = table.get(key) if table else None
    return None if g is None or not g.serves(x) else g.take(key, x, run)


class SiblingPort:
    """what one merge offers `bind`. `item(w)` = the object to group for a weight (None: not served, or grouped already); `kind(item, is_mlp)` = the key
    whose equal items may share a launch (None: alone); `runs(kind, items, apps)` -> [(items, extra)] with apps = the members of each graph value that
    reads any of them, in step order; `build(kind, items, extra)` binds one run -> its group, or None."""
    roles = ROLES
    exact = False                                                     # only weights whose every use reads the same inputs

    def item(self, w):
        raise NotImplementedError

    def kind(self, item, is_mlp):
        return ()

    def runs(self, kind, items, apps):
        return [(items, None)]

    def build(self, kind, items, extra):
        raise NotImplementedError


def bind(graph, weights, port) -> list:
    """the groups of the sibling sets of `graph`; weights: name -> weight"""
    mlp = {n.weights[r] for n in graph.nodes if n.block == "dense_mlp" and n.ins for r in ROLES["dense_mlp"] if n.weights.get(r)}
    every = sibling_sets(graph, port.roles, min_size=1)               # every application, single ones included
    groups = []
    for names in sibling_sets(graph, port.roles, exact=port.exact):
        found = [(nm, it) for nm, w in resolve(weights, names) if w is not None and (it := port.item(w)) is not None]
        for kind, ms in bucket(found, lambda t: port.kind(t[1], t[0] in mlp)).items():
            of, seen = {}, set()
            for nm, it in ms:                                         # one weight under two names counts once
                if id(it) not in seen:
                    seen.add(id(it))
                    of[nm] = it
            if len(of) < 2:
                continue
            apps = [[of[nm] for nm in a if nm in of] for a in every if any(nm in of for nm in a)]
            for items, extra in port.runs(kind, list(of.values()), apps):
                g = port.build(kind, items, extra) if len(items) > 1 else None
                if g is not None:
                    groups.append(g)
    return groups


class RowStacks(SiblingPort):
    """members whose own weights become row views of one stacked StoredMatrix (one copy of the bytes). table: key -> group; store: key -> matrix.
    Subclass: key(w), usable(w), upload(w) -> StoredMatrix, make(keys, widths, matrix, rounds) -> StackGroup."""

    def __init__(self, table, store):
        self.table, self.store = table, store

    def item(self, w):
        return w if self.key(w) not in self.table and self.usable(w) and (w.fmt in FQ_ROW_EXACT or int(w.shape[0]) >= FQ_MIN_N) else None

    def kind(self, w, is_mlp):
        return w.fmt, int(w.shape[1])

    def runs(self, kind, ws, apps):
        of = {id(w): w for w in ws}
        order, rounds = fq_member_order(list(of), [[id(w) for w in a] for a in apps])
        order = order[:FQ_MAX_MEMBERS]
        return [([of[i] for i in order], [min(n, len(order)) for n in rounds])]

    def build(self, kind, ws, rounds):
        ms, keys = [self.upload(w) for w in ws], [self.key(w) for w in ws]
        big = type(ms[0]).grouped(ms)
        if big is None:
            return None
        g = self.make(keys, [m.n for m in ms], big, rounds)
        for k, lo, n in zip(keys, g.offsets, g.widths):
            g.solo[k] = self.store[k] = big.span(lo, lo + n)
            self.table[k] = g
        return g


class LaunchOps(SiblingPort):
    """EXL3 linears launched together on their own tables. op_of(weight) -> the object that runs it (`.inner` = its linear) or None; a group is bound
    on `op.group`, or in `table` {id(op): group} when given. Subclass: launch(inners, extra) -> the kernel of a LaunchGroup, None when it does not take them
    (the run is then tried without its last member)."""
    roles, cap, balance = ROLES_GDN, 8, False

    def __init__(self, op_of, o, stats, table=None):
        self.op_of, self.o, self.stats, self.table = op_of, o, stats, table

    def item(self, w):
        op = self.op_of(w)
        return None if op is None or (getattr(op, "group", None) if self.table is None else self.table.get(id(op))) is not None else op

    def kind(self, op, is_mlp):
        return member_key(getattr(op, "inner", None))

    def runs(self, kind, ops, apps):
        return [(run, None) for run in chunks(ops, self.cap, self.balance)]

    def launch(self, inners, extra):
        raise NotImplementedError

    def build(self, kind, ops, extra):
        k = None
        while len(ops) >= 2 and (k := self.launch([p.inner for p in ops], extra)) is None:
            ops = ops[:-1]
        if k is None:
            return None
        g = LaunchGroup(ops, k, self.o, self.stats)
        for p in ops:
            if self.table is None:
                p.group = g
            else:
                self.table[id(p)] = g
        for key, rows in (("merged", None), ("merged_1", 1), ("merged_rows", 2)):
            self.stats[key] += int(rows is None or k.takes(rows))
        return g


def launch_stats() -> dict:
    """counters of a backend's launch groups: launches run, member launches saved, parked outputs nobody took, refusals; groups planned (at 1 row, at 2+)"""
    return dict.fromkeys(("launches", "saved", "miss", "errors", "merged", "merged_1", "merged_rows"), 0)


class Concats(SiblingPort):
    """members whose rows are copied into one concatenated weight, up to max_bytes of copies.
    table: id(weight) -> group; key_of(weight, is_mlp) -> (kind or None, out_features, bytes of a merged copy); merge(kind, weights) -> weight;
    admit(kind, widths) -> bool; make(keys, widths, merged) -> StackGroup.
    share(merged, widths, weights) -> the members as row views of `merged`, rebound wherever the weights were held (None: the originals stay)"""
    roles, exact = ROLES_GDN, True

    def __init__(self, table, used, key_of, merge, make, admit, max_bytes, share=None):
        self.table, self.used, self.key_of, self.merge, self.make = table, used, key_of, merge, make
        self.admit, self.max_bytes, self.share = admit, max_bytes, share

    def item(self, w):
        return None if id(w) in self.table else w

    def kind(self, w, is_mlp):
        k, n, _ = self.key_of(w, is_mlp)
        return k if n > 0 else None

    def build(self, kind, ws, _):
        keys = [id(w) for w in ws]
        widths, sizes = zip(*(self.key_of(w, False)[1:] for w in ws))
        if not self.admit(kind, widths) or self.used + sum(sizes) > self.max_bytes:
            return None
        self.used += sum(sizes)
        merged = self.merge(kind, ws)
        views = self.share(merged, widths, ws) if self.share is not None else None
        if views is not None:                                        # one copy of the rows: the originals are let go
            ws, keys = views, [id(w) for w in views]
        g = self.make(keys, widths, merged)
        g.members = ws                                                # keeps the weights: their ids are the keys
        self.table.update(dict.fromkeys(keys, g))
        return g


def array_kind(o, w):
    """(concat key, out_features, bytes) of a weight stored as plain arrays (dense [N, K], block-128 fp8 pair, grouped affine dict), else None:
    two weights with the same key concatenate on their rows and keep their per-row maths"""
    if o.is_tensor(w) and w.ndim == 2:
        return ("dense", w.dtype, int(w.shape[1])), int(w.shape[0]), int(w.nbytes)
    if type(w).__name__ == "Fp8BlockWeight" and w.shape[0] % 128 == 0:
        return ("fp8blk", int(w.shape[1])), int(w.shape[0]), int(w.nbytes)
    if type(w) is dict and w.get("fmt") in ("affine4", "affine8"):
        wm = w["w"]
        nb = int(wm.nbytes) + int(w["scales"].nbytes) + int(w["biases"].nbytes)
        return ("affine", w["fmt"], int(w.get("group_size", 64)), int(wm.shape[1])), int(wm.shape[0]), nb
    return None


def merge_arrays(o, kind, ws):
    """the rows of weights of one array_kind, concatenated and materialized"""
    if kind[0] == "dense":
        cat = o.concat(ws, 0)
        o.materialize(cat)
    elif kind[0] == "fp8blk":                                        # bytes and scale rows concatenate together (rows % 128)
        cat = type(ws[0])(o, o.concat([w.w8 for w in ws], 0), o.concat([w.scale for w in ws], 0))
        o.materialize(cat.w8, cat.scale)
    else:
        parts = {k: o.concat([w[k] for w in ws], 0) for k in ("w", "scales", "biases")}
        o.materialize(*parts.values())
        cat = {"fmt": kind[1], "group_size": kind[2], **parts}
    return cat
