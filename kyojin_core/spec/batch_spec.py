"""Speculative decode INSIDE the multi-user batch: what the served batched round (backends/lane_store_torch) needs beside its verify backends
(spec/batch_runner): the VRAM admission of armed slots, the verify-row cap, the drafter contract (batched draft, position slots) and DeviceRows.
One round = one draft pass over N sessions, one verify graph over N x (1 + k) rows, a per-session accept / in-place rewind, one host sync."""
from __future__ import annotations

from kyojin_core.graph.ops import get_ops

import contextlib
import importlib
from typing import Any

from kyojin_core.backends.caps import alloc_free_bytes
from kyojin_core.engine.kv_budget import GIB
from kyojin_core.spec.head_ops import sure
from kyojin_core.graph.flat_rows import equal_totals, total_for

_TORCH_EXPORTS = frozenset(("DeviceVerify", "PlainVerify"))


def _ops():
    return get_ops("torch")


def __getattr__(name: str):
    if name in _TORCH_EXPORTS:
        return getattr(importlib.import_module("kyojin_core.spec.batch_runner"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def spec_rows_cap(backend) -> int:
    """most verify rows ONE batched spec pass may carry (N slots x (k + 1) rows): the backend's
    decode_rows_fast (a backend whose fast decode kernels are gated to few rows, e.g. ROCm MoE T <= 8: past it every expert block takes its
    prefill path and the round costs ~3x a plain step, measured Inkling2 Strix 4u/8u 53.2/71.2 -> 31.2/48.8 tok/s); 0 = no cap"""
    return max(0, int(getattr(backend, "decode_rows_fast", 0) or 0))


def spec_kmax(n_slots: int, depth: int, cap: int) -> int:
    """the most drafts per slot a batched pass of n_slots may verify under the rows cap (0 = the batch runs plain: n_slots x 2 > cap)"""
    if cap <= 0:
        return int(depth)
    return max(0, min(int(depth), cap // max(1, int(n_slots)) - 1))


def _kv_bytes_per_tok(c: dict) -> int:
    na = sum(1 for x in c["layer_types"] if x != "linear_attention")
    nkv, hd = int(c["num_key_value_heads"]), int(c["head_dim"])
    try:
        from kyojin_core.backends import caps
        from kyojin_core.kv import qc_static as QC
        b = QC.bits()
        acc = _ops().accelerator() if caps.current().accel else None    # the packed KV lives on the accelerator
        if b is not None and acc is not None and QC.supported(nkv, hd, acc):
            return na * QC.kv_bytes_per_token(nkv, hd, *b)
    except Exception:
        pass
    return na * nkv * hd * 2 * 2


def _margin_gib(default: float = 1.0) -> float:
    """free VRAM kept after arming a batched-spec slot: `default` (spec_fits_delta: 0.75), 2.0 with the TurboQuant KV store (KYOJIN_TQ: its decode
    workspace and its fp16 ring + sink per session left the 16-row batch graph capture without memory at -c 4096 x 16 slots on 24 GB)"""
    try:
        from kyojin_core.kv import tq_static as TQ
        if TQ.config() is not None:
            return max(2.0, default)
    except Exception:                                                   # noqa: BLE001
        pass
    return default


def _fits_free(need, margin_gib, default_margin: float) -> bool:
    """the ONE batched-spec admission test: need + margin (explicit or the TQ-aware default) fits the free device memory"""
    margin = (_margin_gib(default_margin) if margin_gib is None else float(margin_gib)) * GIB
    return need + margin <= alloc_free_bytes()


def _text_cfg(graph) -> dict:
    """the graph's config with a nested text_config merged over the top level (the outer keys win)"""
    c = dict(getattr(graph, "config", {}) or {})
    return dict(c.get("text_config", {}), **{k: v for k, v in c.items() if k != "text_config"}) if "text_config" in c else c


def _gdn_dims(c: dict):
    """(linear-attention layers, fp32 bytes of one GDN state record per layer, KV bytes per token) of a hybrid config"""
    nl = sum(1 for x in c["layer_types"] if x == "linear_attention")
    rec = int(c["linear_num_value_heads"]) * int(c["linear_key_head_dim"]) * int(c["linear_value_head_dim"]) * 4
    return nl, rec, _kv_bytes_per_tok(c)


def spec_fits_delta(graph, exec_targets, depth, margin_gib=None, held=()) -> bool:
    """Delta VRAM check for live sessions `[(ex, target_len), ...]` or `[(ex, target_len, drafter), ...]`: counts only unallocated GDN history
    rows and KV growth, the drafter's own KV included (spec/heads/mtp_gqa.head_kv_growth: kv_bytes_per_token x rows it does not hold yet),
    and the per-row records arm_states would allocate (state_iface.arm_bytes: e.g. KDA S per verify row, whatever the model config says).
    held: the state names whose history and records a slot-arena pool already holds (SlotArena.fixed): nothing of theirs is counted."""
    from kyojin_core.backends import caps
    if not caps.current().accel:                                        # no device memory to account (host run)
        return True
    from kyojin_core.spec.heads.mtp_gqa import head_kv_growth
    from kyojin_core.spec.state_iface import arm_bytes, rec_keys, state_growth_bytes
    M = depth + 1
    # per-row verify records the batched verify arms (KDA _hrec / _srec, kpool, ...)
    need = sum(arm_bytes({k: v for k, v in item[0].state.items() if k not in held}, M) for item in exec_targets)
    for item in exec_targets:                                         # every family: what the live stores and the drafter's KV still allocate
        ex, rows = item[0], int(item[1]) + M + 2
        need += state_growth_bytes(ex.state, rows)
        if len(item) > 2 and item[2] is not None:
            need += head_kv_growth(item[2], rows)
    c = _text_cfg(graph)
    t = c.get("layer_types")
    if not t or "linear_num_value_heads" not in c:
        if need <= 0:
            return True
    elif not held:                                                      # a pool that holds recurrent states holds every one of them
        nl, rec, _ = _gdn_dims(c)
        for item in exec_targets:
            ex = item[0]
            if any(isinstance(st, dict) and rec_keys(st) for st in ex.state.values()):   # recorded kinds (torch-ref hist / S): arm_bytes above
                continue
            rec_have = 0
            for st in ex.state.values():
                if not isinstance(st, dict):
                    continue
                if "rec" in st and _ops().is_tensor(st["rec"]) and st["rec"].dim() >= 2:
                    rec_have = max(rec_have, int(st["rec"].shape[1]))
                elif "_hist" in st:
                    rec_have = max(rec_have, int(st.get("_hist", 1)))
            need += nl * rec * max(0, M - rec_have)
    return _fits_free(need, margin_gib, 0.75)


# ---- the batched drafter contract -----------------------------------------------------------------------------------------------------
# What BatchGraphEngine._step_batch_spec (the served N-user verify) asks of a per-slot drafter, whatever the head (MTP, DFlash / DFlash2,
# DSpark, Eagle, graph MTP layer):
#   m            the shared head (truthy attribute: the engine's "has a batched interface" test)
#   depth, ext   drafts per round (the engine sets depth = the batch's, ext = 0: no deep tier inside a batch)
#   pending()    None when the head cannot draft this round (a fed row's token not pushed yet / context out of step) -> the batch decodes plain;
#                else a truthy handle that the class's batch_draft reads
#   batch_draft  class: batch_draft(drafters, warmups=1).run([pending() of each]) -> [N, depth] long drafts on the device; .gf = the captured
#                draft graph (n_capture / seen / warm) or None
#   feed(taps of the kept rows) / push(emitted tokens) after the verify (the same calls as the solo GraphSpec round)
# PackMTPDrafter (fused BatchMTPDraft) implements it natively; a head whose context is position-indexed takes
# spec/heads/context_drafter.ContextDrafter.


@contextlib.contextmanager
def ranked(drafters, picks):
    """one draft of several lanes: each drafter (None: that lane makes no draft) ranks it with the noise of its own request's sampler (spec/draft_rank).
    The samplers are forgotten on the way out, however the draft ends"""
    on = [(d, p) for d, p in zip(drafters, picks) if d is not None]
    for d, p in on:
        d.ranker, d.shown = p, None
    try:
        yield
    finally:
        for d, _ in on:
            d.ranker = None


def learn_ranked(drafter, drawn) -> None:
    """the tokens a lane emitted where its ranked draft stood teach the shared head how far to trust it (nothing where the draft was not ranked)"""
    seen = getattr(drafter, "shown", None)
    if seen is not None:
        drafter.head.learn_drawn(drawn, seen)
        drafter.shown = None


class LoopBatchDraft:
    """batch_draft for drafters without a batched kernel: run(pend) -> [N, depth] long drafts on the device, one propose per slot.
    A slot whose propose comes back short (depth cut) is padded with token 0: the pads are verified as input rows (a valid id), and a pad is
    accepted only when it equals the verified argmax, i.e. when it is the right token anyway. gf = None: no captured graph (BatchGraphEngine's adaptive clock reads gf.n_capture / seen / warm with defaults)."""

    def __init__(self, drafters, graph=None, warmups=1):
        self.drs = list(drafters)
        d0 = next(d for d in self.drs if d is not None)
        self.depth = int(d0.depth)
        self.dev = getattr(d0, "dev", None) or getattr(getattr(d0, "m", None), "dev", None) or "cpu"
        self.gf = None
        self.stats = {"runs": 0, "padded": 0}
        self.want_ps = False                                          # read each slot's draft probabilities too (propose_conf heads)
        self.last_ps = None                                           # per slot: probabilities of its drafts (propose_conf heads), else None

    SUBSET = True

    @property
    def DEPTH(self) -> bool:
        """run() takes the round's length: the head's captured passes are priced per length (ContextHead.CUT_ROWS)"""
        return bool(getattr(getattr(next((d for d in self.drs if d is not None), None), "head", None), "CUT_ROWS", False))

    def run(self, pend, who=None, depth=None):
        """who: the slots that draft (pend holds theirs), None = all of them. depth: the most drafts the round can verify (None: self.depth); a one-pass
        hook makes no more, the rest of the row is padding nobody reads"""
        drs = self.drs if who is None else [self.drs[i] for i in who]
        d = self.depth if depth is None else min(self.depth, int(depth))
        fused = self._fused(drs, d)
        if fused is not None:                                         # one block pass for every slot (the head's batch_propose)
            toks, ps = zip(*(sure(t, p) for t, p in zip(*fused)))
            rows = [list(t)[:self.depth] + [0] * max(0, self.depth - len(t)) for t in toks]
            self.stats["padded"] += sum(len(t) < d for t in toks)
            self.stats["runs"] += 1
            self.stats["fused"] = self.stats.get("fused", 0) + 1
            self.last_ps = [list(p)[:self.depth] for p in ps] if self.want_ps else None
            return _ops().to(_ops().asarray(rows, "int64"), self.dev)
        rows, ps = [], []
        conf = self.want_ps and all(callable(getattr(type(dr), "propose_conf", None)) for dr in drs)
        for dr in drs:
            if conf:
                d, p = sure(*dr.propose_conf(self.depth))
                d, p = list(d)[:self.depth], list(p)[:self.depth]
                ps.append(p)
            else:
                d = list(dr.propose(self.depth))[:self.depth]
            if len(d) < self.depth:
                self.stats["padded"] += 1
                d += [0] * (self.depth - len(d))
            rows.append(d)
        self.stats["runs"] += 1
        self.last_ps = ps if conf else None
        return _ops().to(_ops().asarray(rows, "int64"), self.dev)


    def _fused(self, drs, depth):
        """(tokens, probabilities) per slot from the drafters' class hook batch_propose(drafters, depth) when they all share it and
        else None (one propose per slot)"""
        bp = getattr(type(drs[0]), "batch_propose", None)
        if bp is None or any(type(d) is not type(drs[0]) for d in drs):
            return None
        return bp(drs, depth)


class GraphsBuilt:
    """the captures and warm-up runs the graphs of ONE round did in it: such a round is no price for the gate. A graph counts from the moment the round
    takes it: over the slot arena a draft length brings a graph with a history of its own. A graph whose capture failed runs eagerly for good: that is
    its price, not a warm-up. heads: drafters whose shared head captures graphs of its own (`_g`), counted the same way."""

    def __init__(self, graphs=(), heads=()):
        self.at = []
        for g in graphs:
            self.take(g)
        hs = (getattr(d, "head", None) or getattr(d, "m", None) for d in heads if d is not None)
        self.heads = list({id(h): h for h in hs if h is not None}.values())
        self.seen = {id(g): self._n(g) for g in self._head_graphs()}

    def _head_graphs(self):
        for h in self.heads:
            graphs = getattr(h, "_g", None)
            if isinstance(graphs, dict):
                yield from (g[0] if isinstance(g, tuple) else g for g in graphs.values())

    @staticmethod
    def _n(g) -> int:
        return getattr(g, "n_capture", 0) + (0 if getattr(g, "_eager_keys", None) else getattr(g, "n_eager", 0))

    def take(self, g):
        if g is not None:
            self.at.append((g, self._n(g)))
        return g

    def count(self) -> int:
        return (sum(max(0, self._n(g) - n) for g, n in self.at)
                + sum(max(0, self._n(g) - self.seen.get(id(g), 0)) for g in self._head_graphs()))


class DeviceRows:
    """one device-draft round of an N-row batched graph (the `bc` of run_batch(drafts="device") through DeviceVerify):
    rows[j] = the batch row of run_batch item j; pend / p0s / last = every batch row's pending head pairs, verify position, last token (rows no item
    names ride along frozen, their outputs ignored); picks[r] = None (greedy) or the row's server picker (exact rejection sampling on the device);
    drafters[r] = the head fed the kept rows' taps at commit (None: not fed); plan = None (every draft is verified) or plan(ps) -> the drafts of each
    batch row, 0 .. depth: plan(None) before the draft = how many to make, plan(ps) after it = how many to verify (ps None: the first answer stands).
    ks = the drafts verified per batch row; pend[r] may be None for a row that gets no draft."""
    def __init__(self, rows, pend, p0s, last, picks=None, drafters=None, plan=None):
        self.rows, self.pend, self.p0s, self.last = list(rows), pend, list(p0s), list(last)
        self.picked, self.picks = picks is not None, picks or [None] * len(self.p0s)      # picked: the caller said who reads each row
        self.drafters, self.plan = drafters, plan
        self.ks = self.ps = None


class VerifyGraphs:
    """The verify graphs of one set of `lanes` batch rows: ONE per row total, the totals of an equal draft count (kmax, its half, its quarter), so never
    more graphs or rows than one graph per draft count takes. As long as every row brings the same count, a total's graph holds count + 1 rows a session;
    the first round that shares it out unequally replaces it by the flat one (graph/flat_rows: any sharing, kmax + 1 rows a session in the state blocks).
    make(rows, total) -> the graph of `rows` rows a session; total = flat rows shared out anew at each run, None = every session has all of its rows.
    held: graphs by the same keys that outlive this set (a slot arena's). Their sessions and lengths change from round to round, so there is one graph
    per total whatever the round's length: flat, kmax + 1 rows a session in the state blocks (a row nobody drafted is not attended).
    shared() -> are this round's rows shared out by probability? Without probabilities every session brings the same count: the narrow graph of count + 1
    rows a session stays, a recurrent block computes every row of its grid. None = always, over held graphs"""

    def __init__(self, make, lanes: int, kmax: int, held=None, shared=None):
        self.make, self.lanes, self.kmax, self.graphs = make, int(lanes), int(kmax), {}
        self.held = {} if held is None else held
        self.shared_lengths = (lambda: False) if held is None else shared or (lambda: True)
        self.totals = sorted({*equal_totals(self.lanes, self.kmax), *(self.lanes * (k + 1) for k in range(1, min(2, self.kmax) + 1))})   # 1, 2 drafts a lane

    def rows_run(self, rows: int) -> int:
        """the rows a round of `rows` rows (last tokens + drafts) runs"""
        return total_for(rows, self.totals)

    def key(self, ks, cap=None) -> tuple:
        """(rows a session, flat total | None) of the graph that verifies ks; cap: the most drafts a session brings when rows are shared out
        (the state blocks of a flat graph then run cap + 1 rows a session; held graphs: kmax + 1)"""
        k = max(ks)
        if k == 0:                                                    # nobody drafts: the plain round's graph
            return 1, None
        S = self.rows_run(sum(ks) + len(ks))
        if S == self.totals[-1]:                                      # every session's rows are there anyway: no gather
            return self.kmax + 1, None
        if self.shared_lengths():                                     # a graph per (total, rows a session) would capture again at every new length
            return self.kmax + 1, S
        flat = (self.kmax if cap is None else int(cap)) + 1, S
        same = min(ks) == k and self.lanes * (k + 1) == S
        return (k + 1, None) if same and flat not in self.graphs and flat not in self.held else flat

    def get(self, ks, cap=None):
        """-> (its graph, the rows it runs a session, whether it takes `ks`)"""
        key = self.key(ks, cap)
        if key not in self.graphs:
            if key[1] is not None:                                    # its memory goes before the new capture
                for d in (self.graphs, self.held):
                    d.pop((key[1] // self.lanes, None), None)
            self.graphs[key] = self.make(*key)
        return self.graphs[key], key[0], key[1] is not None

    def has(self, ks, cap=None) -> bool:
        return self.key(ks, cap) in self.graphs

    def holds(self, ks, cap=None) -> bool:
        """a round of ks brings no new graph: this set has it, or the arena kept it from a round before"""
        key = self.key(ks, cap)
        return key in self.graphs or key in self.held
