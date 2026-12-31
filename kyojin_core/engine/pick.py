# SPDX-License-Identifier: MIT
"""Batched token picks, written once. `rs` = the draw primitives of the backend (backends/torch_sampler, backends/mlx_sampler):
OPS (its graph/ops name) and what its draw needs."""
from __future__ import annotations

import functools

from kyojin_core.graph.token_guard import draw_valid, token_argmax
from kyojin_core.engine.sampler_params import device_params, lane_seed
from kyojin_core.graph.ops import get_ops


def as_token(o, t):
    """a draw as the 1-D array concat takes"""
    return o.cast(t.reshape(-1), "int32")


def draw_by_law(ops: str, keys: dict, sps: list, rows, probs, draw, least: int = 1, late=None) -> dict:
    """{lane: 1-element token array}: one target_probs call and one draw per group of lanes sharing a key (= a sampling law + what must match).
    keys {lane: key}, rows(lanes) -> [n, V] logits, probs = target_probs, draw([n, V] probabilities, lanes) -> [n] tokens
    late (a list): a group drawn on the shortlist appends (bit "fell short of top_p", redo -> {lane: token}); draw gives a lane the same noise again"""
    by, out = {}, {}
    for i, key in keys.items():
        by.setdefault(key, []).append(i)
    for ix in by.values():
        if len(ix) >= least:
            one = len({device_params(sps[i]) for i in ix}) == 1
            kw = {} if one else {"each": [sps[i] for i in ix]}

            def tokens(bits, ix=ix, kw=kw):
                p = probs(rows(ix), sps[ix[0]], **kw, **({} if bits is None else {"late": bits}))
                return draw_valid(get_ops(ops), p, lambda q: draw(q, ix))
            bits = None if late is None else []
            tk = tokens(bits)
            out.update((i, tk[j:j + 1]) for j, i in enumerate(ix))
            if bits:
                late.append((bits[0], lambda ix=ix, tokens=tokens: dict(zip(ix, tokens(None).tolist()))))
    return out


class WaveSampler:
    """[N, V] logits + each lane's position -> [N] tokens on the device, no host read (a launched step's token feeds the next step). A sampled lane draws
    with the counter key (its seed, its position); sps: one sampling config per lane, None = greedy. ValueError: a lane needs host state."""

    def __init__(self, sps: list, probs, rs):
        laws = [device_params(sp) for sp in sps]
        if any(p is None for p in laws):
            raise ValueError("lane not device-sampleable")
        self.sps, self.probs, self.rs, self.o = sps, probs, rs, get_ops(rs.OPS)
        self.keys = {i: (p[1] < 1.0, *p[2:]) for i, p in enumerate(laws) if p[0] > 0}     # laws apart by temperature / top_p only share one sort
        self.seeds = {i: lane_seed(sps[i]) for i in self.keys}

    def __call__(self, lg, poss):
        am = as_token(self.o, token_argmax(lg))
        if not self.keys:
            return am
        out = draw_by_law(self.rs.OPS, self.keys, self.sps, lambda ix: self.rs.take(lg, ix), self.probs,
                          lambda p, ix: self.rs.keyed_draw(p, [(self.seeds[i], poss[i]) for i in ix]))
        return self.o.concat([out[i] if i in out else am[i:i + 1] for i in range(len(self.sps))])


def pick_groups(picks, rows, probs, rs, late=None) -> dict:
    """the sampled lanes whose noise can race in one launch (each lane's own draw), two lanes of a law or more"""
    if not hasattr(rs, "race_row"):
        return {}
    sps, keys, held = [getattr(pk, "sp", None) for pk in picks], {}, {}
    for i, sp in enumerate(sps):
        if sp is not None and getattr(picks[i], "noise", None) is not None and (p := device_params(sp)) is not None:
            keys[i] = (p, rows[i].dtype, rows[i].numel())

    def race(p, ix):
        for i in ix:
            if i not in held:
                held[i] = picks[i].noise([0], p.shape[-1], rows[i].device)
                picks[i].took()
        o = get_ops(rs.OPS)
        return o.argmax(p / o.concat([held[i] for i in ix]), -1)
    if late is None:                                               # the tokens may feed the next step unread: the shortlist, no host read
        probs = functools.partial(probs, exact=False)
    return draw_by_law(rs.OPS, keys, sps, lambda ix: get_ops(rs.OPS).stack_rows([rows[i] for i in ix]), probs, race, least=2, late=late)


def on_device(pk) -> bool:
    """can this lane's pick draw without the host (None = argmax)? False: a constraint, or penalties that count the tokens read so far"""
    return pk is None or (getattr(pk, "dev", None) is not None and not getattr(pk, "penalized", False))


def mark_picks(picks) -> "callable":
    """-> puts back what a pick advances beyond its draw: a grammar's state, the tokens the penalties count. Asked BEFORE picks that may be played
    again (out of memory): played twice, a JSON reply loses a token and a penalty counts one that never went out"""
    boxes, seen = [], []
    for pk in picks:
        if (box := getattr(pk, "box", None)) is not None:
            boxes.append((box, dict(box)))
        if isinstance(got := getattr(getattr(pk, "sp", None), "seen", None), list):
            seen.append((got, len(got)))

    def back() -> None:
        for box, was in boxes:
            box.update(was)
        for got, n in seen:
            del got[n:]
    return back


def draw_rows(picks: list, rows, probs, rs, greedy=None, late=None) -> tuple:
    """one draw per lane, nothing read for the device ones -> ({lane: host token}, {lane: 1-element token array}). late: the caller reads them before
    any use, and takes the redraws appended here (spec/sampler.deferred)"""
    o = get_ops(rs.OPS)
    dev, out = pick_groups(picks, rows, probs, rs, late), {}
    for i, pk in enumerate(picks):
        if i in dev:
            continue
        if pk is None:
            if greedy is not None:
                out[i] = greedy[i]
                continue
            t = token_argmax(rows[i]).reshape(1)
        else:
            t = None
            if getattr(pk, "dev", None) is not None:
                bits = None if late is None else []
                t = pk.dev(rows[i]) if bits is None else pk.dev(rows[i], bits)
                if bits:
                    bit, redo = bits[0]
                    late.append((bit, lambda i=i, redo=redo: {i: int(redo())}))
        if t is None:
            out[i] = int(pk(rows[i]))
        else:
            dev[i] = as_token(o, t)
    return out, dev


def launch_rows(picks: list, rows, probs, rs) -> tuple:
    """pick_rows without its host read -> ([n] token array, None), the input of a step launched before these tokens are read; (None, tokens): a lane drew on the host"""
    o = get_ops(rs.OPS)
    if all(pk is None for pk in picks):
        return token_argmax(o.stack_rows(rows)), None
    out, dev = draw_rows(picks, rows, probs, rs)
    return (None, _read(o, out, dev, len(picks))) if out else (o.concat([dev[i] for i in range(len(picks))]), None)


def pick_rows(picks: list, rows, probs, rs, greedy=None) -> list[int]:
    """Next token of every lane from its logits row (picks[i] None = argmax; greedy: the argmax tokens when the step already read them), ONE host read for
    the device draws; a picker without one (pick.dev absent, or None for this row) runs on its own."""
    o = get_ops(rs.OPS)
    if greedy is None and all(pk is None for pk in picks):
        return token_argmax(o.stack_rows(rows)).tolist()
    late = []
    return _read(o, *draw_rows(picks, rows, probs, rs, greedy, late), len(picks), late)


def _read(o, out: dict, dev: dict, n: int, late=()) -> list[int]:
    """ONE host read of the device tokens and of the late bits; a set bit redraws its lanes from the exact law"""
    if dev:
        xs = list(dev.values()) + [o.cast(bit.reshape(1), "int32") for bit, _ in late]
        flat = o.concat(xs).tolist()
        out.update(zip(dev, (int(v) for v in flat[:len(dev)])))
        for short, (_, redo) in zip(flat[len(dev):], late):
            if short:
                out.update(redo())
    return [out[i] for i in range(n)]
