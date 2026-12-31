#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Where one SERVED prompt pass spends its time (CUDA, ROCm): ms per operation, launches, gaps between launches, host time, by rows of the pass and by context,
alone (SessionPool.prefill) and beside decoders (SessionPool.step_mixed: one row each, their tokens picked). The twin of tools/step_time.py, which does decode steps.
  wall   one pass, no tracer attached, its token read        launch  what of it the host needs to hand the pass over (the pass returns before the card is done)
  fixed / per row    the straight line through the smallest and the largest pass of a line, per class of kernels
usage: prompt_time.py PACK [--rows 512,2048,8192] [--ctx 4096,18000] [--beside 0,3] [--text FILE] [--passes 5] [--json OUT]"""
import argparse
import collections
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step_time as S  # noqa: E402


class Passes(S.TorchSteps):
    """the engine of step_time, its first lane the reader and the others decoders"""

    def __init__(self, a):
        self.most, self.near = max(a.rows), max(a.beside)
        a.ctx = max(a.ctxs)
        super().__init__(a, [1 + self.near], self.most + 64 * len(a.rows) * (a.passes + a.prof) + 512)

    def open(self, ctx):
        for s in self.lanes:
            self.pool.close(s)
        self.lanes, self.a.ctx, self.nxt = [], ctx + self.most, {}
        enc = self.pk.tokenizer.encode
        t = enc(S.share(self.a.text, 0, 1, 2 * self.a.ctx)) if self.a.text else []
        while len(t) < self.a.ctx:
            t += enc(" ".join(self.rng.choice(S.WORDS) for _ in range(512)))
        for u in range(1 + self.near):                                       # the decoders hold a copy of the reader's prompt, each goes on with a token of its own
            s = self.pool.open()
            self.lanes.append(s)
            self.ids[s], self.nxt[s] = t[:self.a.ctx], t[ctx + 97 * u]
            n = self.pool.clone_prefix(self.lanes[0], s, t[:ctx + 1], t[:ctx]) if u else 0
            for i in range(n, ctx, 2048):
                self.pool.prefill(s, t[i:min(i + 2048, ctx)])
        self.ctx, r = ctx, self.lanes[0]
        self.fed[r] = self.ids[r][:ctx]
        self.mark()

    def mark(self):
        from kyojin_core.spec.state_iface import mark_prefix
        mark_prefix(self.pool.sess[self.lanes[0]], self.ids[self.lanes[0]][:self.ctx])

    def back(self):
        """the reader at the start of its piece again"""
        r = self.lanes[0]
        ids = self.ids[r][:self.ctx]
        n = self.pool.reuse_prefix(r, ids + [0], self.fed[r])
        if n < self.ctx:
            for i in range(n, self.ctx, 2048):
                self.pool.prefill(r, ids[i:i + 2048])
            self.mark()
        self.fed[r] = ids

    def one(self, rows, beside):
        """one pass of `rows` rows, the decoders' among them -> (s until the launch is handed over, s until its tokens are read)"""
        r, dec, pool = self.lanes[0], self.lanes[1:1 + beside], self.pool
        part = self.ids[r][self.ctx:self.ctx + rows - beside]
        t = time.perf_counter()
        if dec:
            lg = pool.step_mixed([*((s, [self.nxt[s]], True) for s in dec), (r, part, False)])
        else:
            lg = {r: pool.prefill(r, part, chunk=len(part))}
        t1 = time.perf_counter()
        got = dict(zip(lg, self._pick({s: v.reshape(-1) for s, v in lg.items()})))
        t2 = time.perf_counter()
        self.nxt.update({s: t for s, t in got.items() if s != r})
        self.fed[r] = self.fed[r] + part
        return t1 - t, t2 - t


def cells(a):
    return [(c, b, r) for c in a.ctxs for b in a.beside for r in a.rows]


def run(a, marks=None, traces=None):
    import torch
    P, out, at = Passes(a), {}, None
    for c, b, r in cells(a):
        if c != at:
            P.open(c)
            at = c
        w = []
        for i in range(2 + (a.passes if marks is None else a.prof)):
            P.back()
            torch.cuda.synchronize()
            t0 = [time.clock_gettime_ns(q) for q in (time.CLOCK_BOOTTIME, time.CLOCK_MONOTONIC)]
            x = P.one(r, b)
            if marks is not None and i > 1:
                torch.cuda.synchronize()
                marks.append((f"{c},{b},{r}", t0, [time.clock_gettime_ns(q) for q in (time.CLOCK_BOOTTIME, time.CLOCK_MONOTONIC)]))
            w.append([1e3 * q for q in x])
        out[f"{c},{b},{r}"] = w                                              # the first two are the warm-up, kept: what a first pass of a size costs
        if traces is not None:                                               # CUDA: more passes of the same cell, under the profiler
            got = traces[f"{c},{b},{r}"] = []
            P.step = lambda: P.one(r, b)
            for _ in range(a.prof):
                P.back()
                got += P.traced(1)
    return out


def table(a, res):
    """ms of every class of kernels, and its fixed part"""
    for c in a.ctxs:
        for b in a.beside:
            rs = [res[f"{c},{b},{r}"] for r in a.rows]
            print(f"\n== context {c}, {'alone' if not b else f'beside {b} decoders'}: ms at {' | '.join(map(str, a.rows))} rows; fixed; us a row; launches")
            cls = []
            for x in rs:
                d = collections.defaultdict(lambda: [0.0, 0.0])
                for k in x["kernels"]:
                    d[k["class"]][0] += k["us"] / 1e3
                    d[k["class"]][1] += k["per_step"]
                d["gaps"][0], d["host"][0], d["WALL"][0] = x["gaps_ms"], x["host_ms"], x["wall_ms"]
                d["overlap"][0] = x["busy_ms"] - sum(k["us"] for k in x["kernels"]) / 1e3
                cls.append(d)
            for q in sorted({q for d in cls for q in d}, key=lambda q: -cls[-1][q][0]):
                v = [d[q][0] for d in cls]
                per = (v[-1] - v[0]) / (a.rows[-1] - a.rows[0]) if len(v) > 1 else 0.0
                print(f"   {q:11s} " + " ".join(f"{x:9.2f}" for x in v) + f"   {v[0] - per * a.rows[0]:8.2f} {1e3 * per:8.2f}   " + " ".join(f"{d[q][1]:6.0f}" for d in cls))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    A = ap.add_argument
    A("pack")
    A("--rows", default="512,2048,8192")
    A("--ctx", default="4096,18000")
    A("--beside", default="0,3")
    A("--text", default="")
    A("--passes", type=int, default=5)
    A("--prof", type=int, default=2)
    A("--top", type=int, default=14)
    A("--json", default="")
    A("--lock", default="", help="a command put before each of the two processes on the card, e.g. \"python3 gpulock strix1\"")
    a = ap.parse_args()
    a.rows, a.ctxs, a.beside = ([int(x) for x in q.split(",")] for q in (a.rows, a.ctx, a.beside))
    a.pack = os.path.expanduser(a.pack)
    sys.path.insert(0, os.environ.get("BD_SRC") or os.path.dirname(HERE))
    import torch
    kind = os.environ.get("STEP_TIME_CHILD")
    if kind:
        marks = [] if kind == "marks" else None
        w = run(a, marks)
        json.dump(w if marks is None else marks, open(os.environ["STEP_TIME_OUT"], "w"))
        return
    if not getattr(torch.version, "hip", None):
        tr = {}
        wall = run(a, traces=tr)
    else:
        S.__file__ = os.path.abspath(__file__)                               # step_time.child starts this file again
        child = S.child
        S.child = lambda kind, d, env=None, wrap=(): child(kind, d, env, [*a.lock.split(), *wrap])
        with S.tmp() as d:
            wall, tr = S.child("wall", d), S.traced(d)
    res = {}
    for k, w in wall.items():
        r = res[k] = S.summary(st.median(x[1] for x in w[2:]), tr[k])
        r.update(launch_ms=st.median(x[0] for x in w[2:]), walls=w, big_gaps=S.big_gaps(tr[k][-1]),
                 seq=[(round(b - tr[k][-1][0][0], 1), round(e - b, 1), S.short(n)[:120]) for b, e, n in tr[k][-1]])
        S.show(k + f" (launched in {r['launch_ms']:.1f})", r, a.top)
    table(a, res)
    if a.json:
        json.dump(res, open(a.json, "w"))


if __name__ == "__main__":
    main()
