#!/usr/bin/env python
# SPDX-License-Identifier: MIT
"""Soak test for the batched server (BatchGraphEngine behind the real HTTP server, toy executor on CPU).

N concurrent clients hammer the server for --duration seconds with: streams, non-streams, client cancels mid-stream, too-long prompts (400),
client-side timeouts (request abandoned), repeated multi-turn conversations (prefix reuse). At the end it asserts:
  - every greedy output == the solo reference; every too-long prompt is a 400; no unexpected HTTP status / transport error
  - no stuck request (each client call has a hard deadline) and the queue drains (no queued / active request)
  - no leaked session: pool.sess <= {single-session sid} + kept sessions, kept <= KYOJIN_PC_KEEP
  - process RSS does not grow beyond --rss-mb between the warm-up end and the end (median of last samples)
Run:  python tools/soak_server.py --duration 3600 --slots 8 --clients 8      (CI size: tests/server/test_soak.py)"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def rss_mb() -> float:
    try:
        return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).split()[0]) / 1024
    except Exception:                                                  # noqa: BLE001
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1 << 20 if sys.platform == "darwin" else 1 << 10)


def build_server(slots=8, delay=0.001, ctx=512):
    from kyojin_core.server import App, make_server
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.fakes import ByteTok, FakeFamily
    from tests.server.test_batch_engine import BPool
    eng = BatchGraphEngine(BPool(slots, delay), ctx=ctx, slots=slots, log=lambda *a: None)
    eng.start()
    app = App(eng, ByteTok(), FakeFamily(), "toy", defaults={"temperature": 0.0}, stop_ids={1})
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return eng, srv


class Soak:
    def __init__(self, eng, port, clients=8, seed=0, deadline=30.0):
        from tests.server.test_graph_engine import ref_text
        self.eng, self.port, self.clients, self.seed, self.deadline = eng, port, clients, seed, deadline
        self._ref, self._ref_fn = {}, ref_text
        self.count, self.fail, self.lock = {}, [], threading.Lock()
        self.stop_at = 0.0

    def ref(self, prompt, n):
        k = (prompt, n)
        if k not in self._ref:
            self._ref[k] = self._ref_fn(prompt + "\nA:", n)
        return self._ref[k]

    def note(self, kind, err=None):
        with self.lock:
            self.count[kind] = self.count.get(kind, 0) + 1
            if err:
                self.fail.append(f"{kind}: {err}")

    def post(self, body, timeout):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        return c, c.getresponse()

    @staticmethod
    def msg(c, n, **kw):
        return {"messages": [{"role": "user", "content": c}], "max_tokens": n, **kw}

    # ---- request kinds
    def k_plain(self, rnd, prompt=None, kind="plain"):
        prompt = prompt or "".join(rnd.choice("abcdefgh xyz") for _ in range(rnd.randint(1, 40)))
        n = rnd.randint(4, 40)
        c, r = self.post(self.msg(prompt, n), self.deadline)
        raw = r.read(); c.close()
        got = json.loads(raw)["choices"][0]["message"]["content"] if r.status == 200 else None
        want = self.ref(prompt, n)
        self.note(kind, None if (r.status == 200 and got == want) else f"status {r.status} {got!r} != {want!r} for {prompt[:30]!r}")

    def k_stream(self, rnd):
        prompt = "".join(rnd.choice("abcdefgh xyz") for _ in range(rnd.randint(1, 40)))
        n = rnd.randint(4, 40)
        c, r = self.post(self.msg(prompt, n, stream=True), self.deadline)
        txt, done = [], False
        for line in r:
            line = line.decode().strip()
            if line == "data: [DONE]":
                done = True
                break
            if line.startswith("data: "):
                ch = json.loads(line[6:]).get("choices") or []
                txt.append((ch[0]["delta"].get("content") or "") if ch else "")
        c.close()
        got, want = "".join(txt), self.ref(prompt, n)
        self.note("stream", None if (r.status == 200 and done and got == want) else f"status {r.status} done={done} {got!r} != {want!r}")

    def k_cancel(self, rnd):
        c, r = self.post(self.msg("cancel me " + str(rnd.random()), 200, stream=True), self.deadline)
        for _ in range(rnd.randint(1, 6)):
            r.fp.readline()
        c.close()                                      # client vanishes mid-stream
        self.note("cancel")

    def k_toolong(self, rnd):
        c, r = self.post(self.msg("x" * rnd.randint(600, 900), 10), self.deadline)
        r.read(); c.close()
        self.note("toolong", None if r.status == 400 else f"status {r.status}")

    def k_timeout(self, rnd):
        try:
            c, r = self.post(self.msg("slow " + str(rnd.random()), 300), rnd.uniform(0.01, 0.05))
            r.read(); c.close()
        except (TimeoutError, OSError):                               # abandoned by the client: the server must not leak
            pass
        self.note("timeout")

    def k_conv(self, rnd):
        base = "".join(rnd.choice("kyojin ") for _ in range(rnd.randint(280, 330)))   # > KYOJIN_PC_MIN: the next turn reuses the kept session
        for t in range(rnd.randint(2, 4)):
            self.k_plain(rnd, base, "turn")
            base += "".join(rnd.choice("abc") for _ in range(rnd.randint(2, 12)))
            if len(base) > 480:
                break

    def worker(self, i):
        rnd = random.Random(self.seed * 1000 + i)
        kinds = [(self.k_plain, 4), (self.k_stream, 4), (self.k_cancel, 2), (self.k_toolong, 1), (self.k_timeout, 1), (self.k_conv, 3)]
        fns = [f for f, w in kinds for _ in range(w)]
        while time.time() < self.stop_at:
            f = rnd.choice(fns)
            try:
                f(rnd)
            except Exception as e:                                     # noqa: BLE001
                self.note(f.__name__, f"{type(e).__name__}: {e}")

    def run(self, duration, sample_every=1.0):
        self.stop_at = time.time() + duration
        ts = [threading.Thread(target=self.worker, args=(i,), daemon=True) for i in range(self.clients)]
        rss, t0 = [], time.time()
        [t.start() for t in ts]
        while time.time() < self.stop_at:
            rss.append((time.time() - t0, rss_mb()))
            time.sleep(sample_every)
        stuck = []
        for t in ts:
            t.join(self.deadline + 10)
            if t.is_alive():
                stuck.append(t.name)
        return rss, stuck

    def drain(self, wait=30.0):
        e, t1 = self.eng, time.time() + wait
        while time.time() < t1 and (e.q or e.act or e.cur is not None):
            time.sleep(0.05)


def check(sk: Soak, rss, stuck, rss_mb_bound=50.0, warm=0.25) -> list[str]:
    from kyojin_core.engine.sched import pc_keep
    e, bad = sk.eng, []
    sk.drain()
    bad += sk.fail[:20] + [f"... {len(sk.fail)} failures" for _ in [0] if len(sk.fail) > 20]
    if stuck:
        bad.append(f"stuck client threads: {stuck}")
    if e.q or e.act or e.cur is not None:
        bad.append(f"not drained: q={len(e.q)} act={len(e.act)} cur={e.cur is not None}")
    allowed = {e.sid} | {k[0] for k in e.kept}
    leak = set(e.pool.sess) - allowed
    if leak:
        bad.append(f"leaked sessions {sorted(leak)} (kept {[k[0] for k in e.kept]}, sid {e.sid})")
    if len(e.kept) > pc_keep():
        bad.append(f"kept {len(e.kept)} > KYOJIN_PC_KEEP {pc_keep()}")
    if e.stats.get("errors") or e.stats.get("oom"):
        bad.append(f"engine errors {e.stats.get('errors')} oom {e.stats.get('oom')}")
    if len(rss) >= 8:
        k = max(3, len(rss) // 10)
        base = statistics.median(m for _, m in rss[int(len(rss) * warm):int(len(rss) * warm) + k])
        end = statistics.median(m for _, m in rss[-k:])
        if end - base > rss_mb_bound:
            bad.append(f"RSS grew {end - base:.1f} MB (> {rss_mb_bound}) after warm-up: {base:.0f} -> {end:.0f}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--clients", type=int, default=8)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--delay", type=float, default=0.001, help="seconds per toy step (requests really overlap)")
    ap.add_argument("--rss-mb", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write the RSS curve + counts as JSON")
    a = ap.parse_args()
    eng, srv = build_server(a.slots, a.delay)
    sk = Soak(eng, srv.server_address[1], a.clients, a.seed)
    rss, stuck = sk.run(a.duration, sample_every=max(1.0, a.duration / 360))
    bad = check(sk, rss, stuck, a.rss_mb)
    total = sum(sk.count.values())
    print(f"requests {total} {sk.count} stats {dict(eng.stats)} rss {rss[0][1]:.0f} -> {rss[-1][1]:.0f} MB kept {len(eng.kept)} sess {len(eng.pool.sess)}")
    if a.out:
        json.dump(dict(count=sk.count, rss=rss, bad=bad, stats=dict(eng.stats)), open(a.out, "w"))
    srv.shutdown(); srv.server_close(); eng.stop()
    for b in bad:
        print("FAIL", b)
    print("SOAK", "FAIL" if bad else "OK")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
