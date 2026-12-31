"""Many users on one toy server (tests/server/test_many_users.py): the engines under test and the client mix. Real HTTP, real scheduler, toy models on the CPU.

A client either reads its whole answer (compared with the same request computed alone) or leaves: during the prompt read, after some tokens, or on a stop string.
At the end the engine holds no lane, no queued request, and no session beside the kept ones."""
from __future__ import annotations

import http.client
import json
import os
import random
import threading
import time

from kyojin_core.server import App, make_server
from tests.server.fakes import ByteTok, FakeFamily

CTX = 400
mp_env = os.environ.get


class AsciiTok(ByteTok):
    def __len__(self):
        return 97


def torch_engine(mp, slots, spec, delay):
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.test_batch_engine import BPool
    mp.setenv("KYOJIN_SPEC", "1" if spec else "0")
    mp.setenv("KYOJIN_PC_MIN", "16")
    eng = BatchGraphEngine(BPool(slots, delay), ctx=CTX, slots=slots, log=lambda *a: None)
    from tests.server.test_graph_engine import ref_text
    return eng, lambda ids, n: ref_text(bytes(ids).decode(), n)


def mlx_engine(mp, slots, spec, delay):
    """the MLX engine over the fake lanes of test_mlx_batch_4u / test_mlx_batch_spec (the token is a hash of the whole history: a wrong row shows at once),
    with every stepper call the lone lane and the pipelined wave make"""
    import mlx.core as mx
    import numpy as np
    from kyojin_core.backends import mlx_batch_decode as BD
    from kyojin_core.backends import mlx_memory
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.spec import state_iface as SI
    from tests.server import test_mlx_batch_4u as F
    from tests.server import test_mlx_batch_spec as S

    class Whole:
        """the calls of Stepper the fakes of the batch tests leave out"""
        whole_chunks = not int(mp_env("KYOJIN_MLX_MIX_ROWS", "0"))

        def prefill(self, ids):
            if self.whole_chunks:
                return super().prefill(ids)
            if hasattr(self, "aux_rows"):
                self.aux_rows = [np.array(list(ids), dtype=np.int64)]
            return F.Lane.step(self, ids)                              # a mixed step's slices are not cut at the chunk grid

        def step(self, ids, rows="last", return_argmax=False):
            time.sleep(delay)
            if rows != "all":
                return super().step(ids)
            am = [super(Whole, self).step([t]) for t in ids]
            return am, mx.array(list(ids))

        def step_argmax(self, ids, taps=True):
            return self.step(ids)

        def pipeline_ok(self):
            return not getattr(self, "aux", None)

        def pipeline_rows_ok(self):
            return True

        def launch_argmax(self, t):
            return mx.array(self.step([int(t)]))

        launch_plain = launch_argmax

    class Plain(Whole, F.Lane):
        def rebuild(self):
            return Plain()

    class Spec(Whole, S.SpecLane):
        def rebuild(self):
            return Spec()

    def slow(fn):
        def run(*a, **k):
            time.sleep(delay)
            return fn(*a, **k)
        return run

    def launch(lanes, toks):
        return mx.array(F.fake_batch_step(lanes, [int(t) for t in (toks.tolist() if hasattr(toks, "tolist") else toks)])[1])
    mp.setattr(BD, "batch_step", slow(F.fake_batch_step))
    mp.setattr(BD, "batch_launch", slow(launch), raising=False)
    mp.setattr(BD, "batch_prefill", slow(F.fake_batch_prefill), raising=False)
    mp.setattr(BD, "batch_verify", slow(S.fake_batch_verify))
    mp.setattr("kyojin_core.server.mlx_batch.BATCH_PREFILL", "1")
    mp.setattr("kyojin_core.server.mlx_batch.PF_CHUNK", F.G)
    mp.setattr(ME, "mx_argmax", S.pick)
    mp.setattr(ME, "_snap_parts", lambda snap, tail=None: {id(snap): 1})
    mp.setattr(SI, "snapshot_states", lambda st, light=False: len(st["h"]))
    mp.setattr(SI, "restore_states", lambda st, snap: st.__setitem__("h", st["h"][:snap]))
    mp.setattr(SI, "rewind_states", lambda st, snap, keep, rows=None: st.__setitem__("h", st["h"][:snap + keep]) or True)
    mp.setattr(mlx_memory, "CACHE_LIMIT", None)
    mp.setenv("KYOJIN_SPEC", "1" if spec else "0")
    st = Spec() if spec else Plain()
    eng = ME.MlxEngine(lambda: st, ctx=CTX, log=lambda *a: None, pick=S.pick, chunk=F.C, slots=slots)
    eng.after_load = lambda: (setattr(eng, "batch_slots", slots), setattr(eng, "n_snaps", 8), setattr(eng, "_snap_budget_bytes", 6), setattr(eng, "batch_pf_full", True))
    return eng, lambda ids, n: bytes(F.ref(ids, n)).decode()


ENGINES = {"torch": torch_engine, "mlx": mlx_engine}


class Server:
    def __init__(self, mp, kind, slots=4, spec=False, delay=0.0005):
        self.eng, self.solo = ENGINES[kind](mp, slots, spec, delay)
        self.logs = []
        self.eng.log = lambda *a: self.logs.append(" ".join(map(str, a)))
        self.eng.start()
        assert self.eng.ready.wait(30) and self.eng.load_error is None
        getattr(self.eng, "after_load", lambda: None)()
        self.app = App(self.eng, AsciiTok(), FakeFamily(), "toy", defaults={"temperature": 0.0}, stop_ids=set(), log=lambda *a: self.logs.append(" ".join(map(str, a))))
        self.srv = make_server(self.app, "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.eng.stop()

    def post(self, body, path="/v1/completions", timeout=60):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        return c, c.getresponse()

    def idle(self, timeout=20.0) -> dict:
        """wait for no request in flight; what is still held then (empty = clean)"""
        eng, end = self.eng, time.time() + timeout
        while time.time() < end and (eng.q or eng._busy() or eng.cur is not None):
            time.sleep(0.01)
        left = {}
        if eng.q or eng._busy() or eng.cur is not None:
            left["in flight"] = (len(eng.q), len(eng._lanes()), eng.cur)
        pool = getattr(eng, "pool", None)
        if pool is not None:
            extra = set(pool.sess) - {eng.sid} - {e[0] for e in eng.kept}
            if extra:
                left["sessions"] = extra
        while time.time() < end and self.app.metrics.running:
            time.sleep(0.01)
        if self.app.metrics.running:
            left["replies"] = len(self.app.metrics.running)
        return left


def sse(resp, leave_after=None):
    """(text, finish, error, done) of a stream; leave_after = stop reading after that many text pieces"""
    out, finish, err, n = [], None, None, 0
    for line in resp:
        line = line.decode().strip()
        if line == "data: [DONE]":
            return "".join(out), finish, err, True
        if not line.startswith("data: "):
            continue
        o = json.loads(line[6:])
        if "error" in o:
            err = o["error"]["message"]
            continue
        for ch in o.get("choices") or ():
            t = ch.get("text") or ""
            if t:
                out.append(t)
                n += 1
                if leave_after is not None and n >= leave_after:
                    return "".join(out), finish, err, False
            finish = ch.get("finish_reason") or finish
    return "".join(out), finish, err, False


def prompts(rnd, shared):
    kind = rnd.random()
    tail = [rnd.randint(33, 95) for _ in range(rnd.choice((1, 3, 9, 20, 47)))]
    if kind < 0.5:
        return rnd.choice(shared)[:rnd.choice((40, 64, 100, 150))] + tail
    if kind < 0.8:
        return tail
    return [rnd.randint(33, 95) for _ in range(rnd.choice((130, 200, 333)))]


class Crowd:
    KINDS = ("plain", "stream", "stop", "leave_prefill", "leave_decode", "ctx", "toolong", "bad")

    def __init__(self, server, users, per_user, seed=0, kinds=KINDS):
        self.sv, self.users, self.per_user, self.seed, self.kinds = server, users, per_user, seed, kinds
        rnd = random.Random(seed)
        self.shared = [[rnd.randint(33, 95) for _ in range(150)] for _ in range(2)]
        self.bad, self.count, self.lock = [], {}, threading.Lock()

    def one(self, rnd, kind):
        sv = self.sv
        ids, n = prompts(rnd, self.shared), rnd.randint(1, 40)
        n = min(n, CTX - 1 - len(ids))
        if kind == "bad":
            c, r = sv.post(rnd.choice(({"prompt": []}, {"prompt": ids, "max_tokens": 0}, {"prompt": ids, "temperature": "x"}, {"prompt": None})))
            raw = r.read()
            c.close()
            return None if r.status == 400 and b"error" in raw else f"{r.status} {raw[:80]}"
        if kind == "toolong":
            c, r = sv.post({"prompt": [40] * (CTX + rnd.randint(0, 5))})
            raw = r.read()
            c.close()
            return None if r.status == 400 and b"context" in raw else f"{r.status} {raw[:80]}"
        if kind == "ctx":                                              # no max_tokens: the answer ends at the context limit
            ids = (ids * 40)[:CTX - rnd.randint(1, 30)]
            c, r = sv.post({"prompt": ids})
            o = json.loads(r.read())
            c.close()
            want = sv.solo(ids, CTX - 1 - len(ids))
            got = o.get("choices", [{}])[0]
            return None if (got.get("text"), got.get("finish_reason")) == (want, "length") else f"{r.status} {len(ids)} {o} != {want!r}"
        want = sv.solo(ids, n)
        if kind == "plain":
            c, r = sv.post({"prompt": ids, "max_tokens": n})
            o = json.loads(r.read())
            c.close()
            got = o.get("choices", [{}])[0]
            ok = (got.get("text"), got.get("finish_reason"), o.get("usage", {}).get("completion_tokens")) == (want, "length", n)
            return None if ok else f"{r.status} {o} != {want!r}"
        if kind == "stream":
            c, r = sv.post({"prompt": ids, "max_tokens": n, "stream": True})
            got = sse(r)
            c.close()
            return None if got == (want, "length", None, True) else f"{got} != {want!r}"
        if kind == "stop":
            a = rnd.randint(0, max(0, n - 1))
            word = want[a:a + rnd.randint(1, 4)]
            c, r = sv.post({"prompt": ids, "max_tokens": n, "stream": True, "stop": [word, "~never~"]})
            got = sse(r)
            c.close()
            return None if got == (want[:want.find(word)], "stop", None, True) else f"stop {word!r}: {got} != {want!r}"
        if kind == "leave_prefill":
            c = http.client.HTTPConnection("127.0.0.1", sv.port, timeout=30)
            c.request("POST", "/v1/completions", json.dumps({"prompt": ids, "max_tokens": 60, "stream": rnd.random() < 0.5}))
            time.sleep(rnd.random() * 0.02)
            c.close()
            return None
        if kind == "leave_decode":
            c, r = sv.post({"prompt": ids, "max_tokens": 60, "stream": True})
            got = sse(r, leave_after=rnd.randint(1, 10))
            r.close()
            c.close()
            full = sv.solo(ids, min(60, CTX - 1 - len(ids)))
            return None if full.startswith(got[0]) else f"{got} is no start of {full!r}"
        raise AssertionError(kind)

    def user(self, i):
        rnd = random.Random(self.seed * 1000 + i)
        for _ in range(self.per_user):
            kind = rnd.choice(self.kinds)
            try:
                err = self.one(rnd, kind)
            except Exception as exc:                                   # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
            with self.lock:
                self.count[kind] = self.count.get(kind, 0) + 1
                if err:
                    self.bad.append(f"{kind}: {err}"[:400])

    def run(self, deadline=90.0):
        ts = [threading.Thread(target=self.user, args=(i,), daemon=True) for i in range(self.users)]
        [t.start() for t in ts]
        end = time.time() + deadline
        [t.join(max(0.0, end - time.time())) for t in ts]
        stuck = sum(t.is_alive() for t in ts)
        if stuck:
            self.bad.append(f"{stuck} clients hang")
        left = self.sv.idle()
        if left:
            self.bad.append(f"left after the last answer: {left}")
        return self.bad
