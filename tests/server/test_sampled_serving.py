"""The server around a sampled reply: queued tokens in one detokenization and frame, tokenizer calls side by side, one vision release a prefill piece,
fork points learned from concurrent submits. No torch, no mlx."""
import collections
import contextlib
import json
import sys
import threading
import types
import urllib.request

import pytest

from kyojin_core.server import http as H
from kyojin_core.server import stream as ST
from kyojin_core.server.app import App
from kyojin_core.server.engine import Engine
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily, FakeHandle

TEXT = "abcdefghij" * 4


class Queued(FakeEngine):
    """every token is already queued when the reply loop starts (a speculative round that ran ahead of the client)"""

    def submit(self, ids, **_kw):
        h = FakeHandle(self)
        for b in TEXT.encode():
            h.events.put(("tok", b))
        h.events.put(("done", "stop", {"prompt_tokens": len(ids), "completion_tokens": len(TEXT), "cached_tokens": 0, "queue_s": 0.0,
                                       "ttft_s": 0.001, "total_s": 0.002}))
        return h


@pytest.mark.parametrize("path,body", [("/v1/completions", {"prompt": "x"}), ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]})])
def test_queued_tokens_go_out_together(path, body, monkeypatch):
    batches, real = [], ST.Reply.push_many
    monkeypatch.setattr(ST.Reply, "push_many", lambda self, toks: (batches.append(len(toks)), real(self, toks))[1])
    app = App(Queued(ctx=4096), ByteTok(), FakeFamily(), "toy", defaults={"temperature": 0.0}, stop_ids=set(), log=lambda *a: None)
    srv = H.make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}{path}", data=json.dumps({**body, "stream": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read().decode()
    finally:
        srv.shutdown()
        srv.server_close()
    chunks = [json.loads(f[6:]) for f in raw.split("\n\n") if f.startswith("data: {")]
    texts = [c["choices"][0].get("text") or c["choices"][0].get("delta", {}).get("content") or "" for c in chunks]
    assert "".join(texts) == TEXT and batches == [len(TEXT)] and sum(map(bool, texts)) == 1


def test_accepted_connections_have_nodelay():
    assert H.NODELAY is True
    assert H.make_handler(types.SimpleNamespace()).disable_nagle_algorithm is True


def test_a_rust_tokenizer_is_not_locked_and_another_one_is():
    Rust = type("Tokenizer", (ByteTok,), {"__module__": "tokenizers"})
    wrapped = ByteTok()
    wrapped.tj = Rust()
    for tk in (Rust(), wrapped):
        assert isinstance(App(FakeEngine(), tk, FakeFamily(), "m").tok_lock, contextlib.nullcontext)
    assert type(App(FakeEngine(), ByteTok(), FakeFamily(), "m").tok_lock) is type(threading.Lock())


def test_building_the_vocabulary_holds_the_tokenizer_lock_per_call_only():
    held = []

    class Tk(ByteTok):
        def decode(self, ids):
            held.append(app.tok_lock.locked())
            if ids == [100]:                                             # in the middle of the build: another request tokenizes
                t = threading.Thread(target=lambda: held.append(app.encode("hi") == [104, 105]))
                t.start()
                t.join(5)
                assert not t.is_alive()
            return super().decode(ids)

    app = App(FakeEngine(), Tk(), FakeFamily(), "m")
    app.constraints().vocab()
    assert held and all(held)


def test_three_images_release_the_tower_once():
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine

    class Vision:
        stats = {"encodes": 0}
        outs = releases = 0

        def out(self, _plan):
            self.outs += 1
            self.stats["encodes"] += 1

        def release(self):
            self.releases += 1

        def is_cached(self, _key):
            return True

    v = Vision()
    spans = [types.SimpleNamespace(start=10 * i, end=10 * i + 5, plan=type("Plan", (), {"key": i})(), vision=v) for i in range(3)]
    ex = types.SimpleNamespace(vision=types.SimpleNamespace(done=False, spans=spans, at=0))
    eng = types.SimpleNamespace(pool=types.SimpleNamespace(sess={1: {"ex": ex}}), _enc=None)
    eng._encode_lane = lambda ln, rows: BatchGraphEngine._encode_lane(eng, ln, rows)
    BatchGraphEngine._encode_ahead(eng, [(types.SimpleNamespace(sid=1, encoded=set()), list(range(30)), None)])
    assert (v.outs, v.releases) == (3, 1)


def test_concurrent_submits_learn_fork_points_without_a_race(monkeypatch):
    from kyojin_core.engine import sched
    monkeypatch.setattr(sched, "pc_min", lambda: 1)
    monkeypatch.setattr(sched, "pc_keep", lambda: 4)
    errors = []

    class Watched(collections.deque):
        def __iter__(self):
            try:
                yield from super().__iter__()
            except RuntimeError as exc:                                  # _fork_cut swallows it: seen here
                errors.append(exc)
                raise

    eng = types.SimpleNamespace(fork_cuts=True, _recent=Watched(maxlen=64), _recent_lock=threading.Lock())
    prefix, got, old = list(range(200)), [], sys.getswitchinterval()

    def run(k):
        for i in range(200):
            got.append(Engine._fork_cut(eng, prefix + [1000 + k, i], ()))
    sys.setswitchinterval(1e-6)
    try:
        ts = [threading.Thread(target=run, args=(k,)) for k in range(16)]
        [t.start() for t in ts]
        [t.join() for t in ts]
    finally:
        sys.setswitchinterval(old)
    assert not errors and sum(1 for c in got if not c) == 1              # every request but the very first learned its fork point
