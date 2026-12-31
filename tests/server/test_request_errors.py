"""A request that fails mid-generation (OOM or any exception) gets an error and a closed stream, the server stays up and the next request works:
the HTTP layer (dead engine thread, memory / error events, /v1/stats request_errors) without torch; BatchGraphEngine (one slot and several; an OOM at
token k whose cleanup also fails, a failed admission, a failed batch cleanup) with the toy torch executor. Before this, each of the engine cases
left the client waiting forever (the request never got its terminal event, or the engine thread died)."""
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from kyojin_core.server import App, make_server
from kyojin_core.server import http as H
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily, FakeHandle

CHAT = {"messages": [{"role": "user", "content": "go"}], "max_tokens": 40}


def call(url, body, timeout=10):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def stats(url):
    with urllib.request.urlopen(url + "/v1/stats", timeout=10) as r:
        return json.loads(r.read())


def ends_with_error(raw: bytes) -> bool:
    frames = [f[6:] for f in raw.decode().split("\n\n") if f.startswith("data: ")]
    return frames[-1] == "[DONE]" and any('"error"' in f for f in frames[:-1])


@pytest.fixture
def http_srv(monkeypatch):
    monkeypatch.setattr(H, "EVENT_POLL_S", 0.1)
    made = []

    def build(eng):
        logs = []
        app = App(eng, ByteTok(), FakeFamily(), "fake", defaults={"temperature": 0.0}, stop_ids={0}, log=logs.append)
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append(s)
        return f"http://127.0.0.1:{s.server_address[1]}", logs
    yield build
    for s in made:
        s.shutdown()
        s.server_close()


class DeadEngine(FakeEngine):
    """the serving thread died: submitted requests never get a single event"""

    def submit(self, ids, **kw):
        return FakeHandle(self)

    def alive(self):
        return False


def test_dead_engine_thread_ends_the_request_with_an_error(http_srv):
    url, logs = http_srv(DeadEngine())
    t0 = time.time()
    c, raw = call(url + "/v1/chat/completions", {**CHAT, "stream": True})
    assert c == 200 and ends_with_error(raw)
    c, raw = call(url + "/v1/completions", {"prompt": "a"})
    assert c == 500 and json.loads(raw)["error"]["type"] == "server_error"
    assert time.time() - t0 < 5
    assert stats(url)["request_errors"] == 2
    assert sum("engine thread is gone" in m for m in logs) == 2 and sum("request failed: error" in m for m in logs) == 2


class FailingEngine(FakeEngine):
    """the next request ends with ("done", reason) after k tokens (engines put memory / error after their own cleanup)"""
    plan = []

    def _run(self, h, n_prompt, limit):
        if not self.plan:
            return super()._run(h, n_prompt, limit)
        reason, k = self.plan.pop(0)
        for b in self.reply[:k]:
            h.events.put(("tok", b))
        with self.lock:
            self.live -= 1
        h.events.put(("done", reason, {"prompt_tokens": n_prompt, "completion_tokens": k, "cached_tokens": 0, "queue_s": 0.0, "ttft_s": 0.0,
                                       "total_s": 0.0, "error": "OutOfMemoryError: CUDA out of memory" if reason == "memory" else "RuntimeError: boom"}))


def test_memory_and_error_events_close_the_stream_and_are_counted(http_srv):
    eng = FailingEngine()
    eng.plan = [("memory", 3), ("memory", 3), ("error", 2), ("error", 2)]
    url, logs = http_srv(eng)
    c, raw = call(url + "/v1/chat/completions", {**CHAT, "stream": True})
    assert c == 200 and ends_with_error(raw) and b"memory" in raw
    c, raw = call(url + "/v1/chat/completions", CHAT)
    assert c == 503 and b"memory" in raw
    c, raw = call(url + "/v1/chat/completions", {**CHAT, "stream": True})
    assert c == 200 and ends_with_error(raw) and b"engine error" in raw
    c, raw = call(url + "/v1/chat/completions", CHAT)
    assert c == 500
    c, raw = call(url + "/v1/chat/completions", CHAT)                       # the next request works
    assert c == 200 and json.loads(raw)["choices"][0]["message"]["content"] == "Hello, wörld! 日本語 🙂"
    assert stats(url)["request_errors"] == 4
    lines = [m for m in logs if "request failed:" in m]
    assert len(lines) == 4 and "CUDA out of memory" in lines[0] and "boom" in lines[2]


# ---------------------------------------------------------------------------------------------- engines (toy torch executor)

def _oom(msg="CUDA out of memory. Tried to allocate 82.00 MiB"):
    torch = pytest.importorskip("torch")
    return torch.cuda.OutOfMemoryError(msg)


class _Plan:
    """raise `exc` on the n-th executor run from now (1 = the next one), and on the `times` - 1 runs after it"""

    def __init__(self):
        self.n, self.exc, self.calls = None, None, 0

    def arm(self, n, exc, times=1):
        self.n, self.exc, self.calls, self.times = n, exc, 0, times

    def tick(self):
        if self.n is None:
            return
        self.calls += 1
        if self.calls >= self.n:
            exc, self.times = self.exc, self.times - 1
            if not self.times:
                self.n, self.exc = None, None
            raise exc


def _engine_srv(monkeypatch, eng):
    monkeypatch.setattr(H, "EVENT_POLL_S", 0.1)
    eng.start()
    app = App(eng, ByteTok(), FakeFamily(), "toy", defaults={"temperature": 0.0}, stop_ids={1}, log=lambda *a: None)
    s = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}"


def _stop(s, eng):
    s.shutdown()
    s.server_close()
    eng.stop()


@pytest.fixture
def graph_srv(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.test_graph_engine import ToyEx, ToyPool
    monkeypatch.setenv("KYOJIN_SPEC", "0")                              # plain decode: one executor run per token
    plan = _Plan()

    class PlanEx(ToyEx):
        def run(self, tokens, pos, head_rows="last"):
            plan.tick()
            return super().run(tokens, pos, head_rows)

    class PlanPool(ToyPool):
        open_fail = []

        def open(self):
            if self.open_fail:
                raise self.open_fail.pop(0)
            self._n += 1
            self.sess[self._n] = dict(ex=PlanEx(), pos=0, logits=None)
            return self._n

    eng = BatchGraphEngine(PlanPool(), slots=1, ctx=512, log=lambda *a: None)
    s, url = _engine_srv(monkeypatch, eng)
    yield eng, url, plan
    _stop(s, eng)


@pytest.mark.parametrize("stream", [False, True])
def test_graph_engine_oom_at_token_k_whose_reset_also_fails(graph_srv, stream):
    from kyojin_core.server.batch_engine import OOM_AGAIN
    from tests.server.test_graph_engine import ref_text
    eng, url, plan = graph_srv
    plan.arm(6, _oom(), times=2 * (OOM_AGAIN + 1))                      # prefill = run 1, token k = 5 decoded; every step run again too
    eng.pool.open_fail.append(_oom("CUDA out of memory (reset)"))      # the error path's session reset OOMs too
    c, raw = call(url + "/v1/chat/completions", {**CHAT, "stream": stream})
    if stream:
        assert c == 200 and ends_with_error(raw) and b"memory" in raw
    else:
        assert c == 503 and b"memory" in raw
    c, raw = call(url + "/v1/chat/completions", CHAT)                   # the server stays up, the next request works
    assert c == 200 and json.loads(raw)["choices"][0]["message"]["content"] == ref_text("go\nA:", 40)
    assert eng.alive() and stats(url)["request_errors"] == 1


def test_graph_engine_generic_exception_at_token_k(graph_srv):
    from tests.server.test_graph_engine import ref_text
    eng, url, plan = graph_srv
    plan.arm(4, RuntimeError("boom"))
    c, raw = call(url + "/v1/chat/completions", {**CHAT, "stream": True})
    assert c == 200 and ends_with_error(raw)
    c, raw = call(url + "/v1/chat/completions", CHAT)
    assert c == 200 and json.loads(raw)["choices"][0]["message"]["content"] == ref_text("go\nA:", 40)
    assert eng.stats["errors"] == 1 and stats(url)["request_errors"] == 1


@pytest.fixture
def batch_srv(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.test_batch_engine import BPool
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 2)
    made = []

    def build(slots=4):
        pool = BPool(slots, delay=0.003)
        eng = BatchGraphEngine(pool, ctx=512, slots=slots, log=lambda *a: None)
        s, url = _engine_srv(monkeypatch, eng)
        made.append((s, eng))
        return eng, url
    yield build
    for s, eng in made:
        _stop(s, eng)


def _concurrent(url, prompts, n=30):
    got = {}

    def one(i):
        got[i] = call(url + "/v1/chat/completions", {"messages": [{"role": "user", "content": prompts[i]}], "max_tokens": n})
    ts = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    [t.start() for t in ts]
    [t.join(15) for t in ts]
    return got


def test_batch_engine_failed_admission_ends_that_request_only(batch_srv):
    from tests.server.test_graph_engine import ref_text
    eng, url = batch_srv()
    orig, armed = eng.pool.open, {"left": 2}                            # the admission and its one retry (test_oom_retry: one failure recovers)

    def open_oom():
        if armed["left"]:
            armed["left"] -= 1
            raise _oom()
        return orig()
    eng.pool.open = open_oom                                            # the first new batch slot cannot get its KV
    prompts = ["go", "ab", "xyz", "hello"]
    got = _concurrent(url, prompts)
    assert len(got) == 4                                                # every client got an answer (none left waiting)
    codes = sorted(c for c, _ in got.values())
    assert codes == [200, 200, 200, 503], codes
    for i, (c, raw) in got.items():
        if c == 200:
            assert json.loads(raw)["choices"][0]["message"]["content"] == ref_text(prompts[i] + "\nA:", 30)
    c, raw = call(url + "/v1/chat/completions", CHAT)
    assert c == 200 and eng.alive() and stats(url)["request_errors"] == 1


def test_batch_engine_failed_cleanup_still_ends_every_request(batch_srv):
    from tests.server.test_graph_engine import ref_text
    eng, url = batch_srv()
    orig_batch, orig_close, armed = eng.pool.decode_batch, eng.pool.close, {"batch": 1, "close": 1}

    def bad_batch(nxt):
        if armed["batch"] and len(nxt) > 1:
            armed["batch"] -= 1
            raise RuntimeError("boom in the batched step")
        return orig_batch(nxt)

    def bad_close(sid):
        if armed["close"] and not armed["batch"]:
            armed["close"] -= 1
            raise RuntimeError("close failed too")
        return orig_close(sid)
    eng.pool.decode_batch, eng.pool.close = bad_batch, bad_close
    got = _concurrent(url, ["go", "ab", "xyz", "hello"])
    assert len(got) == 4 and all(c in (200, 500) for c, _ in got.values()) and any(c == 500 for c, _ in got.values())
    assert armed == {"batch": 0, "close": 0}                            # both faults really fired
    c, raw = call(url + "/v1/chat/completions", CHAT)
    assert c == 200 and json.loads(raw)["choices"][0]["message"]["content"] == ref_text("go\nA:", 40) and eng.alive()


def test_a_clone_that_raises_closes_the_session_opened_for_it(batch_srv):
    eng, _ = batch_srv()
    before = set(eng.pool.sess)

    def boom(*a, **k):
        raise _oom()
    eng.pool.clone_prefix = boom
    dst = eng.pool.open()
    with pytest.raises(Exception):
        eng._clone_or_close(dst, eng.sid, [1, 2, 3], [1, 2])
    assert set(eng.pool.sess) == before                                 # no pool slot leaked (max_sessions would refuse later requests)
