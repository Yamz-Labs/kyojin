"""What one streamed token costs the HTTP thread, counted in calls (never in time): the loop guard and the marker hold run on every token of every
user, on the interpreter lock the engine thread needs. Their results are checked against the plain definitions."""
import random
import sys

import pytest

from kyojin_core.chat.base import partial_suffix
from kyojin_core.server import loopguard as LG


def calls_of(fn) -> int:
    """Python + C calls made by fn()"""
    n = [0]

    def prof(_frame, event, _arg):
        n[0] += event in ("call", "c_call")
    sys.setprofile(prof)
    try:
        fn()
    finally:
        sys.setprofile(None)
    return n[0]


def plain_period(k: int, span: int):
    """the definition: after each token, the smallest period n whose run of `token == the token n back` is long enough"""
    ids, run = [], [0] * (LG.MAX_PERIOD + 1)

    def feed(t):
        i = len(ids)
        ids.append(t)
        for n in range(1, LG.MAX_PERIOD + 1):
            run[n] = run[n] + 1 if i >= n and ids[i] == ids[i - n] else 0
            if run[n] >= max(n * (k - 1), span - n):
                return n
        return None
    return feed


@pytest.mark.parametrize("guard,k,span", [(LG.ContentGuard, LG.CONTENT_PERIOD_K, LG.CONTENT_PERIOD_MIN_SPAN)])
def test_period_rule_equals_its_definition(guard, k, span):
    rnd, fired = random.Random(5), 0
    for case in range(120):
        g, ref = guard(), plain_period(k, span)
        vocab, period = rnd.choice([2, 3, 20, 5000]), rnd.choice([1, 2, 3, 7, 17, 31, 63, 64, 65])
        loop = [rnd.randrange(vocab) for _ in range(period)]
        toks = [rnd.randrange(vocab) for _ in range(rnd.randint(0, 90))] + loop * (700 // period) + [rnd.randrange(vocab) for _ in range(40)]
        for t in toks:                                       # it goes on after a hit too (the caller may drop one)
            hit, want = g.feed([t]), ref(t)
            assert (hit and hit["period"]) == want, (case, period, vocab)
            fired += want is not None
    assert fired > 500


def test_partial_suffix_equals_its_definition():
    def plain(buf, markers):
        return max((n for m in markers for n in range(1, len(m)) if buf.endswith(m[:n])), default=0)
    rnd, marks = random.Random(3), ("</think>", "<think>", "<|end|>", "<<a<<b", "[THINK]", "x", "")
    for _ in range(20000):
        m = rnd.choice(marks)
        buf = "".join(rnd.choice("<|/thinkab[ ") for _ in range(rnd.randint(0, 9))) + m[:rnd.randint(0, len(m))]
        pick = tuple(rnd.sample(marks, rnd.randint(0, 5)))
        assert partial_suffix(buf, pick) == plain(buf, pick), (buf, pick)


def test_calls_per_token_of_the_guard_and_the_marker_hold():
    toks = [(i * 7919) % 50021 for i in range(512)]
    for guard in (LG.ThinkGuard, LG.ContentGuard):
        g = guard()
        assert calls_of(lambda: [g.feed([t], f"w{t} ") for t in toks]) / len(toks) < 20, guard.__name__
    marks = ("</think>", "<|end_of_sentence|>", "<|tool_calls|>")
    assert calls_of(lambda: partial_suffix("a plain word", marks)) <= 16


class Wire:
    """the client side of a handler: what each write carried"""

    def __init__(self):
        self.writes = []

    def write(self, data):
        self.writes.append(bytes(data))
        return len(data)

    def flush(self):
        pass

    def frames(self):
        return [f for f in b"".join(self.writes).split(b"\r\n\r\n", 1)[1].split(b"\n\n") if f]


def handler(feed, body, path="chat"):
    """a request handler over a fake engine whose submit() returns the handle `feed` fills; -> (run, wire)"""
    from kyojin_core.engine.request import Handle
    from kyojin_core.server import App, make_server
    from tests.server.fakes import ByteTok, FakeEngine, FakeFamily

    class Eng(FakeEngine):
        def submit(self, ids, **kw):
            h = Handle(self)
            feed(h)
            return h

        def wake(self):
            pass
    srv = make_server(App(Eng(), ByteTok(), FakeFamily(), "toy", log=lambda *a: None), "127.0.0.1", 0)
    srv.server_close()
    cls = srv.RequestHandlerClass
    h = cls.__new__(cls)
    h.wfile, h.headers, h.request_version, h.requestline, h.client_address = Wire(), {}, "HTTP/1.1", "", ("127.0.0.1", 1)
    msg = {"messages": [{"role": "user", "content": "hi"}], "stream": True, **body}
    return (lambda: h._completion(msg, chat=True, anthropic=path == "anthropic")), h.wfile


def done(n):
    return ("done", "length", {"prompt_tokens": 3, "completion_tokens": n, "cached_tokens": 0, "queue_s": 0.0, "ttft_s": 0.001, "total_s": 0.01})


@pytest.mark.parametrize("path", ["chat", "anthropic"])
def test_tokens_already_there_leave_in_one_frame(path):
    text = b"the tokens of a round, or of a client thread that ran late"

    def feed(h):
        for b in text:
            h.events.put(("tok", b))
        h.events.put(done(len(text)))
    run, wire = handler(feed, {"max_tokens": 99}, path)
    run()
    got = [f for f in wire.frames() if b'"content":"' in f or b'"text_delta"' in f]
    said = [f for f in got if b'"content":""' not in f]
    assert len(said) == 1 and text in said[0]                                      # the queued tokens: one detokenization, one frame
    assert len(wire.writes) <= 6, len(wire.writes)


def test_a_token_is_on_the_wire_before_the_thread_waits_for_the_next():
    import threading
    import time
    box = []
    run, wire = handler(box.append, {"max_tokens": 9})
    t = threading.Thread(target=run, daemon=True)
    t.start()

    def wait_for(piece):
        end = time.time() + 10
        while piece not in b"".join(wire.writes) and time.time() < end:
            time.sleep(0.002)
        assert piece in b"".join(wire.writes), piece
    wait_for(b'"role":"assistant"')
    for b in b"xyz":
        box[0].events.put(("tok", b))
        wait_for(b'"content":"%c"' % b)
    box[0].events.put(done(3))
    t.join(10)
    assert not t.is_alive() and wire.frames()[-1] == b"data: [DONE]"


def test_a_client_that_left_cancels_the_request():
    box = []

    def feed(h):
        box.append(h)
        for b in b"abc":
            h.events.put(("tok", b))
    run, wire = handler(feed, {"max_tokens": 9})

    def write(data):
        if b'"content":"a"' in data:
            raise BrokenPipeError
        return len(data)
    wire.write = write
    run()
    assert box[0].cancelled.is_set()


def test_text_frames_are_the_json_of_their_object():
    import json
    text = 'a "q" \\ / \n\t\x01\x7f é\u2028 漢🙂 </think>'

    def feed(h):
        for b in text.encode():
            h.events.put(("tok", b))
        h.events.put(done(len(text.encode())))
    run, wire = handler(feed, {"max_tokens": 99})
    run()
    frames, got = [f[6:].decode() for f in wire.frames() if f.startswith(b"data: {")], ""
    for f in frames:
        o = json.loads(f)
        assert f == json.dumps(o, ensure_ascii=False, separators=(",", ":"))
        assert list(o)[:5] == ["id", "object", "created", "model", "choices"] and list(o["choices"][0]) == ["index", "delta", "finish_reason"]
        got += o["choices"][0]["delta"].get("content") or ""
    assert got == text


def test_a_streamed_token_builds_no_encoder_and_decodes_once(monkeypatch):
    import json
    from tests.server.fakes import ByteTok
    n, rnd, made, decoded = 400, random.Random(1), [0], [0]
    init, dec = json.JSONEncoder.__init__, ByteTok.decode

    def counted_init(self, *a, **k):
        made[0] += 1
        init(self, *a, **k)

    def counted_decode(self, ids):
        decoded[0] += len(ids) > 0
        return dec(self, ids)

    def feed(h):
        for _ in range(n):
            h.events.put(("tok", rnd.randrange(97, 123)))
        h.events.put(done(n))
    monkeypatch.setattr(json.JSONEncoder, "__init__", counted_init)
    monkeypatch.setattr(ByteTok, "decode", counted_decode)
    monkeypatch.setattr("kyojin_core.server.stream.VERIFY_LEFT", 0)      # the batched text is trusted (the first batches are read twice)
    run, wire = handler(feed, {"max_tokens": n + 1})
    run()
    assert len(wire.frames()) < n / 8
    assert made[0] < 10 and decoded[0] < n / 8, (made, decoded)          # two decodes a batch of queued tokens


def test_deepseek_text_is_scanned_once_per_token():
    from kyojin_core.chat.ds41_parse import StreamParser
    p, n = StreamParser(), [0]
    text = p._text

    def counted(out, final):
        n[0] += 1
        text(out, final)
    p._text = counted
    for i in range(100):
        assert p.feed(f"word{i} ") == [("reasoning", f"word{i} ")]
    assert n[0] == 100
