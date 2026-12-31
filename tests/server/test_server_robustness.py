"""What clients can do to the common server: malformed bodies, unread bodies on a kept connection, leaving early, errors inside an open stream, requests around a stop."""
import http.client
import json
import re
import socket
import threading
import time

import pytest

from kyojin_core.server import App, make_server
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily

MSG = [{"role": "user", "content": "hi"}]


class Srv:
    def __init__(self, eng=None, tok=None):
        self.eng, self.logs = eng or FakeEngine(ctx=4096), []
        self.app = App(self.eng, tok or ByteTok(), FakeFamily(), "toy", defaults={"temperature": 0.0}, stop_ids={1}, log=self.logs.append)
        self.srv = make_server(self.app, "127.0.0.1", 0)
        self.addr = self.srv.server_address[:2]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def post(self, path, body):
        c = http.client.HTTPConnection(*self.addr, timeout=10)
        c.request("POST", path, body if isinstance(body, (bytes, str)) else json.dumps(body))
        r = c.getresponse()
        out = r.status, r.read()
        c.close()
        return out

    def raw(self, data, wait=2.0):
        """all the server says to these bytes"""
        with socket.create_connection(self.addr, timeout=wait) as c:
            c.sendall(data)
            out = b""
            try:
                while d := c.recv(65536):
                    out += d
            except (TimeoutError, ConnectionResetError):
                pass
        return out


@pytest.fixture
def serve():
    made = []

    def make(*a, **k):
        made.append(Srv(*a, **k))
        return made[-1]
    yield make
    for s in made:
        s.srv.shutdown()
        s.srv.server_close()


@pytest.mark.parametrize("path,body,names", [
    ("/v1/chat/completions", {"messages": 5}, "messages"),
    ("/v1/chat/completions", {"messages": [{"role": "assistant", "content": "", "tool_calls": 5}]}, "tool_calls"),
    ("/v1/chat/completions", '{"messages": [{"role": "user", "content": "x"}], "top_k": Infinity}', "top_k"),
    ("/v1/chat/completions", {"messages": MSG, "temperature": 10 ** 400}, "temperature"),
    ("/v1/chat/completions", '{"messages":' + "[" * 200000, "JSON"),
    ("/tokenize", {"prompt": 5}, "prompt"),
    ("/v1/completions", {"prompt": [True, 2]}, "prompt"),
    ("/v1/completions", {"prompt": [5, 99999]}, "99999"),
], ids=["messages", "tool_calls", "top_k", "temperature", "nesting", "tokenize", "bool-id", "id-outside-vocabulary"])
def test_a_malformed_field_is_a_400_that_names_it(serve, path, body, names):
    status, raw = serve().post(path, body)
    assert status == 400 and names in json.loads(raw)["error"]["message"], (status, raw[:200])


BODY = b'{"a": 1}'
GET = b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"


@pytest.mark.parametrize("head,body,second", [
    (b"POST /nope HTTP/1.1\r\nHost: x\r\nContent-Length: 8\r\n\r\n", BODY, True),
    (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n", b"8\r\n" + BODY + b"\r\n0\r\n\r\n", False),
    (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n\r\n", BODY, False),
], ids=["unknown-path", "chunked", "bad-length"])
def test_an_unread_body_is_never_taken_for_the_next_request(serve, head, body, second):
    """the body is skipped (the connection serves on) or the connection ends"""
    out = serve().raw(head + body + GET)
    codes = re.findall(rb"HTTP/1\.1 (\d+) [A-Z]", out)
    assert codes[1:] == ([b"200"] if second else []) and codes[0] in (b"400", b"404") and b"<!DOCTYPE" not in out, out[:400]


def test_a_client_that_resets_the_connection_prints_no_traceback(serve, capfd):
    import struct
    s = serve()
    c = socket.create_connection(s.addr)
    c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    c.sendall(b"GET /hea")
    time.sleep(0.1)
    c.close()
    time.sleep(0.2)
    assert "Traceback" not in capfd.readouterr().err


class BreaksAt(ByteTok):
    def decode(self, ids):
        if ord("w") in ids:
            raise ValueError("cannot decode")
        return super().decode(ids)


def test_an_error_inside_an_open_stream_is_an_event_not_a_second_reply(serve):
    out = serve(tok=BreaksAt()).raw(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 32\r\n\r\n" + b'{"prompt": "hi", "stream": true}')
    assert out.count(b"HTTP/1.") == 1 and b'"error"' in out and out.rstrip().endswith(b"data: [DONE]"), out[-400:]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("silent", [False, True], ids=["decoding", "waiting"])
def test_a_client_that_left_frees_its_request(serve, stream, silent):
    """also when nothing is written to it: a plain reply, or a stream still waiting for its first token"""
    class Eng(FakeEngine):
        def submit(self, ids, **kw):
            from tests.server.fakes import FakeHandle
            self.h = FakeHandle(self)

            def run():
                end = time.time() + 20
                while not self.h.cancelled.is_set() and time.time() < end:
                    if not silent:
                        self.h.events.put(("tok", 65))
                    time.sleep(0.02)
            threading.Thread(target=run, daemon=True).start()
            return self.h
    s = serve(Eng(ctx=4096))
    c = socket.create_connection(s.addr)
    body = json.dumps({"prompt": "hi", "stream": stream}).encode()
    c.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    time.sleep(0.3)
    assert not s.eng.h.cancelled.is_set()
    c.close()
    assert s.eng.h.cancelled.wait(4.0)


@pytest.fixture
def engine(monkeypatch):
    pytest.importorskip("torch")
    from tests.server import schedule_fuzz as SF
    return SF.make(monkeypatch, "torch", 2, False)[0]


def test_a_request_or_an_action_after_the_stop_ends_at_once(engine):
    """the serving thread has ended its queue but is still alive: nobody would ever answer what comes after"""
    out, hold = threading.Event(), threading.Event()

    def run():
        engine._serve_loop()
        out.set()
        hold.wait(10)
    engine._thread = threading.Thread(target=run, daemon=True)
    engine._thread.start()
    with engine.cv:
        engine._stop = True
        engine.cv.notify_all()
    assert out.wait(5)
    try:
        assert engine.submit([40, 41], max_new=2).events.get(timeout=2)[1] == "shutdown"
        assert engine.run_exclusive(lambda: 7, timeout=2) == 7
    finally:
        hold.set()


def test_an_exclusive_action_does_not_wait_for_requests_that_came_after_it(engine):
    from kyojin_core.server.slot_files import Exclusive
    first = engine.submit([40, 41, 42], max_new=30)
    engine._guarded_step()
    engine.ctl.append(Exclusive(lambda: None))
    after = engine.submit([50, 51, 52], max_new=30)
    for _ in range(200):
        if not engine._busy():
            break
        engine._guarded_step()
    assert first.session.done_sent and not after.session.t_first and engine.q
