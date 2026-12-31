import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from kyojin_core.server import App, make_server
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily

REPLY = "Hello, wörld! 日本語 🙂"


@pytest.fixture
def srv():
    made = []

    def build(**kw):
        eng = FakeEngine(**kw)
        app = App(eng, ByteTok(), FakeFamily(), "fake-model", defaults={"temperature": 0.0}, stop_ids={0})
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append(s)
        return eng, f"http://127.0.0.1:{s.server_address[1]}"
    yield build
    for s in made:
        s.shutdown()
        s.server_close()


def call(url, body=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def sse(raw: bytes):
    frames = [f[6:] for f in raw.decode("utf-8").split("\n\n") if f.startswith("data: ")]
    assert frames[-1] == "[DONE]"
    return [json.loads(f) for f in frames[:-1]]


CHAT = {"messages": [{"role": "user", "content": "hi"}]}


def test_stream_equals_non_stream_and_usage(srv):
    _, u = srv()
    code, raw = call(u + "/v1/chat/completions", CHAT)
    full = json.loads(raw)
    assert code == 200 and full["object"] == "chat.completion"
    text = full["choices"][0]["message"]["content"]
    assert text == REPLY
    n = len(REPLY.encode())
    assert full["usage"] == {"prompt_tokens": len(b"hi\nA:"), "completion_tokens": n, "total_tokens": len(b"hi\nA:") + n, "prompt_tokens_details": {"cached_tokens": 0}}
    assert full["choices"][0]["finish_reason"] == "stop"
    code, raw = call(u + "/v1/chat/completions", {**CHAT, "stream": True, "stream_options": {"include_usage": True}})
    chunks = sse(raw)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert streamed == text
    assert "\ufffd" not in streamed
    last = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]][-1]
    assert last["choices"][0]["finish_reason"] == "stop" and "timings" in last
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == full["usage"]


def test_completions_text_and_token_prompt(srv):
    _, u = srv()
    a = json.loads(call(u + "/v1/completions", {"prompt": "abc"})[1])
    b = json.loads(call(u + "/v1/completions", {"prompt": list(b"abc")})[1])
    assert a["object"] == "text_completion" and a["choices"][0]["text"] == REPLY == b["choices"][0]["text"]
    assert a["usage"]["prompt_tokens"] == 3
    chunks = sse(call(u + "/v1/completions", {"prompt": "abc", "stream": True})[1])
    assert "".join(c["choices"][0]["text"] for c in chunks) == REPLY


def test_max_tokens_is_room_left(srv):
    eng, u = srv(ctx=20)
    code, raw = call(u + "/v1/completions", {"prompt": "abcde", "max_tokens": 1000})
    r = json.loads(raw)
    assert code == 200 and r["usage"]["completion_tokens"] == 20 - 5 - 1 and r["choices"][0]["finish_reason"] == "length"
    assert eng.submitted[-1]["limit"] == 14
    r = json.loads(call(u + "/v1/completions", {"prompt": "abcde", "max_tokens": 3})[1])
    assert r["usage"]["completion_tokens"] == 3 and r["choices"][0]["text"] == "Hel"
    assert call(u + "/v1/completions", {"prompt": "x" * 30})[0] == 400          # prompt does not fit: named, not truncated
    assert call(u + "/v1/completions", {"prompt": "a", "max_tokens": 0})[0] == 400


def test_stop_string_cuts_and_counts(srv):
    _, u = srv()
    r = json.loads(call(u + "/v1/completions", {"prompt": "a", "stop": ["wör"]})[1])
    assert r["choices"][0]["text"] == "Hello, " and r["choices"][0]["finish_reason"] == "stop"


def test_cancel_frees_the_slot(srv):
    eng, u = srv(delay=0.02, slots=1)
    req = urllib.request.Request(u + "/v1/completions", data=json.dumps({"prompt": "a", "stream": True}).encode(), headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=10)
    r.read(60)
    assert eng.live == 1
    r.close()                                            # the client leaves mid-stream
    t0 = time.time()
    while eng.live and time.time() - t0 < 5:
        time.sleep(0.02)
    assert eng.live == 0


def test_stop_string_cancels_engine_request(srv):
    eng, u = srv(delay=0.01)
    call(u + "/v1/completions", {"prompt": "a", "stop": ["He"]})
    t0 = time.time()
    while eng.live and time.time() - t0 < 5:
        time.sleep(0.02)
    assert eng.live == 0


@pytest.mark.parametrize("body", [
    {**CHAT, "tools": [{"type": "function"}]},
    {**CHAT, "tools": "nope"},
    {**CHAT, "tools": [{"type": "function", "function": {"name": "f", "parameters": "not a schema"}}]},
    {**CHAT, "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}], "tool_choice": "sometimes"},
    {**CHAT, "tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": {"type": "function", "function": {"name": "g"}}},
    {**CHAT, "tools": [{"type": "function", "function": {"name": "f"}}], "explode": True},       # the template itself fails: 400, never 500
    {"messages": []},
    {**CHAT, "temperature": "hot"},
    {**CHAT, "n": 2},
])
def test_invalid_requests_are_400(srv, body):
    _, u = srv()
    code, raw = call(u + "/v1/chat/completions", body)
    assert code == 400
    err = json.loads(raw)["error"]
    assert err["type"] == "invalid_request_error" and err["message"]


def test_bad_json_and_unknown_route(srv):
    _, u = srv()
    req = urllib.request.Request(u + "/v1/chat/completions", data=b"{oops", headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 400
    assert call(u + "/v1/nothing")[0] == 404
    assert call(u + "/v1/nothing", {})[0] == 404
    assert call(u + "/admin/flags")[0] == 404


def test_utf8_prompt_and_response_bytes(srv):
    eng, u = srv()
    code, raw = call(u + "/v1/chat/completions", {"messages": [{"role": "user", "content": "héllo 日本"}]})
    assert code == 200
    assert "wörld" in raw.decode("utf-8") and "日本語" in raw.decode("utf-8") and "\\u" not in raw.decode("utf-8")      # ensure_ascii=False
    assert bytes(eng.submitted[-1]["ids"]).decode() == "héllo 日本\nA:"
    code, raw = call(u + "/v1/tokenize", {"prompt": "é"})
    assert json.loads(raw) == {"tokens": [0xC3, 0xA9], "count": 2}
    code, raw = call(u + "/v1/tokenize", CHAT)
    assert json.loads(raw)["count"] == len(b"hi\nA:")


def test_models_health_stats(srv):
    _, u = srv()
    m = json.loads(call(u + "/v1/models")[1])
    assert m["object"] == "list" and m["data"][0]["id"] == "fake-model" and m["data"][0]["max_model_len"] == 256
    assert call(u + "/models")[0] == 200
    h = json.loads(call(u + "/health")[1])
    assert h["status"] == "ok" and h["model"] == "fake-model" and h["family"] == "fake"
    call(u + "/v1/completions", {"prompt": "a"})
    s = json.loads(call(u + "/v1/stats")[1])
    assert s["requests"] == 1 and "uptime_s" in s and s["decoding"] == 0


def test_engine_errors_map_to_codes(srv):
    from kyojin_core.server import PromptTooLong, SessionRefused
    for exc, code in ((PromptTooLong("big"), 413), (SessionRefused("busy"), 503), (RuntimeError("boom"), 500)):
        eng, u = srv()
        eng.submit = lambda *a, _e=exc, **k: (_ for _ in ()).throw(_e)
        c, raw = call(u + "/v1/completions", {"prompt": "a"})
        assert c == code
        assert json.loads(raw)["error"]["type"] == ("invalid_request_error" if code < 500 else "server_error")


def test_engine_error_event(srv):
    eng, u = srv()
    orig = eng._run

    def bad(h, n, limit):
        with eng.lock:
            eng.live -= 1
        h.events.put(("done", "error", {"prompt_tokens": n, "completion_tokens": 0, "cached_tokens": 0, "queue_s": 0, "ttft_s": 0, "total_s": 0}))
    eng._run = bad
    assert call(u + "/v1/completions", {"prompt": "a"})[0] == 500
    raw = call(u + "/v1/completions", {"prompt": "a", "stream": True})[1].decode()
    assert '"engine error"' in raw and raw.rstrip().endswith("[DONE]")


def test_no_mlx_no_torch_import():
    import subprocess, sys
    out = subprocess.run([sys.executable, "-c", "import sys, kyojin_core.server as s; bad=[m for m in sys.modules if m.split('.')[0] in ('mlx','torch','transformers','numpy')]; print(bad)"],
                         capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr
