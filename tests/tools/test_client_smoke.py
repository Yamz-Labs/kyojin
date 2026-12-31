"""F25 tools/client_smoke.py: the generic client smoke gate. A scripted OpenAI server that behaves passes every case (exit 0); each client
bug the gate exists for (a stream without [DONE], no usage chunk, a think tag leaked into content, the pass key only in the think block,
tool arguments that are not JSON, a token loop at temperature 0.7, a 500 on a malformed request, a hung request) fails exactly its case
(exit 1); a server that never answers is exit 7. Then the real V2 HTTP layer (App + FakeEngine) passes the cases a byte-echo engine can."""
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import client_smoke as CS                                              # noqa: E402

from kyojin_core.server import App, make_server                       # noqa: E402
from kyojin_core.server import http as H                               # noqa: E402
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily         # noqa: E402


class Model(BaseHTTPRequestHandler):
    """a well-behaved scripted model; `broken` (class set) switches one behaviour off"""
    broken: set = set()

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok", "engine": "kyojin_core", "engine_sha": "abc", "native": True})
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": "toy", "object": "model"}]})
        else:
            self._json(404, {"error": {"message": "no"}})

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if any(not (t.get("function") or {}).get("name") for t in b.get("tools") or []):
            if "500" in self.broken:
                return self._json(500, {"error": {"message": "boom"}})
            return self._json(400, {"error": {"message": "tools[0] must be a function tool with a name"}})
        if "hang" in self.broken and "Count from 1 to 4" in json.dumps(b):
            import time
            time.sleep(3)
        msgs = b.get("messages") or []
        text = b.get("prompt") or " ".join(m.get("content") or "" for m in msgs if isinstance(m.get("content"), str))
        content, reasoning, calls, finish = "Hello there, nice to meet you.", "", [], "stop"
        kw = b.get("chat_template_kwargs") or {}
        if b.get("prompt"):
            content = " Paris."
        elif "thinker" in self.broken and msgs and msgs[-1].get("role") == "tool":
            reasoning = "The tool says 18 C and sunny in Paris, so I should report that. " * 3      # a thought first, at the default effort
            content = "It is sunny and 18 C in Paris."
            if int(b.get("max_tokens") or 0) < 96:                    # the thought alone spends a short budget: no answer (finish length)
                reasoning, content, finish = reasoning[:200], "", "length"
        elif b.get("tool_choice") in ("required",) or isinstance(b.get("tool_choice"), dict):
            args = "{city: Paris" if "bad_args" in self.broken else json.dumps({"city": "Paris"})
            calls, content, finish = [{"index": 0, "id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": args}}], "", "tool_calls"
        elif msgs and msgs[-1].get("role") == "tool":
            content = "It is sunny and 18 C in Paris."
        elif kw.get("enable_thinking") is True:
            reasoning, content = "17 + 25 = 42.", "42"
            if "think_leak" in self.broken:
                content = "<think>17 + 25</think>42"
        elif (m := re.search(r"pass key is (\d+)", text)):
            reasoning, content = "The key is near the start.", m.group(1)
            if "key_in_think" in self.broken:
                reasoning, content = "The key is " + m.group(1), "I do not know."
        elif b.get("temperature") == 0.7:
            content = "The sea is wide and grey. Waves fold over the rocks at dusk."
            if "loop" in self.broken:
                content = "the sea is the sea is " * 40
        usage = {"prompt_tokens": max(1, len(text) // 4), "completion_tokens": 9, "total_tokens": max(1, len(text) // 4) + 9}
        if not b.get("stream"):
            msg = {"role": "assistant", "content": content or None, **({"reasoning_content": reasoning} if reasoning else {}),
                   **({"tool_calls": calls} if calls else {})}
            ch = {"index": 0, "finish_reason": finish, **({"text": content} if b.get("prompt") else {"message": msg})}
            return self._json(200, {"choices": [ch], "usage": usage})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def ev(obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
        if reasoning:
            ev({"choices": [{"index": 0, "delta": {"reasoning_content": reasoning}}]})
        for c in calls:
            ev({"choices": [{"index": 0, "delta": {"tool_calls": [c]}}]})
        for w in re.findall(r"\S+\s*", content) or [""]:
            ev({"choices": [{"index": 0, "delta": {"content": w}, **({"text": w} if b.get("prompt") else {})}]})
        ev({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        if "no_usage" not in self.broken:
            ev({"choices": [], "usage": usage})
        if "no_done" not in self.broken:
            self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def model():
    made = []

    def start(broken=()):
        cls = type("M", (Model,), {"broken": set(broken)})
        s = ThreadingHTTPServer(("127.0.0.1", 0), cls)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append(s)
        return f"http://127.0.0.1:{s.server_address[1]}"
    yield start
    for s in made:
        s.shutdown()
        s.server_close()


def run(base, *extra, tmp=None):
    out = os.path.join(tmp, "smoke.json") if tmp else None
    rc = CS.main(["--base", base, "--passkey-tokens", "2048", "--timeout", "2", *(["--json", out] if out else []), *extra])
    rows = json.load(open(out))["rows"] if out else []
    return rc, {(r["case"], r["mode"]): r["status"] for r in rows}


def test_a_good_server_passes_every_case(model, tmp_path):
    rc, st = run(model(), tmp=str(tmp_path))
    assert rc == 0, st
    assert set(st.values()) == {"PASS"}
    for case in ("health", "models", "chat", "completions", "tools.required", "tools.named", "tools.result", "reasoning.on", "reasoning.off",
                 "passkey2K", "temp07", "refused", "refused.after", "concurrent"):
        assert any(c == case for c, _ in st), case
    doc = json.load(open(tmp_path / "smoke.json"))
    assert doc["ok"] is True and doc["model"] == "toy" and doc["identity"]["engine_sha"] == "abc"


@pytest.mark.parametrize("broken,failing", [
    ("no_done", {("chat", "stream"), ("completions", "stream")}),
    ("no_usage", {("chat", "stream"), ("completions", "stream")}),
    ("think_leak", {("reasoning.on", "plain"), ("reasoning.on", "stream")}),
    ("key_in_think", {("passkey2K", "plain")}),
    ("bad_args", {("tools.required", "plain"), ("tools.required", "stream"), ("tools.named", "plain"), ("tools.named", "stream")}),
    ("loop", {("temp07", "plain"), ("temp07", "stream")}),
    ("500", {("refused", "plain")}),
    ("hang", {("concurrent", "x4")}),
])
def test_each_client_bug_fails_its_case(model, tmp_path, broken, failing):
    rc, st = run(model([broken]), tmp=str(tmp_path))
    assert rc == 1
    assert {k for k, v in st.items() if v == "FAIL"} >= failing, st
    stream_wide = broken in ("no_done", "no_usage")                    # a stream bug may fail any streamed case, never a plain one
    extra = {k for k, v in st.items() if v == "FAIL" and k not in failing and not (stream_wide and k[1] in ("stream", "x4"))}
    assert extra <= {("concurrent", "x4")}, st


def test_a_thinking_first_model_answers_a_tool_result(model, tmp_path, monkeypatch):
    """the Strix Inkling 2 tools.result FAIL (finish length, empty content): the model thinks before answering a tool result at its default
    effort and max_tokens counts the thought; the case gives the thinking budget, the report names the reasoning a short budget spent"""
    rc, st = run(model(["thinker"]), tmp=str(tmp_path))
    assert rc == 0 and st[("tools.result", "plain")] == st[("tools.result", "stream")] == "PASS", st
    r = CS.Rep()
    r.status, r.finish, r.reasoning = 200, "length", "a long thought"
    ok, why = CS.chk_final(r, False)
    assert not ok and "reasoning 14 chars" in why and "content ''" in why


def test_skips_and_no_server(model, tmp_path):
    rc, st = run(model(), "--no-tools", "--no-reasoning", "--concurrency", "1", tmp=str(tmp_path))
    assert rc == 0 and st[("tools", "-")] == st[("reasoning", "-")] == st[("concurrent", "-")] == "SKIP"
    assert CS.main(["--base", "http://127.0.0.1:9", "--wait", "0"]) == 7


def test_the_v2_http_layer_passes_the_engine_free_cases(monkeypatch, tmp_path):
    """the real server (App + http) on a byte-echo engine: health, models, chat / completions in both modes, temp 0.7, refusal + recovery,
    4 concurrent requests (tools / reasoning / passkey need a model)"""
    monkeypatch.setattr(H, "EVENT_POLL_S", 0.1)
    app = App(FakeEngine(reply="Hello from the fake engine.", slots=4), ByteTok(), FakeFamily(), "fake", defaults={"temperature": 0.0},
              stop_ids={0}, log=lambda *a: None)
    s = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        rc, st = run(f"http://127.0.0.1:{s.server_address[1]}/v1", "--no-tools", "--no-reasoning", "--passkey-tokens", "0", tmp=str(tmp_path))
    finally:
        s.shutdown()
        s.server_close()
    assert rc == 0, st
    assert st[("chat", "stream")] == st[("temp07", "plain")] == st[("refused", "plain")] == st[("concurrent", "x4")] == "PASS"
