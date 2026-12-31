"""tools/showcase.py against a scripted OpenAI server (no GPU): a good page passes every check and is saved with its prompt, settings,
tok/s and TTFT; a truncated page, a page without script, a looping page and a server error each fail their demo; index.html lists the runs."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import showcase as SC  # noqa: E402

GOOD = "<!doctype html><html><body><canvas id=c></canvas><script>var x = 1; function f(){ return x + 1; }</script></body></html>"
REPLIES = {}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        d = json.dumps({"status": "ok", "engine_sha": "abc1234", "native": True}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(d)))
        self.end_headers()
        self.wfile.write(d)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append(body)
        key = next((k for k in SC.DEMOS if SC.DEMOS[k] == body["messages"][0]["content"]), "landing")
        text, finish = REPLIES.get(key, ("```html\n" + GOOD + "\n```", "stop"))
        if text is None:
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunks = [text[i:i + 40] for i in range(0, len(text), 40)]
        for c in chunks:
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": c}}]}).encode() + b"\n\n")
        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": finish}]}).encode() + b"\n\n")
        self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 30, "completion_tokens": len(chunks)}}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def server():
    REPLIES.clear()
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    s.seen = []
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()


def run(server, tmp_path, *extra):
    return SC.main(["--base", f"http://127.0.0.1:{server.server_address[1]}", "--out", str(tmp_path), "--command", "serve --model ./pack", *extra])


def test_good_pages_pass_and_are_saved(server, tmp_path):
    assert run(server, tmp_path, "--reasoning-effort", "0.5") == 0
    for n in SC.DEMOS:
        assert (tmp_path / f"{n}.html").read_text().startswith("<!doctype html>")
        j = json.loads((tmp_path / f"{n}.json").read_text())
        assert j["checks"]["ok"] and j["command"] == "serve --model ./pack" and j["engine"]["engine_sha"] == "abc1234"
        assert j["settings"]["temperature"] == 0.7 and j["settings"]["reasoning_effort"] == 0.5 and j["result"]["ttft_s"] is not None
        assert (tmp_path / f"{n}.prompt.txt").read_text().strip() == SC.DEMOS[n]
    assert "iframe" in (tmp_path / "index.html").read_text()
    assert all(b["temperature"] == 0.7 and b["stream"] for b in server.seen)


@pytest.mark.parametrize("reply,finish", [
    ("```html\n" + GOOD[:60], "length"),                                  # truncated
    ("```html\n<!doctype html><html><body><p>x</p></body></html>\n```", "stop"),   # no script
    ("```html\n<html><body><script>" + "var a = 1;\n" * 400 + "</script></body></html>\n```", "stop"),   # token loop
    ("no code here", "stop"),
])
def test_bad_pages_fail_their_demo(server, tmp_path, reply, finish):
    REPLIES["landing"] = (reply, finish)
    assert run(server, tmp_path, "--only", "landing") == 1
    assert json.loads((tmp_path / "landing.json").read_text())["checks"]["ok"] is False


def test_server_error_is_a_failed_demo_not_a_crash(server, tmp_path):
    REPLIES["game"] = (None, "stop")
    assert run(server, tmp_path, "--only", "game,landing") == 1
    assert json.loads((tmp_path / "landing.json").read_text())["checks"]["ok"] is True
    assert "error" in json.loads((tmp_path / "game.json").read_text())["checks"]


def test_unreachable_server_and_unknown_demo(tmp_path):
    assert SC.main(["--base", "http://127.0.0.1:9", "--out", str(tmp_path)]) == 2
    assert SC.main(["--base", "http://127.0.0.1:9", "--out", str(tmp_path), "--only", "nope"]) == 2


def test_extract_html_prefers_the_longest_fence_and_accepts_an_unterminated_one():
    assert SC.extract_html("```html\n<p>a</p>\n```\ntext\n```html\n<p>longer one</p>\n```") == "<p>longer one</p>"
    assert SC.extract_html("```html\n<html>x") == "<html>x"
    assert SC.extract_html("plain <!doctype html><html>y</html> tail").endswith("</html>")
