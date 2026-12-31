"""benchmarks/repro.sh reads the server's own token count: an event of a stream may carry several tokens."""
import json
import re
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "repro.sh"
EVENTS, TOKENS, GAP = 5, 41, 0.05


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _head(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        self._head()
        self.wfile.write(b'{"model": "m"}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._head()
        say = lambda d: (self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n"), self.wfile.flush())
        for i in range(EVENTS):
            time.sleep(GAP if i else 0)
            say({"choices": [{"delta": {"content": "several tokens "}}]})
        if (body.get("stream_options") or {}).get("include_usage"):
            say({"choices": [], "usage": {"completion_tokens": TOKENS}})
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.mark.skipif(not (shutil.which("bash") and shutil.which("python3")), reason="needs bash and python3")
def test_the_speed_counts_tokens_not_events():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        out = subprocess.run(["bash", str(SCRIPT), "--base", f"http://127.0.0.1:{srv.server_port}/v1", "--reps", "1"], capture_output=True, text=True, timeout=60)
    finally:
        srv.shutdown()
        srv.server_close()
    assert out.returncode == 0, out.stderr
    speeds = [float(x) for x in re.findall(r"\| \*\*([\d.]+)\*\* \|", out.stdout)]
    fastest = (TOKENS - 1) / ((EVENTS - 1) * GAP)
    assert len(speeds) == 2 and all((EVENTS - 1) / ((EVENTS - 1) * GAP) * 2 < s <= fastest * 1.05 for s in speeds), out.stdout
