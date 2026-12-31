# SPDX-License-Identifier: MIT
"""matrix_bench curves against a fake streaming server, and the memory walk of /v1/stats?memory=1. CPU only."""
import importlib.util
import json
import os
import threading
import time
import weakref
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from kyojin_core.engine import mem_parts

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools")
spec = importlib.util.spec_from_file_location("matrix_bench", os.path.join(TOOLS, "matrix_bench.py"))
mb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mb)


class Fake(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *a):
        pass

    def _json(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            return self._json({"data": [{"id": "m", "max_model_len": 9000}]})
        self._json({"telemetry": {}, "memory": {"active": 10, "cache": 5, "weights": 7, "rest": 3}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append(body)
        chat = "messages" in body
        prompt = body["messages"][0]["content"] if chat else body["prompt"]
        if "boom" in prompt or ("Document 4-0." in prompt):
            self.send_response(500)
            self.send_header("Content-Length", "3")
            self.end_headers()
            return self.wfile.write(b"OOM")
        self.send_response(200)
        self.end_headers()
        n = body["max_tokens"]
        for i in range(min(n, 8)):
            time.sleep(0.05)
            ch = {"delta": {"content": "abcd "}} if chat else {"text": "abcd "}
            self.wfile.write(b"data: " + json.dumps({"choices": [ch]}).encode() + b"\n\n")
            self.wfile.flush()
        usage = {"prompt_tokens": len(prompt) // 4, "completion_tokens": n}
        self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\ndata: [DONE]\n\n")


def test_curves_run_marks_a_failed_cell_and_goes_on(tmp_path, capsys):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        assert mb.main(["curves", "--base-url", url, "--device", "mlx", "--out", str(tmp_path), "--users", "1,2,4", "--ctx", "2048,6000,65536", "--tokens", "16"]) == 0
    finally:
        srv.shutdown()
    rep = json.load(open(tmp_path / "curves.json"))
    assert rep["users"]["2"]["total"] > 0 and "error" in rep["users"]["4"] and rep["users"]["4"]["memory"]["weights"] == 7
    assert rep["ctx"]["6000"]["decode_tok_s"] > 0 and "not run" in rep["ctx"]["65536"]["error"]
    assert rep["ctx"]["6000"]["turn_prompt_tokens"] > rep["ctx"]["6000"]["prompt_tokens"] + 400
    names = [n for n, _, _ in mb.flatness(rep)]
    assert names == ["decode 5K / 2K", "prompt 5K / 2K", "total 2 users / 1 user", "total 4 users / 1 user"]
    sampled = [b for b in Fake.seen if b["max_tokens"] == 16 and "temperature" not in b]
    assert sampled and any(b.get("temperature") == 0 for b in Fake.seen)
    out = capsys.readouterr().out
    assert "FAILED" in out and "flatness:" in out


def test_memory_walk_bills_a_buffer_once_to_its_first_owner():
    Array = type("array", (), {"__module__": "mlx.core", "__init__": lambda self, n: setattr(self, "nbytes", n)})
    w, kv, drafted, scratch, snap = Array(100), Array(30), Array(7), Array(5), Array(11)
    state = SimpleNamespace(k=kv)
    pool = SimpleNamespace(w={"a": w}, be=None, sess={0: {"ex": SimpleNamespace(state=state), "psnap": ([1], [snap, kv])}},
                           spec_head=(lambda: (drafted, w), ("tap",)))
    engine = SimpleNamespace(pool=pool, scratch=scratch, _lanes=lambda: ())
    engine.dead = weakref.proxy(type("Gone", (), {})())    # its referent is gone already
    got = mem_parts.parts(engine)
    assert (got["weights"], got["kv"], got["snapshots"], got["drafter"], got["engine_other"]) == (100, 30, 11, 7, 5)


def test_memory_walk_finds_a_steppers_weights_before_its_state():
    Array = type("array", (), {"__module__": "mlx.core", "__init__": lambda self, n: setattr(self, "nbytes", n)})
    w, kv = Array(100), Array(30)
    ex = SimpleNamespace(w={"a": w}.get, be=None, state={"k": kv})
    got = mem_parts.parts(SimpleNamespace(st=SimpleNamespace(ex=ex), _lanes=lambda: ()))
    assert (got["weights"], got["kv"]) == (100, 30)


def test_memory_walk_asks_no_object_for_an_attribute_it_does_not_hold():
    """a kernel namespace loads its module on the first lookup (backends/tokidx_stream: Triton): reading the stats must not do that"""
    asked = []

    class Lazy:
        def __getattr__(self, name):
            asked.append(name)
            raise ModuleNotFoundError("No module named 'triton'")
    Lazy.__module__ = "kyojin_core.backends.lazy"
    mem_parts.parts(SimpleNamespace(kernels=Lazy(), _lanes=lambda: ()))
    assert not asked
