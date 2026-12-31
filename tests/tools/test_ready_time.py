"""tools/ready_time.py: served time-to-ready (spawn, poll /health, timestamped log lines, probe, clean stop) on fake servers, CPU."""
import json
import socket
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import ready_time as RT  # noqa: E402

FAKE = textwrap.dedent('''
    import http.server, json, sys, time
    port = int(sys.argv[1])
    print("loading pack", flush=True)
    time.sleep(0.6)
    print("mlx engine: weights 1s active 0.1 GB bound 3", flush=True)
    print("warm-up pass 0.2 s", flush=True)
    print("graph capture: 3 graphs", flush=True)
    time.sleep(0.2)
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass
        def _send(self, obj):
            b = json.dumps(obj).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            self._send({"active_gb": 1.5, "peak_gb": 2.0} if "stats" in self.path else {"status": "ok", "native": True})
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self._send({"choices": [{"text": " world" if body["max_tokens"] == 8 else body["prompt"][::-1], "finish_reason": "length"}], "usage": {"completion_tokens": body["max_tokens"]}})
    s = http.server.HTTPServer(("127.0.0.1", port), H)
    print(f"kyojin core server (fake) on http://127.0.0.1:{port}", flush=True)
    s.serve_forever()
''')


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_ready_time_on_a_fake_server(tmp_path):
    port = free_port()
    f = tmp_path / "fake.py"
    f.write_text(FAKE)
    out = tmp_path / "r.json"
    r = RT.run([str(out), "--port", str(port), "--timeout", "30", "--probe", "--cmd", f"{sys.executable} -u {f} {port}"])
    assert r["ready_s"] is not None and 0.8 <= r["ready_s"] < 20 and r["exit_code"] is None
    assert r["health"] == {"status": "ok", "native": True} and r["probe"]["status"] == 200 and r["probe"]["text"] == " world"
    keys = [ln for _, ln in r["key_lines"]]
    assert keys[:4] == ["loading pack", "mlx engine: weights 1s active 0.1 GB bound 3", "warm-up pass 0.2 s", "graph capture: 3 graphs"]
    times = [t for t, _ in r["key_lines"]]
    assert times == sorted(times) and times[2] >= 0.5                  # timestamped from the spawn
    assert r["listen_line_s"] is not None and r["listen_line_s"] <= r["ready_s"] + 0.5
    assert json.loads(out.read_text())["ready_s"] == r["ready_s"] and 0 < r["child_maxrss_gb"] < 64
    hm = r["host_mem_gb"]
    assert hm["samples"] >= 1 and 0 < hm["max_resident"] < 64                          # sampled every 1 s during the load
    if sys.platform == "darwin":
        assert 0 < hm["max_footprint"] <= hm["lifetime_max_footprint"] + 0.01
    with socket.socket() as s:                                       # the server was stopped
        assert s.connect_ex(("127.0.0.1", port)) != 0


def test_ready_time_reports_a_server_that_dies(tmp_path):
    port = free_port()
    f = tmp_path / "die.py"
    f.write_text("import sys\nprint('loading pack', flush=True)\nprint('Traceback (most recent call last):', flush=True)\nsys.exit(3)\n")
    r = RT.run([str(tmp_path / "r.json"), "--port", str(port), "--timeout", "30", "--cmd", f"{sys.executable} -u {f}"])
    assert r["ready_s"] is None and r["exit_code"] == 3
    assert any("Traceback" in ln for _, ln in r["key_lines"])


def test_server_command_passes_the_args_through(tmp_path, monkeypatch):
    seen = {}

    class P:
        pid, returncode, stdout = 0, 2, iter(["usage: ..."])

        def poll(self):
            return 2

        def wait(self, *a):
            return 2
    monkeypatch.setattr(RT.subprocess, "Popen", lambda cmd, **k: seen.setdefault("cmd", cmd) and P())
    RT.run([str(tmp_path / "r.json"), "--port", "18313", "--python", "PY", "--", "--model", "/p", "--device", "cuda", "-c", "8192"])
    assert seen["cmd"] == ["PY", "-u", "-m", "kyojin_core.server", "--port", "18313", "--model", "/p", "--device", "cuda", "-c", "8192"]


def test_ready_time_md5_and_stats(tmp_path):
    import hashlib
    port = free_port()
    f = tmp_path / "fake.py"
    f.write_text(FAKE)
    pr = tmp_path / "prompt.txt"
    pr.write_text("abc def")
    r = RT.run([str(tmp_path / "r.json"), "--port", str(port), "--timeout", "30", "--md5", str(pr), "--md5-tokens", "64",
                "--cmd", f"{sys.executable} -u {f} {port}"])
    assert r["md5"]["md5"] == hashlib.md5("fed cba".encode()).hexdigest() and r["md5"]["usage"] == {"completion_tokens": 64}
    assert r["stats_ready"] == r["stats_after"] == {"active_gb": 1.5, "peak_gb": 2.0} and "probe" not in r


def test_cmd_mode_samples_the_server_not_the_shell(tmp_path):
    """--cmd through a shell that forks the server (two commands): the sampler follows the heavy child, not the shell's pid"""
    port = free_port()
    f = tmp_path / "fat.py"
    f.write_text("big = bytearray(300 * 2 ** 20)\nfor i in range(0, len(big), 4096):\n    big[i] = 1\n" + FAKE)
    r = RT.run([str(tmp_path / "r.json"), "--port", str(port), "--timeout", "30", "--cmd", f"true; {sys.executable} -u {f} {port}; true"])
    assert r["ready_s"] is not None
    pids = r["host_mem_pid"]
    assert pids["sampled"] != pids["spawned"]                                          # the shell stays the spawned pid
    assert r["host_mem_gb"]["max_resident"] >= 0.25                                    # the 300 MB of the server, not the shell's few MB
