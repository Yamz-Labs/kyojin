"""tools/kv_disk_check.py --piece: a warm check expects the deepest piece-aligned prefix to come from the disk tier; a prompt below one piece has
no checkpoint by design (passes with a note), a warm run that reused less fails. No server: post / prompt_of are replaced."""
import importlib.util
import json
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
PATH = os.path.abspath(os.path.join(HERE, "..", "..", "tools", "kv_disk_check.py"))


def tool(monkeypatch, n, cached):
    spec = importlib.util.spec_from_file_location("kv_disk_check_t", PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "prompt_of", lambda url, tokens, seed: ("x", n))
    monkeypatch.setattr(m, "post", lambda url, body, timeout=3600: {"choices": [{"text": "ok"}],
                                                                    "usage": {"prompt_tokens": n, "prompt_tokens_details": {"cached_tokens": cached}}})
    return m


@pytest.mark.parametrize("n,cached,rc,note", [(8176, 0, 0, True), (32760, 24576, 0, False), (32760, 16384, 1, False), (32760, 0, 1, False),
                                              (8193, 8192, 0, False)])
def test_piece_expectation(monkeypatch, capsys, n, cached, rc, note):
    m = tool(monkeypatch, n, cached)
    monkeypatch.setattr(sys, "argv", ["kv_disk_check.py", "--tokens", str(n), "--expect-cached", "--piece", "8192"])
    assert m.main() == rc
    out, err = capsys.readouterr()
    assert json.loads(out.strip())["expected_cached"] == (n - 1) // 8192 * 8192
    assert ("below one piece" in err) == note


def test_without_piece_any_reuse_passes(monkeypatch):
    m = tool(monkeypatch, 8176, 0)
    monkeypatch.setattr(sys, "argv", ["kv_disk_check.py", "--expect-cached"])
    assert m.main() == 1
    m = tool(monkeypatch, 300, 292)
    assert m.main() == 0


def test_the_process_exits_1_on_fail_and_a_shell_must_read_rc_first(tmp_path):
    """the real CLI process: FAIL -> exit status 1 (a server answering cached_tokens 0 to --expect-cached), PASS -> 0. The Mac gate log showed
    rc=0 because its harness read $? after a $(date) substitution in the same echo (bash resets $? there): the shell test below pins that."""
    import http.server
    import subprocess
    import threading

    class H(http.server.BaseHTTPRequestHandler):
        cached = 0

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = {"count": 40} if "tokenize" in self.path else {
                "choices": [{"text": "ok"}], "usage": {"prompt_tokens": 40, "prompt_tokens_details": {"cached_tokens": H.cached}}}
            assert body is not None
            raw = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a):
            pass
    s = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_address[1]}"
    try:
        def rc(*extra):
            return subprocess.run([sys.executable, PATH, "--url", url, "--tokens", "40", *extra], capture_output=True, text=True, timeout=60)
        r = rc("--expect-cached")
        assert r.returncode == 1 and "FAIL" in r.stderr, (r.returncode, r.stderr[-300:])
        H.cached = 32
        assert rc("--expect-cached").returncode == 0
        H.cached = 0
        sh = subprocess.run(["bash", "-c", f'"{sys.executable}" "{PATH}" --url {url} --tokens 40 --expect-cached >/dev/null 2>&1; rc=$?; '
                             'echo "$(date +%T) rc=$rc"'], capture_output=True, text=True, timeout=60)
        assert sh.stdout.strip().endswith("rc=1")
    finally:
        s.shutdown()
        s.server_close()
