"""CPU test of tools/approx_eval.py against a fake OpenAI server whose accuracy depends on a switch."""
import importlib.util, json, pathlib, re, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

spec = importlib.util.spec_from_file_location("approx_eval", pathlib.Path(__file__).parents[2] / "tools" / "approx_eval.py")
ae = importlib.util.module_from_spec(spec); spec.loader.exec_module(ae)


def solve(prompt):
    if prompt.startswith("Ledger"):
        v = dict((k, int(x)) for k, x in re.findall(r"(\w+_\d+_\d+) = (\d+)", prompt))
        a, op, b = re.search(r"Compute (\w+) ([+-]) (\w+)\.", prompt).groups()
        return v[a] + v[b] if op == "+" else v[a] - v[b]
    if prompt.startswith("List:"):
        items = re.match(r"List: (.*)\.\n", prompt).group(1).split(", ")
        return items.count(re.search(r"'(\w+)'", prompt).group(1))
    if prompt.startswith("Numbers"):
        xs = sorted(map(int, re.match(r"Numbers: (.*)\.\n", prompt).group(1).split(", ")))
        return xs[int(re.search(r"position (\d+)", prompt).group(1)) - 1]
    if prompt.startswith("Evaluate"):
        return eval(re.match(r"Evaluate exactly: (.*)\n", prompt).group(1))
    return int(re.search(r"passkey is (\d+)", prompt).group(1))


def serve(wrong_every=0):
    cnt = [0]; lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(json.dumps({"data": [{"id": "fake"}]}).encode())
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ans = solve(body["messages"][-1]["content"])
            with lock:
                cnt[0] += 1
                if wrong_every and cnt[0] % wrong_every == 0: ans += 1
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for d in ({"choices": [{"delta": {"content": f"ok\nANSWER: {ans}"}}]},
                      {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}):
                self.wfile.write(("data: " + json.dumps(d) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_port}"


def test_set_deterministic_and_solvable():
    a, b = ae.build_set(50, 3), ae.build_set(50, 3)
    assert a == b and {r["family"] for r in a} == set(ae.FAMILIES)
    assert all(solve(r["prompt"]) == r["answer"] for r in a)
    assert ae.build_set(10, 4) != ae.build_set(10, 3)


def test_sign_test():
    assert ae.sign_test_p(0, 0) == 1.0
    assert ae.sign_test_p(5, 0) == pytest.approx(1 / 32)
    assert ae.sign_test_p(0, 5) == 1.0


def run(url, tmp, name):
    out = str(tmp / name)
    assert ae.main(["run", "--base-url", url, "--n", "40", "--needle-tokens", "200", "--concurrency", "1", "--out", out]) == 0
    return out


def test_identical_arms_pass_and_degraded_arm_fails(tmp_path):
    s1, u1 = serve(); s2, u2 = serve(); s3, u3 = serve(wrong_every=4)
    try:
        off, off2, bad = run(u1, tmp_path, "off.json"), run(u2, tmp_path, "off2.json"), run(u3, tmp_path, "bad.json")
    finally:
        for s in (s1, s2, s3): s.shutdown()
    assert ae.main(["compare", off, off2]) == 0
    assert ae.main(["compare", off, bad, "--json-out", str(tmp_path / "r.json")]) == 2
    rep = json.loads((tmp_path / "r.json").read_text())
    assert rep["verdict"] == "FAIL" and rep["off_right_on_wrong"] == 10 and rep["acc_off"] == 1.0
    assert ae.main(["compare", off, off2, "--off2", off2]) == 0


def test_mismatched_sets_rejected(tmp_path):
    s, u = serve()
    try:
        a = run(u, tmp_path, "a.json")
        b = str(tmp_path / "b.json")
        ae.main(["run", "--base-url", u, "--n", "40", "--seed", "9", "--needle-tokens", "200", "--concurrency", "1", "--out", b])
    finally:
        s.shutdown()
    with pytest.raises(ValueError):
        ae.main(["compare", a, b])
