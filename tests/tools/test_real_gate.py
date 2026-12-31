# SPDX-License-Identifier: MIT
"""agentic_sessions_bench.py --real-gate against a tiny mock server (stdlib http.server, no model), and the ABBA verdict.
The mock counts 4 characters per token, so the lanes run at the frozen ~17K context."""
import base64
import json
import re
import struct
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import abba_verdict  # noqa: E402
import agentic_sessions_bench as B  # noqa: E402

SHA = "0123abcd"


class Mock:
    def __init__(self, **knobs):
        self.k = {"bad_call": False, "bad_key": False, "english": False, "head": True, "spec": 3, "spec_task2": None, "price": None, "price1": None, "stale": False, "sampling": None,
                  "encodes": 1, "native": True, "truncate": None, "sha": SHA, **knobs}
        self.lock = threading.Lock()
        self.bodies = []
        self.t = dict(pid=4242, replies=0, spec_steps=0, plain_steps=0, spec_drafted=0, spec_accepted=0, vision_encodes=5)

    def telemetry(self):
        return {**self.t, "spec_head_loaded": self.k["head"], "gate_price": self.k["price"], "arena_active": None,
                "gate_prices": {n: {**p, "obs": 7 if self.k["stale"] else self.t["replies"]}
                                for n, p in (("4", self.k["price"]), ("1", self.k["price1"])) if p}}

    def reply(self, body):
        """-> (content, tool call path or None, spec rounds)"""
        msgs = body["messages"]
        first = msgs[0]["content"]
        if isinstance(first, list):
            png = base64.b64decode(first[1]["image_url"]["url"].split(",", 1)[1])
            assert png.startswith(b"\x89PNG")
            n = struct.unpack(">I", png[33:37])[0]
            raw = zlib.decompress(png[41:41 + n])
            rgb = tuple(raw[(1 + 224 * 3) * 112 + 1 + 112 * 3:][:3])
            with self.lock:
                self.t["vision_encodes"] += self.k["encodes"]
            return next(name for name, (c, _) in B.COLORS.items() if c == rgb), None, 0
        if "tools" not in body:
            return "x", None, 0
        users = [m for m in msgs if m["role"] == "user"]
        rounds = self.k["spec"] if len(users) == 1 or self.k["spec_task2"] is None else self.k["spec_task2"]
        if msgs[-1]["role"] == "user":
            path = re.search(r"`([^`]+)`", msgs[-1]["content"]).group(1)
            return "", "wrong.txt" if self.k["bad_call"] else path, rounds
        asked = re.search(r"REPORT_KEY = (\w+)", msgs[-1]["content"])
        if not asked:                                       # a call without --real-gate
            return "ANSWER: 0", None, rounds
        key = asked.group(1)
        value = int(re.search(rf"{key} = (\d+)", users[0]["content"]).group(1)) + bool(self.k["bad_key"])
        text = ("The log is fine and the value of the key is in the file. " if self.k["english"] else
                "Le journal montre que les blocs sont écrits dans une file et que la valeur est dans le fichier. ")
        if self.k["truncate"] == "answer" and self.k["bad_key"]:  # cut before the last line: no passkey
            return text * 3, None, rounds
        return text * 3 + f"\nANSWER: {value}", None, rounds


@pytest.fixture
def serve(monkeypatch):
    monkeypatch.setattr(B, "gpu_others", lambda pid: [])        # the test never looks at this host's GPU
    monkeypatch.setattr(B, "GATE_MIN_STEADY_S", 0.05)
    servers = []

    def start(**knobs):
        mock = Mock(**knobs)

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                ident = {"engine_sha": mock.k["sha"], "engine_backend": "mock", "native": mock.k["native"]}
                if self.path == "/v1/models":
                    self.send({"data": [{"id": "mock"}]})
                elif self.path == "/health":
                    self.send({"status": "ok", "vision": {"tower": "mock"}, **ident})
                else:
                    self.send({**ident, "telemetry": mock.telemetry(), "sampling_defaults": mock.k["sampling"]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with mock.lock:
                    mock.bodies.append(body)
                content, path, rounds = mock.reply(body)
                image = isinstance(body["messages"][0]["content"], list)
                prompt = 300 if image else len(json.dumps(body["messages"])) // 4
                usage = {"prompt_tokens": prompt, "completion_tokens": 40}
                with mock.lock:                                       # counted before the reply ends, as the real server does
                    mock.t["replies"] += 1
                    mock.t["plain_steps"] += 39 - 4 * rounds
                    mock.t["spec_steps"] += rounds
                    mock.t["spec_drafted"] += 4 * rounds
                    mock.t["spec_accepted"] += 3 * rounds
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def sse(ev):
                    self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                    self.wfile.flush()

                time.sleep(0.02)
                if path:
                    call = {"index": 0, "function": {"name": "read_file", "arguments": json.dumps({"path": path})}}
                    sse({"choices": [{"delta": {"tool_calls": [call]}}]})
                else:
                    for i in range(0, len(content), 20):
                        sse({"choices": [{"delta": {"content": content[i:i + 20]}}]})
                        time.sleep(0.02)
                finish = "tool_calls" if path else "stop"
                asked = "REPORT_KEY" in str(body["messages"][-1]["content"])
                if mock.k["truncate"] and mock.k["truncate"] == ("vision" if image else "answer" if asked else "other"):
                    finish = "length"
                sse({"choices": [{"delta": {}, "finish_reason": finish}]})     # as real servers do: its own chunk, empty delta
                sse({"choices": [], "usage": usage, "timings": {"spec_rounds": rounds} if rounds else {"predicted_n": 40}})
                self.wfile.write(b"data: [DONE]\n\n")

        s = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        servers.append(s)
        return f"http://127.0.0.1:{s.server_address[1]}", mock

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def gate(url, tmp_path, *extra, name="r.json"):
    out = tmp_path / name
    code = B.main(["--real-gate", "--base-url", url, "--json-out", str(out), *extra])
    return code, json.loads(out.read_text())


def test_passing_run(serve, tmp_path):
    url, mock = serve()
    code, r = gate(url, tmp_path, "--expect-sha", SHA + "ef")
    assert (code, r["verdict"], r["void_reasons"], r["fail_reasons"]) == (0, "PASS", [], [])
    q, w, c = r["quality"], r["windows"], r["counters"]
    assert (q["calls_ok"], q["answers_ok"], q["french_ok"], q["vision"]["ok"]) == ("8/8", "8/8", "8/8", True)
    assert len(r["requests"]) == 16 and {x["turn"] for x in r["requests"]} == {1, 2, 3, 4}
    assert all("temperature" not in b and "seed" in b for b in mock.bodies)
    assert 15000 <= r["ctx_mean"] <= r["ctx_max"] <= 22000
    assert w["ttft_cold"]["p50"] > 0 and w["decode_4u_steady"]["agg_tok_s"] > w["decode_4u_steady"]["user_tok_s"] > 0
    assert "decode_during_prefill" in w and w["stall_max"] > 0
    assert c["delta_spec_steps"] == 48 and c["delta_vision_encodes"] == 1 and c["spec_accept_pct"] == 75.0 and c["arena_active"] is None
    assert all(b["max_tokens"] == 2048 for b in mock.bodies if b["max_tokens"] != 1)      # 1 = calibration
    assert sum(b["max_tokens"] == 2048 for b in mock.bodies) == 17                          # 16 agentic turns + vision
    assert q["truncated_requests"] == 0 and q["finish_reasons"] == {"tool_calls": 8, "stop": 8}
    assert [x["finish_reason"] for x in r["requests"][:2]] == ["tool_calls", "stop"] and q["vision"]["finish_reason"] == "stop"
    assert r["sampling_mode"] == "pack" and len(r["harness_sha256"]) == len(r["prompts_sha256"]) == 64
    again = gate(url, tmp_path, name="s.json")[1]
    assert again["prompts_sha256"] == r["prompts_sha256"] and again["tag"] != r["tag"]


@pytest.mark.parametrize("knob", ["bad_call", "bad_key", "english"])
def test_fail_quality(serve, tmp_path, knob):
    code, r = gate(serve(**{knob: True})[0], tmp_path)
    assert (code, r["verdict"]) == (1, "FAIL_QUALITY")


@pytest.mark.parametrize("missing_key", [True, False])
def test_fail_quality_on_a_truncated_reply(serve, tmp_path, missing_key):
    code, r = gate(serve(truncate="answer", bad_key=missing_key)[0], tmp_path, "--dump")
    q = r["quality"]
    assert (code, r["verdict"]) == (1, "FAIL_QUALITY")
    assert q["truncated_requests"] == 8 and q["finish_reasons"] == {"tool_calls": 8, "length": 8}
    assert q["answers_ok"] == ("0/8" if missing_key else "8/8")          # truncated fails even with the passkey
    assert "FAIL_QUALITY: replies truncated at max_tokens 8" in r["fail_reasons"]
    assert all(x["finish_reason"] == ("length" if x["kind"] == "answer" else "tool_calls") and "text" in x for x in r["requests"])


def test_fail_quality_on_a_truncated_vision_reply(serve, tmp_path):
    r = gate(serve(truncate="vision")[0], tmp_path)[1]
    assert r["verdict"] == "FAIL_QUALITY" and r["quality"]["vision"]["ok"] is False and r["quality"]["truncated_requests"] == 0


def test_dump_keeps_finish_reason_without_real_gate(serve, tmp_path):
    out = tmp_path / "plain.json"
    assert B.main(["--base-url", serve()[0], "--levels", "1", "--dump", "--json-out", str(out)]) == 0
    assert {x["finish_reason"] for x in json.loads(out.read_text())[0]["requests"]} == {"tool_calls", "stop"}


def test_fail_spec_without_a_measured_refusal(serve, tmp_path):
    refusal = {"source": "break_even_4", "pms": 20.0, "sms": 31.0, "state": "off"}
    assert gate(serve(spec=0)[0], tmp_path)[1]["verdict"] == "FAIL_SPEC"
    assert gate(serve(spec=0, price=refusal)[0], tmp_path)[1]["verdict"] == "PASS"
    assert gate(serve(spec=0, price={**refusal, "state": "on"})[0], tmp_path)[1]["verdict"] == "FAIL_SPEC"
    assert gate(serve(spec=0, price={**refusal, "sms": None})[0], tmp_path)[1]["verdict"] == "FAIL_SPEC"
    assert gate(serve(spec=0, head=False)[0], tmp_path)[1]["verdict"] == "PASS"


def test_only_a_fresh_refusal_at_4_lanes_excuses(serve, tmp_path):
    refusal = {"source": "batch_cost_1", "pms": 20.0, "sms": 31.0, "state": "off"}
    assert gate(serve(spec=0, price1=refusal)[0], tmp_path)[1]["verdict"] == "FAIL_SPEC"
    assert gate(serve(spec=0, price1=refusal, price={**refusal, "state": "on"})[0], tmp_path)[1]["verdict"] == "FAIL_SPEC"
    assert gate(serve(spec=0, price={**refusal, "state": "probe"})[0], tmp_path)[1]["verdict"] == "FAIL_SPEC"
    url, mock = serve(spec=0, price=refusal, stale=True)
    mock.t["replies"] = 1
    assert gate(url, tmp_path)[1]["verdict"] == "FAIL_SPEC"


def test_penalized_pack_sampling_records_why_nothing_drafted(serve, tmp_path):
    sampling = {"repetition_penalty": {"value": 1.1, "source": "pack"}}
    r = gate(serve(spec=0, sampling=sampling)[0], tmp_path)[1]
    assert r["verdict"] == "PASS" and "repetition_penalty=1.1" in r["counters"]["spec_skip_reason"] and r["sampling_defaults"] == sampling


@pytest.mark.parametrize("change,reason", [({"commit": {"server_sha": "B+dirty"}}, "dirty"),
                                           ({"sampling_defaults": {"temperature": {"value": 0.7}}}, "sampling_defaults differs")])
def test_abba_refuses_dirty_builds_and_other_sampling(change, reason):
    runs = abba(100, 120, 121, 101)
    for r in runs[1:3]:                                            # the whole B arm: only the new rule can refuse
        r.update(change)
    res = abba_verdict.compare(runs)
    assert res["verdict"] == "REFUSED" and any(reason in x for x in res["reasons"])


def test_fail_spec_after_the_prefix_hit(serve, tmp_path):
    r = gate(serve(spec_task2=0)[0], tmp_path)[1]
    assert r["verdict"] == "FAIL_SPEC" and r["counters"]["delta_spec_steps"] > 0 and r["counters"]["spec_rounds_by_task"] == [24, 0]


def test_fail_vision(serve, tmp_path):
    r = gate(serve(encodes=0)[0], tmp_path)[1]
    assert r["verdict"] == "FAIL_VISION" and r["counters"]["delta_vision_encodes"] == 0


@pytest.mark.parametrize("knobs,args,reason", [({"native": False}, (), "native_false"),
                                               ({"sha": "deadbeef"}, ("--expect-sha", SHA), "sha_mismatch"),
                                               ({"sha": SHA + "+dirty"}, ("--expect-sha", SHA), "sha_mismatch"),
                                               ({}, ("--mac-gpu-mhz", "1200"), "mac_gpu_clock"), ({}, ("--no-vision",), "vision_skipped")])
def test_void(serve, tmp_path, knobs, args, reason):
    code, r = gate(serve(**knobs)[0], tmp_path, *args)
    assert (code, r["verdict"]) == (3, "VOID") and any(x.startswith(reason) for x in r["void_reasons"])


def test_void_on_shared_gpu(serve, tmp_path, monkeypatch):
    url, _ = serve()
    monkeypatch.setattr(B, "gpu_others", lambda pid: [99])
    r = gate(url, tmp_path)[1]
    assert r["verdict"] == "VOID" and r["gpu_shared"] is True


def test_gate_is_frozen_and_default_calls_stay_greedy(serve, tmp_path):
    url, mock = serve()
    for bad in (["--tasks", "1"], ["--levels", "1"], ["--sampling", "greedy"], ["--extra", '{"temperature": 1}']):
        with pytest.raises(SystemExit):
            B.main(["--real-gate", "--base-url", url, *bad])
    out = tmp_path / "plain.json"
    assert B.main(["--base-url", url, "--levels", "1", "--json-out", str(out)]) == 0
    assert isinstance(json.loads(out.read_text()), list)
    assert all(b["temperature"] == 0 and "seed" not in b and b["max_tokens"] == 160 for b in mock.bodies)
    mock.bodies.clear()
    B.main(["--base-url", url, "--levels", "1", "--sampling", "pack"])
    assert mock.bodies and all("temperature" not in b for b in mock.bodies)


def report(tag, sha, tok_s, ttft=1.0):
    return {"verdict": "PASS", "tag": tag, "commit": {"server_sha": sha}, "prompts_sha256": "p", "harness_sha256": "h", "model": "m",
            "machine": "x", "backend": "b", "N": 4,
            "windows": {"decode_4u_steady": {"user_tok_s": tok_s, "agg_tok_s": 4 * tok_s}, "ttft_cold": {"p50": ttft}}}


def abba(a1, b1, b2, a2, b_ttft=1.0):
    return [report("a1", "A", a1), report("b1", "B", b1, b_ttft), report("b2", "B", b2, b_ttft), report("a2", "A", a2)]


def test_abba_verdicts(tmp_path, capsys):
    assert abba_verdict.compare(abba(100, 120, 121, 101))["verdict"] == "PASS_GAIN"
    assert abba_verdict.compare(abba(100, 80, 81, 101))["verdict"] == "REGRESSION"
    assert abba_verdict.compare(abba(100, 130, 90, 120))["verdict"] == "INCONCLUSIF"
    assert abba_verdict.compare(abba(100, 120, 121, 101, b_ttft=2.0))["verdict"] == "REGRESSION"
    paths = []
    for r in abba(100, 120, 121, 101):
        paths.append(tmp_path / f"{r['tag']}.json")
        paths[-1].write_text(json.dumps(r))
    assert B.main(["--compare-abba", ",".join(map(str, paths))]) == 0
    assert "PASS_GAIN" in capsys.readouterr().out


@pytest.mark.parametrize("change", [{"verdict": "VOID"}, {"verdict": "FAIL_SPEC"}, {"prompts_sha256": "q"}, {"harness_sha256": "i"},
                                    {"tag": "a1"}])
def test_abba_refuses(change):
    runs = abba(100, 120, 121, 101)
    runs[1].update(change)
    assert abba_verdict.compare(runs)["verdict"] == "REFUSED"
    assert abba_verdict.compare(runs[:2])["verdict"] == "REFUSED"
