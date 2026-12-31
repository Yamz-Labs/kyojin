# SPDX-License-Identifier: MIT
"""Unit and live HTTP integration tests for tools/agent_bench.py."""
from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import agent_bench as AB  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(base_url: str, timeout: float = 15.0, proc: subprocess.Popen | None = None) -> None:
    deadline = time.perf_counter() + timeout
    last_err = None
    while time.perf_counter() < deadline:
        if proc is not None and proc.poll() is not None:
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"server exited early with code {proc.returncode}: {stderr}")
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception as e:
            last_err = e
            time.sleep(0.05)
    raise RuntimeError(f"server at {base_url} did not become healthy: {last_err}")


def _solve_from_messages(messages: list[dict[str, str]]) -> int:
    """Deterministic solver for agent_bench ledger prompts (used by mock SSE server)."""
    ledger: dict[str, int] = {}
    for m in messages:
        if m.get("role") == "user":
            for k, v in re.findall(r"([A-Z]+_\d+_\d+)\s*=\s*(-?\d+)", m.get("content", "")):
                ledger[k] = int(v)
    last_user = messages[-1]["content"]
    # Turn 1 pattern: (KEY1 +/- KEY2)
    m1 = re.search(r"\(([A-Z]+_\d+_\d+)\s*([+-])\s*([A-Z]+_\d+_\d+)\)", last_user)
    if m1:
        k1, op, k2 = m1.group(1), m1.group(2), m1.group(3)
        return ledger[k1] + ledger[k2] if op == "+" else ledger[k1] - ledger[k2]
    # Follow-up pattern: (previous_answer +/- KEY)
    m2 = re.search(r"\(previous_answer\s*([+-])\s*([A-Z]+_\d+_\d+)\)", last_user)
    if m2:
        op, kt = m2.group(1), m2.group(2)
        prev_assistant = [m["content"] for m in messages if m.get("role") == "assistant"][-1]
        prev_val = AB.extract_answer(prev_assistant)
        assert prev_val is not None
        return prev_val + ledger[kt] if op == "+" else prev_val - ledger[kt]
    raise ValueError(f"Unrecognized prompt: {last_user}")


def _start_solver_mock(fail_status: int | None = None):
    """Start an in-process OpenAI SSE mock server that solves agent_bench prompts and simulates KV reuse."""
    recorded_histories: list[list[dict[str, str]]] = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "mock-solver"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if fail_status is not None:
                body = json.dumps({"error": {"message": "injected failure"}}).encode()
                self.send_response(fail_status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            msgs = req["messages"]
            with lock:
                recorded_histories.append(msgs)
            is_turn2_plus = any(m.get("role") == "assistant" for m in msgs)
            ans = _solve_from_messages(msgs)

            # Simulate faster TTFT on Turn 2+ due to KV prefix cache hit.
            time.sleep(0.004 if is_turn2_plus else 0.025)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            chunks = ["Computing ", "result. ", "ANSWER: ", str(ans)]
            for ch in chunks:
                time.sleep(0.002)
                payload = {"choices": [{"delta": {"content": ch}, "finish_reason": None}]}
                self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")
                self.wfile.flush()

            prompt_tokens = sum(len(m["content"].split()) for m in msgs)
            cached_tokens = int(prompt_tokens * 0.8) if is_turn2_plus else 0
            final_chunk = {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": len(chunks),
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                },
            }
            self.wfile.write(b"data: " + json.dumps(final_chunk).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    ThreadingHTTPServer.request_queue_size = 128
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", recorded_histories


def test_task_generation_deterministic_and_unique():
    a = AB.generate_agent_tasks(concurrency=8, turns=2, seed=123, shared_prefix_tokens=0)
    b = AB.generate_agent_tasks(concurrency=8, turns=2, seed=123, shared_prefix_tokens=0)
    c = AB.generate_agent_tasks(concurrency=8, turns=2, seed=456, shared_prefix_tokens=0)

    assert a == b
    assert a != c
    assert len(a) == 8
    # Every agent gets a unique Turn-1 prompt.
    assert len({t.turns[0].user_prompt for t in a}) == 8
    # Every agent has 2 turns.
    assert all(len(t.turns) == 2 for t in a)


def test_shared_prefix_tokens_identical_across_agents():
    small = AB.generate_agent_tasks(concurrency=4, turns=2, seed=7, shared_prefix_tokens=0)
    large = AB.generate_agent_tasks(concurrency=4, turns=2, seed=7, shared_prefix_tokens=200)

    assert len({t.system_prompt for t in large}) == 1
    assert len(large[0].system_prompt) > len(small[0].system_prompt) + 300


def test_verify_answer_formats():
    assert AB.verify_answer("Step 1... ANSWER: 42", 42) == (True, 42)
    assert AB.verify_answer("Result is **ANSWER:** `-17`", -17) == (True, -17)
    assert AB.verify_answer("ANSWER: 1,234", 1234) == (True, 1234)
    assert AB.verify_answer("ANSWER: 10\nWait, actually ANSWER: 99", 99) == (True, 99)
    assert AB.verify_answer("The final value is 512.", 512) == (True, 512)
    assert AB.verify_answer("The quick brown fox jumps over the lazy dog.", 512) == (False, None)
    assert AB.verify_answer("ANSWER: 100", 101) == (False, 100)
    assert AB.verify_answer("", 0) == (False, None)


def test_percentile_and_aggregate_wave():
    assert AB.percentile([], 50.0) is None
    assert AB.percentile([10.0], 95.0) == 10.0
    assert AB.percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert AB.percentile([10.0, 20.0, 30.0, 40.0], 10.0) == pytest.approx(13.0)

    results = [
        AB.TurnResult(0, 1, 10, 10, True, 0.10, 0.40, 0.50, 20.0, 50.0, 100, 20, 0, "stop", "ANSWER: 10"),
        AB.TurnResult(0, 2, 25, 25, True, 0.02, 0.40, 0.42, 20.0, 50.0, 140, 20, 110, "stop", "ANSWER: 25"),
        AB.TurnResult(1, 1, 30, 31, False, 0.20, 0.50, 0.70, 25.0, 40.0, 100, 20, 0, "stop", "ANSWER: 31"),
        AB.TurnResult(1, 2, 45, 45, True, 0.04, 0.50, 0.54, 25.0, 40.0, 140, 20, 110, "stop", "ANSWER: 45"),
    ]
    agg = AB.aggregate_wave(concurrency=2, turns=2, results=results, wall_s=2.0)

    assert agg["concurrency"] == 2
    assert agg["total_completion_tokens"] == 80
    assert agg["agg_tok_s"] == pytest.approx(40.0)
    assert agg["per_user_tok_s_p50"] == pytest.approx(45.0)
    assert agg["per_user_tok_s_p10"] == pytest.approx(40.0)
    assert agg["pass_time_ms_p50"] == pytest.approx(22.5)
    assert agg["ttft_t1_p50_ms"] == pytest.approx(150.0)
    assert agg["ttft_t1_p95_ms"] == pytest.approx(195.0)
    assert agg["ttft_t2_p50_ms"] == pytest.approx(30.0)
    assert agg["ttft_t2_p95_ms"] == pytest.approx(39.0)
    assert agg["correct_t1"] == 1
    assert agg["total_t1"] == 2
    assert agg["correct_t2"] == 2
    assert agg["total_t2"] == 2
    assert agg["errors"] == 0

    table = AB.format_table([agg])
    assert "agg_tok/s" in table
    assert "1/2" in table
    assert "2/2" in table


def test_end_to_end_solver_mock_exact_accuracy_and_kv_reuse(tmp_path):
    srv, url, histories = _start_solver_mock()
    json_out = tmp_path / "bench.json"
    try:
        rc = AB.main([
            "--base-url", url,
            "--concurrency", "1,4",
            "--turns", "2",
            "--max-tokens", "32",
            "--shared-prefix-tokens", "64",
            "--seed", "99",
            "--json-out", str(json_out),
        ])
    finally:
        srv.shutdown()

    assert rc == 0
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["config"]["model"] == "mock-solver"
    assert report["total_errors"] == 0
    assert len(report["waves"]) == 2

    for wave, expected_n in zip(report["waves"], [1, 4]):
        assert wave["concurrency"] == expected_n
        assert wave["errors"] == 0
        assert wave["correct_t1"] == expected_n
        assert wave["total_t1"] == expected_n
        assert wave["correct_t2"] == expected_n
        assert wave["total_t2"] == expected_n
        assert wave["agg_tok_s"] > 0
        assert wave["per_user_tok_s_p50"] > 0
        assert wave["pass_time_ms_p50"] > 0
        # KV reuse is checked by the cached-token count, not by wall-clock TTFT (flaky on a loaded host).
        assert wave["ttft_t2_p50_ms"] > 0
        assert wave["cached_t2_avg"] > 0

    # Verify Turn-2 requests carried full 4-message conversation history: [system, u1, a1, u2].
    t2_histories = [h for h in histories if len(h) == 4]
    assert len(t2_histories) == 5  # 1 + 4
    for h in t2_histories:
        assert [m["role"] for m in h] == ["system", "user", "assistant", "user"]


def test_end_to_end_error_handling():
    srv, url, _ = _start_solver_mock(fail_status=500)
    try:
        rc = AB.main(["--base-url", url, "--concurrency", "2", "--turns", "2", "--max-tokens", "16"])
    finally:
        srv.shutdown()
    assert rc == 1


def test_end_to_end_against_toy_server(tmp_path):
    """Live integration test against tests/tools/fixtures/toy_server.py (real kyojin_core.server HTTP/SSE)."""
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    toy_script = os.path.join(ROOT, "tests", "tools", "fixtures", "toy_server.py")
    proc = subprocess.Popen(
        [sys.executable, toy_script, "--port", str(port), "--ctx", "4096", "--delay", "0.0005"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    json_out = tmp_path / "toy_bench.json"
    try:
        _wait_health(base_url, timeout=15.0, proc=proc)
        rc = AB.main([
            "--base-url", base_url,
            "--concurrency", "1,4",
            "--turns", "2",
            "--max-tokens", "24",
            "--shared-prefix-tokens", "32",
            "--timeout", "30",
            "--json-out", str(json_out),
        ])
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    assert rc == 0
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["total_errors"] == 0
    assert report["config"]["model"] == "toy"
    assert len(report["waves"]) == 2
    for wave, n in zip(report["waves"], [1, 4]):
        assert wave["concurrency"] == n
        assert wave["errors"] == 0
        assert wave["total_completion_tokens"] > 0
        assert wave["agg_tok_s"] > 0
        assert wave["per_user_tok_s_p50"] > 0
        assert wave["pass_time_ms_p50"] > 0
        assert wave["ttft_t1_p50_ms"] is not None
        assert wave["ttft_t2_p50_ms"] is not None
        # toy_server emits fixed non-numeric fox text, so exact answers are 0/N.
        assert wave["correct_t1"] == 0
        assert wave["correct_t2"] == 0


def test_truncated_replies_and_tool_call_deltas():
    """a reply cut by max_tokens is counted apart from a wrong one; streamed tool calls come back whole"""
    cut = AB.TurnResult(agent_id=0, turn=1, expected_answer=1, extracted_answer=None, correct=False, ttft_s=0.1, gen_s=0.1, total_s=0.2,
                        pass_time_ms=1.0, decode_tok_s=10.0, prompt_tokens=5, completion_tokens=96, cached_tokens=0, finish_reason="length",
                        content="Ledger:")
    assert AB.aggregate_wave(concurrency=1, turns=1, results=[cut], wall_s=1.0)["truncated"] == 1

    deltas = [{"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "read_ledger", "arguments": ""}}]},
              {"tool_calls": [{"index": 0, "function": {"arguments": "{\"key\": "}}]},
              {"tool_calls": [{"index": 0, "function": {"arguments": "\"K\"}"}}]}]
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for d in deltas:
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': d}]})}\n\n".encode())
            self.wfile.write(b'data: {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}\n\ndata: [DONE]\n\n')

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        r = AB.stream_chat_completion(f"http://127.0.0.1:{srv.server_address[1]}", "m", [{"role": "user", "content": "x"}],
                                      max_tokens=8, temperature=0.0, timeout=10, extra={"tools": [{"type": "function"}]})
    finally:
        srv.shutdown()
    assert r["error"] is None and r["ttft_s"] is not None and bodies[0]["tools"] == [{"type": "function"}]
    assert r["tool_calls"] == [{"id": "c1", "type": "function", "function": {"name": "read_ledger", "arguments": "{\"key\": \"K\"}"}}]
