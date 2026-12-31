"""matrix_bench against an in-process mock OpenAI server (prefix cache, per-token SSE, admin flags). No network, no model."""
import http.client
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import matrix_bench as mb  # noqa: E402
import matrix_table  # noqa: E402
import v2_scoreboard  # noqa: E402


class SimTime:
    """The clock the bench reads in these tests. The mock server stamps every event with the time it leaves (an SSE comment, `: at <s>`), the
    connection below sets the clock of the reading thread to it: a stream paced at 100 tok/s measures 100 tok/s on a busy host too. One clock per
    client thread; a thread starts at the clock of the thread that made the fixture (it is blocked in join() meanwhile)."""
    def __init__(self):
        self.main, self.loc, self.t = threading.get_ident(), threading.local(), 1000.0

    def perf_counter(self):
        return self.t if threading.get_ident() == self.main else getattr(self.loc, "t", self.t)

    def set(self, t):
        if threading.get_ident() == self.main:
            self.t = t
        else:
            self.loc.t = t

    def sleep(self, s):
        self.set(self.perf_counter() + s)

    time = staticmethod(time.time)


@pytest.fixture(autouse=True)
def simulated_time(monkeypatch):
    clock = SimTime()

    class Response(http.client.HTTPResponse):
        def readline(self, *a):
            line = super().readline(*a)
            while line.startswith(b": at "):
                clock.set(float(line[5:]))
                line = super().readline(*a)
            return line

    class Connection(http.client.HTTPConnection):
        response_class = Response

        def request(self, method, url, body=None, headers={}, **k):
            super().request(method, url, body, {**headers, "X-Now": repr(clock.perf_counter())}, **k)
    monkeypatch.setattr(mb, "time", clock)
    monkeypatch.setattr(mb.Client, "_conn", lambda self: Connection(self.host, self.port, timeout=self.timeout))
    return clock


class Mock:
    def __init__(self, ctx=40000, cache=True, rate=2_000_000, tok_s=1500.0, flags_ok=True, rewind=True, short_user=None, burst=False, serial=False, identity=True, engine_name="kyojin_core", stats_only=False, spec_tau=None, pack="any", rate_for=None, abort_passkey=False):
        self.ctx, self.cache, self.rate, self.tok_s, self.flags_ok = ctx, cache, rate, tok_s, flags_ok
        self.short_user, self.burst, self.serial, self.identity = short_user, burst, serial, identity
        self.engine_name, self.stats_only, self.spec_tau = engine_name, stats_only, spec_tau
        self.abort_passkey = abort_passkey       # True = end a passkey request with an empty 200 stream (no content, no usage)
        self.rate_for = rate_for                 # optional prompt -> tok/s (per-request decode speed)
        self.pack = pack                         # any = answers raw and chat; chat_only = raw passkey ends at once, chat thinks then answers;
                                                 # think_only = the key only inside the think block; base = no chat path (HTTP 400)
        self.chat_seen, self.instr_seen = [], []
        self.stream_lock, self.free_at = threading.Lock(), 0.0      # serial: one stream at a time, the next one starts when it ends
        self.rewind = rewind                     # False = ring / recurrent state: reuse only when the prompt continues the kept tokens exactly
        self.kept = ""
        self.flags = {}
        self.lock = threading.Lock()
        self.requests = []
        self.slow_flag = None

        outer = self

        class H(BaseHTTPRequestHandler):
            disable_nagle_algorithm = True          # else delayed-ACK stalls distort the per-event timing
            def log_message(self, *a):
                pass

            def _j(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path in ("/health", "/v1/stats") and not (outer.stats_only and self.path == "/health"):
                    return self._j(200, {"status": "ok", **({"engine": outer.engine_name, "engine_sha": "abc1234", "engine_backend": "cpu"} if outer.identity else {})})
                if self.path == mb.ADMIN_FLAGS and outer.flags_ok:
                    return self._j(200, {"flags": outer.flags})
                self._j(404, {})

            def do_POST(self):
                n = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(n))
                if self.path == mb.ADMIN_FLAGS:
                    if not outer.flags_ok:
                        return self._j(404, {})
                    refuse = sorted(set(body.get("set", {})) & set(getattr(outer, "refuse", ())))
                    if refuse:
                        return self._j(409, {"error": {"message": "needs restart: " + refuse[0] + " (read at load)", "type": "needs_restart"}})
                    outer.flags.update(body.get("set", {}))
                    for k in body.get("unset", []):
                        outer.flags.pop(k, None)
                    return self._j(200, {"flags": outer.flags})
                if "messages" in body and outer.pack == "base":
                    return self._j(400, {"error": "this pack has no chat template"})
                prompt = body.get("prompt") or body["messages"][0]["content"]
                outer.requests.append(body)
                outer.chat_seen.append("chat") if ("messages" in body and body["max_tokens"] != 1 and "ignore_eos" not in body) else None
                outer.instr_seen.append(prompt[-300:]) if ("messages" in body and "ignore_eos" not in body and body["max_tokens"] != 1) else None
                ntok = len(prompt) // 3
                if ntok >= outer.ctx:
                    return self._j(400, {"error": "prompt does not fit"})
                with outer.lock:
                    if not outer.cache:
                        cp = 0
                    elif outer.rewind or prompt.startswith(outer.kept):
                        cp = mb.common_prefix(prompt, outer.kept) // 3
                    else:
                        cp = 0
                    if getattr(outer, "disk_hit", False) and prompt.startswith("[cold "):
                        cp = ntok - 1                                    # a disk KV tier kept by an earlier process answers
                now = float(self.headers["X-Now"]) + (ntok - cp) / outer.rate          # the prefill
                m = re.search(r"the pass key is (\d+)\. Remember", prompt)
                chat = "messages" in body
                if outer.abort_passkey and prompt.endswith("the pass key is "):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    return
                if prompt.endswith("the pass key is ") and m and outer.pack == "think_cut":
                    out = [("content", "<think>the key is "), ("content", m.group(1)), ("content", " so I")] if chat else []
                elif prompt.endswith("the pass key is ") and m and outer.pack in ("chat_only", "think_only"):
                    out = ([] if not chat else [("reasoning_content", "the key is "), ("reasoning_content", m.group(1))]
                           + ([("content", "I do not know")] if outer.pack == "think_only" else [("content", m.group(1))]))
                elif prompt.endswith("the pass key is ") and m:
                    out = list(m.group(1))
                else:
                    out = ["tok%d " % i for i in range(body["max_tokens"])]
                out = out[:body["max_tokens"]]
                if outer.short_user is not None and prompt.endswith(f"[user {outer.short_user}]\n"):
                    out = []                                                  # this user's reply is EOS at once: a 200 with no content event
                rate = (outer.rate_for(prompt) if outer.rate_for else outer.tok_s) * (0.5 if outer.flags.get("KYOJIN_SLOW") == "1" else 1.0)
                if outer.serial:
                    outer.stream_lock.acquire()
                    now = max(now, outer.free_at)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for t in out:
                    ch = {"delta": {t[0]: t[1]}, "index": 0} if isinstance(t, tuple) else {"text": t, "index": 0}
                    self.wfile.write(f": at {now!r}\ndata: ".encode() + json.dumps({"choices": [ch]}).encode() + b"\n\n")
                    self.wfile.flush()
                    if not outer.burst:
                        now += 1.0 / rate
                outer.kept = prompt + "".join(t[1] if isinstance(t, tuple) else t for t in out)
                u = {"prompt_tokens": ntok, "completion_tokens": len(out), "prompt_tokens_details": {"cached_tokens": cp}}
                fin = {"choices": [], "usage": u}
                if outer.spec_tau:                                       # core server: the final chunk carries the speculation counters
                    on = outer.flags.get("KYOJIN_SPEC") != "0"
                    fin["timings"] = {"draft_n": 40 if on else 0, "draft_n_accepted": 30 if on else 0, "tau": outer.spec_tau if on else 1.0}
                outer.free_at = now
                self.wfile.write(f": at {now!r}\ndata: ".encode() + json.dumps(fin).encode() + b"\n\ndata: [DONE]\n\n")
                if outer.serial:
                    outer.stream_lock.release()

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    def stop(self):
        self.srv.shutdown()


@pytest.fixture
def mock():
    m = Mock()
    yield m
    m.stop()


def args(m, tmp_path, *extra):
    ap_args = ["run", "--text", "prose", "--base-url", m.url, "--model", "mock", "--out", str(tmp_path), "--max-ctx", "20000",
               "--machine", "TestBox", "--model-label", "Mock 1B", *extra]
    if "--spec-bands" not in extra:
        ap_args.append("--no-spec-cell")                       # the SPEC cell has its own tests; 256-token chat requests would slow every other test
    return ap_args


def test_run_full_pass_prefix_cache(tmp_path, capsys):
    m = Mock(tok_s=100.0)
    try:
        assert mb.main(args(m, tmp_path)) == 0
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        assert rep["schema"] == mb.SCHEMA and rep["cache"] == "prefix"
        bands = rep["bands"]
        assert list(bands) == ["1K", "8K", "max"]
        # the 8K band prefilled only its NEW part (the 1K prefix was cached)
        p8 = bands["8K"]["prefill"]
        assert p8["cached_tokens"] >= 900 and p8["new_tokens"] < p8["prompt_tokens"] - 900
        assert 70 < bands["1K"]["decode"]["tok_s"] < 105                        # mock decodes at 100 tok/s
        assert bands["1K"]["decode"]["tokens"] == mb.DECODE_TOKENS
        assert bands["8K"]["users"]["users"] == 4 and bands["8K"]["users"]["agg_wall_tok_s"] > 0
        assert bands["8K"]["users_warm"]["agg_decode_tok_s"] > 200                                   # 4 overlapping 100 tok/s streams
        assert bands["max"]["passkey"]["correct"] is True
        assert rep["prefill_cold_8K"]["cached_tokens"] in (0, None)             # the unique salt line defeats the cache
        out = capsys.readouterr().out
        assert "| Mock 1B | TestBox | decode @1K / 8K / max" in out and "passkey" in out and "correct" in out
    finally:
        m.stop()


def test_no_cache_server_is_flagged_and_still_measured(tmp_path):
    m = Mock(cache=False)
    try:
        mb.main(args(m, tmp_path))
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        assert rep["cache"] == "none"
        assert rep["bands"]["8K"]["prefill"]["new_tokens"] == rep["bands"]["8K"]["prefill"]["prompt_tokens"]
    finally:
        m.stop()


def test_family_ports_refused(tmp_path):
    for port in (8200, 8172, 8175, 8176, 8391, 8392, 8292):
        with pytest.raises(SystemExit, match="refused"):
            mb.check_port(f"http://127.0.0.1:{port}/v1")
    with pytest.raises(SystemExit):
        mb.check_port("http://127.0.0.1:9999/v1", extra_deny=[9999])
    mb.check_port("http://127.0.0.1:8433/v1")


def test_haystack_prefixes_are_nested_and_hold_the_key():
    h = mb.Haystack()
    a, b, c = h.prefix(2000), h.prefix(9000), h.prefix(30000)
    assert b.startswith(a) and c.startswith(b) and len(a) <= 2000
    assert f"the pass key is {h.key}." in a
    assert mb.Haystack().prefix(5000) == mb.Haystack().prefix(5000)         # deterministic


def test_bands():
    assert mb.make_bands(32768) == [("1K", 1024), ("8K", 8192), ("32K", 32512)]
    b = mb.make_bands(131072)
    assert [l for l, _ in b][:4] == ["1K", "8K", "32K", "64K"] and b[-1] == ("max", 131072 - mb.RESERVE)
    assert [l for l, _ in mb.make_bands(20000)] == ["1K", "8K", "max"]


def test_decode_stats_median_p90_and_chunked_events():
    r = {"t": [0.5 + 0.01 * i for i in range(33)], "completion_tokens": 33}
    s = mb.decode_stats(r)
    assert s["ms_med"] == pytest.approx(10.0, abs=0.01) and s["tok_s"] == pytest.approx(100.0, abs=0.1)
    spec = {"t": [0.5, 0.52, 0.54, 0.56], "completion_tokens": 7}           # 2 tokens per event after the first
    assert mb.decode_stats(spec)["tokens_per_event"] == 1.75 and mb.decode_stats(spec)["ms_med"] == pytest.approx(10.0, abs=0.01)
    assert mb.decode_stats({"t": [0.5], "completion_tokens": 1})["tok_s"] is None


def test_spec_decode_span_excludes_first_flush():
    # 6 flushes of 5 tokens, 30 ms apart: 30 tokens, the first 5 already out at t0 -> 25 tokens decoded in 150 ms = 6 ms/token (not 150/29)
    t = []
    for g in range(6):
        t += [1.0 + 0.03 * g] * 5
    r = {"t": t, "completion_tokens": 30, "spec": {"draft_n": 30, "draft_acc": 24, "tau": 5.0}}
    s = mb.decode_stats(r)
    assert s["ms_med"] == pytest.approx(6.0, abs=0.01) and s["tok_s"] == pytest.approx(166.67, abs=0.1)
    assert s["tokens_per_event"] == 1.0 and s["tokens_per_flush"] == 5.0 and s["sse_events"] == 30 and s["first_flush_tokens"] == 5


def test_wrong_passkey_is_reported(mock, tmp_path):
    orig = mb.Haystack.__init__

    def bad(self, seed=0, kind="prose", corpus_dir=""):
        orig(self, seed, kind, corpus_dir)
        self.key = "00000"                                                   # the server will answer the real one, not this
    mb.Haystack.__init__ = bad
    try:
        mb.main(args(mock, tmp_path, "--no-cold"))
    finally:
        mb.Haystack.__init__ = orig
    # real key sits in the text only for the real Haystack; with the patched key the text holds 00000 and the mock reads it back
    rep = json.load(open(tmp_path / "matrix_bench.json"))
    assert "passkey" in rep["bands"]["max"] and "prefill_cold_8K" not in rep


def test_arms_flip_flags_and_compare(mock, tmp_path):
    mb.main(args(mock, tmp_path, "--no-cold", "--arm", "slow=KYOJIN_SLOW=1", "--reps", "2"))
    rep = json.load(open(tmp_path / "matrix_bench.json"))
    arms = rep["arms"]
    assert arms["base"]["1K"]["reps"] == 2 and arms["slow"]["1K"]["reps"] == 2
    assert arms["slow"]["1K"]["ms_med_mean"] > 1.5 * arms["base"]["1K"]["ms_med_mean"]      # the flag halves the mock's speed
    assert arms["base"]["1K"]["match_vs_base"]["exact"]
    assert "KYOJIN_SLOW" not in mock.flags                                                 # restored after the arms
    assert "SCAN" in arms["reps_note"]
    assert "slow {'KYOJIN_SLOW': '1'}" in mb.render(rep)


def test_arms_without_admin_route_report_error(tmp_path):
    m = Mock(flags_ok=False)
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--arm", "x=KYOJIN_A=1"))
        assert "error" in json.load(open(tmp_path / "matrix_bench.json"))["arms"]
    finally:
        m.stop()


def test_cold_prefill_with_cached_tokens_is_an_error(tmp_path):
    m = Mock()
    m.disk_hit = True
    try:
        mb.main(args(m, tmp_path, "--arm", "x=KYOJIN_A=1", "--prefill-arm"))
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        cold = rep["prefill_cold_8K"]
        assert cold["tok_s"] is None and cold["cached_tokens"] > 0 and "cache answered" in cold["error"]
        assert rep["arms"]["x"]["prefill_cold_8K_tok_s_mean"] is None                  # the arm's cold reps carry no number either
        assert "prefill @8K (cold)" not in "".join(mb.matrix_rows(rep))
    finally:
        m.stop()


def test_arm_refused_with_409_says_why(tmp_path):
    m = Mock(flags_ok=True)
    m.refuse = ("KYOJIN_SPEC",)
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--spec-arm"))
        err = json.dumps(json.load(open(tmp_path / "matrix_bench.json"))["arms"])
        assert "needs restart: KYOJIN_SPEC" in err and "restart the server" in err
    finally:
        m.stop()


def test_ref_match_and_old_engine_column(mock, tmp_path):
    d1, d2 = tmp_path / "a", tmp_path / "b"
    mb.main(args(mock, d1, "--no-cold"))
    mb.main(args(mock, d2, "--no-cold", "--ref", str(d1 / "matrix_bench.json"), "--engine", "old"))
    rep = json.load(open(d2 / "matrix_bench.json"))
    assert rep["match_vs_ref"]["1K"]["exact"] is True
    row = mb.matrix_rows(rep)[0]
    cols = [c.strip() for c in row.strip("|").split("|")]
    assert cols[3] == "?" and cols[4] != "?"                                                # old engine fills the 'Old best' column


def test_oversized_prompt_is_a_cell_error_not_a_crash(tmp_path):
    m = Mock(ctx=3000)
    try:
        assert mb.main(args(m, tmp_path, "--no-cold", "--users", "1")) == 0
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        assert "error" in rep["bands"]["8K"]
    finally:
        m.stop()


def test_chat_api_path(mock, tmp_path):
    mb.main(args(mock, tmp_path, "--no-cold", "--api", "chat"))
    assert mock.requests and all("messages" in r and "prompt" not in r for r in mock.requests)


def test_chain_reuses_a_state_that_cannot_rewind_and_no_chain_shows_it(tmp_path):
    m = Mock(rewind=False)
    try:
        mb.main(args(m, tmp_path / "c", "--no-cold", "--users", "1", "--chain-own-text"))   # --chain-own-text continues the server's kept session (no rewind needed)
        assert json.load(open(tmp_path / "c" / "matrix_bench.json"))["cache"] == "prefix"
        rep = json.load(open(tmp_path / "c" / "matrix_bench.json"))
        assert rep["bands"]["8K"]["prefill"]["cached_tokens"] >= 900
        mb.main(args(m, tmp_path / "n", "--no-cold", "--no-chain"))
        assert json.load(open(tmp_path / "n" / "matrix_bench.json"))["cache"] in ("none", "partial")
    finally:
        m.stop()


def test_chain_prompts_nest_and_take_is_deterministic():
    h = mb.Haystack()
    a = h.take(4000)
    b = a + "GEN" + h.take(3000)
    assert a.startswith(h.head) and f"the pass key is {h.key}." in a and len(b) > len(a) + 3000
    h2 = mb.Haystack()
    assert h2.take(4000) == a


def test_users_with_an_empty_reply_do_not_blank_the_aggregate(tmp_path):
    m = Mock(short_user=1)
    try:
        mb.main(args(m, tmp_path, "--no-cold"))
        u = json.load(open(tmp_path / "matrix_bench.json"))["bands"]["8K"]["users"]
        assert u["users_ok"] == 3 and u["short_users"] == [1] and u["agg_wall_tok_s"] > 0 and "3 of 4 users usable" in u["note"]
    finally:
        m.stop()


def test_users_all_failing_reports_the_reason(tmp_path):
    m = Mock(ctx=40000)
    try:
        b = mb.Bench(mb.Client(m.url, "mock"), type("A", (), {"max_ctx": 20000, "budget_s": 100, "users": 4, "users_tokens": 32})())
        u = b.users("x" * 300000, 3)                                          # 100 K tokens > ctx: every user gets an HTTP 400
        assert "error" in u and u["errors"] and "400" in u["errors"][0] and u["users_ok"] == 0
    finally:
        m.stop()


def test_burst_with_a_measurable_stream_end_is_timed_first_token_to_end():
    t = [1.0] + [1.0 + 1e-5 * i for i in range(1, 31)] + [1.5]                # 31 events in one flush, the last one 0.5 s later
    s = mb.decode_stats({"t": t, "completion_tokens": 32, "t_end": 1.62})
    assert s["buffered"] is True and s["ms_p90"] is None and "approx" in s and not s.get("invalid")
    assert s["tok_s"] == pytest.approx(31 / 0.62, rel=0.01)                  # (t_end - first) / (n - 1)


def test_low_tau_spec_stream_is_timed_over_the_span_not_the_median_round():
    # tau ~1.3: 24 single-token rounds of 38 ms + 7 accepted tokens arriving with their round (gap ~0) -> median = one round (26 tok/s)
    t, now = [1.0], 1.0
    for i in range(31):
        now += 0.0 if i % 4 == 3 else 0.038
        t.append(now)
    s = mb.decode_stats({"t": t, "completion_tokens": 32, "spec": {"draft_n": 10, "draft_acc": 7, "tau": 1.3}})
    assert "approx" in s and s["tok_s"] == pytest.approx(31 / (t[-1] - t[0]), rel=0.01) and s["tok_s"] > 30


def test_one_burst_is_invalid_never_an_impossible_number():
    t = [2.0 + 2e-6 * i for i in range(32)]                                   # 32 tokens in 60 microseconds: the 24514 tok/s case
    s = mb.decode_stats({"t": t, "completion_tokens": 32, "t_end": 2.0001})
    assert s["invalid"] and s["tok_s"] is None and s["ms_med"] is None and s["tok_s_avg"] is None
    rep = {"model": "m", "machine": "x", "engine": "old", "date": "d", "bands": {"8K": {"decode": s}}}
    assert "INVALID" in mb.matrix_rows(rep)[0] and "24514" not in mb.matrix_rows(rep)[0]


def test_implausible_speed_without_burst_is_invalid_too():
    t = [1.0 + 0.00015 * i for i in range(33)]                                # 150 us gaps = 6667 tok/s, spread so not a burst
    s = mb.decode_stats({"t": t, "completion_tokens": 33, "t_end": 1.01})
    assert s["invalid"] and s["tok_s"] is None


def test_invalid_users_are_left_out_of_the_aggregate(tmp_path):
    m = Mock(burst=True)                                                      # the mock flushes every event at once
    try:
        mb.main(args(m, tmp_path, "--no-cold"))
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        assert rep["bands"]["1K"]["decode"].get("invalid") or rep["bands"]["1K"]["decode"].get("approx")
        w = rep["bands"]["8K"]["users_warm"]
        assert "agg_decode_tok_s" not in w or w["agg_decode_tok_s"] < mb.MAX_PLAUSIBLE_TOK_S
    finally:
        m.stop()


class StubUsers(mb.Bench):
    """Bench whose user streams are canned: [(send_abs, [event offsets], tokens)] per user, to test the two cells' arithmetic exactly."""
    def __init__(self, streams):
        self.a = type("A", (), {"users_tokens": 32, "max_ctx": 1000})()
        self.c = type("C", (), {"stream": lambda *a, **k: {"t": [0.01], "t_end": 0.01, "t0_abs": 0.0}})()
        self.streams = streams

    def _user_pass(self, prompt, n):
        return [{"t": t, "t_end": t[-1], "t0_abs": t0, "completion_tokens": tok, "cached_tokens": 8000} for t0, t, tok in self.streams]


def _steady(start, dur, n):                       # n events spread evenly over dur seconds, first at start
    return [start + dur * i / (n - 1) for i in range(n)]


def test_wall_cell_is_tokens_over_first_send_to_last_token_with_ttft():
    # user 0: sent at 0, first token 1 s, last 2 s; user 1: sent at 0, first token 3 s (queued behind), last 4 s; 32 tokens each
    b = StubUsers([(0.0, _steady(1.0, 1.0, 32), 32), (0.0, _steady(3.0, 1.0, 32), 32)])
    u = b.users("p", 2)
    assert u["agg_wall_tok_s"] == pytest.approx(64 / 4.0) and u["wall_s"] == pytest.approx(4.0)
    assert u["ttft_s"] == [1.0, 3.0] and u["cached_tokens"] == [8000, 8000]


def test_warm_cell_is_none_when_the_streams_do_not_overlap_not_a_sum_of_averages():
    b = StubUsers([(0.0, _steady(1.0, 1.0, 32), 32), (0.0, _steady(3.0, 1.0, 32), 32)])      # each alone decodes 32 tok/s; summed = 64, real = serial
    w = b.users_warm("p", 2)
    assert "agg_decode_tok_s" not in w and "did not overlap" in w["error"]


def test_warm_cell_counts_only_the_overlap_window():
    # both decode 32 tokens at 32 tok/s; user 1 starts 0.5 s later: overlap window = [1.5, 2.0] -> each yields ~16 tok/s share, both together 32 tok/s ... per window
    b = StubUsers([(0.0, _steady(1.0, 1.0, 33), 33), (0.0, _steady(1.5, 1.0, 33), 33)])
    w = b.users_warm("p", 2)
    assert w["overlap_s"] == pytest.approx(0.5, abs=0.01)
    assert w["agg_decode_tok_s"] == pytest.approx(66.0, rel=0.1)                              # 33 tok/s each while both decode


def test_serialised_mock_server_gives_wall_cell_but_no_warm_aggregate(tmp_path):
    m = Mock(serial=True, tok_s=200)
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--users-tokens", "40"))
        c = json.load(open(tmp_path / "matrix_bench.json"))["bands"]["8K"]
        assert c["users"]["agg_wall_tok_s"] > 0 and max(c["users"]["ttft_s"]) > 2 * min(c["users"]["ttft_s"])
        assert "did not overlap" in c["users_warm"]["error"]
    finally:
        m.stop()


def test_corpus_text_is_natural_fixed_seeded_and_never_repeats_a_unit():
    h = mb.Haystack(seed=0, kind="prose")
    txt = h.prefix(150000)
    units = [u for u in txt.split("\n\n") if u.strip()]
    assert len(units) == len(set(units)) and len(txt) > 140000                  # 150 K chars of distinct paragraphs, nothing cycles
    assert txt == mb.Haystack(seed=0, kind="prose").prefix(150000)              # same seed, same text
    assert txt != mb.Haystack(seed=1, kind="prose").prefix(150000)
    import zlib
    assert 0.3 < len(zlib.compress(txt.encode())) / len(txt.encode()) < 0.5     # English prose, not salad (~0.2) and not random bytes
    words = txt.lower().split()
    assert len(set(words)) > 5000 and "the" in words and "and" in words


def test_code_corpus_is_python_source_and_holds_the_key_as_a_comment():
    h = mb.Haystack(seed=0, kind="code")
    t = h.prefix(20000)
    assert "def " in t and "class " in t or "def " in t
    assert f"# Remember: the pass key is {h.key}." in t


def test_long_context_needs_no_repeat_within_the_corpus_and_cycles_by_new_passes_beyond():
    h = mb.Haystack(seed=0, kind="prose")
    txt = h.prefix(131072 * 5)                                                 # ~131K tokens of English at ~4.5-5 chars/token
    assert h.passes == 1 and len(txt) > 131072 * 4.5                           # the shipped corpus (prose + prose_more) covers a true-max run alone
    units = [u for u in txt.split("\n\n") if u.strip()]
    assert len(units) == len(set(units))
    h2 = mb.Haystack(seed=0, kind="prose")
    big = h2.prefix(3_000_000)                                                 # far beyond the corpus: new passes
    assert h2.passes >= 3 and big.startswith(txt[:200000])                     # a longer ask never changes the text of a shorter one
    us = [u for u in big.split("\n\n") if u.strip()]
    wins = [tuple(us[i:i + 4]) for i in range(len(us) - 3)]
    assert len(wins) == len(set(wins))                                         # no window of 4 consecutive paragraphs ever repeats
    assert all(x != y for x, y in zip(us, us[1:]))


def test_tiny_corpus_cycles_and_reports_passes(tmp_path):
    (tmp_path / "prose.txt").write_text("one paragraph of text here.\n\f\nsecond paragraph here.\n\f\nthird one.\n\f\nfourth one.\n")
    h = mb.Haystack(seed=0, kind="prose", corpus_dir=str(tmp_path))
    assert len(h.prefix(2000)) >= 600 and h.passes > 1


def test_true_max_run_at_131k_fills_every_band(tmp_path):
    m = Mock(ctx=140000)
    try:
        mb.main(["run", "--base-url", m.url, "--model", "mock", "--out", str(tmp_path), "--max-ctx", "131072", "--machine", "T", "--model-label", "M",
                 "--no-cold", "--users", "1", "--text", "prose", "--budget-s", "250"])
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        top = rep["bands"]["max"]
        assert "error" not in top and top["prefill"]["prompt_tokens"] > 100000 and "passkey" in top and "64K" in rep["bands"] and "error" not in rep["bands"]["64K"]
        assert rep["corpus_passes"] >= 1
    finally:
        m.stop()


def test_code_pass_runs_separately_and_is_reported(mock, tmp_path, capsys):
    mb.main(["run", "--base-url", mock.url, "--model", "mock", "--out", str(tmp_path), "--max-ctx", "20000", "--machine", "T", "--model-label", "M",
             "--no-cold", "--users", "1", "--text", "prose,code", "--code-bands", "1K,8K"])
    rep = json.load(open(tmp_path / "matrix_bench.json"))
    assert list(rep["code"]["bands"]) == ["1K", "8K"] and "decode" in rep["code"]["bands"]["8K"] and "users" not in rep["code"]["bands"]["8K"]
    assert rep["code"]["cache"] == "prefix" and "passkey" not in rep["code"]["bands"]["8K"]
    assert "(code text, median)" in capsys.readouterr().out


def test_core_cells_are_invalid_without_engine_identity_from_health(tmp_path, capsys):
    m = Mock(identity=False)
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--users", "1"))
        out = capsys.readouterr()
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        assert mb.identity_missing(rep) == ["engine", "engine_sha", "engine_backend"]
        assert all("INVALID" in r for r in mb.matrix_rows(rep)) and "engine identity" in mb.matrix_rows(rep)[0]
        assert "WARNING" in out.err
    finally:
        m.stop()


def test_core_cells_carry_the_engine_identity_and_old_engine_needs_none(tmp_path):
    m = Mock()
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--users", "1"))
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        assert rep["identity"] == {"engine": "kyojin_core", "engine_sha": "abc1234", "engine_backend": "cpu"}
        assert not any("INVALID" in r for r in mb.matrix_rows(rep))
        old = dict(rep, engine="old", identity={})
        assert not any("INVALID" in r for r in mb.matrix_rows(old))
    finally:
        m.stop()


def test_foreign_engine_name_is_invalid_for_core(tmp_path):
    m = Mock(engine_name="serve_py_1x")
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--users", "1"))
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        assert mb.identity_missing(rep)[0].startswith("engine=serve_py_1x")
        assert all("INVALID" in r for r in mb.matrix_rows(rep))
    finally:
        m.stop()


def test_identity_is_written_in_the_row_and_stats_is_a_fallback(tmp_path):
    m = Mock(stats_only=True)                                              # /health unusable, /v1/stats carries the identity
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--users", "1"))
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        assert all("engine=kyojin_core abc1234 backend=cpu" in r for r in mb.matrix_rows(rep))
    finally:
        m.stop()


def test_old_engine_row_records_engine_old_and_its_tree(tmp_path):
    m = Mock(identity=False)
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--users", "1", "--engine", "old", "--engine-tree", "old_tree_x"))
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        rows = mb.matrix_rows(rep)
        assert rows and all("engine=old old_tree_x" in r and "INVALID" not in r for r in rows)
    finally:
        m.stop()


def test_spec_counters_are_captured_and_shown_next_to_tok_s(tmp_path, capsys):
    m = Mock(spec_tau=2.5)
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--users", "1"))
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        sp = rep["bands"]["1K"]["decode"]["spec"]
        assert {k: sp[k] for k in ("draft_n", "draft_acc", "accept_rate", "tau")} == {"draft_n": 40, "draft_acc": 30, "accept_rate": 0.75, "tau": 2.5}
        assert sp.get("round_ms") is not None and sp["round_ms"] > 0
        rows = mb.matrix_rows(rep)
        assert any("spec accepted/proposed, tau" in r and "30/40 (75%) tau 2.50" in r for r in rows)
    finally:
        m.stop()


def test_spec_arm_runs_spec_off_at_8k_only_and_reports_the_gain(tmp_path):
    m = Mock(spec_tau=2.5)
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--users", "1", "--spec-arm", "--reps", "2"))
        arms = json.load(open(tmp_path / "matrix_bench.json"))["arms"]
        assert set(k for k in arms if k not in ("reps_note", "error")) == {"base", "spec_off"}
        assert "8K" in arms["spec_off"] and "1K" not in arms["spec_off"] and arms["spec_off"]["flags"] == {"KYOJIN_SPEC": "0"}
        assert arms["base"]["8K"]["tau_mean"] == 2.5 and arms["spec_off"]["8K"]["tau_mean"] == 1.0
        assert "KYOJIN_SPEC" not in m.flags
    finally:
        m.stop()


def test_speculative_stream_with_accepted_tokens_together_is_timed_over_the_span_not_invalid():
    # 8 verify steps of 40 ms, each releases 4 tokens in one flush (gaps ~0 inside a step): the first flush (4 tokens) is already out at t0: 28 tokens in 0.28 s = 100 tok/s
    t = []
    for k in range(8):
        t += [1.0 + 0.04 * k + 1e-6 * i for i in range(4)]
    spec = {"draft_n": 24, "draft_acc": 24, "tau": 4.0}
    s = mb.decode_stats({"t": t, "completion_tokens": 32, "t_end": t[-1] + 0.01, "spec": spec})
    assert not s.get("invalid") and not s.get("buffered") and "speculative" in s["approx"]
    assert s["tok_s"] == pytest.approx(28 / (t[-1] - t[0]), rel=0.01) and s["spec"]["accept_rate"] == 1.0
    no_spec = mb.decode_stats({"t": t, "completion_tokens": 32, "t_end": t[-1] + 0.01})
    assert no_spec.get("buffered") is True                                           # without spec counters the same stream is flagged as bursty


def test_spec_cell_sends_chat_template_prose_and_code_requests_and_reports_acceptance(tmp_path, capsys):
    m = Mock(spec_tau=2.5)
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--users", "1", "--spec-bands", "1K,8K", "--spec-tokens", "40"))
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        sc = rep["spec_cell"]
        assert set(sc) == {"prose", "code"} and set(sc["prose"]) == {"1K", "8K"}
        d = sc["prose"]["8K"]
        assert d["spec"]["tau"] == 2.5 and d["prompt_tokens"] > 5000 and d["tokens"] <= 40 and d.get("tok_s")
        assert m.chat_seen and all(x == "chat" for x in m.chat_seen)                   # chat-template endpoint, whatever --api says
        assert any("printing press" in x for x in m.instr_seen) and any("LRU cache with get and put" in x for x in m.instr_seen)
        assert d["tokens_per_event"] == pytest.approx(d["tokens"] / d["sse_events"], abs=0.05) and d["flush_groups"] >= 1
        for kind in sc:                                                                   # spec-path pass key at every spec band (API-AUDIT rows 12,19,58,59)
            for lab in sc[kind]:
                pk = sc[kind][lab]["passkey"]
                assert pk["spec_path"] is True and pk["ctx"] == lab and "correct" in pk
        rows = [r for r in mb.matrix_rows(rep) if "SPEC cell" in r]
        assert len(rows) == 2 and "tau 2.50" in rows[0] and "30/40" in rows[0]
    finally:
        m.stop()


def test_spec_cell_reps_use_fixed_distinct_documents_and_report_spread(tmp_path):
    def run(out):
        m = Mock(spec_tau=2.0)
        try:
            mb.main(args(m, out, "--no-cold", "--users", "1", "--spec-bands", "1K", "--spec-kinds", "prose", "--spec-tokens", "20", "--spec-reps", "3"))
            return json.load(open(out / "matrix_bench.json"))["spec_cell"]["prose"]["1K"], list(m.chat_seen)
        finally:
            m.stop()
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    a, ca = run(tmp_path / "a")
    b, cb = run(tmp_path / "b")
    assert len(a["samples"]) == 3 and len(a["samples_spec"]) == 3 and a["spread"] is not None
    assert a["tok_s"] == sorted(a["samples"])[1]                                       # the median rep
    assert len(b["samples"]) == 3 and cb == ca


def test_spec_cell_custom_prompts_and_off_switch(tmp_path):
    m = Mock(spec_tau=2.0)
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--users", "1", "--spec-bands", "1K", "--spec-tokens", "20",
                     "--spec-prompt-prose", "WRITE ABOUT BOX PROSE", "--spec-prompt-code", "WRITE BOX CODE"))
        assert any("WRITE ABOUT BOX PROSE" in x for x in m.instr_seen) and any("WRITE BOX CODE" in x for x in m.instr_seen)
        mb.main(["run", "--text", "prose", "--base-url", m.url, "--model", "mock", "--out", str(tmp_path / "b"), "--max-ctx", "20000", "--machine", "T",
                 "--model-label", "M", "--no-cold", "--users", "1", "--no-spec-cell"])
        assert "spec_cell" not in json.load(open(tmp_path / "b" / "matrix_bench.json"))
    finally:
        m.stop()


@pytest.mark.parametrize("pack,want_api,want_ok", [("any", "chat", True), ("chat_only", "chat", True), ("think_only", "chat", False), ("base", "raw", True)])
def test_passkey_goes_through_the_chat_template_and_checks_the_answer(tmp_path, pack, want_api, want_ok):
    m = Mock(pack=pack)
    try:
        mb.main(args(m, tmp_path, "--no-cold"))
    finally:
        m.stop()
    pk = json.load(open(tmp_path / "matrix_bench.json"))["bands"]["max"]["passkey"]
    assert pk["api"] == want_api and pk["correct"] is want_ok
    if pack == "think_only":
        assert pk["key_in_think"]                                       # the key was only thought, never answered: WRONG
    if pack == "base":
        assert "no chat path" in pk["note"]


def test_a_complete_passkey_reply_too_fast_to_time_is_graded(tmp_path):
    """every token of the reply in one flush: its speed cannot be measured, the reply is complete and holds the key. It was called ABORTED"""
    m = Mock(burst=True)
    try:
        mb.main(args(m, tmp_path, "--no-cold"))
    finally:
        m.stop()
    pk = json.load(open(tmp_path / "matrix_bench.json"))["bands"]["max"]["passkey"]
    assert pk["tok_s"] is None and pk["completion_tokens"] and pk["correct"] is True and pk["status"] == "OK"
    for reader in (mb, matrix_table, v2_scoreboard):
        assert reader.passkey_aborted(pk) is None
        assert reader.passkey_aborted({"correct": False, "completion_tokens": None, "tok_s": None}) and reader.passkey_aborted({"tok_s": None})


def test_events_are_timed_as_they_arrive_not_when_the_stream_ends(simulated_time):
    """real order, no clock: the server sends event k+1 only once the client has timed event k. A client that buffered the stream would never read it"""
    timed, times = threading.Semaphore(0), []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            while timed.acquire(blocking=False):                             # the clock reads before the first event
                pass
            for i in range(5):
                self.wfile.write(b'data: {"choices": [{"text": "x"}]}\n\n')
                self.wfile.flush()
                if not timed.acquire(timeout=60):
                    return
                times.append(i)
            self.wfile.write(b"data: [DONE]\n\n")
    read = simulated_time.perf_counter
    simulated_time.perf_counter = lambda: (timed.release(), read())[1]
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        r = mb.Client(f"http://127.0.0.1:{srv.server_address[1]}/v1", "mock").stream("hello", 5)
        assert len(r["t"]) == 5 and times == [0, 1, 2, 3, 4]
    finally:
        srv.shutdown()


def test_raw_passkey_on_a_chat_only_pack_is_the_old_empty_answer(tmp_path):
    m = Mock(pack="chat_only")
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--passkey-api", "raw"))
    finally:
        m.stop()
    pk = json.load(open(tmp_path / "matrix_bench.json"))["bands"]["max"]["passkey"]
    assert pk["api"] == "raw" and not pk["correct"] and pk["answer"] == ""


def test_answer_part_strips_an_inline_think_block():
    assert mb.answer_part({"answer": "<think>key 123</think>\n\n456"}) == "\n\n456"
    assert mb.answer_part({"answer": "789", "think": "123"}) == "789"
    assert mb.answer_part({"answer": "<think>the key is 123 and"}) == ""          # cut inside the think block: no answer, so not correct


def test_a_key_only_inside_an_unclosed_inline_think_is_wrong(tmp_path):
    m = Mock(pack="think_cut")
    try:
        mb.main(args(m, tmp_path, "--no-cold"))
    finally:
        m.stop()
    pk = json.load(open(tmp_path / "matrix_bench.json"))["bands"]["max"]["passkey"]
    assert pk["api"] == "chat" and not pk["correct"] and pk["answer"] == "" and pk["key_in_think"]


def test_aborted_passkey_is_never_graded_wrong(tmp_path, capsys):
    m = Mock(abort_passkey=True)
    try:
        mb.main(args(m, tmp_path, "--no-cold"))
    finally:
        m.stop()
    pk = json.load(open(tmp_path / "matrix_bench.json"))["bands"]["max"]["passkey"]
    assert pk["status"] == "ABORTED" and pk["correct"] is False
    assert pk["completion_tokens"] is None and pk["tok_s"] is None and pk.get("aborted")
    out = capsys.readouterr().out
    assert "passkey @max (chat): ABORTED" in out and "WRONG" not in out


def test_aborted_spec_passkey_is_never_graded_wrong(tmp_path, capsys):
    m = Mock(abort_passkey=True, spec_tau=2.5)
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--users", "1", "--spec-bands", "1K", "--spec-kinds", "prose", "--spec-tokens", "8"))
    finally:
        m.stop()
    rep = json.load(open(tmp_path / "matrix_bench.json"))
    pk = rep["spec_cell"]["prose"]["1K"]["passkey"]
    assert pk["status"] == "ABORTED" and pk["correct"] is False and pk["completion_tokens"] is None and pk["tok_s"] is None
    out = capsys.readouterr().out
    assert "spec passkey @1K (chat): ABORTED" in out and "WRONG" not in out
    assert any("passkey ABORTED" in r for r in mb.matrix_rows(rep))


def test_transport_error_passkey_is_aborted_not_wrong():
    class Down:
        def stream(self, *a, **k):
            raise RuntimeError("transport error: [Errno 61] Connection refused")

    logs = []
    b = mb.Bench(Down(), SimpleNamespace(passkey_api="chat", passkey_tokens=16, corpus_dir=""), log=logs.append)
    pk = b.passkey("the pass key is ")
    assert pk["api"] == "chat" and pk["status"] == "ABORTED" and pk["correct"] is False and "Connection refused" in pk["error"]
    sp = b.spec_passkey("8K", 1024, 3.0)
    assert sp["status"] == "ABORTED" and sp["spec_path"] is True and sp["ctx"] == "8K"
    assert any("spec passkey @8K (chat): ABORTED" in x for x in logs) and not any("WRONG" in x for x in logs)


def test_v1_context_rows_are_bands():
    labels = [l for l, _ in mb.make_bands(1006592 + mb.RESERVE)]
    assert labels[-1] == "983K" and "256K" in labels and "500K" in labels and "128K" in labels
    assert mb.make_bands(1006592 + mb.RESERVE)[-1][1] == 1006592
    assert [l for l, _ in mb.make_bands(500 * 1024 + mb.RESERVE)][-1] == "500K"
    assert [l for l, _ in mb.make_bands(1006592 + mb.RESERVE, only="500K,983K,256K")] == ["256K", "500K", "983K"]


def test_prefill_rand_is_a_cold_random_word_cell(tmp_path):
    m = Mock(cache=False)
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--prefill-rand"))
    finally:
        m.stop()
    d = json.load(open(tmp_path / "matrix_bench.json"))["prefill_rand_8K"]
    assert d["tok_s"] and not d.get("error")


def test_rand_prompt_is_shuffled_unique_and_sized():
    h = mb.Haystack.__new__(mb.Haystack)
    b = mb.Bench.__new__(mb.Bench)
    b.cpt = 3.0
    b.hay = type("H", (), {"prefix": lambda self, n: ("alpha beta gamma delta " * (n // 20 + 1))[:n]})()
    p1, p2 = b.rand_prompt(100, 1), b.rand_prompt(100, 1)
    assert p1 != p2 and p1.startswith("[rand ") and 290 <= len(p1.split("\n", 1)[1]) <= 320       # unique first line, ~tokens*cpt chars
    assert b.rand_prompt(100, 1).split("\n", 1)[1] == b.rand_prompt(100, 1).split("\n", 1)[1]    # same seed, same words


def test_bands_accept_4k_and_16k_on_request_only():
    assert mb.make_bands(131072, "16K,4K,8K") == [("4K", 4096), ("8K", 8192), ("16K", 16384)]
    assert [l for l, _ in mb.make_bands(131072)][:3] == ["1K", "8K", "32K"]         # the default chain is unchanged
    with pytest.raises(SystemExit):
        mb.make_bands(131072, "5K")


def test_only_bands_are_clamped_to_the_context():
    import matrix_bench as mb
    assert mb.make_bands(32768, "1K,8K,32K") == [("1K", 1024), ("8K", 8192), ("32K", 32768 - mb.RESERVE)]
    assert mb.make_bands(65536, "64K") == [("64K", 65536 - mb.RESERVE)]
    assert mb.make_bands(1006848, "983K") == [("983K", 1006592)]


def test_passkey_band_keeps_the_reply_budget_below_max_ctx():
    """the top band (the pass-key one) leaves >= --passkey-tokens of room: a think block + the key must fit before the context ends (inkling2 36864: prompt 36791 + 72 gen = ctx - 1)"""
    import types
    assert mb.passkey_reserve(types.SimpleNamespace(passkey_tokens=1024)) == 1024
    assert mb.passkey_reserve(types.SimpleNamespace(passkey_tokens=4096)) == 4096
    assert mb.passkey_reserve(types.SimpleNamespace(passkey_tokens=10)) == mb.RESERVE
    assert mb.make_bands(36864)[-1] == ("max", 36864 - mb.RESERVE)                       # the default stays the V1 reserve
    b = mb.make_bands(36864, reserve=1024)
    assert b[-1] == ("max", 36864 - 1024) and 36864 - b[-1][1] >= 1024
    assert mb.make_bands(36864, "1K,8K,32K", 4096)[-1] == ("32K", 32768)                  # fits: nominal size kept
    assert mb.make_bands(32768, "32K", 1024) == [("32K", 32768 - 1024)]                    # clamped below the reserve, never ctx - 73
    assert mb.make_bands(1006592 + mb.RESERVE, reserve=1024)[-1] == ("983K", 1006592 + mb.RESERVE - 1024)   # the V1 row name survives the larger reserve


def test_wall_cell_warms_the_prefix_before_the_users_start():
    """the 4-user wall must not contain a cold prefill: one 1-token request on the same prompt runs BEFORE the user streams (q27-4u: cached [0, 8394, ...] = 20.9 vs warm 101.9 tok/s)"""
    order = []
    b = StubUsers([(0.0, _steady(1.0, 1.0, 32), 32), (0.0, _steady(1.0, 1.0, 32), 32)])
    b.c = type("C", (), {"stream": lambda self, prompt, n, **k: (order.append(("warm", prompt, n)), {"t": [0.01], "t_end": 0.01, "t0_abs": 0.0})[1]})()
    orig = b._user_pass
    b._user_pass = lambda prompt, n: (order.append(("users", prompt, n)), orig(prompt, n))[1]
    u = b.users("PROMPT", 2)
    assert order[0] == ("warm", "PROMPT", 1) and order[1][0] == "users" and "agg_wall_tok_s" in u and "warmup_error" not in u
    b.c = type("C", (), {"stream": lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))})()
    assert b.users("PROMPT", 2)["warmup_error"] == "boom"                       # a failed warm-up is recorded, the cell still runs


def test_multi_rep_decode_never_repeats_a_prompt_nor_feeds_back_output(mock, tmp_path):
    """--reps 3 decode: every rep gets its own salted prompt + fresh corpus slice (a lookup/n-gram drafter learned the repeated/fed-back text: RTX q27 49.9 -> 76 -> 113 -> 215 tok/s)"""
    assert mb.main(args(mock, tmp_path, "--bands", "1K", "--reps", "3", "--adaptive-tol", "0", "--no-cold", "--users", "1")) == 0
    dec = [r.get("prompt") for r in mock.requests if r.get("ignore_eos") and r.get("max_tokens") in (mb.DECODE_TOKENS, mb.REP_DECODE_TOKENS) and r.get("prompt")]
    assert len(dec) == 4                                                       # the band's own request + 3 reps
    assert len(set(dec)) == 4
    reps = dec[1:]
    for i, p in enumerate(reps, 1):
        assert f"[rep {i} " in p
        assert all(f"[rep {j} " not in p for j in range(1, 4) if j != i)       # no other measured rep's salt / output in this prompt
    tails = [p.rsplit("]\n", 1)[1] for p in reps]
    assert len(set(tails)) == 3 and all(len(t) > 50 for t in tails)            # distinct fresh slices, never the same text twice
    rep = json.load(open(tmp_path / "matrix_bench.json"))
    assert len(rep["bands"]["1K"]["decode"]["samples"]) == 3


def test_decode_reps_use_128_tokens_and_record_per_rep_spec_counters(tmp_path):
    m = Mock(spec_tau=2.5)
    try:
        assert mb.main(args(m, tmp_path, "--bands", "1K", "--reps", "3", "--adaptive-tol", "0", "--no-cold", "--users", "1")) == 0
        assert mb.REP_DECODE_TOKENS == 128
        assert sum(1 for r in m.requests if r.get("ignore_eos") and r.get("max_tokens") == 128) == 4     # band decode (DECODE_TOKENS = 128 now) + 3 reps
        dec = json.load(open(tmp_path / "matrix_bench.json"))["bands"]["1K"]["decode"]
        assert len(dec["samples_spec"]) == 3 and all(x["tau"] == 2.5 and x["draft_n"] == 40 for x in dec["samples_spec"])
        assert dec["unstable"] is False or dec["unstable"] is True
    finally:
        m.stop()


def test_decode_span_rate_is_the_reps_median_not_the_warmup_rep(tmp_path):
    """tok_s_avg (read by every span decode cell) = median of reps 1..n span rates, like tok_s; rep 0 (the cold-prefill request) is the warmup.
    It used to stay rep 0: a plain arm slow on rep 0 only showed rep 0 in every span-read cell."""
    m = Mock(rate_for=lambda p: 200.0 if "[rep " in p else 50.0)
    try:
        assert mb.main(args(m, tmp_path, "--bands", "1K", "--reps", "3", "--adaptive-tol", "0", "--no-cold", "--users", "1")) == 0
        dec = json.load(open(tmp_path / "matrix_bench.json"))["bands"]["1K"]["decode"]
        assert dec["warmup_tok_s_avg"] < 70                                     # rep 0 at 50 tok/s, kept apart
        assert len(dec["samples_span"]) == 3 and all(x > 120 for x in dec["samples_span"])
        assert dec["tok_s_avg"] == sorted(dec["samples_span"])[1]               # the reps median, same reps as tok_s
        assert dec["tok_s_avg"] > 120 and dec["tok_s"] > 120
    finally:
        m.stop()


def test_unstable_flag_above_25_percent_spread():
    assert mb.is_unstable(0.26) and not mb.is_unstable(0.25) and not mb.is_unstable(0.0) and not mb.is_unstable(None)


def test_spec_cell_omits_passkey_and_records_round_ms(tmp_path):
    m = Mock(spec_tau=2.5)
    try:
        assert mb.main(args(m, tmp_path, "--bands", "1K", "--spec-bands", "1K", "--spec-kinds", "code", "--spec-reps", "1", "--reps", "1", "--adaptive-tol", "0", "--no-cold", "--users", "1")) == 0
        chat_reqs = [r["messages"][0]["content"] for r in m.requests if "messages" in r and r.get("max_tokens") != 1 and not r["messages"][0]["content"].endswith(mb.QUESTION)]
        assert chat_reqs and all("pass key" not in p.lower() for p in chat_reqs)
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        sp = rep["spec_cell"]["code"]["1K"]["spec"]
        assert sp["round_ms"] is not None and sp["round_ms"] > 0
        assert rep["bands"]["1K"]["passkey"]["correct"] is True
    finally:
        m.stop()


def test_spec_plan_runs_every_kind_at_every_band_band_major_and_reports_drops():
    bands = [("1K", 1000), ("8K", 8000), ("32K", 32000)]
    plan, dropped = mb.spec_plan(bands, "prose,code", "1K,8K,32K", ["prose", "code", "chat"])
    assert [(k, l) for k, l, _ in plan] == [("prose", "1K"), ("code", "1K"), ("prose", "8K"), ("code", "8K"), ("prose", "32K"), ("code", "32K")] and not dropped
    plan, dropped = mb.spec_plan([("32K", 32000)], "prose,code,bogus", "1K,32K", ["prose", "code", "chat"])
    assert [(k, l) for k, l, _ in plan] == [("prose", "32K"), ("code", "32K")] and len(dropped) == 2


def test_spec_cell_budget_cut_skips_the_largest_band_for_all_kinds_and_says_so(tmp_path, capsys):
    m = Mock(spec_tau=2.0)
    try:
        mb.main(args(m, tmp_path, "--no-cold", "--users", "1", "--spec-bands", "1K,8K", "--spec-tokens", "20", "--budget-s", "0.0"))
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        assert "spec_cell" not in rep or all(v.get("skipped") for c in rep["spec_cell"].values() for v in c.values())
    finally:
        m.stop()


def test_passkey_all_bands(mock, tmp_path):
    mb.main(args(mock, tmp_path, "--no-cold", "--passkey-all"))
    rep = json.load(open(tmp_path / "matrix_bench.json"))
    assert all("passkey" in v for v in rep["bands"].values() if isinstance(v, dict) and "decode" in v)
    assert "passkey per band" in mb.render(rep)


def test_server_error_event_fails_the_request():
    """an SSE {"error": ...} event (engine failure inside a stream) raises: the cell is an error, never an empty measurement"""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"error": {"message": "engine error", "type": "server_error"}}\n\ndata: [DONE]\n\n')
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = mb.Client(f"http://127.0.0.1:{srv.server_address[1]}/v1", "mock")
        with pytest.raises(RuntimeError, match="server error event"):
            c.stream("hello", 8)
    finally:
        srv.shutdown()



def test_users_reps_median_minmax_and_spread():
    """--users-reps 5: each read salts its user suffix; the result is the median read with samples, spread (half-range / median) and unstable."""
    class VarUsers(StubUsers):
        def __init__(self):
            super().__init__([])
            self.a = type("A", (), {"users_tokens": 32, "max_ctx": 1000, "users_reps": 5})()
            self.seen = []

        def _user_pass(self, prompt, n, rep=0):
            self.seen.append((prompt, rep))
            dur = {0: 1.0, 1: 3.0, 2: 1.0, 3: 1.0, 4: 1.0}[rep]          # rep 1 is slow: wall 64/4 = 16 vs 32 tok/s
            return [{"t": _steady(1.0, dur, 32), "t_end": 1.0 + dur, "t0_abs": 0.0, "completion_tokens": 32, "cached_tokens": 8000} for _ in range(n)]

    b = VarUsers()
    u = b.users("p", 2)
    assert [r for _, r in b.seen] == [0, 1, 2, 3, 4]                            # 5 reads
    assert u["samples"] == [16.0, 32.0, 32.0, 32.0, 32.0] and u["agg_wall_tok_s"] == 32.0   # median of the 5 reads
    assert u["spread"] == 0.25 and u["unstable"] is False                        # half-range 8 / 32 = 0.25 (matrix_bench bar; sweep.py judges full range 15 pct)
    # suffix salt: rep 0 is the old suffix (byte-identical), rep > 0 adds r<rep> (fresh tokens, no cached-suffix carry-over)
    calls = []
    real = object.__new__(mb.Bench)
    real.a = type("A", (), {"users_tokens": 4})()
    real.c = type("C", (), {"stream": lambda self, prompt, n, **k: (calls.append(prompt), {"t": [0.01], "t_end": 0.01, "t0_abs": 0.0, "completion_tokens": 1, "cached_tokens": 1})[1]})()
    mb.Bench._user_pass(real, "P", 1, 0)
    assert calls[-1].endswith("[user 0]\n")
    mb.Bench._user_pass(real, "P", 1, 2)
    assert calls[-1].endswith("[user 0] r2\n")


def test_pf_cold_cell_unique_first_line_per_band_and_zero_cached(tmp_path):
    m = Mock(tok_s=100.0)
    try:
        assert mb.main(args(m, tmp_path, "--bands", "1K,8K", "--reps", "1", "--no-cold", "--users", "1")) == 0
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        b = rep["bands"]
        assert rep["pf_cold"]["verdict"] == "OK"
        assert b["1K"]["prefill"]["cached_tokens"] == 0 and b["8K"]["prefill"]["cached_tokens"] == 0
        assert b["1K"]["prefill"]["verdict"] == "COLD" and b["8K"]["prefill"]["verdict"] == "COLD"
        # every band of a cold pf cell carries its own first line: the prefix the previous band left cannot answer it
        gates = [r.get("prompt", "")[:1] for r in m.requests if "[cold-gate-" in r.get("prompt", "")[:40]]
        assert len(gates) >= 2 and len(set(gates)) >= 2                       # distinct first char per band: no shared first token
    finally:
        m.stop()


def test_pf_cold_verdict_invalid_when_a_band_prefill_had_cached_tokens():
    rep = {"bands": {"8K": {"prefill": {"cached_tokens": 0, "prompt_tokens": 8200, "verdict": "COLD"}},
                     "32K": {"prefill": {"cached_tokens": 7232, "prompt_tokens": 33000, "verdict": "INVALID"}}}}
    pc = mb.pf_cold_verdict(rep)
    assert pc["verdict"] == "INVALID" and pc["bands"]["32K"]["verdict"] == "INVALID" and pc["bands"]["8K"]["verdict"] == "COLD"
    rows = "".join(mb.matrix_rows({"bands": rep["bands"], "pf_cold": pc,
                                   "identity": {"engine": "kyojin_core", "engine_sha": "abc1234", "engine_backend": "cpu"}}))
    assert "INVALID" in rows and "32K" in rows
    s = mb.prefill_stats({"prompt_tokens": 33000, "cached_tokens": 32000, "t": [2.0]}, hit=True)
    assert s["verdict"] == "HIT" and s["hit_frac"] == pytest.approx(32000 / 33000, abs=1e-3) and s["tok_s"] == 16500.0
    c = mb.prefill_stats({"prompt_tokens": 1000, "cached_tokens": 900, "t": [1.0]}, cold=True)
    assert c["tok_s"] is None and c["verdict"] == "INVALID"
    assert mb.pf_cold_verdict(rep, a=type("A", (), {"bands": "", "pf_hit": False})())["verdict"] is None


def test_pf_hit_cell_keeps_the_chain_prefix_and_counts_the_hit(tmp_path):
    m = Mock(tok_s=100.0)
    try:
        assert mb.main(args(m, tmp_path, "--bands", "1K,8K", "--pf-hit", "--reps", "1", "--no-cold", "--users", "1")) == 0
        rep = json.load(open(tmp_path / "matrix_bench.json"))
        assert rep["pf_cold"]["verdict"] is None
        p8 = rep["bands"]["8K"]["prefill"]
        assert p8["verdict"] == "HIT" and p8["cached_tokens"] >= 900 and p8["tok_s"] > 0 and 0 < p8["hit_frac"] < 1
    finally:
        m.stop()
