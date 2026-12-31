"""F6 Prometheus /metrics (V1 parity, contributor @nobert): GET /metrics answers the text exposition format with the llama.cpp metric names
of the V1 servers; its counters equal the replies' usage (prompt / cached / completion tokens), a failed request counts as failed (not as
finished), the speculative counters follow the done stats, the live gauges come from engine.status() at scrape."""
import json
import re
import threading
import time
import types
import urllib.error
import urllib.request

import pytest

from kyojin_core.server import App, make_server
from kyojin_core.server import http as H
from kyojin_core.server.app import gate_price, gate_prices, spec_head_loaded
from kyojin_core.server.metrics import Metrics
from kyojin_core.spec.policy import batch_gates
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily
from tools.agentic_sessions_bench import measured_refusal

# the llama.cpp names a V1 dashboard scrapes (V1 tools/*/serve_metrics.py METRICS)
LLAMACPP = ["prompt_tokens_total", "prompt_tokens_cached_total", "prompt_seconds_total", "tokens_predicted_total", "tokens_predicted_seconds_total",
            "n_tokens_max", "spec_decode_num_drafts_total", "spec_decode_num_draft_tokens_total", "spec_decode_num_accepted_tokens_total",
            "prompt_tokens_seconds", "predicted_tokens_seconds", "requests_processing", "requests_deferred", "kv_cache_usage_ratio"]
SAMPLE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(?:[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*",?)*\})? (-?[0-9.eE+-]+|NaN|[+-]Inf)$')


def parse(text):
    """strict text-format parse: every sample's family has one HELP and one TYPE line before it; returns {name or name{labels}: value}, {name: type}"""
    out, types, helps = {}, {}, set()
    for line in text.splitlines():
        if line.startswith("# HELP "):
            name = line.split()[2]
            assert name not in helps, f"two HELP lines for {name}"
            helps.add(name)
        elif line.startswith("# TYPE "):
            _, _, name, typ = line.split()
            assert typ in ("counter", "gauge") and name not in types
            types[name] = typ
        else:
            m = SAMPLE.match(line)
            assert m, f"not a sample line: {line!r}"
            assert m.group(1) in types and m.group(1) in helps, f"{m.group(1)} has no HELP / TYPE"
            out[m.group(1) + (m.group(2) or "")] = float(m.group(3))
    return out, types


def scrape(url):
    with urllib.request.urlopen(url + "/metrics", timeout=10) as r:
        return r.headers.get("Content-Type"), r.read().decode()


def post(url, body):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


class ErrEngine(FakeEngine):
    fail_next = False

    def _run(self, h, n_prompt, limit):
        if self.fail_next:
            self.fail_next = False
            with self.lock:
                self.live -= 1
            h.events.put(("done", "error", {"error": "boom", "prompt_tokens": n_prompt, "completion_tokens": 0, "cached_tokens": 0,
                                            "queue_s": 0.0, "ttft_s": 0.0, "total_s": 0.0}))
            return
        super()._run(h, n_prompt, limit)


@pytest.fixture
def srv(monkeypatch):
    monkeypatch.setattr(H, "EVENT_POLL_S", 0.1)
    eng = ErrEngine(reply="Hello", slots=2)
    app = App(eng, ByteTok(), FakeFamily(), "fake-model", defaults={"temperature": 0.0}, stop_ids={0}, log=lambda *a: None)
    s = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}", eng, app
    s.shutdown()
    s.server_close()


def test_scrape_has_the_llamacpp_names_and_matches_the_replies(srv):
    url, eng, app = srv
    ctype, body = scrape(url)
    assert ctype.startswith("text/plain") and "version=0.0.4" in ctype
    m, types = parse(body)
    for n in LLAMACPP:
        assert "llamacpp:" + n in types, n                              # every V1 name answers from the first scrape (a dashboard needs no warm-up)
    assert m["llamacpp:prompt_tokens_total"] == 0 and m["kyojin:requests_total"] == 0
    usage = []
    for body_ in ({"messages": [{"role": "user", "content": "hi"}]}, {"messages": [{"role": "user", "content": "a longer prompt"}], "max_tokens": 3}):
        code, text = post(url, body_)
        assert code == 200
        usage.append(json.loads(text)["usage"])
    code, text = post(url, {"messages": [{"role": "user", "content": "stream"}], "stream": True, "stream_options": {"include_usage": True}})
    assert code == 200
    usage.append(next(json.loads(l[6:]) for l in text.splitlines() if l.startswith("data: {") and '"usage"' in l and json.loads(l[6:]).get("usage"))["usage"])
    m, types = parse(scrape(url)[1])
    assert types["llamacpp:prompt_tokens_total"] == "counter" and types["llamacpp:requests_processing"] == "gauge"
    assert m["llamacpp:prompt_tokens_total"] == sum(u["prompt_tokens"] for u in usage)
    assert m["llamacpp:tokens_predicted_total"] == sum(u["completion_tokens"] for u in usage) == 5 + 3 + 5
    assert m["llamacpp:prompt_tokens_cached_total"] == sum(u["prompt_tokens_details"]["cached_tokens"] for u in usage)
    assert m["llamacpp:n_tokens_max"] == max(u["total_tokens"] for u in usage)
    assert m["kyojin:requests_total"] == 3 and m["kyojin:requests_failed_total"] == 0
    assert m['kyojin:finish_reasons_total{reason="stop"}'] == 2 and m['kyojin:finish_reasons_total{reason="length"}'] == 1
    assert m["llamacpp:requests_processing"] == 0 and m["llamacpp:requests_deferred"] == 0 and m["kyojin:sessions"] == 2
    assert m["kyojin:context_tokens"] == eng.ctx and m["llamacpp:kv_cache_usage_ratio"] == 0
    assert any(k.startswith('kyojin:info{') and 'model="fake-model"' in k for k in m)


def test_stats_telemetry(srv):
    url, eng, app = srv
    post(url, {"messages": [{"role": "user", "content": "hi"}]})
    with urllib.request.urlopen(url + "/v1/stats", timeout=10) as r:
        t = json.loads(r.read())["telemetry"]
    assert t["replies"] == 1 and t["spec_steps"] == 0 and t["plain_steps"] == 4 and t["pid"] > 0
    assert {"moe_split8", "split_calls"} <= set(t)                     # None without the MLX expert kernels
    assert t["vision_encodes"] is None and t["spec_head_loaded"] is False and t["gate_price"] is None and t["arena_active"] is None
    app.metrics.observe({"spec_rounds": 2, "draft_n": 6, "draft_n_accepted": 4}, 7)
    assert app.metrics.totals() == {"replies": 2, "spec_steps": 2, "plain_steps": 4, "spec_drafted": 6, "spec_accepted": 4}
    eng._batch_be = {4: types.SimpleNamespace(stats=lambda: {"be_plain_ms": 20.0, "be_spec_ms_per_tok": 31.0, "be_state": "off"})}
    t = app.telemetry({})
    assert t["gate_price"] == {"width": 4, "source": "break_even_4", "pms": 20.0, "sms": 31.0, "state": "off", "obs": None}
    assert t["gate_prices"] == {"4": t["gate_price"]}


@pytest.mark.parametrize("arena,active", [
    ({"on": True, "enabled": True, "bytes": {"kv": 1}, "slots": 5}, True),
    ({"on": True, "enabled": True, "bytes": {"kv": 1}, "spec_off_why": "head KV is the packed store"}, True),   # the plain steps stay on it
    ({"on": False, "enabled": True, "off_why": "arena needs 3.10 GiB, free 3.05 GiB"}, False),
    ({"on": True, "enabled": True}, False),                             # a transient refusal lifted: nothing allocated
    ({"on": True, "enabled": True, "bytes": {"kv": 1}, "plain_off": True}, False),
    ({"on": False, "enabled": False}, False),
    ("off: arena needs 3.10 GiB, free 3.05 GiB", False),
    (None, None),                                                       # MLX: no slot arena
])
def test_arena_active(srv, arena, active):
    _, _, app = srv
    assert app.telemetry({} if arena is None else {"slot_arena": arena})["arena_active"] is active


def test_gate_price_reports_a_real_adapt_gate_refusal():
    gates = batch_gates()
    gate = gates["adapt"]
    for _ in range(5):
        gate.ran(4, 0.020)
    for _ in range(gate.TRIES):
        if not gate.skip(4):
            gate.decide(4, 4)
            gate.observe(4, True, 8, 12, 0.100, True)
    assert gate.ad[4]["win"] is False and gate.ad[4]["cool"] == 0
    eng = types.SimpleNamespace(_bs_gates=gates, _bs_adapt=gate.ad)
    price = gate_price(eng)
    assert (price["width"], price["state"], price["pms"], price["sms"]) == (4, "off", 5.0, 12.5)
    assert measured_refusal(None, gate_prices(eng)["4"])
    assert not measured_refusal(price, gate_price(eng))             # nothing seen at 4 lanes since: stale
    gate.ran(4, 0.020)
    assert measured_refusal(price, gate_price(eng))


def test_gate_price_reads_the_break_even_rule_of_the_batch_gates():
    be = types.SimpleNamespace(stats=lambda: {"be_plain_ms": 20.0, "be_spec_ms_per_tok": 31.0, "be_state": "off", "be_off_rounds": 3})
    eng = types.SimpleNamespace(_bs_gates={"be": types.SimpleNamespace(store={(4, False): be})})
    assert gate_prices(eng)["4"] == {"width": 4, "source": "break_even_4_sampled", "pms": 20.0, "sms": 31.0, "state": "off", "obs": 3}


@pytest.mark.parametrize("engine,loaded", [
    (dict(pool=dict(spec_head=(object, ["tap"]), sess={})), True),                  # pool head (batched MTP / DSpark)
    (dict(pool=dict(spec_head=None, sess={1: {"gspec": "mtp"}})), True),            # one slot: the session's own MTP head
    (dict(pool=dict(spec_head=None, sess={1: {"dr": "mtp"}})), True),               # a slot's armed drafter
    (dict(drafter="mtp"), True),                                                    # MLX
    (dict(pool=dict(spec_head=None, sess={1: {"gspec": "copy"}})), False),
    (dict(pool=dict(spec_head=None, sess={1: {"gspec": None}})), False),
])
def test_spec_head_loaded(engine, loaded):
    ns, head = types.SimpleNamespace, types.SimpleNamespace(copy_only=False)
    if "drafter" in engine:
        engine = dict(drafter=head)
    else:
        pool = engine["pool"]
        for s in pool["sess"].values():
            for k, v in list(s.items()):
                dr = None if v is None else ns(copy_only=v == "copy")
                s[k] = ns(dr=dr) if k == "gspec" else dr
        engine = dict(pool=ns(**pool))
    assert spec_head_loaded(ns(**engine)) is loaded


def test_failed_request_counts_as_failed(srv):
    url, eng, app = srv
    eng.fail_next = True
    assert post(url, {"messages": [{"role": "user", "content": "x"}]})[0] == 500
    m, _ = parse(scrape(url)[1])
    assert m["kyojin:requests_failed_total"] == 1 and m["kyojin:requests_total"] == 0 and m["llamacpp:tokens_predicted_total"] == 0
    assert app.stats()["request_errors"] == 1                          # the same event /v1/stats counts


def test_live_gauges_read_the_engine_at_scrape(srv):
    url, eng, app = srv
    eng.status = lambda: {"sessions": 4, "waiting": 3, "prefilling": 1, "decoding": 2, "active_gb": 1.5}
    m, _ = parse(scrape(url)[1])
    assert m["llamacpp:requests_deferred"] == 3 and m["llamacpp:requests_processing"] == 3 and m["kyojin:sessions"] == 4
    assert m["kyojin:gpu_memory_allocated_bytes"] == 1.5 * 2 ** 30


def test_in_flight_request_shows_in_kv_ratio_and_oldest_age(srv):
    url, eng, app = srv
    eng.delay = 0.3
    orig = eng.submit

    def submit(ids, **kw):
        h = orig(ids, **kw)
        h.session = types.SimpleNamespace(n_prompt=len(ids), n_gen=1)
        return h
    eng.submit = submit
    t = threading.Thread(target=post, args=(url, {"messages": [{"role": "user", "content": "in flight"}]}))
    t.start()
    deadline = time.time() + 5
    while not eng.submitted and time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)
    m, _ = parse(scrape(url)[1])
    n = len(eng.submitted[-1]["ids"])
    assert m["llamacpp:kv_cache_usage_ratio"] == pytest.approx((n + 1) / (2 * eng.ctx), abs=1e-6)
    assert m["kyojin:oldest_request_age_seconds"] > 0
    t.join(10)
    m, _ = parse(scrape(url)[1])
    assert m["llamacpp:kv_cache_usage_ratio"] == 0 and m["kyojin:oldest_request_age_seconds"] == 0 and m["kyojin:requests_total"] == 1


def test_spec_counters_speeds_and_running_requests():
    mt = Metrics("m")
    mt.observe({"prompt_tokens": 100, "cached_tokens": 40, "queue_s": 0.5, "ttft_s": 1.5, "total_s": 3.5,
                "spec_rounds": 10, "draft_n": 30, "draft_n_accepted": 21}, 33, "stop")
    mt.observe({"prompt_tokens": 10, "cached_tokens": 0, "queue_s": 0.0, "ttft_s": 0.5, "total_s": 1.5}, 11, "length")
    slot = mt.begin()

    class S:
        n_prompt, n_gen = 50, 14

    class Hd:
        session = S()
    slot["handle"] = Hd()

    class E:
        ctx = 128

        def status(self):
            return {"sessions": 1, "waiting": 0, "prefilling": 0, "decoding": 1}
    time.sleep(0.01)
    m, _ = parse(mt.render(E(), {"engine_sha": "abc123", "engine_backend": "cpu"}).decode())
    assert m["llamacpp:spec_decode_num_drafts_total"] == 10 and m["llamacpp:spec_decode_num_draft_tokens_total"] == 30
    assert m["llamacpp:spec_decode_num_accepted_tokens_total"] == 21
    assert m["llamacpp:prompt_seconds_total"] == pytest.approx(1.0 + 0.5) and m["llamacpp:tokens_predicted_seconds_total"] == pytest.approx(2.0 + 1.0)
    assert m["llamacpp:prompt_tokens_seconds"] == pytest.approx(10 / 0.5)            # the last request's prefill speed (prompt - cached) / prefill
    assert m["llamacpp:predicted_tokens_seconds"] == pytest.approx(10 / 1.0)         # the last request's decode speed, as its reply timings
    assert m["llamacpp:kv_cache_usage_ratio"] == pytest.approx(64 / 128)
    assert m["kyojin:oldest_request_age_seconds"] > 0 and m["kyojin:queue_seconds_total"] == pytest.approx(0.5)
    assert any('engine_sha="abc123"' in k and 'backend="cpu"' in k for k in m)
    mt.end(slot)
    m, _ = parse(mt.render(E()).decode())
    assert m["kyojin:oldest_request_age_seconds"] == 0 and m["llamacpp:kv_cache_usage_ratio"] == 0


def test_a_scrape_survives_a_failing_status_and_escapes_labels():
    mt = Metrics('we"ird\\model\n')

    class E:
        ctx = 8

        def status(self):
            raise RuntimeError("engine busy")
    m, types = parse(mt.render(E()).decode())
    assert "llamacpp:requests_processing" not in m and "llamacpp:prompt_tokens_total" in m
    assert any(k.startswith("kyojin:info{") for k in m)
