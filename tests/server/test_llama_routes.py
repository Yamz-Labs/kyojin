"""V1 routes on the stdlib server (server/llama_routes.py): llama.cpp /completion (JSON and SSE), /apply-template, /admin/knobs, with the V1
payloads of tools/qwen/serve.py and tools/glm/serve.py. One implementation for every engine: the fake engine here, a BatchGraphEngine toy below."""
import json
import os
import threading

import pytest

from kyojin_core.server import App, make_server
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily
from tests.server.test_server import call

REPLY = "Hello, wörld! 日本語 🙂"
KNOB = "KYOJIN_KV_DISK_OFF"                    # a flag the source reads (admin_flags allowlist)
KNOB2 = "KYOJIN_PC_MIN"


@pytest.fixture(autouse=True)
def _env_back():
    """the knob routes write os.environ from the server thread (monkeypatch does not record a variable that was absent): restore it whole"""
    keep = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(keep)


@pytest.fixture
def srv():
    made = []

    def build(eng=None, **kw):
        eng = eng or FakeEngine(**kw)
        app = App(eng, ByteTok(), FakeFamily(), "fake-model", defaults={"temperature": 0.0}, stop_ids={0})
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append(s)
        return eng, f"http://127.0.0.1:{s.server_address[1]}"
    yield build
    for s in made:
        s.shutdown()
        s.server_close()


def _json(code_raw):
    code, raw = code_raw
    return code, json.loads(raw)


def frames(raw: bytes):
    out = [f[6:] for f in raw.decode("utf-8").split("\n\n") if f.startswith("data: ")]
    assert "[DONE]" not in out                                         # llama.cpp /completion: the final object ends the stream
    return [json.loads(f) for f in out]


# ------------------------------------------------------------------------------------------------ /completion
def test_completion_v1_payload_limit(srv):
    eng, u = srv()
    code, r = _json(call(u + "/completion", {"prompt": "hi", "n_predict": 5, "temperature": 0}))
    assert code == 200 and eng.submitted[-1]["ids"] == list(b"hi")    # verbatim: no chat template
    assert r["object"] == "completion" and r["model"] == "fake-model" and r["content"] == "Hello" and r["stop"] is True
    assert r["tokens_predicted"] == 5 and r["tokens_evaluated"] == 2 and r["tokens_cached"] == 0 and r["cache_prompt"] is True
    assert r["stop_type"] == "limit" and r["stopped_limit"] is True and r["stopped_eos"] is False and r["stopped_word"] is None
    assert r["timings"]["prompt_n"] == 2 and r["timings"]["predicted_n"] == 5


def test_completion_default_n_predict_and_eos(srv):
    eng, u = srv(ctx=1024)
    code, r = _json(call(u + "/completion", {"prompt": "hi"}))
    assert code == 200 and eng.submitted[-1]["limit"] == 128             # V1 default n_predict
    assert r["content"] == REPLY and r["stop_type"] == "eos" and r["stopped_eos"] is True and r["stopped_limit"] is False
    call(u + "/completion", {"prompt": "hi", "n_predict": -1})
    call(u + "/completion", {"prompt": "hi", "n_predict": 10 ** 6})
    assert [s["limit"] for s in eng.submitted[-2:]] == [128, 1024 - 2 - 1]   # <= 0 -> 128; capped at 8192, then at the room left


def test_completion_stop_word(srv):
    _, u = srv()
    code, r = _json(call(u + "/completion", {"prompt": "hi", "stop": ["wö", "zz"], "cache_prompt": False}))
    assert code == 200 and r["content"] == "Hello, " and r["stop_type"] == "word" and r["stopped_word"] == "wö" and r["stopping_word"] == "wö"
    assert r["stopped_eos"] is False and r["cache_prompt"] is False
    assert _json(call(u + "/completion", {"prompt": "hi", "stop": "!"}))[1]["content"] == "Hello, wörld"


def test_completion_stream_equals_json(srv):
    _, u = srv()
    code, raw = call(u + "/completion", {"prompt": "hi", "stream": True, "n_predict": 40})
    fs = frames(raw)
    assert code == 200 and all(f["stop"] is False for f in fs[:-1]) and fs[-1]["stop"] is True
    assert "".join(f["content"] for f in fs[:-1]) == REPLY == _json(call(u + "/completion", {"prompt": "hi", "n_predict": 40}))[1]["content"]
    last = fs[-1]
    assert last["content"] == "" and last["stop_type"] == "eos" and last["tokens_predicted"] == len(REPLY.encode()) and "timings" in last


def test_completion_sampling_and_errors(srv):
    eng, u = srv()
    assert call(u + "/completion", {"prompt": "hi", "temperature": 0.7, "top_k": 5, "seed": 3})[0] == 200
    sp = eng.submitted[-1]["sampling"]
    assert sp.temperature == 0.7 and sp.top_k == 5
    n = len(eng.submitted)
    for bad, word in (({}, "prompt"), ({"prompt": ""}, "prompt"), ({"prompt": "hi", "n_predict": "x"}, "n_predict"),
                      ({"prompt": "hi", "stop": 3}, "stop"), ({"prompt": "hi", "cache_prompt": "yes"}, "cache_prompt"),
                      ({"prompt": "hi", "typical_p": 0.9}, "typical_p")):
        code, r = _json(call(u + "/completion", bad))
        assert code == 400 and word in r["error"]["message"], (bad, r)
    assert len(eng.submitted) == n                                     # nothing reached the engine
    assert call(u + "/completion", {"prompt": "hi", "typical_p": 1.0})[0] == 200    # the neutral value passes (llama.cpp clients send it)
    assert call(u + "/completion", {"prompt": "hi", "repeat_penalty": 1.3, "presence_penalty": 0.5})[0] == 200
    assert eng.submitted[-1]["sampling"].repetition_penalty == 1.3 and eng.submitted[-1]["sampling"].presence_penalty == 0.5


def test_completion_token_ids(srv):
    eng, u = srv()
    assert call(u + "/completion", {"prompt": [104, 105], "n_predict": 2})[0] == 200 and eng.submitted[-1]["ids"] == [104, 105]


# ------------------------------------------------------------------------------------------------ /apply-template
def test_apply_template_is_the_chat_prompt(srv):
    eng, u = srv()
    code, r = _json(call(u + "/apply-template", {"messages": [{"role": "user", "content": "hi"}]}))
    assert code == 200 and r == {"prompt": "hi\nA:"} and not eng.submitted
    assert call(u + "/apply-template", {"messages": []})[0] == 400
    assert call(u + "/apply-template", {"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function", "function": {"name": "f"}}],
                                        "explode": True})[0] == 400      # a template failure is the client's 400, never a 500


# ------------------------------------------------------------------------------------------------ /admin/knobs
class KnobEngine(FakeEngine):
    def __init__(self):
        super().__init__()
        self.excl = self.resets = self.flags_changed = 0

    def run_exclusive(self, fn, timeout=600.0):
        self.excl += 1
        return fn()

    def reset_prefix_cache(self):
        self.resets += 1

    def on_flags_changed(self):
        self.flags_changed += 1


def test_knobs_are_gated_like_admin_flags(srv, monkeypatch):
    monkeypatch.delenv("KYOJIN_ADMIN_FLAGS", raising=False)
    _, u = srv()
    assert call(u + "/admin/knobs")[0] == 404 and call(u + "/admin/knobs", {KNOB: "1"})[0] == 404
    assert KNOB not in os.environ or os.environ[KNOB] != "1"


def test_knobs_v1_shapes(srv, monkeypatch):
    monkeypatch.setenv("KYOJIN_ADMIN_FLAGS", "1")
    monkeypatch.delenv(KNOB, raising=False)
    monkeypatch.setenv(KNOB2, "256")
    eng, u = srv(KnobEngine())
    code, r = _json(call(u + "/admin/knobs"))
    assert code == 200 and r["effective"][KNOB2] == "256" and KNOB not in r["effective"]
    code, r = _json(call(u + "/admin/knobs", {KNOB: True, KNOB2: 64}))      # V1 values: booleans -> "1"/"0", numbers -> text
    assert code == 200 and r["effective"][KNOB] == "1" and r["effective"][KNOB2] == "64" and r["prefix_cache_reset"] is True
    assert os.environ[KNOB] == "1" and eng.excl == 1 and eng.resets == 1 and eng.flags_changed == 1
    code, r = _json(call(u + "/admin/knobs", {KNOB2: "64"}))                # no real change: no reset, no re-trace
    assert r["prefix_cache_reset"] is False and eng.resets == 1 and eng.flags_changed == 1
    code, r = _json(call(u + "/admin/knobs", {KNOB: None}))                 # null unsets
    assert code == 200 and KNOB not in r["effective"] and KNOB not in os.environ and eng.resets == 2
    for bad in ({"KYOJIN_NOT_A_FLAG_XYZ": "1", KNOB2: "8"}, {KNOB2: "bad value!"}, {KNOB2: [1]}, ["x"]):
        code, r = _json(call(u + "/admin/knobs", bad))
        assert code == 400, bad
    assert os.environ[KNOB2] == "64"                                    # a refused body changes nothing


def test_knobs_refuse_what_needs_a_restart(srv, monkeypatch):
    monkeypatch.setenv("KYOJIN_ADMIN_FLAGS", "1")
    monkeypatch.delenv(KNOB, raising=False)
    monkeypatch.setenv("KYOJIN_SPEC", "1")
    eng, u = srv(KnobEngine())
    code, r = _json(call(u + "/admin/knobs", {KNOB: "1", "KYOJIN_SPEC": "0"}))   # this engine does not re-apply KYOJIN_SPEC
    assert code == 409 and r["error"]["needs_restart"] == {"KYOJIN_SPEC": "the speculative decoder is built at load"}
    assert KNOB not in os.environ and os.environ["KYOJIN_SPEC"] == "1" and eng.excl == 0 and eng.flags_changed == 0


def test_knobs_without_engine_hooks(srv, monkeypatch):
    monkeypatch.setenv("KYOJIN_ADMIN_FLAGS", "1")
    monkeypatch.delenv(KNOB, raising=False)
    _, u = srv()
    code, r = _json(call(u + "/admin/knobs", {KNOB: "1"}))
    assert code == 200 and r == {"effective": {**r["effective"], KNOB: "1"}, "prefix_cache_reset": False}   # nothing to reset: said so


# ------------------------------------------------------------------------------------------------ a real served engine
def test_completion_on_a_graph_engine_equals_v1_completions():
    pytest.importorskip("torch")
    from tests.server.test_slot_files import MAKERS, Server
    a = Server(MAKERS["graph"])
    try:
        prompt = "slot " * 70 + "end"
        code, r = a.call("/completion", {"prompt": prompt, "n_predict": 6, "temperature": 0})
        code2, o = a.call("/v1/completions", {"prompt": prompt, "max_tokens": 6, "temperature": 0})
        assert code == code2 == 200 and r["content"] == o["choices"][0]["text"] and r["tokens_predicted"] == o["usage"]["completion_tokens"]
        code3, r3 = a.call("/completion", {"prompt": prompt, "n_predict": 6, "temperature": 0})
        assert code3 == 200 and r3["content"] == r["content"] and r3["tokens_cached"] > 0      # the prefix cache serves the native route too
    finally:
        a.close()


@pytest.mark.parametrize("name", ["graph", "batch"])
def test_prefix_cache_reset_is_real_on_served_engines(monkeypatch, tmp_path, name):
    """a cached prompt -> a real knob change (/admin/knobs, then /admin/flags) or POST /admin/reset-prefix-cache -> the same prompt gives
    cached_tokens 0. The knob path resets from inside run_exclusive on the live engine thread (no deadlock); ?disk=1 empties the disk tier."""
    pytest.importorskip("torch")
    from kyojin_core.engine import kv_disk as K
    from tests.server.test_slot_files import MAKERS, PROMPT, Server
    monkeypatch.setenv("KYOJIN_ADMIN_FLAGS", "1")
    monkeypatch.delenv(KNOB, raising=False)
    a = Server(MAKERS[name])
    body = {"prompt": PROMPT, "max_tokens": 4, "temperature": 0}

    def cached():
        code, o = a.call("/v1/completions", body)
        assert code == 200, o
        return o["usage"]["prompt_tokens_details"]["cached_tokens"]
    try:
        assert cached() == 0 and cached() > 0
        code, r = a.call("/admin/knobs", {KNOB: "1"})
        assert code == 200 and r["prefix_cache_reset"] is True
        assert cached() == 0 and cached() > 0
        code, r = a.call("/admin/flags", {"set": {KNOB: "0"}})
        assert code == 200 and r["prefix_cache_reset"] is True and cached() == 0
        code, r = a.call("/admin/flags", {"set": {KNOB: "0"}})          # no real change: the cache stays
        assert r["prefix_cache_reset"] is False and cached() > 0
        a.eng.disk = K.KvDisk(str(tmp_path), {"backend": "torch", "model": "toy"}, min_tokens=1, writer=False)
        code, r = a.call("/admin/reset-prefix-cache", {})
        assert code == 200 and r["prefix_cache_reset"] is True and r["dropped"]["ram_tokens"] > 0 and r["dropped"]["disk_files"] == 0
        assert cached() == 0 and list(tmp_path.rglob("*" + K.SUFFIX))   # served cold, checkpointed
        code, r = a.call("/admin/reset-prefix-cache?disk=1", {})
        assert code == 200 and r["disk"] is True and r["dropped"]["disk_files"] >= 1 and not list(tmp_path.rglob("*" + K.SUFFIX))
        assert cached() == 0
    finally:
        a.close()


def test_reset_route_is_gated_and_needs_an_engine_cache(srv, monkeypatch):
    monkeypatch.delenv("KYOJIN_ADMIN_FLAGS", raising=False)
    _, u = srv()
    assert call(u + "/admin/reset-prefix-cache", {})[0] == 404
    monkeypatch.setenv("KYOJIN_ADMIN_FLAGS", "1")
    code, r = _json(call(u + "/admin/reset-prefix-cache", {}))
    assert code == 400 and "no prompt prefix cache" in r["error"]["message"]


def test_knobs_are_applied_live(srv, monkeypatch):
    monkeypatch.setenv("KYOJIN_ADMIN_FLAGS", "1")
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "1")                  # registered with monkeypatch: the admin write is undone at teardown
    monkeypatch.setenv("KYOJIN_LOOP_GUARD", "1")
    eng, u = srv(KnobEngine())
    code, r = _json(call(u + "/admin/knobs", {"KYOJIN_SPEC_GATE": 0, "KYOJIN_LOOP_GUARD": 0}))
    assert code == 200, r                                       # not 409: applied without a restart
    assert os.environ["KYOJIN_SPEC_GATE"] == "0" and os.environ["KYOJIN_LOOP_GUARD"] == "0"



@pytest.mark.parametrize("key,value", [("json_schema", {"type": "object"}), ("json_schema", {}), ("grammar", 'root ::= "a"')])
def test_completion_refuses_a_constraint_it_would_ignore(srv, key, value):
    u = srv()[-1]
    code, r = _json(call(u + "/completion", {"prompt": "hi", key: value}))
    assert code == 400 and r["error"]["message"].startswith(f"{key} is not supported")
    assert call(u + "/completion", {"prompt": "hi", "grammar": "", "json_schema": None})[0] == 200     # unset, as clients send it
