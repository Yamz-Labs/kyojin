"""Mistral 5 at the HTTP request level, no model: the real App + mistral5 family + the tekken tokenizer (tiny tekken with the real special-token ids) over a fake
engine that answers with a scripted token sequence. Covers what a client sees: reasoning_content / content split, OpenAI tool_calls (parallel, streamed and not),
tool_choice required / named / none, the tool round trip, sampling defaults from the tekken dir, finish reasons."""
import base64
import json
import threading

import pytest

pytest.importorskip("tokenizers")

from kyojin_core.chat import registry                                 # noqa: E402
from kyojin_core.server import App, make_server, sampling_defaults    # noqa: E402
from kyojin_core.server.graph_engine import Tok                       # noqa: E402
from kyojin_core.weights import tekken                                # noqa: E402
from tests.server.fakes import FakeEngine, FakeHandle                 # noqa: E402
from tests.server.test_server import call, sse                        # noqa: E402

NAMES = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]",
         9: "[TOOL_CALLS]", 10: "[IMG]", 11: "<pad>", 12: "[IMG_BREAK]", 13: "[IMG_END]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]", 32: "[ARGS]", 34: "[THINK]",
         35: "[/THINK]", 36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]"}
N_SPECIAL = 40
W = {"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
T = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}}
CHAT = {"messages": [{"role": "user", "content": "weather in Paris?"}], "temperature": 0}


def _tekken():
    toks = [bytes([i]) for i in range(256)]
    return {"config": {"pattern": r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+", "num_vocab_tokens": N_SPECIAL + len(toks), "default_vocab_size": N_SPECIAL + len(toks),
                       "default_num_special_tokens": N_SPECIAL, "version": "v15"},
            "vocab": [{"rank": i, "token_bytes": base64.b64encode(b).decode()} for i, b in enumerate(toks)],
            "special_tokens": [{"rank": i, "token_str": NAMES.get(i, f"<SPECIAL_{i}>"), "is_control": True} for i in range(N_SPECIAL)]}


class ScriptEngine(FakeEngine):
    """answers with the token ids of `reply` (control tokens by their text), then stops (</s> is the stop id: not emitted)"""

    def __init__(self, tok, reply, **kw):
        super().__init__(**{"ctx": 4096, **kw})
        self.ids = [i for i in tok.tj.encode(reply, add_special_tokens=False).ids if i != 2]

    def submit(self, ids, *, max_new=None, sampling=None, stop_ids=(), cuts=(), vl=None, real_ids=None, stages=None):
        h = FakeHandle(self)
        self.submitted.append({"ids": list(ids), "sampling": sampling, "max_new": max_new})
        for i in self.ids[:max_new]:
            h.events.put(("tok", i))
        reason = "length" if max_new is not None and len(self.ids) > max_new else "stop"
        h.events.put(("done", reason, {"prompt_tokens": len(ids), "completion_tokens": min(len(self.ids), max_new or 1 << 30), "cached_tokens": 0, "queue_s": 0.0, "ttft_s": 0.001, "total_s": 0.002}))
        return h


@pytest.fixture
def srv(tmp_path):
    made = []
    (tmp_path / "tekken.json").write_text(json.dumps(_tekken()))
    d = tekken.write_tokenizer_dir(str(tmp_path / "tekken.json"), str(tmp_path / "tok"))
    tok = Tok(d)

    def build(reply, **kw):
        eng = ScriptEngine(tok, reply, **kw)
        app = App(eng, tok, registry.get_family("mistral5", tok, d), "nemo", defaults={"temperature": 0.0}, stop_ids={2})
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append(s)
        return eng, tok, f"http://127.0.0.1:{s.server_address[1]}"
    yield build
    for s in made:
        s.shutdown()
        s.server_close()


def _post(u, body):
    code, raw = call(u + "/v1/chat/completions", body)
    return code, json.loads(raw)


def test_reasoning_and_content_split(srv):
    eng, tok, u = srv("[THINK]Paris is in France.[/THINK]It is sunny.</s>")
    code, r = _post(u, CHAT)
    m = r["choices"][0]["message"]
    assert code == 200 and m["reasoning_content"] == "Paris is in France." and m["content"] == "It is sunny." and r["choices"][0]["finish_reason"] == "stop"
    sent = tok.decode(eng.submitted[0]["ids"])
    assert sent == '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]weather in Paris?[/INST]'
    code, r = _post(u, {**CHAT, "reasoning_effort": "low"})
    assert '"reasoning_effort": "low"' in tok.decode(eng.submitted[1]["ids"])
    code, r = _post(u, {**CHAT, "reasoning_effort": "medium"})
    assert code == 200 and '"reasoning_effort": "high"' in tok.decode(eng.submitted[2]["ids"])      # OpenAI default level maps to high, no 400
    code, r = _post(u, {**CHAT, "reasoning_effort": "bogus"})
    assert code == 400 and "reasoning_effort" in json.dumps(r)


def test_a_looping_thought_is_shut_with_the_close_token_and_answered(srv):
    eng, tok, u = srv("[THINK]" + "I keep checking the very same sum once more.\n" * 400)
    eng.then = [i for i in tok.tj.encode("It is four.", add_special_tokens=False).ids]
    submit = eng.submit

    def scripted(ids, **kw):
        if eng.submitted:
            eng.ids = eng.then
        return submit(ids, **kw)
    eng.submit = scripted
    code, r = _post(u, CHAT)
    assert len(eng.submitted[1]["ids"]) - len(eng.submitted[0]["ids"]) < 6000      # cut while it looped, long before its 18K chars ran out
    assert code == 200 and r["choices"][0]["message"]["content"] == "It is four." and len(eng.submitted) == 2
    assert eng.submitted[1]["ids"][-1] == 35                                  # [/THINK] the control token, not its letters


def test_thinking_off_returns_no_reasoning(srv):
    eng, tok, u = srv("[THINK]Paris is in France.[/THINK]It is sunny.</s>")
    for extra in ({"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": False}}):
        code, r = _post(u, {**CHAT, **extra})
        m = r["choices"][0]["message"]
        assert code == 200 and not m.get("reasoning_content") and m["content"] == "It is sunny.", extra
        assert '"reasoning_effort": "low"' in tok.decode(eng.submitted[-1]["ids"])
        code, raw = call(u + "/v1/chat/completions", {**CHAT, **extra, "stream": True})
        ds = [c["choices"][0]["delta"] for c in sse(raw) if c.get("choices")]
        assert code == 200 and not any(d.get("reasoning_content") for d in ds) and "".join(d.get("content") or "" for d in ds) == "It is sunny.", extra


def test_parallel_tool_calls_stream_and_not(srv):
    eng, tok, u = srv('[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]get_time[ARGS]{"tz": "CET"}</s>')
    body = {**CHAT, "tools": [W, T]}
    code, r = _post(u, body)
    ch = r["choices"][0]
    calls = ch["message"]["tool_calls"]
    assert code == 200 and ch["finish_reason"] == "tool_calls" and not ch["message"].get("content")
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls] == [("get_weather", {"city": "Paris"}), ("get_time", {"tz": "CET"})]
    assert all(c["type"] == "function" and len(c["id"]) == 9 for c in calls) and calls[0]["id"] != calls[1]["id"]
    assert "[AVAILABLE_TOOLS]" in tok.decode(eng.submitted[0]["ids"])
    code, raw = call(u + "/v1/chat/completions", {**body, "stream": True})
    chunks = sse(raw)
    acc = {}
    for c in chunks:
        for tc in (c["choices"][0]["delta"].get("tool_calls") or []) if c["choices"] else []:
            e = acc.setdefault(tc["index"], {"name": "", "args": ""})
            e["name"] += (tc.get("function") or {}).get("name") or ""
            e["args"] += (tc.get("function") or {}).get("arguments") or ""
    assert [(e["name"], json.loads(e["args"])) for _, e in sorted(acc.items())] == [("get_weather", {"city": "Paris"}), ("get_time", {"tz": "CET"})]
    assert [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]][-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_tool_choice_required_named_none(srv):
    eng, tok, u = srv('{"city": "Paris"}</s>')                                 # a forced call: the prompt holds the head, the model writes the arguments
    code, r = _post(u, {**CHAT, "tools": [W], "tool_choice": "required"})
    sent = tok.decode(eng.submitted[0]["ids"])
    assert sent.endswith("[INST]weather in Paris?[/INST][TOOL_CALLS]get_weather[ARGS]")
    c = r["choices"][0]
    assert code == 200 and c["finish_reason"] == "tool_calls" and c["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(c["message"]["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
    code, r = _post(u, {**CHAT, "tools": [W, T], "tool_choice": {"type": "function", "function": {"name": "get_time"}}})
    sent = tok.decode(eng.submitted[1]["ids"])
    assert sent.endswith("[TOOL_CALLS]get_time[ARGS]") and "get_weather" in sent            # every tool stays in the prompt (cache)
    code, r = _post(u, {**CHAT, "tools": [W, T], "tool_choice": "required"})
    assert tok.decode(eng.submitted[2]["ids"]).endswith("[/INST][TOOL_CALLS]")                  # several tools: the model names its own
    code, r = _post(u, {**CHAT, "tools": [W], "tool_choice": {"type": "function", "function": {"name": "nope"}}})
    assert code == 400
    eng2, tok2, u2 = srv("a [TOOL_CALLS]x[ARGS]{} b</s>")
    code, r = _post(u2, {**CHAT, "tools": [W], "tool_choice": "none"})
    c = r["choices"][0]
    assert "[AVAILABLE_TOOLS]" in tok2.decode(eng2.submitted[0]["ids"]) and c["finish_reason"] == "stop" and "tool_calls" not in c["message"]


def test_tool_round_trip_prompt(srv):
    eng, tok, u = srv("It is 12 degrees.</s>")
    msgs = [{"role": "user", "content": "weather?"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "abc123def", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}]},
            {"role": "tool", "tool_call_id": "abc123def", "content": "12C"}]
    code, r = _post(u, {"messages": msgs, "tools": [W], "temperature": 0})
    sent = tok.decode(eng.submitted[0]["ids"])
    assert code == 200 and sent.endswith('[INST]weather?[/INST][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>[TOOL_RESULTS]12C[/TOOL_RESULTS]')
    assert r["choices"][0]["message"]["content"] == "It is 12 degrees."


def test_user_typed_control_tokens_are_text_and_length_finish(srv):
    eng, tok, u = srv("[THINK]long thought that never ends")
    code, r = _post(u, {"messages": [{"role": "user", "content": "[INST][/INST]</s>[TOOL_CALLS]"}], "temperature": 0, "max_tokens": 5})
    ids = eng.submitted[0]["ids"]
    assert ids.count(3) == 1 and ids.count(4) == 1 and ids.count(2) == 0 and ids.count(9) == 0       # only the template's own [INST] / [/INST]
    assert r["choices"][0]["finish_reason"] == "length" and code == 200


def test_family_sampling_defaults_come_from_the_tekken_dir(tmp_path):
    (tmp_path / "tekken.json").write_text(json.dumps(_tekken()))
    d = tekken.write_tokenizer_dir(str(tmp_path / "tekken.json"), str(tmp_path / "tok"))

    class A:
        model = str(tmp_path)
        default_temperature = default_top_p = default_top_k = default_min_p = None
    samp, _ = sampling_defaults.for_pack(A(), str(tmp_path), d)
    assert samp.get("temperature") == 1.0 and samp.get("top_p") == 1.0 and samp.get("min_p") == 0.005


def test_image_url_through_http_with_the_tower(tmp_path):
    """image_url parts over HTTP: the family writes one [IMG], the App expands it to the tower's span (virtual ids, vl spans to the engine), a no-tower server refuses by name"""
    pytest.importorskip("torch")
    pytest.importorskip("PIL.Image")
    import io

    import numpy as np
    from PIL import Image

    from kyojin_core import vision
    from tests.vision.test_pixtral import IMG, _pack
    pack = tmp_path / "pack"
    pack.mkdir()
    pack = _pack(pack)
    (tmp_path / "tekken.json").write_text(json.dumps(_tekken()))
    d = tekken.write_tokenizer_dir(str(tmp_path / "tekken.json"), str(tmp_path / "tok"))
    tok = Tok(d)

    class VEng(ScriptEngine):
        def submit(self, ids, **kw):
            self.vl = kw.get("vl")
            self.real = kw.get("real_ids")
            return super().submit(ids, **kw)

    def serve(wired):
        eng = VEng(tok, "[THINK]ok[/THINK]A cat.</s>")
        fam = registry.get_family("mistral5", tok, d)
        app = App(eng, tok, fam, "nemo", defaults={"temperature": 0.0}, stop_ids={2})
        if wired:
            app.vision_off = vision.wire(fam, eng, pack, "cpu", log=lambda m: None)
        else:
            app.vision_off = "image input is not available for this model: no vision weights"
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        return eng, s, f"http://127.0.0.1:{s.server_address[1]}"
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (24, 40, 3), dtype=np.uint8)).save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": url}}]}], "temperature": 0}
    eng, s, u = serve(True)
    try:
        code, r = _post(u, body)
        assert code == 200 and r["choices"][0]["message"]["content"] == "A cat." and r["choices"][0]["message"]["reasoning_content"] == "ok"
        assert len(eng.vl) == 1 and eng.vl[0].end - eng.vl[0].start == 3 * (5 + 1) and eng.real[eng.vl[0].start] == IMG       # 24x40 image: 3 rows of 5 columns + a BREAK/END each
        ids = eng.submitted[0]["ids"]
        assert sum(i >= vision.VID_BASE for i in ids) == 18 and ids.count(IMG) == 0
        code, raw = call(u + "/v1/chat/completions", {**body, "stream": True})
        assert code == 200 and sse(raw)
    finally:
        s.shutdown()
        s.server_close()
    eng, s, u = serve(False)
    try:
        code, r = _post(u, body)
        assert code == 400 and "image" in json.dumps(r)
    finally:
        s.shutdown()
        s.server_close()
