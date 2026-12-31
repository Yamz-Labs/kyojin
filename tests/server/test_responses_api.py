# SPDX-License-Identifier: MIT
"""OpenAI Responses API (/v1/responses): request conversion, event sequence, and the prompt of the next turn, over the real HTTP server, the real
chat families and a scripted engine (no weights). Shapes are those of the Codex CLI 0.180 (codex-rs/codex-api, codex-rs/protocol)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import threading
import urllib.error
import urllib.request

import pytest

from tests.server.fakes import ByteTok, FakeEngine, FakeFamily
from kyojin_core.chat import ChatError, registry
from kyojin_core.server import App, make_server
from kyojin_core.server import responses_routes as RR
from kyojin_core.server.api import PromptTooLong

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("agentic_chat_parity", ROOT / "tools" / "agentic_chat_parity.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

ASSETS = ROOT / "kyojin_core" / "chat" / "assets"
FAMS = {"ds41": None, "glm": None, "ernie55": None, "qwen": ASSETS / "qwen38-template-effort.jinja"}
PATCH = "*** Begin Patch\n*** Add File: a.txt\n+hé \"quoted\" \\ back\n+\ttab\n*** End Patch\n"
TOOLS = [
    {"type": "function", "name": "exec_command", "description": "Runs a command.", "strict": False,
     "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}, "yield_time_ms": {"type": "number"}}, "required": ["cmd"]}},
    {"type": "custom", "name": "apply_patch", "description": "Edit files.", "format": {"type": "grammar", "syntax": "lark", "definition": "start: begin_patch"}},
    {"type": "namespace", "name": "goals", "description": "Goal tools.", "tools": [
        {"type": "function", "name": "get_goal", "description": "Get.", "strict": False, "parameters": {"type": "object", "properties": {}}}]},
    {"type": "web_search", "external_web_access": False},
    {"type": "tool_of_2030", "name": "x"},
]


def _family(fid, lead=""):
    tpl = FAMS[fid]
    return registry.get_family(fid, tokenizer=None, model_dir="/nonexistent", template=lead + tpl.read_text() if tpl else None, defaults={})


def _app(family=None, **kw):
    return App(FakeEngine(ctx=4_000_000, **kw), ByteTok(), family or FakeFamily(), "toy", log=lambda *a: None)


def _msg(role, text, kind="input_text"):
    return {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}


def _chat(items, app=None, **body):
    return RR.Request({"input": items, **body}, app or _app()).chat


class Server:
    def __init__(self, app):
        self.app, self.srv = app, make_server(app, "127.0.0.1", 0)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.srv.shutdown()
        self.srv.server_close()

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.srv.server_address[1]}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def stream(self, body):
        code, raw = self.post("/v1/responses", {**body, "stream": True})
        assert code == 200, raw
        evs = []
        for frame in raw.strip().split("\n\n"):
            name, data = frame.split("\n", 1)
            ev = json.loads(data.removeprefix("data: "))
            assert name == f"event: {ev['type']}"
            evs.append(ev)
        assert [e["sequence_number"] for e in evs] == list(range(len(evs)))
        return evs

    def prompt(self):
        return bytes(self.app.engine.submitted[-1]["ids"]).decode()


# ------------------------------------------------------------------------------------------------------------ request
def test_input_forms_and_lead_messages():
    assert _chat("hi")["messages"] == [{"role": "user", "content": "hi"}]
    got = _chat([_msg("developer", "D1"), _msg("system", "D2"), {"role": "user", "content": "U"}], instructions="I")["messages"]
    assert got == [{"role": "system", "content": "I\n\nD1\n\nD2"}, {"role": "user", "content": "U"}]


@pytest.mark.parametrize("fid", sorted(FAMS))
def test_late_developer_message_renders_on_every_family(fid):
    app = _app(_family(fid))
    chat = _chat([_msg("developer", "D1"), _msg("developer", "D2"), _msg("user", "U"), _msg("assistant", "A", "output_text"), _msg("developer", "LATE"), _msg("user", "V")], app)
    assert chat["messages"][3]["role"] == ("user" if fid == "qwen" else "system")          # its template takes a system message first or not at all
    prompt = app.render(chat).prompt
    assert all(t in prompt for t in ("D1", "D2", "LATE"))


def test_calls_outputs_and_reasoning_go_back_into_one_assistant_message():
    key = "0" * 24
    items = [_msg("user", "U"),
             {"type": "reasoning", "id": f"rs_{key}_0", "summary": [], "encrypted_content": RR.seal("thinking…")},
             {**_msg("assistant", "I run it.", "output_text"), "id": f"msg_{key}_1"},
             {"type": "function_call", "id": f"fc_{key}_2", "call_id": "c1", "name": "exec_command", "arguments": '{"cmd": "ls"}'},
             {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": "a.txt"}]},      # a client may put it before the next call
             {"type": "custom_tool_call", "id": f"ctc_{key}_3", "call_id": "c2", "name": "apply_patch", "input": PATCH},
             {"type": "custom_tool_call_output", "call_id": "c2", "output": "Done"}]
    want_calls = [{"id": "c1", "type": "function", "function": {"name": "exec_command", "arguments": '{"cmd": "ls"}'}},
                  {"id": "c2", "type": "function", "function": {"name": "apply_patch", "arguments": json.dumps({"input": PATCH}, ensure_ascii=False)}}]
    want = [{"role": "user", "content": "U"},
            {"role": "assistant", "content": "I run it.", "reasoning_content": "thinking…", "tool_calls": want_calls},
            {"role": "tool", "tool_call_id": "c1", "content": "a.txt"}, {"role": "tool", "tool_call_id": "c2", "content": "Done"}]
    assert _chat(items)["messages"] == want
    bare = [{k: v for k, v in it.items() if k != "id"} for it in items]                    # no ids: a call after a result is a new reply
    assert [m["role"] for m in _chat(bare)["messages"]] == ["user", "assistant", "tool", "assistant", "tool"]


def test_two_replies_in_a_row_stay_two_messages():
    a, b = {**_msg("assistant", "A", "output_text"), "id": f"msg_{'1' * 24}_0"}, {**_msg("assistant", "B", "output_text"), "id": f"msg_{'2' * 24}_0"}
    assert [m["content"] for m in _chat([_msg("user", "U"), a, b, _msg("user", "V")])["messages"]] == ["U", "A", "B", "V"]


def test_reasoning_sources():
    text = "é\n\n  spaces \ud83d kept"                                                       # half a surrogate pair must not break the turn
    assert RR.unseal(RR.seal(text)) == text
    for blob in (None, 3, "gAAAAAB-other-provider", RR.REASONING_TAG + "!!", RR.REASONING_TAG + "AAAA"):
        assert RR.unseal(blob) is None
    item = {"type": "reasoning", "summary": [{"type": "summary_text", "text": "S"}], "encrypted_content": "gAAAA"}
    assert _chat([_msg("user", "U"), item, _msg("user", "V")])["messages"][1] == {"role": "assistant", "content": "", "reasoning_content": "S"}
    item["content"] = [{"type": "reasoning_text", "text": "C"}]
    assert _chat([_msg("user", "U"), item, _msg("user", "V")])["messages"][1]["reasoning_content"] == "C"


def test_tools():
    tools = {t["function"]["name"]: t["function"] for t in _chat("hi", tools=TOOLS)["tools"]}
    assert list(tools) == ["exec_command", "apply_patch", "goals__get_goal"]                # hosted and unknown kinds are left out
    assert tools["exec_command"]["parameters"] == TOOLS[0]["parameters"]
    assert tools["apply_patch"]["parameters"]["required"] == ["input"] and "start: begin_patch" in tools["apply_patch"]["description"]
    assert tools["goals__get_goal"]["description"] == "Goal tools.\nGet."
    assert "tools" not in _chat("hi", tools=[{"type": "web_search"}], tool_choice="required")
    assert RR._flat("mcp__srv__", "t") == RR._flat("mcp__srv", "t") == "mcp__srv__t"


def test_tool_choice():
    def pick(tc):
        return _chat("hi", tools=TOOLS, tool_choice=tc)
    assert pick("required")["tool_choice"] == "required"
    assert pick({"type": "custom", "name": "apply_patch"})["tool_choice"] == {"type": "function", "function": {"name": "apply_patch"}}
    assert pick({"type": "web_search"})["tool_choice"] == "auto"
    only = pick({"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "exec_command"}]})
    assert only["tool_choice"] == "required" and [t["function"]["name"] for t in only["tools"]] == ["exec_command"]
    with pytest.raises(ChatError, match="nope"):
        pick({"type": "function", "name": "nope"})


def test_knobs_and_structured_output():
    fmt = {"type": "json_schema", "name": "n", "strict": True, "schema": {"type": "object"}}
    chat = _chat("hi", max_output_tokens=9, temperature=0.5, top_p=0.9, reasoning={"effort": "low", "summary": "auto"}, parallel_tool_calls=False,
                 text={"format": fmt, "verbosity": "low"}, metadata={"a": "b"}, store=True, include=["x"], field_of_2030=1)
    assert (chat["max_tokens"], chat["temperature"], chat["top_p"], chat["reasoning_effort"], chat["parallel_tool_calls"]) == (9, 0.5, 0.9, "low", False)
    assert chat["response_format"] == {"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object"}, "strict": True}}
    assert _chat("hi", text={"format": {"type": "json_object"}})["response_format"] == {"type": "json_object"}
    assert "response_format" not in _chat("hi", text={"format": {"type": "text"}})
    assert "reasoning_effort" not in _chat("hi", reasoning={"effort": "level_of_2030"})
    assert not {"metadata", "store", "include", "field_of_2030"} & set(chat)


def test_what_the_model_cannot_take_leaves_a_note():
    img = {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "high"}
    items = [_msg("user", "U"), {"type": "function_call", "call_id": "c", "name": "view_image", "arguments": "not json"},
             {"type": "function_call_output", "call_id": "c", "output": [img]}, {"type": "web_search_call", "id": "ws_1", "status": "completed"},
             {"type": "function_call_output", "call_id": "lost", "output": "orphan"}, {"type": "agent_message", "author": "a", "recipient": "b", "content": [{"type": "input_text", "text": "from a"}]},
             {"type": "compaction_trigger"}]
    got = _chat(items)["messages"]
    assert json.loads(got[1]["tool_calls"][0]["function"]["arguments"]) == {"arguments": "not json"}
    assert "input_image omitted" in got[2]["content"]
    assert got[3:] == [{"role": "user", "content": "orphan"}, {"role": "user", "content": "from a"}]
    app = _app()
    app.family.vision = object()                                                            # a served tower: the image goes through
    try:
        assert _chat(items, app)["messages"][2]["content"] == [{"type": "image_url", "image_url": {"url": img["image_url"]}}]
    finally:
        del app.family.vision


@pytest.mark.parametrize("body,word", [
    ({"input": "hi", "previous_response_id": "resp_1"}, "previous_response_id"), ({"input": "hi", "conversation": "c"}, "conversation"),
    ({"input": "hi", "background": True}, "background"), ({"input": [{"type": "item_reference", "id": "x"}]}, "item_reference"),
    ({}, "input"), ({"input": []}, "input"), ({"input": [3]}, r"input[0]"), ({"input": "hi", "tools": "x"}, "tools"),
    ({"input": [{"role": "critic", "content": "x"}]}, "critic"), ({"input": "hi", "instructions": 3}, "instructions"),
])
def test_refusals_name_the_field(body, word):
    with Server(_app()) as s:
        code, raw = s.post("/v1/responses", body)
        assert code == 400 and word in json.loads(raw)["error"]["message"]


# ------------------------------------------------------------------------------------------------------------ reply
def _native(fid, calls, content=""):
    """the reply text a model of the family writes, think block included"""
    fam = _family(fid)
    base = [{"role": "system", "content": "S"}, {"role": "user", "content": "Do it."}]
    text = P.native_reply(fam, list(registry.stop_tokens_of(fid)), base, P._call_msg(calls, content=content))
    close = "</ernie:think>" if fid == "ernie55" else "</think>"
    text = text.split(close, 1)[-1]
    text = text.lstrip("\n") if fid == "qwen" else text
    return "I need the tool." + (f"\n{close}\n\n" if fid == "qwen" else close) + text


def _kinds(evs):
    """event names without repeats of a delta"""
    out = []
    for e in evs:
        name = e["type"].removeprefix("response.")
        if not (name.endswith(".delta") and out and out[-1] == name):
            out.append(name)
    return out


@pytest.mark.parametrize("fid", sorted(FAMS))
def test_event_sequence_with_reasoning_text_and_both_kinds_of_call(fid):
    app = _app(_family(fid))
    app.engine.reply = _native(fid, [("exec_command", {"cmd": "ls -l"}), ("apply_patch", {"input": PATCH})], "I look first.").encode()
    with Server(app) as s:
        evs = s.stream({"input": "go", "tools": TOOLS})
        fn = ["function_call_arguments.delta", "function_call_arguments.done"]
        assert _kinds(evs) == ["created", "in_progress", "output_item.added", "content_part.added", "reasoning_text.delta", "reasoning_text.done", "content_part.done",
                               "output_item.done", "output_item.added", "content_part.added", "output_text.delta", "output_text.done", "content_part.done",
                               "output_item.done", "output_item.added", *fn, "output_item.done", "output_item.added", "custom_tool_call_input.delta",
                               "custom_tool_call_input.done", "output_item.done", "completed"]
        done, items = evs[-1]["response"], [e["item"] for e in evs if e["type"] == "response.output_item.done"]
        assert done["output"] == items and [e["output_index"] for e in evs if e["type"] == "response.output_item.done"] == [0, 1, 2, 3]
        assert [i["type"] for i in items] == ["reasoning", "message", "function_call", "custom_tool_call"]
        assert "need the tool." in RR.unseal(items[0]["encrypted_content"]) and items[0]["content"][0]["text"] == RR.unseal(items[0]["encrypted_content"])
        assert items[1]["content"][0]["text"].strip() == "I look first."
        assert items[2]["name"] == "exec_command" and json.loads(items[2]["arguments"]) == {"cmd": "ls -l"}
        assert items[3]["name"] == "apply_patch" and items[3]["input"].strip("\n") == PATCH.strip("\n")
        for i, it in enumerate(items):                                                       # the deltas add up to the item
            text = "".join(e["delta"] for e in evs if e["type"].endswith(".delta") and e["item_id"] == it["id"])
            assert text == (it["content"][0]["text"] if i < 2 else it["arguments"] if i == 2 else it["input"])
        use = done["usage"]
        assert use["total_tokens"] == use["input_tokens"] + use["output_tokens"] and 0 < use["output_tokens_details"]["reasoning_tokens"] < use["output_tokens"]
        assert done["status"] == "completed" and done["store"] is False
        code, raw = s.post("/v1/responses", {"input": "go", "tools": TOOLS})                 # the plain reply is the same object
        plain = json.loads(raw)
        assert code == 200 and [i["type"] for i in plain["output"]] == [i["type"] for i in items] and set(plain) == set(done)
        assert plain["output"][3]["input"] == items[3]["input"]


def test_namespace_call_comes_back_split():
    app = _app(_family("ds41"))
    for name in ("goals__get_goal", "get_goal"):                                             # as offered, and without the prefix
        app.engine.reply = _native("ds41", [(name, {})]).encode()
        with Server(app) as s:
            item = s.stream({"input": "go", "tools": TOOLS})[-1]["response"]["output"][-1]
        assert (item["type"], item["namespace"], item["name"]) == ("function_call", "goals", "get_goal")
    assert _chat([_msg("user", "U"), item])["messages"][1]["tool_calls"][0]["function"]["name"] == "goals__get_goal"


@pytest.mark.parametrize("fid", sorted(FAMS))
def test_a_call_cut_by_the_token_limit_is_never_handed_out(fid):
    """a parser may close the call for the model (valid JSON, half a command): no output_item.done, so that no client runs it"""
    app = _app(_family(fid))
    text = _native(fid, [("exec_command", {"cmd": "rm -rf /srv/x/scratch"})])
    app.engine.reply = text.encode()
    with Server(app) as s:
        evs = s.stream({"input": "go", "tools": TOOLS, "max_output_tokens": len(text[:text.index("/srv") + 4].encode())})
    end = evs[-1]
    assert end["type"] == "response.incomplete" and end["response"]["status"] == "incomplete"
    assert end["response"]["incomplete_details"] == {"reason": "max_output_tokens"}
    assert not [e for e in evs if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"]
    assert all(i["status"] == "incomplete" for i in end["response"]["output"] if i["type"] == "function_call")


def test_plain_text_stream_and_empty_reply():
    app = _app(reply="Hi ☃")
    with Server(app) as s:
        evs = s.stream({"input": "go"})
        assert "".join(e["delta"] for e in evs if e["type"] == "response.output_text.delta") == "Hi ☃"
        app.engine.reply = b""
        out = s.stream({"input": "go"})[-1]["response"]["output"]
        assert [i["type"] for i in out] == ["message"] and out[0]["content"][0]["text"] == ""


def test_engine_error_ends_the_stream_as_failed():
    app = _app()

    def run(h, n_prompt, limit):
        h.events.put(("tok", 65))
        h.events.put(("done", "error", {"error": "boom"}))
    app.engine._run = run
    with Server(app) as s:
        evs = s.stream({"input": "go"})
    assert evs[-1]["type"] == "response.failed" and evs[-1]["response"]["error"]["code"] == "server_error"
    assert not [e for e in evs if e["type"] == "response.completed"]


def test_silent_stretches_send_events_not_comments(monkeypatch):
    """Codex's idle timer (300 s) counts events only: a long prefill, and call text the parser holds, both keep talking"""
    monkeypatch.setattr(RR, "ALIVE_S", 0.02)
    app = _app(_family("glm"), delay=0.002)
    app.engine.reply = _native("glm", [("exec_command", {"cmd": "echo " + "x" * 200})]).encode()
    with Server(app) as s:
        evs = s.stream({"input": "go", "tools": TOOLS})
    assert sum(e["type"] == "response.in_progress" for e in evs) > 2


# ------------------------------------------------------------------------------------------------------------ the next turn's prompt
def _sent_back(item, how):
    """an output item as a client replays it: Codex 0.180 keeps it whole ("whole"); a client may keep encrypted_content only and no ids ("sealed")"""
    item = json.loads(json.dumps(item))
    if how == "sealed":
        item = {k: v for k, v in item.items() if k not in ("id", "status")}
        if item["type"] == "reasoning":
            del item["content"]
    return item


@pytest.mark.parametrize("fid", sorted(FAMS))
@pytest.mark.parametrize("how", ["whole", "sealed"])
def test_next_prompt_is_the_chat_routes_and_extends_the_reply(fid, how):
    """three turns (function call, custom call, text) on both routes: the same prompts, byte for byte; and each prompt starts with the one before plus
    the reply wherever the chat route has that"""
    app = _app(_family(fid, "{%- set effort_placement = 'head' %}"))                          # (qwen) the effort text at the tail: no route extends then
    replies = [_native(fid, [("exec_command", {"cmd": "ls"})], "I look."), _native(fid, [("apply_patch", {"input": PATCH})])]
    items = [_msg("developer", "S1"), _msg("developer", "S2"), _msg("user", "Do it.")]
    chat = [{"role": "system", "content": "S1\n\nS2"}, {"role": "user", "content": "Do it."}]
    tools = _chat("x", tools=TOOLS)["tools"]
    before, extends = None, 0
    with Server(app) as s:
        for n in range(3):
            app.engine.reply = (replies[n] if n < 2 else "Done.").encode()
            out = s.stream({"input": items, "tools": TOOLS})[-1]["response"]["output"]
            mine = s.prompt()
            msg = json.loads(s.post("/v1/chat/completions", {"messages": chat, "tools": tools})[1])["choices"][0]["message"]
            theirs = s.prompt()
            assert mine == theirs
            if before is not None:
                assert mine.startswith(before) == theirs.startswith(before)
                extends += mine.startswith(before)
            if n == 2:
                break
            before = mine + replies[n]
            back = [_sent_back(i, how) for i in out]
            call = back[-1]
            items += back + [{"type": call["type"] + "_output", "call_id": call["call_id"], "output": "ok"}]
            msg["tool_calls"][0]["id"] = call["call_id"]
            chat += [msg, {"role": "tool", "tool_call_id": call["call_id"], "content": "ok"}]
    assert extends == (0 if fid == "glm" else 2)                                              # glm: its template moves the effort line to the new tail each turn
    assert mine.count("I need the tool.") == 2                                               # both thoughts of the running turn are in the prompt


def test_a_prompt_past_the_window_is_refused_in_the_words_codex_compacts_on():
    app = App(FakeEngine(ctx=64), ByteTok(), FakeFamily(), "toy", log=lambda *a: None)
    with Server(app) as s:
        code, text = s.post("/v1/responses", {"input": "x" * 500})
    err = json.loads(text)["error"]
    assert (code, err["code"], err["param"]) == (400, "context_length_exceeded", "input")


@pytest.mark.parametrize("why", ["window", "memory"])
def test_a_streamed_prompt_too_long_fails_in_the_stream(why):
    """the one form in which every Codex takes the window as full: a 413 is only shown to the user, and so is the 400 before Codex 0.170"""
    app = App(FakeEngine(ctx=64 if why == "window" else 4096), ByteTok(), FakeFamily(), "toy", log=lambda *a: None)
    if why == "memory":
        def full(n):
            raise PromptTooLong(f"prompt too long for the device memory: {n} tokens")
        app.engine.kv_admit = full
    with Server(app) as s:
        evs = s.stream({"input": "x" * 500})
        code, text = s.post("/v1/responses", {"input": "x" * 500})
        assert [e["type"] for e in evs] == ["response.created", "response.in_progress", "response.failed"]
        r = evs[-1]["response"]
        assert (r["status"], r["error"]["code"], r["output"]) == ("failed", "context_length_exceeded", [])
        assert code == (400 if why == "window" else 413) and json.loads(text)["error"]["message"] == r["error"]["message"]      # a plain reply keeps its status
        assert app.engine.submitted == []
        if why == "window":
            assert s.stream({"input": "hi"})[-1]["type"] == "response.completed"


def test_a_replayed_reasoning_blob_cannot_fill_the_memory():
    import base64
    import zlib
    bomb = RR.REASONING_TAG + base64.b64encode(zlib.compress(b"a" * (RR.REASONING_MAX + 1))).decode()
    assert RR.unseal(bomb) is None
    assert RR.unseal(RR.seal("so é 日本")) == "so é 日本"
