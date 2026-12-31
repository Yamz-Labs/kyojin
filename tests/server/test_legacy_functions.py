"""Legacy OpenAI function calling (functions / function_call) on top of the tools path: server/legacy_fn.py and its three hooks in http.py."""
import json
import threading

import pytest

from kyojin_core.chat import ChatError, Rendered
from kyojin_core.chat.family_base import FamilyBase
from kyojin_core.chat.qwen import QwenParser
from kyojin_core.server import App, make_server
from kyojin_core.server import legacy_fn as LF
from tests.server.fakes import ByteTok, FakeEngine
from tests.server.test_server import call, sse

FN = {"name": "get_weather", "description": "weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
CALL = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'


def test_plain_and_tools_requests_are_untouched():
    b = {"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": FN}], "tool_choice": "auto"}
    out, legacy = LF.upgrade(b)
    assert out is b and legacy is False


@pytest.mark.parametrize("fc,tc", [("auto", "auto"), ("none", "none"), ({"name": "get_weather"}, {"type": "function", "function": {"name": "get_weather"}})])
def test_request_translation(fc, tc):
    b = {"messages": [{"role": "user", "content": "hi"}], "functions": [FN], "function_call": fc, "temperature": 0.3}
    out, legacy = LF.upgrade(b)
    assert legacy is True and out["tools"] == [{"type": "function", "function": FN}] and out["tool_choice"] == tc
    assert "functions" not in out and "function_call" not in out and out["temperature"] == 0.3
    assert "tools" not in b and b["functions"] == [FN]                        # the caller's body is not modified


def test_history_translation_pairs_results_with_calls():
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "function_call": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
            {"role": "function", "name": "get_weather", "content": "18C"},
            {"role": "assistant", "content": None, "function_call": {"name": "a", "arguments": {"x": 1}}},
            {"role": "assistant", "content": None, "function_call": {"name": "b"}},
            {"role": "function", "name": "b", "content": "rb"},
            {"role": "function", "name": "a", "content": "ra"},
            {"role": "function", "name": "orphan", "content": "?"},
            {"role": "assistant", "content": None, "function_call": {"name": "a", "arguments": "{\"x\": 2}"}},
            {"role": "assistant", "content": None, "function_call": {"name": "a", "arguments": "{\"x\": 3}"}},
            {"role": "function", "name": "a", "content": "r2"},
            {"role": "function", "name": "a", "content": "r3"}]
    out, legacy = LF.upgrade({"messages": msgs})
    m = out["messages"]
    assert legacy is False                                                    # no functions in the request: a tools-shaped reply
    assert m[1]["tool_calls"] == [{"id": "call_fn_0", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]
    assert "function_call" not in m[1]
    assert m[2] == {"name": "get_weather", "content": "18C", "role": "tool", "tool_call_id": "call_fn_0"}
    assert m[3]["tool_calls"][0]["function"]["arguments"] == '{"x": 1}' and m[4]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert m[5]["tool_call_id"] == m[4]["tool_calls"][0]["id"] and m[6]["tool_call_id"] == m[3]["tool_calls"][0]["id"]   # answered out of order: by name
    assert m[7]["role"] == "tool" and m[7]["tool_call_id"] not in {m[1]["tool_calls"][0]["id"], m[3]["tool_calls"][0]["id"], m[4]["tool_calls"][0]["id"]}
    assert [m[k]["tool_call_id"] for k in (10, 11)] == [m[8]["tool_calls"][0]["id"], m[9]["tool_calls"][0]["id"]]   # same name twice: in call order
    assert len({m[k]["tool_calls"][0]["id"] for k in (1, 3, 4, 8, 9)}) == 5
    assert msgs[2]["role"] == "function"                                      # the input is not modified


def test_mixed_history_tool_reply_consumes_its_call():
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "r1"},
            {"role": "assistant", "content": None, "function_call": {"name": "f", "arguments": "{}"}},
            {"role": "function", "name": "f", "content": "r2"}]
    m = LF.upgrade({"messages": msgs})[0]["messages"]
    assert m[4]["tool_call_id"] == m[3]["tool_calls"][0]["id"] != "t1"


@pytest.mark.parametrize("body,needle", [
    ({"functions": [FN], "tools": [{"type": "function", "function": FN}]}, "functions and tools"),
    ({"functions": [FN], "function_call": "auto", "tool_choice": "auto"}, "function_call and tool_choice"),
    ({"functions": FN}, "functions must be an array"),
    ({"functions": [{"description": "x"}]}, "functions[0]"),
    ({"functions": [FN], "function_call": "required"}, "function_call must be"),
    ({"messages": [{"role": "function", "content": "x"}]}, "needs the function's name"),
    ({"messages": [{"role": "assistant", "function_call": "f"}]}, "function_call must be an object"),
])
def test_bad_legacy_requests_name_the_field(body, needle):
    body = {"messages": [{"role": "user", "content": "hi"}], **body}
    with pytest.raises(ChatError, match=needle.replace("[", r"\[").replace("]", r"\]")):
        LF.upgrade(body)


def test_reply_translation():
    m = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                                                              {"id": "c2", "type": "function", "function": {"name": "g", "arguments": "{}"}}]}
    assert LF.message(m) == {"role": "assistant", "content": None, "function_call": {"name": "f", "arguments": "{}"}}
    assert LF.message({"role": "assistant", "content": "x"}) == {"role": "assistant", "content": "x"}
    assert LF.finish("tool_calls") == "function_call" and LF.finish("stop") == "stop" and LF.finish(None) is None
    assert LF.delta({"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "f", "arguments": ""}}]}) == {"function_call": {"name": "f", "arguments": ""}}
    assert LF.delta({"tool_calls": [{"index": 0, "function": {"arguments": "{\"a\""}}]}) == {"function_call": {"arguments": "{\"a\""}}
    assert LF.delta({"tool_calls": [{"index": 1, "function": {"arguments": "{}"}}]}) == {}
    assert LF.delta({"content": "x"}) == {"content": "x"} and LF.delta(None) is None


class ToolFamily(FamilyBase):
    """Renders nothing model-specific; records the body each request rendered with; parses the reply as Qwen tool calls."""
    name = "fake-tools"
    vision = None

    def __init__(self):
        self.seen = []

    def render(self, body):
        self.seen.append(body)
        return Rendered("\n".join(str(m.get("content", "")) for m in body["messages"]) + "\nA:", tools=body.get("tools"),
                        parse_tools=body.get("tool_choice") != "none")

    def parser(self, r):
        return QwenParser(False, r.tools, r.parse_tools)


@pytest.fixture
def tool_srv():
    made = []

    def build(reply):
        fam = ToolFamily()
        app = App(FakeEngine(reply=reply), ByteTok(), fam, "fake-model", defaults={"temperature": 0.0}, stop_ids={0})
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append(s)
        return fam, f"http://127.0.0.1:{s.server_address[1]}"
    yield build
    for s in made:
        s.shutdown()
        s.server_close()


def test_http_legacy_functions_non_stream_and_stream(tool_srv):
    fam, url = tool_srv(CALL)
    body = {"messages": [{"role": "user", "content": "weather?"}], "functions": [FN], "function_call": {"name": "get_weather"}, "max_tokens": 200}
    st, raw = call(url + "/v1/chat/completions", body)
    assert st == 200, raw
    ch = json.loads(raw)["choices"][0]
    assert ch["finish_reason"] == "function_call" and "tool_calls" not in ch["message"]
    assert ch["message"]["function_call"] == {"name": "get_weather", "arguments": '{"city": "Paris"}'}
    seen = fam.seen[-1]
    assert seen["tools"] == [{"type": "function", "function": FN}] and seen["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}
    assert "functions" not in seen
    st, raw = call(url + "/v1/chat/completions", {**body, "stream": True})
    assert st == 200
    frames = sse(raw)
    deltas = [f["choices"][0]["delta"] for f in frames if f.get("choices")]
    assert not any("tool_calls" in d for d in deltas)
    fc = [d["function_call"] for d in deltas if "function_call" in d]
    assert fc[0]["name"] == "get_weather" and "".join(x.get("arguments", "") for x in fc) == '{"city": "Paris"}'
    assert [f["choices"][0]["finish_reason"] for f in frames if f.get("choices")][-1] == "function_call"


def test_http_tools_request_keeps_tools_shape(tool_srv):
    fam, url = tool_srv(CALL)
    st, raw = call(url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "weather?"}], "tools": [{"type": "function", "function": FN}]})
    ch = json.loads(raw)["choices"][0]
    assert st == 200 and ch["finish_reason"] == "tool_calls" and ch["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert "function_call" not in ch["message"]


def test_http_legacy_history_and_text_reply(tool_srv):
    fam, url = tool_srv("It is 18C in Paris.")
    msgs = [{"role": "user", "content": "weather?"}, {"role": "assistant", "content": None, "function_call": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
            {"role": "function", "name": "get_weather", "content": "18C"}]
    st, raw = call(url + "/v1/chat/completions", {"messages": msgs, "functions": [FN]})
    ch = json.loads(raw)["choices"][0]
    assert st == 200 and ch["finish_reason"] == "stop" and ch["message"]["content"] == "It is 18C in Paris." and "function_call" not in ch["message"]
    m = fam.seen[-1]["messages"]
    assert m[2]["role"] == "tool" and m[2]["tool_call_id"] == m[1]["tool_calls"][0]["id"]


def test_http_bad_legacy_request_is_400(tool_srv):
    _, url = tool_srv(CALL)
    st, raw = call(url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "functions": [FN], "tools": [{"type": "function", "function": FN}]})
    assert st == 400 and b"functions and tools" in raw
