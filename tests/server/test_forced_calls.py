"""tool_choice required / named on the qwen and glm families (chat/forced_call.py): the prompt ends in the call head, the parser holds it,
the reply comes back as a tool call. Also through HTTP with the legacy function_call {"name"} form."""
import json
import threading

import pytest

from kyojin_core.chat import ChatError
from kyojin_core.chat.glm import GlmFamily
from kyojin_core.chat.qwen import JinjaFamily, QwenFamily
from kyojin_core.server import App, make_server
from tests.server.fakes import ByteTok, FakeEngine
from tests.server.test_server import call

GEN = ("{% if add_generation_prompt %}<|im_start|>assistant\n"
       "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}{% endif %}")
HEAD = ("{% if tools %}<|im_start|>system\nTOOLS:{% for t in tools %} {{ t.function.name }}{% endfor %}\n{{ FMT }}<|im_end|>\n{% endif %}"
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}")
XML_T = HEAD.replace("{{ FMT }}", "<tool_call>\n<function=example_function_name>\n</function>\n</tool_call>") + GEN
JSON_T = HEAD.replace("{{ FMT }}", '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>') + GEN
ALWAYS_THINK_T = HEAD.replace("{{ FMT }}", "<tool_call>\n<function=x>\n</function>\n</tool_call>") + "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}"

W = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
T2 = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}}
MSG = [{"role": "user", "content": "weather in Paris?"}]
NAMED = {"type": "function", "function": {"name": "get_weather"}}


def run(fam, r, text):
    p = fam.parser(r)
    ev = p.feed(text) + p.finish()
    calls = [(e[3], "".join(a[2] for a in ev if a[0] == "tool_args" and a[1] == e[1])) for e in ev if e[0] == "tool_start"]
    content = "".join(e[1] for e in ev if e[0] == "content")
    return calls, content


def test_qwen_xml_named():
    fam = QwenFamily(None, ".", template=XML_T)
    r = fam.render({"messages": MSG, "tools": [W, T2], "tool_choice": NAMED})
    assert r.prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n")
    assert "TOOLS: get_weather get_time<tool_call>" in r.prompt and not r.thinking_first            # every tool stays (cache)
    calls, content = run(fam, r, "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>")
    assert calls == [("get_weather", '{"city": "Paris"}')] and content == ""


def test_qwen_json_required_single_tool_and_thinking_off():
    fam = QwenFamily(None, ".", template=JSON_T)
    r = fam.render({"messages": MSG, "tools": [W], "tool_choice": "required", "reasoning_effort": "high"})
    assert r.prompt.endswith('<think>\n\n</think>\n\n<tool_call>\n{"name": "get_weather", "arguments": ')
    calls, _ = run(fam, r, '{"city": "Paris"}}\n</tool_call>')
    assert calls == [("get_weather", '{"city": "Paris"}')]


def test_qwen_required_several_tools_opens_the_call_only():
    fam = QwenFamily(None, ".", template=XML_T)
    r = fam.render({"messages": MSG, "tools": [W, T2], "tool_choice": "required"})
    assert r.prompt.endswith("</think>\n\n<tool_call>\n") and "TOOLS: get_weather get_time<tool_call>" in r.prompt
    calls, _ = run(fam, r, "<function=get_time>\n<parameter=tz>\nCET\n</parameter>\n</function>\n</tool_call>")
    assert calls == [("get_time", '{"tz": "CET"}')]


@pytest.mark.parametrize("tc", [None, "auto", "none"])
def test_qwen_not_forced_is_unchanged(tc, monkeypatch):
    fam = QwenFamily(None, ".", template=XML_T)
    body = {"messages": MSG, "tools": [W], **({"tool_choice": tc} if tc else {})}
    r = fam.render(body)
    assert r.prompt.endswith("<|im_start|>assistant\n<think>\n") and r.thinking_first and not r.opts.get("start")
    calls, content = run(fam, r, "hmm</think>\n\nIt is sunny.")
    assert calls == [] and content == "It is sunny."


def test_qwen_template_that_always_thinks_is_closed():
    fam = QwenFamily(None, ".", template=ALWAYS_THINK_T)
    r = fam.render({"messages": MSG, "tools": [W], "tool_choice": "required"})
    assert r.prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n") and not r.thinking_first


def test_qwen_forced_call_uses_the_template_own_no_think_form():
    t = XML_T.replace("<think>\n\n</think>\n\n{% else %}", "<think></think>{% else %}")
    r = QwenFamily(None, ".", template=t).render({"messages": MSG, "tools": [W], "tool_choice": "required"})
    assert r.prompt.endswith("<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n")


def test_jinja_fallback_family_does_not_force():
    fam = JinjaFamily(None, ".", template=XML_T)
    r = fam.render({"messages": MSG, "tools": [W], "tool_choice": "required"})
    assert not r.opts.get("start") and not r.prompt.rstrip().endswith("<function=get_weather>")


def test_named_tool_not_in_tools_is_refused():
    with pytest.raises(ChatError, match="not in tools"):
        QwenFamily(None, ".", template=XML_T).render({"messages": MSG, "tools": [W], "tool_choice": {"type": "function", "function": {"name": "nope"}}})
    with pytest.raises(ChatError, match="not in tools"):
        GlmFamily(None, ".").render({"messages": MSG, "tools": [W], "tool_choice": {"type": "function", "function": {"name": "nope"}}})


@pytest.mark.parametrize("tc,tools,tail", [(NAMED, [W, T2], "<think></think><tool_call>get_weather"),
                                           ("required", [W], "<think></think><tool_call>get_weather"),
                                           ("required", [W, T2], "<think></think><tool_call>")])
def test_glm_forced(tc, tools, tail):
    fam = GlmFamily(None, ".")
    r = fam.render({"messages": MSG, "tools": tools, "tool_choice": tc, "reasoning_effort": "high"})    # thinking asked: a forced call turns it off
    assert r.prompt.endswith(tail) and not r.thinking_first
    reply = ("" if tail.endswith("get_weather") else "get_weather") + "<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
    calls, content = run(fam, r, reply)
    assert calls == [("get_weather", '{"city": "Paris"}')] and content == ""


def test_glm_auto_unchanged():
    fam = GlmFamily(None, ".")
    r = fam.render({"messages": MSG, "tools": [W], "tool_choice": "auto"})
    assert r.prompt.endswith("<|assistant|><think>") and r.thinking_first and not r.opts.get("start")


def test_http_legacy_named_function_call_is_forced():
    """legacy function_call {"name"} -> tool_choice named -> the qwen prompt ends in the call; the model writes only the parameters"""
    fam = QwenFamily(None, ".", template=XML_T)
    eng = FakeEngine(ctx=4096, reply="<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>")
    app = App(eng, ByteTok(), fam, "fake-model", defaults={"temperature": 0.0}, stop_ids={0})
    s = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{s.server_address[1]}"
        st, raw = call(url + "/v1/chat/completions", {"messages": MSG, "functions": [W["function"], T2["function"]], "function_call": {"name": "get_weather"}})
        assert st == 200, raw
        ch = json.loads(raw)["choices"][0]
        assert ch["finish_reason"] == "function_call" and ch["message"]["function_call"] == {"name": "get_weather", "arguments": '{"city": "Paris"}'}
        assert bytes(eng.submitted[-1]["ids"]).decode().endswith("<tool_call>\n<function=get_weather>\n")
    finally:
        s.shutdown()
        s.server_close()


class _Scripted(FakeEngine):
    """the first draw repeats the history call; a draw with a Sampling.ban answers in text (what the excluded continuation leaves)"""

    def submit(self, ids, **kw):
        sp = kw.get("sampling")
        self.reply = (b"It is sunny in Paris." if sp is not None and sp.ban else self.first)
        return super().submit(ids, **kw)


def _repeat_server(monkeypatch, on):
    monkeypatch.setenv("KYOJIN_TOOL_REPEAT_GUARD", "1" if on else "0")
    CALL = "hmm</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
    eng = _Scripted(ctx=4096)
    eng.first = CALL.encode()
    app = App(eng, ByteTok(), QwenFamily(None, ".", template=XML_T), "fake-model", defaults={"temperature": 0.0}, stop_ids={0})
    s = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return eng, s, f"http://127.0.0.1:{s.server_address[1]}"


HIST = [{"role": "user", "content": "weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{ "city" : "Paris" }'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]


@pytest.mark.parametrize("stream", [False, True])
def test_http_tool_repeat_guard_resamples_once(monkeypatch, stream):
    eng, s, url = _repeat_server(monkeypatch, True)
    try:
        st, raw = call(url + "/v1/chat/completions", {"messages": HIST, "tools": [W], "stream": stream})
        assert st == 200, raw
        if stream:
            from tests.server.test_server import sse
            chunks = sse(raw)
            assert not any("tool_calls" in c["choices"][0]["delta"] for c in chunks if c["choices"])
            content = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
            fin = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]][-1]
        else:
            ch = json.loads(raw)["choices"][0]
            assert "tool_calls" not in ch["message"]
            content, fin = ch["message"]["content"], ch["finish_reason"]
        assert content == "It is sunny in Paris." and fin == "stop"
        assert len(eng.submitted) == 2 and eng.submitted[1]["sampling"].ban and not eng.submitted[0]["sampling"].ban
        assert bytes(eng.submitted[1]["ids"]).decode().endswith("hmm</think>")             # resumed after the thinking, repeat excluded
    finally:
        s.shutdown()
        s.server_close()


def test_http_tool_repeat_guard_off_and_new_call_are_untouched(monkeypatch):
    eng, s, url = _repeat_server(monkeypatch, False)
    try:
        st, raw = call(url + "/v1/chat/completions", {"messages": HIST, "tools": [W]})
        assert st == 200 and json.loads(raw)["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather" and len(eng.submitted) == 1
    finally:
        s.shutdown()
        s.server_close()
    eng, s, url = _repeat_server(monkeypatch, True)
    try:
        other = [HIST[0], {**HIST[1], "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'}}]}, HIST[2]]
        st, raw = call(url + "/v1/chat/completions", {"messages": other, "tools": [W]})
        assert st == 200 and json.loads(raw)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == '{"city": "Paris"}' and len(eng.submitted) == 1
        st, raw = call(url + "/v1/chat/completions", {"messages": HIST[:1], "tools": [W]})                 # no call in the history: nothing held
        assert st == 200 and len(eng.submitted) == 2 and not eng.submitted[1]["sampling"].ban
    finally:
        s.shutdown()
        s.server_close()


def test_toolrepeat_history_needs_a_result():
    from kyojin_core.server import toolrepeat as TR
    assert TR.history(HIST) == {("get_weather", '{"city":"Paris"}')}
    assert TR.history(HIST[:2]) == set()                                                    # a call without its result is not a repeat source
    assert TR.canon('{"b": 1, "a": [2]}') == TR.canon({"a": [2], "b": 1})
