"""A second system message never gets a 400: where the template refuses one, the chat route merges it as the Messages route does. CPU, no model."""
import pytest

from kyojin_core.chat.base import ASSETS
from kyojin_core.chat.qwen import QwenFamily
from kyojin_core.chat.system_turns import fold_system, system_anywhere
from kyojin_core.server import anthropic_routes, responses_routes
from kyojin_core.server.app import App
from tests.server.fakes import ByteTok, FakeEngine

R = "<system-reminder>\nB\n</system-reminder>"
ANY = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}"


def app_of(template):
    return App(FakeEngine(), ByteTok(), QwenFamily(None, ".", template=template), "m")


def strict():
    return app_of((ASSETS / "qwen38-template-effort.jinja").read_text())


def M(role, content, **kw):
    return {"role": role, "content": content, **kw}


CASES = {"two leading": [M("system", "A"), M("system", "B"), M("user", "q")],
         "system then developer": [M("system", "A"), M("developer", "B"), M("user", "q")],
         "mid after user": [M("system", "A"), M("user", "q"), M("system", "B")],
         "mid after assistant": [M("user", "q"), M("assistant", "a"), M("system", "B"), M("user", "r")],
         "only at the end": [M("user", "q"), M("assistant", "a"), M("system", "B")]}


@pytest.mark.parametrize("name", CASES)
def test_the_strict_template_renders_them_on_the_chat_route(name):
    app = strict()
    assert not system_anywhere(app.family)
    assert "B" in app.render({"messages": CASES[name]}).prompt


def test_a_template_that_takes_them_keeps_its_prompt():
    app = app_of(ANY)
    assert system_anywhere(app.family)
    assert app.render({"messages": CASES["mid after assistant"]}).prompt == "<user>q<assistant>a<system>B<user>r"


def test_the_merge_is_the_messages_routes():
    for chat, messages in (([M("system", "A"), M("system", "B"), M("user", "q")], {"system": "A", "messages": [M("system", "B"), M("user", "q")]}),
                           ([M("user", "q"), M("assistant", "a"), M("system", "B"), M("user", "r")], {"messages": [M("user", "q"), M("assistant", "a"), M("system", "B"), M("user", "r")]}),
                           ([M("user", "q"), M("system", "B")], {"messages": [M("user", "q"), M("system", "B")]})):
        assert fold_system(chat) == anthropic_routes.chat_body({"max_tokens": 1, **messages})["messages"]


def test_a_reminder_follows_the_last_tool_result():
    call = M("assistant", "", tool_calls=[{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}])
    msgs = [M("user", "q"), call, M("system", "B"), M("tool", "r1", tool_call_id="1"), M("tool", "r2", tool_call_id="2")]
    out = fold_system(msgs)
    assert [m["content"] for m in out[2:]] == ["r1", f"r2\n\n{R}"] and msgs[-1]["content"] == "r2"


def test_part_lists_and_the_callers_messages_are_left_alone():
    img = {"type": "image_url", "image_url": {"url": "data:,"}}
    msgs = [M("system", "A"), M("system", [{"type": "text", "text": "B"}]), M("user", "q"), M("assistant", "a"), M("system", "C"), M("user", [img])]
    before = [dict(m) for m in msgs]
    out = fold_system(msgs)
    assert msgs == before and out[0]["content"] == "A\n\nB"
    assert out[-1]["content"] == [{"type": "text", "text": "<system-reminder>\nC\n</system-reminder>\n\n"}, img]


@pytest.mark.parametrize("route", ["messages", "responses"])
def test_the_other_routes_render_two_system_messages_too(route):
    app = strict()
    if route == "messages":
        body = anthropic_routes.chat_body({"max_tokens": 1, "system": "A", "messages": [M("system", "B"), M("user", "q")]}, app)
    else:
        body = responses_routes.Request({"instructions": "A", "input": [M("developer", "B"), M("user", "q")]}, app).chat
    assert "A\n\nB" in app.render(body).prompt


@pytest.mark.parametrize("at", ["after the result", "between the call and its result"])
def test_a_late_developer_message_gives_the_responses_route_the_chat_routes_prompt(at):
    """as a user message of its own it became the last query of the history, and split a call from its result"""
    app = strict()
    call = {"type": "function_call", "call_id": "1", "name": "f", "arguments": "{}"}
    result = {"type": "function_call_output", "call_id": "1", "output": "r"}
    asked = M("assistant", "", tool_calls=[{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}])
    answer, note = M("tool", "r", tool_call_id="1"), M("developer", "B")
    late = at == "after the result"
    items = [M("user", "q"), call, *([result, note] if late else [note, result])]
    chat = [M("user", "q"), asked, *([answer, note] if late else [note, answer])]
    body = responses_routes.Request({"input": items}, app).chat
    prompt = app.render(body).prompt
    assert prompt == app.render({"messages": chat}).prompt and R in prompt


def test_ernie_takes_a_developer_message_as_a_system_one():
    from kyojin_core.chat.ernie import ErnieFamily
    fam = ErnieFamily()
    msgs = [M("user", "q"), M("assistant", "a"), M("developer", "B"), M("user", "r")]
    assert fam.render({"messages": msgs}).prompt == fam.render({"messages": [*msgs[:2], M("system", "B"), msgs[3]]}).prompt
