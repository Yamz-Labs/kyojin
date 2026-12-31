"""A forced HY call is written as the template writes one, the HY rows stop on both suffixes, and an empty history call renders. CPU, no model."""
import json
import os

import pytest

from kyojin_core.chat import registry
from kyojin_core.chat.base import ASSETS, render_jinja
from kyojin_core.chat.ds41 import Ds41Family
from kyojin_core.chat.ernie import ErnieFamily
from kyojin_core.chat.glm import Hy4Family
from kyojin_core.chat.mistral5 import Mistral5Family
from kyojin_core.chat.qwen import QwenFamily
from kyojin_core.server.app import App
from kyojin_core.server.pack_config import stop_ids
from tests.server.fakes import ByteTok, FakeEngine

CONTRACT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "contract")
USER = {"role": "user", "content": "weather in Paris?"}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]


def _history(arguments):
    fn = {"name": "get_weather"} if arguments is Ellipsis else {"name": "get_weather", "arguments": arguments}
    call = {"id": "call_0", "type": "function", "function": fn}
    return [USER, {"role": "assistant", "content": None, "tool_calls": [call]}, {"role": "tool", "tool_call_id": "call_0", "content": "18 C"}]


# ------------------------------------------------------------------------------------------------ forced HY call


@pytest.mark.parametrize("suffix", [":6124c78e", ":opensource"])
@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "get_weather"}}])
def test_a_forced_hy_call_starts_the_way_the_template_writes_one(suffix, choice):
    with open(os.path.join(CONTRACT, "data", "hy4_chat_oracle.json"), encoding="utf-8") as f:
        template = json.load(f)["template"].replace(":6124c78e", suffix)
    fam = Hy4Family(None, CONTRACT, template)
    forced = fam.render({"messages": [USER], "tools": TOOLS, "tool_choice": choice}).prompt
    written = fam.render({"messages": _history('{"city": "Paris"}'), "tools": TOOLS, "reasoning_effort": "no_think"}).prompt
    assert forced.endswith(f"</think{suffix}><tool_calls{suffix}><tool_call{suffix}>get_weather")
    assert written.startswith(forced)


# ------------------------------------------------------------------------------------------------ HY stop strings


@pytest.mark.parametrize("suffix", ["6124c78e", "opensource"])
def test_the_hy_row_stops_whichever_suffix_the_tokenizer_has(suffix):
    class Tok:
        def token_to_id(self, t):
            return 120025 if t == f"<\uff5chy_end:{suffix}\uff5c>" else None
    assert stop_ids(Tok(), "hy4") == {120025}
    assert f"<\uff5chy_end:{suffix}\uff5c>" in registry.stop_tokens_of("hy4")


# ------------------------------------------------------------------------------------------------ empty arguments of a history call

EMPTY = ["", "  ", None, Ellipsis]
ITEMS = "{% for m in messages %}{% for c in m.tool_calls or [] %}[{% for k, v in c.function.arguments|items %}{{ k }}{% endfor %}]{% endfor %}{% endfor %}"
JOINED = "{% for m in messages %}{% for c in m.tool_calls or [] %}{{ 'args=' + c.function.arguments }}{% endfor %}{% endfor %}"


@pytest.mark.parametrize("arguments", EMPTY, ids=["empty", "blank", "null", "absent"])
def test_empty_arguments_reach_a_template_as_an_empty_object(arguments):
    assert render_jinja(ITEMS, _history(arguments), TOOLS) == "[]"
    assert render_jinja(JOINED, _history(arguments), TOOLS) == "args={}"           # a template that wants the JSON text


def test_arguments_that_are_there_are_kept():
    assert render_jinja(ITEMS, _history('{"city": "Paris"}'), TOOLS) == "[city]"
    assert render_jinja(ITEMS, _history({"city": "Paris"}), TOOLS) == "[city]"


FAMILIES = {
    "qwen38": lambda: QwenFamily(None, ".", template=(ASSETS / "qwen38-template-effort.jinja").read_text()),
    "ds41": lambda: Ds41Family(),
    "ernie55": lambda: ErnieFamily(),
    "mistral5": lambda: Mistral5Family(None, ""),
}


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("arguments", EMPTY, ids=["empty", "blank", "null", "absent"])
def test_the_server_renders_an_empty_call_as_one_without_arguments(family, arguments):
    app = App(FakeEngine(), ByteTok(), FAMILIES[family](), "m")
    sent = _history(arguments)
    before = json.dumps(sent)
    assert app.render({"messages": sent, "tools": TOOLS}).prompt == app.render({"messages": _history("{}"), "tools": TOOLS}).prompt
    assert json.dumps(sent) == before                                              # the caller's messages are left alone
