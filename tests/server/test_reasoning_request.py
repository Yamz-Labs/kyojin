"""One reading of a request's reasoning settings, on every route and family: levels fitted to the template, every off switch honoured, the request
over the server defaults. CPU, no model: the templates below refuse what the real Qwen4 and Muse ones refuse."""
import pytest

from kyojin_core.chat import ChatError
from kyojin_core.chat.base import ASSETS
from kyojin_core.chat.ds41_render import chat_options
from kyojin_core.chat.ernie import ErnieFamily
from kyojin_core.chat.glm import GlmFamily
from kyojin_core.chat.mistral5 import Mistral5Family
from kyojin_core.chat.muse import MuseFamily
from kyojin_core.chat.qwen import QwenFamily
from kyojin_core.chat.reasoning import fit_request, reasoning_options
from kyojin_core.server.app import App
from tests.server.fakes import ByteTok, FakeEngine

U = [{"role": "user", "content": "hi"}]
QWEN4 = """{%- set e = reasoning_effort | default(none) -%}{%- set t = enable_thinking | default(none) -%}
{%- if e is not none and e not in ('xhigh', 'high', 'low', 'off') -%}{{ raise_exception('Unexpected reasoning effort ' ~ e) }}{%- endif -%}
{%- if t is false and e is not none and e != 'off' -%}{{ raise_exception('Conflicting thinking settings') }}{%- endif -%}
effort={{ e }} thinking={{ t }}"""
MUSE = """{%- set e = reasoning_effort | default('xhigh', true) -%}{%- if e not in ('low', 'medium', 'high', 'xhigh') -%}{{ raise_exception('Unsupported reasoning_effort: ' ~ e) }}{%- endif -%}
effort={{ e }}"""


def fams(defaults=None):
    return {"qwen4": QwenFamily(None, ".", template=QWEN4, defaults=defaults),
            "qwen38": QwenFamily(None, ".", template=(ASSETS / "qwen38-template-effort.jinja").read_text(), defaults=defaults),
            "muse": MuseFamily(None, ".", template=MUSE, defaults=defaults)}


def app_of(family):
    return App(FakeEngine(), ByteTok(), family, "m")


@pytest.mark.parametrize("family,level,want", [("qwen4", "medium", "effort=low "), ("qwen4", "max", "effort=xhigh "), ("qwen4", "high", "effort=high "),
                                               ("muse", "max", "effort=xhigh"), ("muse", "minimal", "effort=low"), ("muse", "medium", "effort=medium")])
def test_a_level_the_template_lacks_takes_the_nearest(family, level, want):
    app = app_of(fams()[family])
    for body in ({"reasoning_effort": level}, {"reasoning": {"effort": level}}, {"chat_template_kwargs": {"reasoning_effort": level}}):
        assert want in app.render({"messages": U, **body}).prompt, body


def test_qwen38_takes_max():
    app = app_of(fams()["qwen38"])
    assert app.render({"messages": U, "reasoning_effort": "max"}).prompt == app.render({"messages": U, "reasoning_effort": "xhigh"}).prompt


def test_an_unknown_level_is_still_refused():
    with pytest.raises(ChatError):
        app_of(fams()["qwen4"]).render({"messages": U, "reasoning_effort": "banana"})
    body = {"messages": U, "reasoning_effort": 7}
    assert fit_request(fams()["muse"], body) is body


@pytest.mark.parametrize("spelled,name", [("High", "high"), (" low ", "low"), ("MEDIUM", "medium"), ("None", "none")])
def test_a_level_name_is_read_whatever_its_case(spelled, name):
    """check_request lets these through and /v1/messages lowers them: the other routes gave a 400, or a different prompt"""
    for family in fams().values():
        app = app_of(family)
        want = app.render({"messages": U, "reasoning_effort": name})
        for body in ({"reasoning_effort": spelled}, {"reasoning": {"effort": spelled}}, {"chat_template_kwargs": {"reasoning_effort": spelled}}):
            r = app.render({"messages": U, **body})
            assert (r.prompt, r.opts) == (want.prompt, want.opts), body


OFF = [{"thinking": False}, {"thinking": {"type": "disabled"}}, {"enable_thinking": False}, {"reasoning": {"enabled": False}},
       {"reasoning": {"effort": "none"}}, {"reasoning_effort": "none"}, {"chat_template_kwargs": {"thinking": False}}]


@pytest.mark.parametrize("off", OFF)
def test_every_off_switch_is_honoured(off):
    f = fams()
    for name in f:
        app = app_of(f[name])
        r, plain = app.render({"messages": U, **off}), app.render({"messages": U, "enable_thinking": False})
        assert r.prompt == plain.prompt and r.opts == plain.opts, name
    assert "thinking=False" in app_of(f["qwen4"]).render({"messages": U, **off}).prompt
    assert app_of(f["muse"]).render({"messages": U, **off}).opts == {"hide_reasoning": True}
    assert ErnieFamily().template_kwargs({"messages": U, **off}) == {"enable_thinking": False}
    assert Mistral5Family(None, "")._effort(off) == ("low", True)


def test_reasoning_object_sets_the_level():
    assert "effort=low" in app_of(fams()["qwen4"]).render({"messages": U, "reasoning": {"effort": "low"}}).prompt
    assert ErnieFamily().template_kwargs({"reasoning": {"effort": "low"}}) == {"reasoning_effort": "low"}
    assert "effort=None" in app_of(fams()["qwen4"]).render({"messages": U, "reasoning": {"effort": "hyper"}}).prompt      # unknown: ignored, never a 400


@pytest.mark.parametrize("defaults,body,want", [
    ({"reasoning_effort": "high"}, {"enable_thinking": False}, (False, None)),
    ({"enable_thinking": False, "thinking": False}, {"reasoning_effort": "low"}, (None, "low")),
    ({"enable_thinking": False, "thinking": False}, {"thinking": True}, (True, None)),
    ({"enable_thinking": False, "thinking": False}, {}, (False, None)),
    ({"reasoning_effort": "low"}, {}, (None, "low")),
    ({"reasoning_effort": "low"}, {"thinking": True}, (True, "low")),
    ({"reasoning_effort": "none"}, {}, (False, None)),
    ({"reasoning_effort": "none"}, {"reasoning_effort": "low"}, (None, "low")),
    ({"reasoning_effort": "low"}, {"reasoning_effort": "high"}, (None, "high")),
])
def test_the_request_wins_over_the_server_defaults(defaults, body, want):
    assert reasoning_options(body, defaults) == want


@pytest.mark.parametrize("defaults,body", [({"reasoning_effort": "high"}, {"enable_thinking": False}),
                                           ({"enable_thinking": False, "thinking": False}, {"reasoning_effort": "high"})])
def test_no_conflict_400_from_a_server_default(defaults, body):
    app_of(fams(defaults)["qwen4"]).render({"messages": U, **body})


def test_a_requested_level_turns_a_no_thinking_server_on():
    off = {"enable_thinking": False, "thinking": False}
    assert chat_options({"reasoning_effort": "high"}, default_thinking=False).thinking is True
    assert chat_options({}, default_thinking=False).thinking is False
    assert GlmFamily(None, "", defaults=off)._options({"reasoning_effort": "high"}, {}) == (True, "high")
    assert GlmFamily(None, "", defaults=off)._options({}, {})[0] is False
    assert Mistral5Family(None, "", defaults=off)._effort({"reasoning_effort": "high"}) == ("high", False)
    assert Mistral5Family(None, "", defaults=off)._effort({}) == ("low", True)


@pytest.mark.parametrize("route", ["chat", "messages", "responses"])
def test_all_three_routes_render_a_medium_request_on_a_template_without_it(route):
    from kyojin_core.server import anthropic_routes, responses_routes
    app = app_of(fams()["qwen4"])
    body = {"chat": {"messages": U, "reasoning_effort": "medium"},
            "messages": {"max_tokens": 4, "messages": U, "output_config": {"effort": "medium"}},
            "responses": {"input": "hi", "reasoning": {"effort": "medium"}}}[route]
    if route == "messages":
        body = anthropic_routes.chat_body(body, app)
    elif route == "responses":
        body = responses_routes.Request(body, app).chat
    assert "effort=low" in app.render(body).prompt


def test_a_default_level_the_template_lacks_stops_the_start_even_with_no_thinking():
    from kyojin_core.server import chat_defaults
    d = {"reasoning_effort": "medium", "enable_thinking": False, "thinking": False}
    assert "refuses" in chat_defaults.check(fams(d)["qwen4"], d)
    d = {"reasoning_effort": "high", "enable_thinking": False, "thinking": False}
    assert chat_defaults.check(fams(d)["qwen4"], d) is None
