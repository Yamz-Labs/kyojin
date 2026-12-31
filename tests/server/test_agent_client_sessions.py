# SPDX-License-Identifier: MIT
"""What long coding-agent sessions send over HTTP (CPU, no weights): the overflow answer their clients recognize, system messages in the middle of a
conversation, deferred tools and tool references, count_tokens, effort levels, images and documents, on every chat family that builds without a pack."""
import functools
import importlib.util
import json
import pathlib
import threading
from types import SimpleNamespace

import pytest

from kyojin_core.chat import ChatError, registry
from kyojin_core.server import App, SessionRefused, make_server
from kyojin_core.server import anthropic_routes as AR
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily
from tests.server.test_server import call

ROOT = pathlib.Path(__file__).resolve().parents[2]
ASSETS = ROOT / "kyojin_core" / "chat" / "assets"
spec = importlib.util.spec_from_file_location("agentic_chat_parity", ROOT / "tools" / "agentic_chat_parity.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

# a template that takes one system message (the first), then user / assistant in turn, and knows three effort levels
STRICT = """{%- set ns = namespace(want='user') %}{%- for m in messages %}
{%- if m.role == 'system' %}{%- if not loop.first %}{{ raise_exception('system must be first') }}{%- endif %}{{ '<s>' + m.content + '</s>' }}{%- if tools %}{{ '<t>' + tools|tojson + '</t>' }}{%- endif %}
{%- elif m.role == 'tool' %}{{ '<r>' + m.content + '</r>' }}
{%- else %}{%- if m.role != ns.want %}{{ raise_exception('roles must alternate') }}{%- endif %}{%- set ns.want = 'assistant' if m.role == 'user' else ('assistant' if m.tool_calls else 'user') %}{{ '<' + m.role + '>' + m.content + (m.tool_calls|tojson if m.tool_calls else '') + '</e>' }}
{%- endif %}{%- endfor %}{%- if reasoning_effort is defined and reasoning_effort not in ('low', 'medium') %}{{ raise_exception('unknown effort') }}{%- endif %}{%- if add_generation_prompt %}{{ '<assistant>' }}{%- endif %}"""


@functools.lru_cache(None)
def _template(fid):
    return {"qwen": lambda: (ASSETS / "qwen38-template-effort.jinja").read_text(),
            "muse": lambda: (ROOT / "tests" / "server" / "data" / "muse.pack.jinja").read_text(),
            "inkling2": lambda: (ROOT / "tests" / "fixtures" / "inkling2" / "chat_template.jinja").read_text(),
            "hy4": lambda: json.loads((ROOT / "tests" / "contract" / "data" / "hy4_chat_oracle.json").read_text())["template"],
            "jinja": lambda: STRICT}.get(fid, lambda: None)()


FAMILIES = ("ds41", "ernie55", "glm", "hy4", "inkling2", "jinja", "mistral5", "muse", "qwen")
TYPED = ("ds41", "ernie55", "glm", "qwen")                      # families whose native call text the parity tool can write


def family(fid):
    return registry.get_family(fid, tokenizer=None, model_dir="/nonexistent", template=_template(fid), defaults={})


def app_of(fam, **kw):
    return App(FakeEngine(ctx=kw.pop("ctx", 1 << 20), **kw), ByteTok(), fam, "m", defaults={"temperature": 0.0}, stop_ids={0}, log=lambda *a: None)


@pytest.fixture
def serve():
    made = []

    def build(app):
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append(s)
        return f"http://127.0.0.1:{s.server_address[1]}"
    yield build
    for s in made:
        s.shutdown()
        s.server_close()


def tool(name, props=None, **kw):
    return {"name": name, "description": f"about {name}", "input_schema": {"type": "object", "properties": props or {"q": {"type": "string"}}}, **kw}


LATE_PROPS = {"cron": {"type": "string"}, "n": {"type": "integer"}, "recurring": {"type": "boolean"}, "tag": {"type": "string"}}
TOOLS = [tool("Read"), tool("ToolSearch"), tool("CronCreate", LATE_PROPS, defer_loading=True), tool("Hidden", {"zz_secret": {"type": "string"}}, defer_loading=True)]


def text(t):
    return {"type": "text", "text": t}


def user(*blocks):
    return {"role": "user", "content": [text(b) if isinstance(b, str) else b for b in blocks]}


def use(i, name, **inp):
    return {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": inp}


def result(i, content):
    return {"type": "tool_result", "tool_use_id": f"toolu_{i}", "content": content}


def req(messages, **kw):
    return {"model": "m", "max_tokens": 64, "system": [text("Be brief.")], "tools": TOOLS, "messages": messages, **kw}


def prompt_of(app, body):
    return app.render(AR.chat_body(body, app), resume=True)


# ------------------------------------------------------------------------------------------------ errors
OVER = {"/v1/messages": ({"max_tokens": 5, "messages": [{"role": "user", "content": "x" * 300}]},
                         lambda n, m: {"type": "error", "error": {"type": "invalid_request_error", "message": f"prompt is too long: {n} tokens > {m} maximum"}}),
        "/v1/chat/completions": ({"messages": [{"role": "user", "content": "x" * 300}]},
                                 lambda n, m: {"error": {"message": f"This model's maximum context length is {m} tokens. However, your messages resulted in {n} tokens. "
                                                                    "Please reduce the length of the messages.",
                                                         "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}})}


@pytest.mark.parametrize("where", ["http", "engine"])
@pytest.mark.parametrize("path", sorted(OVER))
def test_overflow_has_the_words_and_shape_of_each_api(serve, path, where):
    from kyojin_core.server.api import ContextOverflow
    app = app_of(FakeFamily(), ctx=256)
    n = 303                                                            # 300 characters + "\nA:"
    if where == "engine":                                              # the HTTP check let it through (an engine whose window is smaller): same answer
        eng = app.engine
        eng.ctx = 0
        eng.submit = lambda ids, **kw: (_ for _ in ()).throw(ContextOverflow(len(ids), 256))
    body, want = OVER[path]
    for stream in (False, True):
        code, raw = call(serve(app) + path, {**body, "stream": stream})
        assert code == 400 and json.loads(raw) == want(n, 256)


def test_the_engine_check_raises_the_same_exception():
    from kyojin_core.server.api import ContextOverflow
    from kyojin_core.server.engine import Engine
    with pytest.raises(ContextOverflow) as e:
        Engine.submit(SimpleNamespace(ctx=4, vision_ok=False), [1] * 5)
    assert (e.value.n_tokens, e.value.ctx) == (5, 4) and isinstance(e.value, ValueError)


def test_overflow_of_a_raw_prompt_names_the_prompt(serve):
    url = serve(app_of(FakeFamily(), ctx=256))
    err = json.loads(call(url + "/v1/completions", {"prompt": "x" * 300})[1])["error"]
    assert err["code"] == "context_length_exceeded" and err["param"] == "prompt" and "maximum context length is 256 tokens" in err["message"]
    err = json.loads(call(url + "/completion", {"prompt": "x" * 300})[1])["error"]
    assert err["type"] == "exceed_context_size_error" and (err["n_prompt_tokens"], err["n_ctx"]) == (300, 256)


def test_errors_on_the_messages_route_have_its_shape(serve):
    app = app_of(FakeFamily())
    url = serve(app)
    hi = {"max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}

    def got(path, body):
        code, raw = call(url + path, body)
        d = json.loads(raw)
        assert set(d) == {"type", "error"} and d["type"] == "error" and d["error"]["message"]
        return code, d["error"]["type"]
    assert got("/v1/messages", {"messages": hi["messages"]}) == (400, "invalid_request_error")
    assert got("/v1/messages?beta=true", {"max_tokens": 5}) == (400, "invalid_request_error")
    assert got("/v1/messages/nothing", hi) == (404, "not_found_error")
    for exc, want in ((SessionRefused("busy"), (503, "overloaded_error")), (RuntimeError("boom"), (500, "api_error"))):
        app.engine.submit = lambda *a, _e=exc, **k: (_ for _ in ()).throw(_e)
        assert got("/v1/messages", hi) == want
    assert json.loads(call(url + "/v1/chat/completions", {"messages": []})[1]).keys() == {"error"}       # the OpenAI routes keep theirs


def test_an_error_in_an_open_stream_is_an_error_event(serve):
    app = app_of(FakeFamily())
    app.engine._run = lambda h, n, limit: h.events.put(("done", "error", {"prompt_tokens": n, "completion_tokens": 0, "cached_tokens": 0, "queue_s": 0, "ttft_s": 0, "total_s": 0}))
    raw = call(serve(app) + "/v1/messages", {"max_tokens": 5, "stream": True, "messages": [{"role": "user", "content": "hi"}]})[1].decode()
    last = raw.strip().split("\n\n")[-1].split("\n")
    assert last[0] == "event: error" and json.loads(last[1][6:]) == {"type": "error", "error": {"type": "api_error", "message": "engine error"}}
    assert "[DONE]" not in raw


# ------------------------------------------------------------------------------------------------ system messages, deferred tools, prefix
def session():
    """the growing `messages` of one agent session: one list per request"""
    think = {"type": "thinking", "thinking": "let me see", "signature": ""}
    m = [user("Hello there."), {"role": "system", "content": "NOTE-ONE CronCreate can be loaded."}]
    out = [list(m)]
    m += [{"role": "assistant", "content": [think, text("Loading."), use(1, "ToolSearch", q="select:CronCreate")]},
          user(result(1, [{"type": "tool_reference", "tool_name": "CronCreate"}]))]
    out.append(list(m))
    m += [{"role": "assistant", "content": [think, use(2, "CronCreate", cron="1 2 3", n=4, recurring=False)]}, user(result(2, "scheduled")), {"role": "system", "content": [text("NOTE-TWO")]}]
    out.append(list(m))
    m += [{"role": "assistant", "content": [use(3, "Read", q="a"), use(4, "Read", q="b")]}, user(result(3, "AAA"), result(4, [text("BBB")]))]
    out.append(list(m))
    return out


@pytest.mark.parametrize("fid", FAMILIES)
def test_every_turn_continues_the_prompt_of_the_turn_before(fid):
    app, before = app_of(family(fid)), ""
    for k, msgs in enumerate(session()):
        r = prompt_of(app, req(msgs))
        assert r.prompt.startswith(before) and len(r.prompt) > len(before), f"request {k + 1} re-reads the conversation"
        before = max(r.cut_texts, key=len)                             # the conversation without the generation header
        assert "NOTE-ONE" in before and ("NOTE-TWO" in before) == (k >= 2)


@pytest.mark.parametrize("fid", FAMILIES)
def test_a_system_message_is_accepted_wherever_it_stands(fid):
    app = app_of(family(fid))
    s, u, a = {"role": "system", "content": "NOTE-X"}, user("question"), {"role": "assistant", "content": "answer"}
    called = [u, {"role": "assistant", "content": [use(1, "Read", q="a")]}]
    for msgs in ([s, u], [u, s], [u, s, s], [u, a, s], [u, a, s, u], [u, a, s, a, u], [*called, user(result(1, "r")), s], [*called, s, user(result(1, "r"))]):
        r = prompt_of(app, req(msgs))
        assert r.prompt.count("NOTE-X") == msgs.count(s)
        assert r.prompt.index("NOTE-X") > r.prompt.index("Be brief.")


def test_a_system_message_goes_in_the_turn_it_follows():
    msgs = AR.chat_body(req([user("hi"), {"role": "system", "content": "A"}, {"role": "assistant", "content": [use(1, "Read", q="a")]}, user(result(1, "r")),
                             {"role": "system", "content": "<system-reminder>\nB\n</system-reminder>"}]))["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool"]
    assert msgs[1]["content"] == "hi\n\n<system-reminder>\nA\n</system-reminder>"
    assert msgs[3]["content"] == "r\n\n<system-reminder>\nB\n</system-reminder>"
    first = AR.chat_body(req([{"role": "system", "content": "S"}, user("hi")]))["messages"]
    assert first == [{"role": "system", "content": "Be brief.\n\nS"}, {"role": "user", "content": "hi"}]


@pytest.mark.parametrize("fid", FAMILIES)
def test_a_deferred_schema_enters_the_prompt_with_its_reference(fid):
    app, turns = app_of(family(fid)), session()
    first, second = prompt_of(app, req(turns[0])).prompt, prompt_of(app, req(turns[1])).prompt
    assert "about Read" in first and "about CronCreate" not in first and "about Hidden" not in first
    assert second.count("about CronCreate") == 1 and "recurring" in second and "zz_secret" not in second
    assert second.index("about CronCreate") > second.index("Loading.")                 # in the tool result, not in the tools block at the head


@pytest.mark.parametrize("fid", TYPED)
def test_a_call_of_a_loaded_tool_is_typed_by_its_schema(fid):
    fam = family(fid)
    app = app_of(fam)
    args = {"cron": "1 2 3", "n": 4, "recurring": False, "tag": "12"}                   # "12" is a string of the schema: it must not become a number
    r = prompt_of(app, req(session()[1]))
    reply = P.native_reply(fam, list(registry.stop_tokens_of(fid)), [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}], P._call_msg([("CronCreate", args)]))
    if r.thinking_first and "</think>" not in reply:
        reply = "ok\n</think>\n\n" + reply
    p = fam.parser(r)
    calls = P._calls_of(p.feed(reply) + p.finish())
    assert [(c[0], json.loads(c[1]) if isinstance(c[1], str) else c[1]) for c in calls] == [("CronCreate", args)]


def test_deferred_tools_that_cannot_be_loaded_are_given_at_once():
    def names(**kw):
        out = AR.chat_body(req([user("hi")], **kw))
        return [t["function"]["name"] for t in out.get("tools") or []], out.get("tool_choice")
    assert names() == (["Read", "ToolSearch"], None)
    assert names(tool_choice={"type": "tool", "name": "CronCreate"})[0] == ["Read", "ToolSearch", "CronCreate"]
    assert names(tools=[TOOLS[2]])[0] == ["CronCreate"]                                # nothing else could load it
    assert names(tools=[{"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}, TOOLS[0], TOOLS[2]])[0] == ["Read", "CronCreate"]    # a search the API runs
    unknown = AR.chat_body(req([user("hi"), {"role": "assistant", "content": [use(1, "ToolSearch", q="x")]}, user(result(1, [{"type": "tool_reference", "tool_name": "Gone"}]))]))
    assert "Gone" in unknown["messages"][-1]["content"]


# ------------------------------------------------------------------------------------------------ count_tokens
@pytest.mark.parametrize("fid", FAMILIES)
def test_count_tokens_is_what_a_real_request_reads(serve, fid):
    app = app_of(family(fid))
    url = serve(app)
    for msgs in session()[:2]:
        body = {**req(msgs), "output_config": {"effort": "high"}}
        app.engine.submitted.clear()
        code, raw = call(url + "/v1/messages/count_tokens?beta=true", {k: v for k, v in body.items() if k != "max_tokens"})
        assert code == 200 and app.engine.submitted == []
        assert call(url + "/v1/messages", body)[0] == 200
        assert json.loads(raw) == {"input_tokens": len(app.engine.submitted[0]["ids"])}


def test_count_tokens_counts_past_the_window_and_refuses_in_shape(serve):
    url = serve(app_of(FakeFamily(), ctx=64))
    code, raw = call(url + "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "x" * 300}]})
    assert code == 200 and json.loads(raw) == {"input_tokens": 303}
    code, raw = call(url + "/v1/messages/count_tokens", {"messages": []})
    assert code == 400 and json.loads(raw)["type"] == "error"


# ------------------------------------------------------------------------------------------------ effort
@pytest.mark.parametrize("fid", FAMILIES)
def test_no_effort_level_is_refused(fid):
    app = app_of(family(fid))
    plain = prompt_of(app, req([user("hi")])).prompt
    for level in ("minimal", "low", "medium", "high", "xhigh", "max"):
        body = AR.chat_body(req([user("hi")], output_config={"effort": level}, thinking={"type": "adaptive"}), app)
        assert body["reasoning_effort"]
        app.render(body)
    for odd in ("hyper", "", 7, None, {"a": 1}):                       # a level of a later client: the server's own default
        assert prompt_of(app, req([user("hi")], output_config={"effort": odd})).prompt == plain
    prompt_of(app, req([user("hi")], output_config="high", thinking="yes"))


def test_the_nearest_level_a_template_takes():
    def level(fid, effort, **kw):
        return AR.chat_body(req([user("hi")], output_config={"effort": effort}, **kw), app_of(family(fid))).get("reasoning_effort")
    assert [level("jinja", e) for e in ("low", "medium", "high", "max")] == ["low", "medium", "medium", "medium"]
    assert [level("ernie55", e) for e in ("low", "xhigh", "max")] == ["low", "high", "high"]
    assert [level("qwen", e) for e in ("low", "medium", "max")] == ["low", "medium", "xhigh"]
    assert [level("ds41", e) for e in ("low", "xhigh", "max")] == ["low", "xhigh", "max"]
    assert level("qwen", "high", thinking={"type": "disabled"}) == "none"
    assert level("qwen", "low", thinking={"type": "enabled", "budget_tokens": 30000}) == "low"                 # the named level wins over the budget
    app = app_of(family("ds41"))
    assert len({prompt_of(app, req([user("hi")], output_config={"effort": e})).prompt for e in ("low", "medium", "high", "max")}) == 4


# ------------------------------------------------------------------------------------------------ images, documents, blocks of later versions
class Eyes:
    """family.vision of a server that sees: one placeholder per image, nothing decoded"""
    marker_ids = ()

    def available(self):
        return True

    def plan(self, rec):
        return rec

    def expand(self, ids, plans, whole=True):
        return ids, plans

    def real_ids(self, ids):
        return ids


def image(data="aW1n"):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def tool_turn(*blocks):
    return [user("look"), {"role": "assistant", "content": [use(1, "Read", q="a.png")]}, user(result(1, list(blocks)))]


@pytest.mark.parametrize("fid", FAMILIES)
def test_an_image_in_a_tool_result_reaches_the_model_or_says_so(fid):
    fam = family(fid)
    app = app_of(fam)
    blind = prompt_of(app, req(tool_turn(text("shot:"), image())))
    assert not blind.images and "[image omitted" in blind.prompt and "shot:" in blind.prompt and "aW1n" not in blind.prompt
    assert "[image omitted" in prompt_of(app, req([user("see", image())])).prompt
    if fid in ("hy4", "ernie55", "jinja"):                             # text only families, and a template with no place for an image
        return
    fam.vision = Eyes()
    r = prompt_of(app_of(fam), req(tool_turn(text("shot:"), image("b25l"), image("dHdv"))))
    assert [json.dumps(i).count("b25l") + 2 * json.dumps(i).count("dHdv") for i in r.images] == [1, 2] and "omitted" not in r.prompt
    one = prompt_of(app_of(fam), req(tool_turn(text("shot:"), image("b25l"))))
    assert len(r.prompt) > len(one.prompt)                             # one placeholder each


def test_a_template_without_images_in_tool_results_gets_them_in_the_user_turn():
    fam = registry.get_family("qwen", tokenizer=None, model_dir="/nonexistent", defaults={}, template=(
        "{% for m in messages %}<{{ m.role }}>{% if m.content is string %}{{ m.content }}{% elif m.role == 'user' %}{% for p in m.content %}{{ '<IMG>' if p.type == 'image' else p.text }}"
        "{% endfor %}{% else %}?{% endif %}{% endfor %}"))
    fam.vision = Eyes()
    r = prompt_of(app_of(fam), req(tool_turn(text("shot:"), image())))
    assert len(r.images) == 1 and r.prompt.count("<IMG>") == 1 and "?" not in r.prompt and r.prompt.index("shot:") < r.prompt.index("<IMG>")


def test_an_image_that_is_not_inline_is_a_note():
    app = app_of(family("qwen"))
    app.family.vision = Eyes()
    r = prompt_of(app, req([user("see", {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}, {"type": "image"})]))
    assert not r.images and r.prompt.count("[image omitted") == 2


def test_documents_are_read_or_named():
    def said(*blocks):
        return AR.chat_body(req([user(*blocks)]))["messages"][-1]["content"]
    pdf = {"type": "document", "title": "plan.pdf", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="}}
    assert "plan.pdf" in said("read", pdf) and "omitted" in said("read", pdf) and "JVBERi0=" not in said("read", pdf)
    assert "HELLO" in said({"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "HELLO"}})
    assert "SGVsbG8" not in said({"type": "document", "source": {"type": "base64", "media_type": "text/plain", "data": "SGVsbG8="}}) and \
        "Hello" in said({"type": "document", "source": {"type": "base64", "media_type": "text/plain", "data": "SGVsbG8="}})
    assert "INNER" in said({"type": "document", "source": {"type": "content", "content": [text("INNER")]}})
    msgs = AR.chat_body(req(tool_turn(pdf)))["messages"]
    assert msgs[-1]["role"] == "tool" and "plan.pdf" in msgs[-1]["content"]


def test_what_a_later_client_adds_is_not_refused(serve):
    app = app_of(family("qwen"))
    body = req([user("hi", {"type": "hologram", "beam": 1}, {"type": "search_result", "title": "T", "source": "http://s", "content": [text("FOUND")]}),
                {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "x"}, {"type": "server_tool_use", "id": "a", "name": "web_search", "input": {}}, text("ok")], "mood": 1},
                user({"type": "novel", "text": "PLAIN"}, result(9, [{"type": "novel_result", "content": "NESTED"}, 5])), {"role": "user", "content": None}],
               tools=[*TOOLS, {"type": "web_search_20250305", "name": "web_search"}, {"type": "mcp_toolset", "mcp_server_name": "x"}, {"type": "bash_20250124", "name": "bash"}],
               tool_choice={"type": "novel"}, context_management={"edits": []}, speed="fast", output_config={"effort": "beyond"}, thinking={"type": "novel"})
    code, raw = call(serve(app) + "/v1/messages", body)
    assert code == 200, raw
    p = bytes(app.engine.submitted[0]["ids"]).decode()
    assert "[hologram" in p and all(w in p for w in ("FOUND", "PLAIN", "NESTED", '"bash"')) and "web_search" not in p


def test_malformed_requests_are_still_refused():
    for bad in ({"messages": "x"}, {"messages": [{"role": "robot", "content": "x"}]}, {"messages": [user("x")], "max_tokens": 0}, {"messages": [user("x")], "tools": "x"},
                {"messages": [{"role": "user", "content": 5}]}, {"messages": [user("x")], "tools": [{"description": "no name"}]}):
        with pytest.raises(ChatError):
            AR.chat_body({"max_tokens": 5, **bad})


@pytest.mark.parametrize("quiet", [False, True])
def test_a_stream_holds_only_the_events_of_its_api(serve, monkeypatch, quiet):
    """The progressive timings of the chat route never enter a Messages stream; text the parser holds back becomes a ping."""
    import http.client
    import urllib.parse
    from kyojin_core.server import http as H
    monkeypatch.setattr(H, "TIMINGS_PERIOD_S", 0.0)
    monkeypatch.setattr(H, "live_timings", lambda s, now: {"predicted_n": 1})
    monkeypatch.setattr(AR, "ALIVE_S", 0.0, raising=False)
    fam = FakeFamily()
    if quiet:                                                          # the parser says nothing until the end
        make = fam.parser

        def parser(rendered):
            p = make(rendered)
            p.push = lambda *a, **k: []
            return p
        fam.parser = parser
    url = urllib.parse.urlsplit(serve(app_of(fam, reply="hello there")))
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=20)
    c.request("POST", "/v1/messages", json.dumps({"max_tokens": 50, "stream": True, "messages": [{"role": "user", "content": "hi"}]}), {"Content-Type": "application/json"})
    frames = [f for f in c.getresponse().read().decode().split("\n\n") if f and not f.startswith(":")]
    c.close()
    kinds = []
    for f in frames:
        head, data = f.split("\n", 1)
        assert head.startswith("event: "), f
        assert json.loads(data.removeprefix("data: "))["type"] == head.removeprefix("event: ")
        kinds.append(head.removeprefix("event: "))
    assert kinds[0] == "message_start" and kinds[-1] == "message_stop"
    assert ("ping" in kinds) is quiet or not quiet
