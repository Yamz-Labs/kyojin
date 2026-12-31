# SPDX-License-Identifier: MIT
"""What a coding agent gets when a tool call is cut, long and repetitive, or malformed in its history (real HTTP server and chat families, scripted
engine, one token per byte). A cut `rm -rf /srv/data/tmp-build` closed into valid JSON is `rm -rf /srv/data`, and Claude Code runs it."""
import json
from pathlib import Path

import pytest

from kyojin_core.chat import registry
from kyojin_core.chat.events import leave_cut_call_open
from kyojin_core.chat.mistral5 import Mistral5Parser
from kyojin_core.server import App
from kyojin_core.server.http import whole_characters
from kyojin_core.server.loopguard import CALL_SUSTAIN, ReplyGuard
from tests.server import test_responses_api as T
from tests.server.fakes import ByteTok, FakeEngine

FAMILIES = ["qwen", "glm", "ds41", "ernie55", "muse"]
CALLS = [("Read", {"file_path": "/a", "limit": 3}), ("Bash", {"command": "rm -rf /srv/data/tmp-build"})]
TOOLS = [{"type": "function", "function": {"name": n, "description": "d", "parameters": {"type": "object", "properties": p, "required": list(p)}}}
         for n, p in (("Bash", {"command": {"type": "string"}}), ("Read", {"file_path": {"type": "string"}, "limit": {"type": "integer"}}))]
ANTHROPIC_TOOLS = [{"name": t["function"]["name"], "description": "d", "input_schema": t["function"]["parameters"]} for t in TOOLS]
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
ASK = [{"role": "user", "content": "go"}]


def _family(fid):
    if fid != "muse":
        return T._family(fid)
    template = (Path(__file__).parent / "data" / "muse.pack.jinja").read_text()
    return registry.get_family("muse", tokenizer=None, model_dir="/nonexistent", template=template, defaults={})


def _reply(fid, calls):
    base = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    return T.P.native_reply(_family(fid), list(registry.stop_tokens_of(fid)), base, T.P._call_msg(calls, content=""))


def _app(fid, reply=""):
    a = App(FakeEngine(ctx=1_000_000), ByteTok(), _family(fid), "toy", log=lambda *x: None)
    a.engine.reply = reply.encode()
    return a


def _events(raw):
    return [json.loads(line[6:]) for line in raw.split("\n") if line.startswith("data: ") and line != "data: [DONE]"]


def _chat(s, **body):
    code, raw = s.post("/v1/chat/completions", {"messages": ASK, "tools": TOOLS, **NO_THINK, **body, "stream": True})
    assert code == 200, raw
    calls, finish = {}, None
    for e in _events(raw):
        for c in e.get("choices") or []:
            finish = c["finish_reason"] or finish
            for t in c["delta"].get("tool_calls") or []:
                q = calls.setdefault(t["index"], ["", ""])
                q[0] += t["function"].get("name") or ""
                q[1] += t["function"].get("arguments") or ""
    return finish, [tuple(v) for v in calls.values()]


def _messages(s, **body):
    code, raw = s.post("/v1/messages", {"max_tokens": 100_000, "messages": ASK, "tools": ANTHROPIC_TOOLS, "thinking": {"type": "disabled"}, **body, "stream": True})
    assert code == 200, raw
    calls, finish = {}, None
    for e in _events(raw):
        if e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use":
            calls[e["index"]] = [e["content_block"]["name"], ""]
        elif e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
            calls[e["index"]][1] += e["delta"]["partial_json"]
        elif e["type"] == "message_delta":
            finish = e["delta"]["stop_reason"]
    return finish, [tuple(v) for v in calls.values()]


def _runs(args):
    """the call an agent would run for this argument text ("" is a call without arguments), None when it is not JSON"""
    try:
        return json.loads(args or "{}")
    except ValueError:
        return None


def _cuts(text, step):
    raw = text.encode()
    return [n for n in range(5, len(raw), step) if raw[n] & 0xC0 != 0x80]          # between characters: a byte token splits what a real one does not


@pytest.mark.parametrize("ask,step", [(_chat, 3), (_messages, 7)])
@pytest.mark.parametrize("fid", FAMILIES)
def test_a_cut_call_never_reads_as_a_whole_one(fid, ask, step):
    text = _reply(fid, CALLS)
    with T.Server(_app(fid, text)) as s:
        finish, got = ask(s)
        assert [(n, json.loads(a)) for n, a in got] == CALLS and finish in ("tool_calls", "tool_use")
        for n in _cuts(text, step):
            _, got = ask(s, max_tokens=n)
            for i, (name, args) in enumerate(got):
                assert _runs(args) in (None, CALLS[i][1]), (n, name, args)


@pytest.mark.parametrize("fid", ["qwen", "ds41", "muse"])
def test_a_plain_messages_reply_leaves_the_cut_call_out(fid):
    text = _reply(fid, CALLS)
    n = len(text[:text.index("/tmp-build")].encode())
    with T.Server(_app(fid, text)) as s:
        for limit, want in ((n, CALLS[:1]), (100_000, CALLS)):
            code, raw = s.post("/v1/messages", {"max_tokens": limit, "messages": ASK, "tools": ANTHROPIC_TOOLS, "thinking": {"type": "disabled"}})
            r = json.loads(raw)
            assert code == 200 and [(b["name"], b["input"]) for b in r["content"] if b["type"] == "tool_use"] == want
            assert r["stop_reason"] == ("max_tokens" if limit == n else "tool_use")


@pytest.mark.parametrize("fid", ["qwen", "ds41", "muse"])
def test_a_whole_call_the_model_left_without_its_closing_tags_is_run(fid):
    """the model ends its turn after the last argument: the call is complete. Stopped by max_tokens at the same place, or by itself inside a value or a
    tag, it is not"""
    text = _reply(fid, CALLS)
    raw, start = text.encode(), text.rindex("/tmp-build")
    ends = [n for n in range(len(text[:start].encode()), len(raw)) if raw[n] & 0xC0 != 0x80]
    whole = {}
    with T.Server(_app(fid)) as s:
        for n in ends:
            s.app.engine.reply = raw[:n]
            end, got = _chat(s)
            s.app.engine.reply = raw
            capped_end, capped = _chat(s, max_tokens=n)
            assert _runs(got[-1][1]) in (None, CALLS[-1][1]), (n, got)
            assert capped_end == "length" and (end == "length" or _runs(got[-1][1]) is not None), (n, end, capped_end)
            whole[n] = _runs(got[-1][1]) == CALLS[-1][1], _runs(capped[-1][1]) == CALLS[-1][1]
        first = min(n for n, (own, _) in whole.items() if own)
        value_end = start + len("/tmp-build")
        assert len(text[:value_end].encode()) < first < len(raw)                       # only once the argument's own closing tag is there
        assert not whole[first][1]                                                     # the same text, cut by max_tokens
        s.app.engine.reply = raw[:first]
        code, answer = s.post("/v1/messages", {"max_tokens": 100_000, "messages": ASK, "tools": ANTHROPIC_TOOLS, "thinking": {"type": "disabled"}})
        assert code == 200 and [(b["name"], b["input"]) for b in json.loads(answer)["content"] if b["type"] == "tool_use"] == CALLS
        assert json.loads(answer)["stop_reason"] == "tool_use"
        tools = [{"type": "function", **t["function"]} for t in TOOLS]
        for reply, limit, state, runs in ((raw[:first], 100_000, "completed", 2), (raw, first, "incomplete", 1)):
            s.app.engine.reply = reply
            code, answer = s.post("/v1/responses", {"input": "go", "tools": tools, "reasoning": {"effort": "none"}, **NO_THINK, "max_output_tokens": limit, "stream": True})
            done = [e["item"] for e in _events(answer) if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"]
            assert code == 200 and _events(answer)[-1]["type"] == f"response.{state}"
            assert [(i["name"], json.loads(i["arguments"])) for i in done if i["status"] == "completed"] == CALLS[:runs]


def test_a_tag_begun_after_a_whole_argument_is_a_cut():
    text = _reply("muse", CALLS)
    at = text.index(">", text.rindex("/tmp-build") + len("/tmp-build")) + 1
    with T.Server(_app("muse", text[:at] + "<")) as s:
        assert _runs(_chat(s)[1][-1][1]) is None


def test_only_the_open_call_loses_its_closing_events():
    end = [("tool_args", 1, '"'), ("tool_args", 1, "}"), ("tool_end", 1)]
    assert leave_cut_call_open(end, ['{"a": 1}', '{"b": "x']) == [("tool_end", 1)]
    assert leave_cut_call_open([("tool_args", 0, "{}"), ("tool_end", 0)], [""]) == [("tool_args", 0, "{"), ("tool_end", 0)]
    late = [("tool_start", 1, "id", "Bash", None), ("tool_args", 1, '{"c": "x"}'), ("tool_end", 1)]
    assert leave_cut_call_open(late, ['{"a": 1}']) == [late[0], ("tool_args", 1, "{"), late[2]]
    assert leave_cut_call_open([("content", "x")], ['{"a": 1}']) == [("content", "x")]


@pytest.mark.parametrize("content", ["int a[] = {" + "0, " * 400 + "0};", "| a | b |\n" + "|   |   |\n" * 60, '{"x": 0, "y": 0},\n' * 80])
@pytest.mark.parametrize("fid", FAMILIES)
def test_a_repetitive_file_is_written_whole(fid, content):
    calls = [("Bash", {"command": content})]
    with T.Server(_app(fid, _reply(fid, calls))) as s:
        finish, got = _chat(s)
        assert finish == "tool_calls" and [(n, json.loads(a)) for n, a in got] == calls


def test_a_call_cut_before_its_first_argument_is_not_a_call_without_arguments():
    p = Mistral5Parser()
    seen = p.feed("[TOOL_CALLS]Bash[ARGS]")
    last = p.finish()
    assert p.truncated and not seen and leave_cut_call_open(last, []) == [last[0], ("tool_args", 0, "{"), ("tool_end", 0)]


class _Parser:
    think_mode = "content"


@pytest.mark.parametrize("row", [[5], list(range(300, 340)), list(range(400, 500))])
def test_a_runaway_inside_a_call_still_stops(row):
    g, n = ReplyGuard(_Parser()), 0
    g.observe([1], [("tool_start", 0, "id", "Write", None)], False)
    while n < 4 * CALL_SUSTAIN:
        t = row[n % len(row)]
        n += 1
        if g.observe([t], [("tool_args", 0, f"w{t} ")], False):
            break
    assert CALL_SUSTAIN - 64 <= n <= 2 * CALL_SUSTAIN


def test_the_answer_after_a_call_has_the_same_limit_as_the_call():
    g, n = ReplyGuard(_Parser()), 0
    g.observe([1], [("tool_start", 0, "id", "Write", None)], False)
    while n < 4 * CALL_SUSTAIN:
        n += 1
        if g.observe([7], [("content", "la ")], False):
            break
    assert CALL_SUSTAIN - 64 <= n <= 2 * CALL_SUSTAIN


@pytest.mark.parametrize("args", ['{"command": "ls -', "ls", "3", "", "  ", "[1, 2]"])
@pytest.mark.parametrize("fid", FAMILIES)
def test_a_malformed_call_in_the_history_does_not_refuse_the_conversation(fid, args):
    past = [*ASK, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": args}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "the call could not be parsed"}]
    with T.Server(_app(fid, "ok")) as s:
        code, raw = s.post("/v1/chat/completions", {"messages": past, "tools": TOOLS, **NO_THINK})
        assert code == 200, raw


def test_hollow_recursive_defs_returns_400_without_breaking_other_requests():
    """a recursive $defs entry without structure must fail with 400 at request validation, not mid-decode in the engine thread"""
    hollow = {"type": "object", "properties": {"a": {"$ref": "#/$defs/L"}}, "required": ["a"],
              "$defs": {"L": {"anyOf": [{"$ref": "#/$defs/L"}, {"type": "string"}]}}}
    with T.Server(_app("qwen", "ok")) as s:
        code, raw = s.post("/v1/chat/completions", {"messages": ASK, "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": hollow}}})
        assert code == 400 and "recursive" in raw.lower()
        code2, _ = s.post("/v1/chat/completions", {"messages": ASK})
        assert code2 == 200


# ------------------------------------------------------------------------------------------------ what stays in the history must not end the session
IMAGE = "data:image/png;base64,AAAA"
NOTE = "[image omitted: this server cannot show images to the model]"


def _prompt(s, path, body):
    code, raw = s.post(path, body)
    assert code == 200, raw
    return bytes(s.app.engine.submitted[-1]["ids"]).decode()


@pytest.mark.parametrize("fid", FAMILIES)
def test_an_image_for_a_text_model_is_the_same_note_on_chat_and_messages(fid):
    call = {"id": "c1", "type": "function", "function": {"name": "Read", "arguments": '{"file_path": "/a.png"}'}}
    img = {"type": "image_url", "image_url": {"url": IMAGE}}
    chat = [{"role": "user", "content": [{"type": "text", "text": "look"}, img, "and here"]}, {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": [img]}, {"role": "user", "content": "next"}]
    block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    messages = [{"role": "user", "content": [{"type": "text", "text": "look"}, block, {"type": "text", "text": "and here"}]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "Read", "input": {"file_path": "/a.png"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [block]}, {"type": "text", "text": "next"}]}]
    with T.Server(_app(fid, "ok")) as s:
        got = _prompt(s, "/v1/chat/completions", {"messages": chat, "tools": TOOLS, "reasoning_effort": "none"})
        assert got.count(NOTE) == 2 and f"look\n{NOTE}\nand here" in got and "AAAA" not in got
        assert got == _prompt(s, "/v1/messages", {"max_tokens": 9, "messages": messages, "tools": ANTHROPIC_TOOLS, "thinking": {"type": "disabled"}})
        code, raw = s.post("/v1/chat/completions", {"messages": [{"role": "user", "content": [img, {"type": "input_audio", "input_audio": {}}]}]})
        assert code in (200, 400), raw                                       # another part a family refuses is still its own 400, never a 500


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/completions"])
def test_half_an_emoji_is_repaired_and_whole_ones_are_kept(path):
    text = "cut \ud83d here, whole \U0001f642, half \ude42 and the text \\ud83d"           # json.dumps escapes them all, as a client does
    body = {"input": text} if path.endswith("responses") else {"prompt": text} if path == "/v1/completions" else {"messages": [{"role": "user", "content": text}]}
    with T.Server(_app("qwen", "ok")) as s:
        assert "cut \ufffd here, whole \U0001f642, half \ufffd and the text \\ud83d" in _prompt(s, path, {**body, "max_tokens": 9})


def test_a_body_without_half_characters_is_not_rebuilt():
    body = {"a": "\U0001f642 é", "b": [1.5, None, "\\ud83d"]}
    assert whole_characters(body) is body
    assert whole_characters({"k\ud83d": ["\ud83d\\"]}) == {"k\ufffd": ["\ufffd\\"]}


@pytest.mark.parametrize("fid", FAMILIES)
def test_a_failed_tool_is_told_to_the_model(fid):
    def ask(s, **result):
        past = [*ASK, {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "Bash", "input": {"command": "ls"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", **result}]}]
        return _prompt(s, "/v1/messages", {"max_tokens": 9, "messages": past, "tools": ANTHROPIC_TOOLS, "thinking": {"type": "disabled"}})
    with T.Server(_app(fid, "ok")) as s:
        plain = ask(s, content="exit 2")
        assert plain == ask(s, content="exit 2", is_error=False) == ask(s, content="exit 2", is_error=None) and "tool error" not in plain
        assert ask(s, content="exit 2", is_error=True) == plain.replace("exit 2", "[tool error]\nexit 2")
        blocks = [{"type": "text", "text": "exit 2"}]
        assert ask(s, content=blocks, is_error=True) == plain.replace("exit 2", "[tool error]\nexit 2")
        assert "[tool error]" in ask(s, is_error=True)                       # a tool that failed without a word
