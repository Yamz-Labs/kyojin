"""Thinking off on a model that still thinks: the client's max_tokens counts the answer only, the context stays the hard cap, usage counts every token.
HTTP level, no model: the real App + mistral5 family over the scripted engine of test_mistral5_requests."""
import pytest

pytest.importorskip("tokenizers")

from kyojin_core.server.stream import HiddenThink                                      # noqa: E402
from tests.server.test_mistral5_requests import CHAT, ScriptEngine, _post, srv         # noqa: E402,F401
from tests.server.test_server import call, sse                                         # noqa: E402

OFF = {**CHAT, "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 64}
TEXT = "".join(f"{i} " for i in range(200))                                            # no period: the loop guard stays quiet
THINK = "[THINK]" + TEXT[:300] + "[/THINK]"                                            # far over the limit of 64


def _both(url, body):
    """(content, finish_reason, usage) of the plain and of the streamed reply"""
    code, r = _post(url, body)
    c = r["choices"][0]
    yield c["message"]["content"], c["finish_reason"], r["usage"]
    assert code == 200 and not c["message"].get("reasoning_content")
    code, raw = call(url + "/v1/chat/completions", {**body, "stream": True, "stream_options": {"include_usage": True}})
    chunks = sse(raw)
    ch = [x["choices"][0] for x in chunks if x.get("choices")]
    assert code == 200 and not any(x["delta"].get("reasoning_content") for x in ch)
    yield ("".join(x["delta"].get("content") or "" for x in ch), [x["finish_reason"] for x in ch if x["finish_reason"]][-1],
           [x["usage"] for x in chunks if x.get("usage")][-1])


@pytest.mark.parametrize("stop", [None, ["NEVER IN THE REPLY"]])                       # a stop string holds text back: the boundary must not move
@pytest.mark.parametrize("answer,content,finish", [("It is sunny.", "It is sunny.", "stop"), (TEXT[:64], TEXT[:64], "length"), (TEXT[:200], TEXT[:64], "length")])
def test_the_limit_starts_at_the_answer(srv, stop, answer, content, finish):
    eng, tok, u = srv(THINK + answer + "</s>")
    for got, reason, usage in _both(u, {**OFF, **({"stop": stop} if stop else {})}):
        assert (got, reason) == (content, finish)
        assert usage["completion_tokens"] == 302 + len(content)                        # [THINK], 300 tokens, [/THINK], the answer
    assert eng.submitted[0]["max_new"] is None     # the engine stops at the context only


def test_the_context_is_still_the_cap(srv, monkeypatch):
    plain = ScriptEngine.submit                                                        # the scripted engine, stopping at the room left as every engine does

    def submit(self, ids, *, max_new=None, **kw):
        room = self.ctx - len(ids) - 1
        return plain(self, ids, max_new=room if max_new is None else min(max_new, room), **kw)
    monkeypatch.setattr(ScriptEngine, "submit", submit)
    eng, tok, u = srv(THINK + "It is sunny.</s>", ctx=200)
    for got, reason, usage in _both(u, OFF):
        assert (got, reason) == ("", "length")
        assert usage["prompt_tokens"] + usage["completion_tokens"] == eng.ctx - 1


def test_a_reply_without_a_think_block_is_limited(srv):
    eng, tok, u = srv(TEXT[:200] + "</s>")
    for got, reason, usage in _both(u, OFF):
        assert (got, reason, usage["completion_tokens"]) == (TEXT[:64], "length", 64)


def test_thinking_on_counts_the_thinking(srv):
    eng, tok, u = srv(THINK + "It is sunny.</s>")
    code, r = _post(u, {**CHAT, "max_tokens": 64})
    c = r["choices"][0]
    assert c["finish_reason"] == "length" and not c["message"]["content"] and r["usage"]["completion_tokens"] == 64
    assert eng.submitted[0]["max_new"] == 64


def test_tags_split_over_tokens():
    h = HiddenThink(("<think>", "</think>"), True, 2)                                  # the prompt ends inside the block
    assert [h.full(t) for t in ("x", "</thi", "nk>", "a", "b")] == [False, False, False, False, True]
