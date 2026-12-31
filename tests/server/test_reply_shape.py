"""response_format beside thinking and tools (server/structured.ReplyShape) and the quoted think close tag (chat/qwen.Splitter). CPU only, a toy tokenizer."""
import json

import numpy as np
import pytest

from kyojin_core.chat.base import answer_shape, tag_shape
from kyojin_core.chat.qwen import Splitter
from kyojin_core.server.structured import Constraints, constrained_pick

CHARS = list(' \n{}[]:,"\\/-+.0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_<>`|=()\'')
EOS, CALL = 0, 1                                                  # CALL: a special token with text (decode gives it, the vocabulary skips it)


class Tok:
    def __init__(self):
        self.toks = ["<eos>", "<CALL>"] + CHARS + ["</think>", "<think>", "\n\n", '{"', "<tool_call>"]
        self.all_special_ids = [EOS, CALL]

    def decode(self, ids):
        return "".join(self.toks[i] for i in ids)


TOK = Tok()
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


def shape(opens=("<tool_call>",), thinking=True, open_="", block=None):
    c = Constraints(TOK, len(TOK.toks), [EOS])
    j = c.for_request({"type": "json_schema", "json_schema": {"schema": SCHEMA}})
    extra = {CALL: "<CALL>"}
    return c.shaped(j, "</think>", open_, opens, thinking, extra, c.blocking([], block) if block else None), c


def ids(text):
    """longest match"""
    out, i = [], 0
    while i < len(text):
        n, t = max((len(t), k) for k, t in enumerate(TOK.toks) if text.startswith(t, i))
        out, i = out + [t], i + n
    return out


def run(g, toks):
    st = g.m.start()
    for t in toks:
        st = g.advance(st, t)
        if st is None:
            return None
    return st


def test_thinking_is_free_then_the_answer_is_json():
    g, _ = shape()
    think = ids('I will say {not json} <tool_call> ')
    assert run(g, think)[0] == "think"
    row = np.zeros(len(TOK.toks))
    assert g.mask(run(g, think), row) is row                              # nothing masked while thinking
    st = run(g, think + ids('</think>\n\n'))
    assert st[0] == "start" and ids("{")[0] in g.allowed(st) and ids("<tool_call>")[0] in g.allowed(st)
    assert ids("h")[0] not in g.allowed(st) and EOS not in g.allowed(st)
    st = run(g, think + ids('</think>\n\n{"a": 3}'))
    assert st[0] == "json" and EOS in g.json.allowed(st[1])
    assert run(g, ids('</think>hello')) is None


def test_a_tool_call_stays_open_and_split_tags_count():
    g, _ = shape()
    for call in (ids("</think>\n\n<tool_call>"), ids("</think>") + [ids(c)[0] for c in "\n\n<tool_call>"]):
        st = run(g, call + ids("\n<function=f>anything"))
        assert st == ("free",)
    g, _ = shape(opens=("<CALL>",))
    assert run(g, ids("</think>") + [CALL] + ids("x y")) == ("free",)
    assert CALL in g.allowed(run(g, ids("</think>")))


def test_quoted_close_tag_keeps_thinking():
    g, _ = shape()
    for text in ('the `</think>` tag', 'print("</think>")'):
        assert run(g, ids(text))[0] == "think", text
        assert run(g, [ids(c)[0] for c in text])[0] == "think", text
    assert run(g, ids('he said "no"') + ids("</think>") + ids('{"a":1}'))[0] == "json"
    assert run(g, ids('a `') + ids("</think>") + ids("`"))[0] == "think"


def test_no_thinking_tools_only_and_the_self_opened_block():
    g, _ = shape(thinking=False)
    assert run(g, ids("<tool_call>x")) == ("free",) and run(g, ids('{"a":1}'))[0] == "json" and run(g, ids("<think>")) is None
    g, _ = shape(thinking=False, open_="<think>")
    st = run(g, ids("<think>hm"))
    assert st[0] == "think" and run(g, ids('<think>hm</think>\n\n{"a":1}'))[0] == "json"
    assert g.answering().start()[0] == "start"                            # loop guard resume: the close is in the prompt


def test_tool_choice_none_blocks_calls_while_thinking():
    g, _ = shape(opens=(), block=("<tool_call>",))
    assert run(g, ids("x <tool_call>")) is None
    assert run(g, ids("</think><tool_call>")) is None


@pytest.mark.parametrize("draft", [False, True])
def test_pick_and_verify_follow_the_shape(draft):
    """the served pick: rows that prefer the wanted text, plus one illegal token the answer must refuse"""
    g, _ = shape()
    want = ids('ok </think>\n\n{"a":7}') + [EOS]
    bad = ids("h")[0]
    api = __import__("kyojin_core.server.api", fromlist=["Sampling"])
    pk = constrained_pick(g, api.Sampling(), None)

    def row(t, in_answer):
        r = np.zeros(len(TOK.toks), np.float32)
        r[t] = 1.0
        if in_answer:
            r[bad] = 2.0
        return r
    close = want.index(ids("</think>")[0])
    rows = [row(t, i > close and t != EOS) for i, t in enumerate(want)]
    pytest.importorskip("mlx.core")
    import mlx.core as mx
    if not draft:
        assert [pk(mx.array(r)) for r in rows] == want
    else:
        got = pk.verify(mx.array(np.stack(rows)), want[:-1])
        assert got == want


def test_answer_shapes():
    assert tag_shape("x<think>\n", "<think>", ()) == ("</think>", "", (), True)
    assert tag_shape("x", "<think>", ()) == ("</think>", "<think>", (), False)
    assert tag_shape("x<think>\n\n</think>\n\n", "<think>", ()) == ()
    assert tag_shape("x", "plain", ()) == ()
    assert answer_shape(opens=("<tool_call>",)) == ("", "", ("<tool_call>",), False)


def split(text, chunk):
    s, ev = Splitter(True), []
    for i in range(0, len(text), chunk):
        ev += s.feed(text[i:i + chunk])
    ev += s.finish()
    return "".join(t for k, t in ev if k == "reasoning"), "".join(t for k, t in ev if k == "content")


@pytest.mark.parametrize("chunk", [1, 3, 8, 999])
@pytest.mark.parametrize("quoted", ['the `</think>` tag closes it', 'print("</think>") ends', "it is '</think>' here"])
def test_splitter_quoted_close(chunk, quoted):
    assert split(quoted + "\n</think>\n\nDone.", chunk) == (quoted, "Done.")


@pytest.mark.parametrize("chunk", [1, 4, 999])
def test_splitter_real_close_after_a_quote(chunk):
    assert split('say "no"</think>\n\n"yes"', chunk) == ('say "no"', '"yes"')
    assert split('say `x`</think>', chunk) == ("say `x`", "")
