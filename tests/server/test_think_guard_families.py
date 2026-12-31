"""The thinking-loop guard watches every family that thinks, and a forced-shut block opens the answer in the family's own format. CPU, no model."""
import json
import threading

import pytest

from kyojin_core.chat.base import think_close
from kyojin_core.chat.events import ParserBase
from kyojin_core.chat.harmony import HarmonyFamily, HarmonyParser
from kyojin_core.chat.inkling2 import Inkling2Family, Inkling2Parser
from kyojin_core.chat.mistral5 import Mistral5Family, Mistral5Parser
from kyojin_core.chat.muse import MuseFamily, MuseParser
from kyojin_core.server import loopguard as LG
from kyojin_core.server.app import App
from kyojin_core.server.http import make_server
from tests.server.fakes import ByteTok, FakeEngine
from tests.server.test_server import call, sse

LOOP = "I keep checking the very same sum once more.\n" * 400                       # 18K chars: far past the 4000 the guard waits for
MUSE_T = "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor %}<|start|>assistant"


@pytest.mark.parametrize("parser,opening", [
    (lambda: MuseParser(), " to=self<|message|>abc"),
    (lambda: Mistral5Parser(), "[THINK]abc"),
    (lambda: HarmonyParser(None, False), "<|channel|>analysis<|message|>abc"),
    (lambda: Inkling2Parser(), "<|message_model|><|content_thinking|>abc"),
], ids=["muse", "mistral5", "harmony", "inkling2"])
def test_think_mode_is_exposed_and_the_guard_is_armed(parser, opening):
    p = parser()
    assert p.think_mode == "content" and LG.ReplyGuard(p).think_on
    p.feed(opening)
    assert p.think_mode == "reasoning" and LG.in_think(p)


def test_any_parser_with_a_mode_is_watched_and_one_without_is_not():
    class Newer(ParserBase):
        mode = "reasoning"
    assert Newer().think_mode == "reasoning" and ParserBase().think_mode is None


def test_mistral5_names_its_call_block():
    p = Mistral5Parser([{"function": {"name": "f"}}])
    p.feed("[TOOL_CALLS]f[ARGS]{")
    assert p.think_mode == "tool"


def test_close_text_opens_the_answer():
    assert think_close(MuseFamily) == "<|eom|><|start|>assistant to=user<|message|>"
    assert think_close(Mistral5Family) == "[/THINK]"
    for family, parser, think in ((MuseFamily, MuseParser(), " to=self<|message|>abc"), (HarmonyFamily, HarmonyParser(None, False), "<|channel|>analysis<|message|>abc"),
                                  (Inkling2Family, Inkling2Parser(), "<|message_model|><|content_thinking|>abc")):
        parser.feed(think)
        ev = parser.feed(think_close(family) + "Four.") + parser.finish()
        assert "".join(e[1] for e in ev if e[0] == "content") == "Four.", family.name


class _LoopThenAnswer(FakeEngine):
    """the first draw thinks in circles; the resumed one answers"""

    def __init__(self, first, then, **kw):
        super().__init__(**kw)
        self.first, self.then = first.encode(), then.encode()

    def submit(self, ids, **kw):
        self.reply = self.then if self.submitted else self.first
        return super().submit(ids, **kw)


@pytest.mark.parametrize("stream", [False, True])
def test_http_muse_looping_thought_is_shut_and_answered(stream):
    eng = _LoopThenAnswer(" to=self<|message|>" + LOOP, "It is four.", ctx=32768, delay=0.0002)
    app = App(eng, ByteTok(), MuseFamily(None, ".", template=MUSE_T), "muse", defaults={"temperature": 0.0}, stop_ids={0})
    logged = []
    app.log = logged.append
    s = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        st, raw = call(f"http://127.0.0.1:{s.server_address[1]}/v1/chat/completions", {"messages": [{"role": "user", "content": "2+2?"}], "stream": stream})
    finally:
        s.shutdown()
        s.server_close()
    assert st == 200, raw
    if stream:
        content = "".join(c["choices"][0]["delta"].get("content") or "" for c in sse(raw) if c["choices"])
    else:
        content = json.loads(raw)["choices"][0]["message"]["content"]
    assert content == "It is four." and len(eng.submitted) == 2
    resumed = bytes(eng.submitted[1]["ids"]).decode()
    assert resumed.endswith("<|eom|><|start|>assistant to=user<|message|>")
    assert any("loop guard: loop" in line and "exact" in line for line in logged), logged     # the rule cut it, not the engine's stop token


@pytest.mark.parametrize("stream", [False, True])
def test_http_an_answer_held_back_for_a_stop_string_is_not_read_as_an_open_thought(stream):
    """the close tag can still sit in the stop-string hold-back when the engine ends the turn: resuming would say the answer twice"""
    from kyojin_core.chat.qwen import QwenFamily
    eng = FakeEngine(ctx=4096, reply="hm</think>It is four.")
    app = App(eng, ByteTok(), QwenFamily(None, ".", template="{% for m in messages %}{{ m.content }}{% endfor %}<think>"), "q",
              defaults={"temperature": 0.0}, stop_ids={0})
    s = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        st, raw = call(f"http://127.0.0.1:{s.server_address[1]}/v1/chat/completions",
                       {"messages": [{"role": "user", "content": "2+2?"}], "stream": stream, "stop": ["NEVER IN THE REPLY"]})
    finally:
        s.shutdown()
        s.server_close()
    assert st == 200, raw
    if stream:
        content = "".join(c["choices"][0]["delta"].get("content") or "" for c in sse(raw) if c["choices"])
    else:
        content = json.loads(raw)["choices"][0]["message"]["content"]
    assert content == "It is four." and len(eng.submitted) == 1
