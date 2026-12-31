# SPDX-License-Identifier: MIT
"""The prompt prefix survives what an agent changes between turns: tool_choice (none / named / required) and midnight. No weights, no GPU."""
import datetime as dt
import shutil
from pathlib import Path

import pytest

from kyojin_core.chat import base, ds41, ds41_render, mistral5, muse
from kyojin_core.server.structured import BlockMarks, ConstrainedPick, Vocab


def _tool(name):
    return {"type": "function", "function": {"name": name, "description": f"The {name} tool. " + "It reads and writes project files. " * 20,
                                             "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}


TOOLS = [_tool("read_file"), _tool("search"), _tool("terminal")]
MSGS = [{"role": "system", "content": "You are a coding agent. " * 40}, {"role": "user", "content": "Read the file. " * 40},
        {"role": "assistant", "content": "Done.", "reasoning_content": "I read it. " * 20}, {"role": "user", "content": "Summarise."}]
CHOICES = ["none", "required", {"type": "function", "function": {"name": "terminal"}}]


class _NoVision:
    def available(self):
        return False


def _nano(tmp_path):
    f = mistral5.Mistral5Family.__new__(mistral5.Mistral5Family)
    f.defaults, f.vision = {}, None
    return f


def _deepseek(tmp_path):
    f = ds41.Ds41Family.__new__(ds41.Ds41Family)
    f.thinking, f.effort, f.vision = True, ds41_render.DEFAULT_EFFORT, _NoVision()
    return f


def _muse(tmp_path):
    shutil.copy(Path(__file__).parent / "data" / "muse.pack.jinja", tmp_path / "chat_template.jinja")
    return muse.MuseFamily(None, str(tmp_path), defaults={"reasoning_effort": "medium"})


@pytest.mark.parametrize("make", [_nano, _deepseek, _muse])
@pytest.mark.parametrize("choice", CHOICES, ids=["none", "required", "named"])
def test_tool_choice_keeps_the_prompt_prefix(tmp_path, make, choice):
    fam = make(tmp_path)
    auto = fam.render({"messages": MSGS, "tools": TOOLS})
    other = fam.render({"messages": MSGS, "tools": TOOLS, "tool_choice": choice})
    same = next((i for i, (a, b) in enumerate(zip(auto.prompt, other.prompt)) if a != b), min(len(auto.prompt), len(other.prompt)))
    assert same / len(auto.prompt) > 0.95, (same, len(auto.prompt), other.prompt[same - 80:same + 80])
    assert bool(other.block) == (choice == "none") and not auto.block and other.parse_tools == (choice != "none")


def test_muse_blocks_the_call_openers(tmp_path):
    r = _muse(tmp_path).render({"messages": MSGS, "tools": TOOLS, "tool_choice": "none"})
    assert r.block == ("<atem:function_calls", " to=r", " to=sea", " to=t")          # not `s`: `to=self` stays


PIECES = ["a", " to", "=", "r", "self", "ead_file", "<atem:", "function_calls", "[TOOL_CALLS]", "</s>"]


class _Tok:
    def decode(self, ids):
        return "".join("" if PIECES[i] == "[TOOL_CALLS]" else PIECES[i] for i in ids)


def test_block_mask_stops_a_mark_across_tokens_and_keeps_drafts():
    torch = pytest.importorskip("torch")
    g = BlockMarks([8], [" to=r", "<atem:function_calls"], Vocab(_Tok(), len(PIECES), {9}))
    state = g.start()
    for t in (1, 2):                                    # " to", "="
        state = g.advance(state, t)
    assert g.advance(state, 3) is None and g.advance(state, 5) == "" and g.advance(state, 4) == ""
    assert g.advance(g.advance("", 6), 7) is None and g.advance("", 8) is None and g.advance("", 9) == ""
    assert set(g.allowed(state)) == set(range(len(PIECES))) - {3, 8}

    class Sp:
        greedy = True
    pick = ConstrainedPick(g, Sp(), None)
    rows = torch.zeros((4, len(PIECES)))
    rows[:, 8] = 9                                      # the model wants a call on every row
    rows[:, 0] = 1
    assert pick(rows[0]) == 0
    assert pick.verify(rows, [0, 0, 8])[:3] == [0, 0, 0]  # a draft holding the call is refused at its position, the others stand


def test_block_calls_is_not_a_penalty():
    from kyojin_core.server.api import Sampling
    from kyojin_core.server.app import App

    app = App.__new__(App)
    app.encode = lambda text: [8]
    app.constraints = lambda: type("C", (), {"blocking": staticmethod(lambda ids, texts: ("grammar", ids, texts))})
    sp = Sampling()
    app.block_calls(sp, ("[TOOL_CALLS]",))
    assert sp.constraint == ("grammar", [8], []) and not sp.penalized and sp.greedy and not sp.ban


def test_date_is_frozen_per_conversation_across_midnight(tmp_path, monkeypatch):
    fam = _muse(tmp_path)
    day = [dt.datetime(2026, 12, 24, 23, 59)]
    monkeypatch.setattr(base, "_clock", lambda: day[0])
    first = [MSGS[0], MSGS[1]]
    assert "Current date: 2026-12-24." in fam.render({"messages": first}).prompt
    day[0] = dt.datetime(2026, 12, 25, 0, 1)
    assert "Current date: 2026-12-24." in fam.render({"messages": MSGS}).prompt                    # the ongoing conversation
    assert "Current date: 2026-12-25." in fam.render({"messages": first}).prompt                   # a new one with the same opener
    assert "Current date: 2026-12-25." in fam.render({"messages": [{"role": "user", "content": "hello"}]}).prompt
