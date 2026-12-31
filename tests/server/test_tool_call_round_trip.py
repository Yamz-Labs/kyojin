"""Tool-call round trip of every chat family that builds without a pack (CPU, no weights): the reply text a model writes for an assistant tool call
is taken from the family's own template (tools/agentic_chat_parity.native_reply), then parsed back by the family's stream parser. The parsed calls
must equal the rendered ones (names, argument JSON incl. nested objects / arrays / unicode / quotes / newlines), whatever the chunking, and a reply
cut at any character must never raise. Same check as the V1 parity tool, V2 side only, so it runs in CI."""
import importlib.util
import json
import pathlib
import random

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("agentic_chat_parity", ROOT / "tools" / "agentic_chat_parity.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

from kyojin_core.chat import registry  # noqa: E402

ASSETS = ROOT / "kyojin_core" / "chat" / "assets"
# family id -> bundled template (None: the family renders without one)
BUILDABLE = {"ds41": None, "glm": None, "ernie55": None, "qwen": ASSETS / "qwen38-template-effort.jinja"}
MODES = {"think_on": {"chat_template_kwargs": {"enable_thinking": True, "thinking": True}},
         "think_off": {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}}
BASE = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Do it."}]


def _family(fid):
    tpl = BUILDABLE[fid]
    return registry.get_family(fid, tokenizer=None, model_dir="/nonexistent", template=tpl.read_text() if tpl else None, defaults={})


def _reply(fam, body, calls, content):
    stops = list(registry.stop_tokens_of(fam_id_of(fam)))
    text = P.native_reply(fam, stops, BASE, P._call_msg(calls, content=content))
    assert text is not None, "the template shows no assistant tool call"
    r = fam.render(json.loads(json.dumps(body)))
    if r.thinking_first and "</think>" not in text:                        # the template keeps no think block of a past turn: the model writes one
        text = "Let me use the tool.\n</think>\n\n" + text
    return r, text


def fam_id_of(fam):
    return next(fid for fid in BUILDABLE if isinstance(fam, type(_family(fid))))


@pytest.mark.parametrize("fid", sorted(BUILDABLE))
@pytest.mark.parametrize("mode", sorted(MODES))
@pytest.mark.parametrize("case", sorted(P.CALLS))
@pytest.mark.parametrize("content", ["", "I will call the tool."])
def test_tool_call_round_trip(fid, mode, case, content):
    fam = _family(fid)
    body = {"messages": BASE, "tools": P.TOOLS, **MODES[mode]}
    r, text = _reply(fam, body, P.CALLS[case], content)
    want = [(n, a) for n, a in P.CALLS[case]]
    whole = P.run_parser(fam, r, text, lambda t: [t])
    assert P._calls_of(whole) == want, text
    rng = random.Random(0)

    def rand(t):
        out, i = [], 0
        while i < len(t):
            n = rng.randint(1, 9)
            out.append(t[i:i + n]); i += n
        return out

    assert P.run_parser(fam, r, text, list) == whole                    # one character at a time
    assert P.run_parser(fam, r, text, rand) == whole


@pytest.mark.parametrize("fid", sorted(BUILDABLE))
def test_tool_call_cut_anywhere_never_raises(fid):
    fam = _family(fid)
    body = {"messages": BASE, "tools": P.TOOLS, **MODES["think_off"]}
    r, text = _reply(fam, body, P.CALLS["two"], "Two calls.")
    for j in range(len(text) + 1):
        ev = P.run_parser(fam, r, text[:j], lambda t: [t])
        for name, args in P._calls_of(ev):                             # a call the parser emits always carries valid JSON arguments
            assert not (isinstance(args, tuple) and args[0] == "<bad json>"), (j, text[:j])


def test_native_reply_backs_off_a_shared_tag_head():
    """<think> (generation prompt) and <tool_call> (reply) share '<t': the reply must start at its own tag."""
    class Fam:
        def render(self, body):
            ms = body["messages"]
            out = "".join(f"<{m['role']}>{m.get('content', '')}" for m in ms if not m.get("tool_calls"))
            for m in ms:
                if m.get("tool_calls"):
                    out = out.replace("<tool>", "<tool_call>X</tool_call><eot><tool>", 1)
            return type("R", (), {"prompt": out + "<think>\n"})()
    text = P.native_reply(Fam(), ["<eot>"], BASE, P._call_msg(P.CALLS["one"]))
    assert text == "<tool_call>X</tool_call>"
