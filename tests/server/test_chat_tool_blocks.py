"""A reply that only names the tool tag keeps its text, no declared tool means no tool mode, and a call cut short is never silent. CPU, no model."""
import json
from types import SimpleNamespace

import pytest

from kyojin_core.chat.base import Rendered
from kyojin_core.chat.events import call_left_open, parse_reply, split_events
from kyojin_core.chat.glm import GlmParser, Hy4Parser
from kyojin_core.chat.qwen import QwenParser

TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
QWEN_CALL = "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
GLM_CALL = "<tool_call>read<arg_key>path</arg_key><arg_value>a.py</arg_value></tool_call>"
H = ":6124c78e"
HY4_CALL = f"<tool_call{H}>read<arg_key{H}>path</arg_key{H}><arg_value{H}>a.py</arg_value{H}></tool_call{H}>"

FORMATS = {
    "qwen": (lambda first, tools: QwenParser(first, tools, bool(tools), think_open=True), "<tool_call>", "</think>", QWEN_CALL),
    "glm": (lambda first, tools: GlmParser(first, bool(tools), tools), "<tool_call>", "</think>", GLM_CALL),
    "hy4": (lambda first, tools: Hy4Parser(first, bool(tools), tools), f"<tool_call{H}>", f"</think{H}>", HY4_CALL),
}


def run(make, text, chunk):
    p = make()
    ev = []
    for i in range(0, len(text), chunk or len(text)):
        ev += p.feed(text[i:i + (chunk or len(text))])
    ev += p.finish()
    msg = split_events(ev)
    msg["calls"] = [(c["function"]["name"], c["function"]["arguments"]) for c in msg.pop("tool_calls")]
    return msg, p


def every_chunking(make, text):
    whole, p = run(make, text, 0)
    for n in (1, 3, 7):
        assert run(make, text, n)[0] == whole, n
    return whole, p


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("tools", [TOOLS, None])
def test_prose_naming_the_tag_keeps_the_answer(fmt, tools):
    make, tag, _, _ = FORMATS[fmt]
    text = f"The {tag} tag opens a call. Then the model writes its name."
    msg, p = every_chunking(lambda: make(False, tools), text)
    assert msg["content"] == text and msg["calls"] == [] and not p.truncated


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("tools", [TOOLS, None])
def test_tag_named_inside_the_reasoning(fmt, tools):
    make, tag, close, _ = FORMATS[fmt]
    msg, p = every_chunking(lambda: make(True, tools), f"I could emit {tag} here.{close}The answer is 4.")
    assert msg["reasoning_content"] == f"I could emit {tag} here." and msg["content"] == "The answer is 4." and not p.truncated


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_real_call_still_parses(fmt):
    make, _, close, call = FORMATS[fmt]
    msg, p = every_chunking(lambda: make(True, TOOLS), f"think{close}Reading.\n\n{call}")
    assert msg["content"] == "Reading." and [(n, json.loads(a)) for n, a in msg["calls"]] == [("read", {"path": "a.py"})] and not p.truncated


@pytest.mark.parametrize("text", [
    'see <tool_call>{"oops"}</tool_call> above',
    "see <tool_call>\n{not json}\n</tool_call> above",
])
def test_a_closed_block_without_a_call_goes_back_as_text(text):
    msg, p = every_chunking(lambda: QwenParser(False, TOOLS, think_open=True), text)
    assert msg["content"] == text and msg["calls"] == [] and not p.truncated


def test_a_closed_block_without_a_call_stays_reasoning():
    msg, _ = every_chunking(lambda: QwenParser(True, TOOLS, think_open=True), "a <tool_call>{x}</tool_call> b</think>done")
    assert msg["reasoning_content"] == "a <tool_call>{x}</tool_call> b" and msg["content"] == "done"


def test_a_json_call_still_parses_and_keeps_its_place():
    msg, _ = every_chunking(lambda: QwenParser(False, TOOLS, think_open=True),
                            'ok <tool_call>{"name": "read", "arguments": {"path": "<function=x>"}}</tool_call>')
    assert msg["content"] == "ok" and [(n, json.loads(a)) for n, a in msg["calls"]] == [("read", {"path": "<function=x>"})]


@pytest.mark.parametrize("fmt", ["glm", "hy4"])
def test_a_call_cut_by_max_tokens_is_flagged_truncated(fmt):
    """Aligned with Qwen / DS4.1 / Muse (shared XmlCalls reader): a call cut after opening its name is flagged truncated & left open;
    a block cut before any call opens is returned as text."""
    make, tag, close, call = FORMATS[fmt]
    for cut in (call[:len(call) - 20], call[:call.index("a.py") + 2]):
        msg, p = every_chunking(lambda: make(True, TOOLS), f"t{close}Reading.{cut}")
        assert len(msg["calls"]) == 1 and p.truncated and call_left_open(p) and msg["content"] == "Reading."
    head_cut = f"{tag}re"
    msg, p = every_chunking(lambda: make(True, TOOLS), f"t{close}Reading.{head_cut}")
    assert msg["calls"] == [] and p.truncated and msg["content"] == f"Reading.{head_cut}"


@pytest.mark.parametrize("fmt", ["glm", "hy4"])
def test_the_whole_calls_before_a_cut_one_survive(fmt):
    make, tag, close, call = FORMATS[fmt]
    cut = call[:call.index("a.py")]
    if fmt == "hy4":
        text = f"t{close}<tool_calls{H}>\n{call}\n{cut}"
    else:
        text = f"t{close}{call}{cut}"
    msg, p = every_chunking(lambda: make(True, TOOLS), text)
    assert len(msg["calls"]) == 2 and msg["content"] == ""
    assert (msg["calls"][0][0], json.loads(msg["calls"][0][1])) == ("read", {"path": "a.py"})          # first whole call survives intact
    assert p.truncated and call_left_open(p)


def test_a_wrapper_the_model_never_closed_is_not_a_cut_call():
    msg, p = every_chunking(lambda: Hy4Parser(False, True, TOOLS), f"<tool_calls{H}>\n{HY4_CALL}\n")
    assert len(msg["calls"]) == 1 and msg["content"] == "" and not p.truncated


@pytest.mark.parametrize("cut", ['<tool_call>{"name": "read", "argu', "<tool_call>\n<func"])
def test_a_qwen_block_cut_before_any_call_is_returned_as_text(cut):
    msg, p = every_chunking(lambda: QwenParser(False, TOOLS, think_open=True), "Ok. " + cut)
    assert msg["calls"] == [] and p.truncated and msg["content"] == "Ok. " + cut


def test_a_forced_call_cut_before_its_name_is_returned_as_text():
    start = "<tool_call>\n<function="

    def make():
        p = QwenParser(False, TOOLS, think_open=True)
        p.sp.start_tool(start)
        return p
    msg, p = every_chunking(make, "re")
    assert msg["content"] == start + "re" and p.truncated and not msg["calls"]


def test_no_declared_tool_means_no_tool_mode():
    assert Rendered("p").parse_tools is False and Rendered("p", tools=[]).parse_tools is False
    assert Rendered("p", tools=TOOLS).parse_tools is True and Rendered("p", parse_tools=False, tools=TOOLS).parse_tools is False


@pytest.mark.parametrize("fmt", FORMATS)
def test_whole_call_text_without_tools_is_content(fmt):
    make, _, _, call = FORMATS[fmt]
    msg, p = every_chunking(lambda: make(False, None), "Example:\n" + call)
    assert msg["calls"] == [] and msg["content"].endswith(call) and not p.truncated


def test_family_without_tools_leaves_the_call_text(tmp_path):
    from kyojin_core.chat.qwen import QwenFamily
    fam = QwenFamily(SimpleNamespace(), str(tmp_path), template="{{ messages[0].content }}")
    r = fam.render({"messages": [{"role": "user", "content": "hi"}]})
    assert parse_reply(fam, r, QWEN_CALL)["content"] == QWEN_CALL
