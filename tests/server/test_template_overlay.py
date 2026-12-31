"""Template overlays (chat/assets): a pack whose chat template text has a listed sha256 is served with the engine's copy of that exact template.
One rule for every copy: it says nothing the model's own template does not say. It may only move the effort line to the prompt's end, so that a change
of effort keeps the cached prefix. The model's own template of each asset is tests/server/data/<asset name>.pack.jinja.
Chosen by template content only; --chat-template wins; any other template is served unchanged."""
import hashlib
import json
import re
from pathlib import Path

import pytest

from kyojin_core.chat import base
from kyojin_core.chat.base import render_jinja
from kyojin_core.chat.glm import GlmFamily
from kyojin_core.chat.qwen import QwenFamily


class _Tok:
    chat_template = None


def _overlay_dir(tmp_path, pack_text, asset_text):
    (tmp_path / "ext.jinja").write_text(asset_text)
    sha = hashlib.sha256(pack_text.encode()).hexdigest()
    (tmp_path / "template_overlays.json").write_text(json.dumps({"_doc": "x", sha: "ext.jinja"}))
    return tmp_path


def test_listed_template_is_served_extended(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    monkeypatch.setattr(base, "ASSETS", _overlay_dir(tmp_path / "a", "PACK", "EXTENDED"))
    pack = tmp_path / "p"
    pack.mkdir()
    (pack / "chat_template.jinja").write_text("PACK")
    assert QwenFamily(_Tok(), str(pack)).template == "EXTENDED"
    (pack / "chat_template.jinja").write_text("OTHER")
    assert QwenFamily(_Tok(), str(pack)).template == "OTHER"                 # an unlisted template is untouched
    (pack / "chat_template.jinja").write_text("PACK")
    assert QwenFamily(_Tok(), str(pack), template="FLAG").template == "FLAG"  # --chat-template wins


def test_shipped_table_points_at_shipped_assets():
    table = json.loads((base.ASSETS / "template_overlays.json").read_text())
    entries = {k: v for k, v in table.items() if not k.startswith("_")}
    assert entries
    for sha, name in entries.items():
        assert len(sha) == 64 and (base.ASSETS / name).is_file()
        assert hashlib.sha256((base.ASSETS / name).read_text().encode()).hexdigest() != sha   # the overlay differs from the pack text it replaces


DATA = Path(__file__).parent / "data"
SHIPPED = sorted(p.name for p in base.ASSETS.glob("*.jinja"))
LEVELS = (None, "low", "medium", "high", "xhigh", "max")
_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
MSGS = [
    {"role": "system", "content": "You are a careful agent."},
    {"role": "user", "content": "Weather in Paris?"},
    {"role": "assistant", "reasoning_content": "Call the weather tool.", "content": "",
     "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "sunny, 21 C"},
    {"role": "user", "content": "And tomorrow?"},
]


def _own(name):
    """the model's own template of a shipped asset"""
    return (DATA / name.replace(".jinja", ".pack.jinja")).read_text()


def _texts(template, level, tools, **kw):
    """the lines of a prompt without its control tokens and role names, sorted; None when the template refuses the level"""
    try:
        out = render_jinja(template, MSGS, tools, **({} if level is None else {"reasoning_effort": level}), **kw)
    except Exception:                                                                   # the template's own raise_exception
        return None
    return sorted(x.strip() for x in re.split(r"<\|im_start\|>\w+|<\|[^|]*\|>|\n", out) if x.strip())


@pytest.mark.parametrize("tools", [None, [_WEATHER]], ids=["no_tools", "tools"])
@pytest.mark.parametrize("name", SHIPPED)
def test_an_asset_says_only_what_the_models_own_template_says(name, tools):
    own, ours = _own(name), (base.ASSETS / name).read_text()
    known = [t for t in (_texts(own, v, tools) for v in LEVELS) if t is not None]
    assert known
    for level in LEVELS:
        got = _texts(ours, level, tools)
        assert got is None or got in known, f"{name} at effort {level}: text that is not the model's"


def test_every_listed_template_is_the_models_own():
    table = json.loads((base.ASSETS / "template_overlays.json").read_text())
    for sha, name in table.items():
        if not sha.startswith("_"):
            assert hashlib.sha256(_own(name).encode()).hexdigest() == sha


def test_qwen_medium_is_the_models_own_prompt():
    """issue #259: the model's template writes nothing at medium, and neither do we"""
    own, ours = _own("qwen38-template-effort.jinja"), (base.ASSETS / "qwen38-template-effort.jinja").read_text()
    for tools in (None, [_WEATHER]):
        assert render_jinja(ours, MSGS, tools, reasoning_effort="medium") == render_jinja(own, MSGS, tools, reasoning_effort="medium")
    fam = QwenFamily(_Tok(), "", template=ours, defaults={"reasoning_effort": "medium"})
    assert "Reasoning effort" not in fam.render({"messages": MSGS, "tools": [_WEATHER]}).prompt


@pytest.mark.parametrize("name, level, line", [
    ("qwen38-template-effort.jinja", "xhigh", "Reasoning effort is set to xhigh."),
    ("qwen38-template-effort.jinja", "low", "Reasoning effort is set to low."),
    ("glm53-template-medium.jinja", "low", "Reasoning Effort: Low"),
])
def test_the_effort_line_is_at_the_end(name, level, line):
    out = render_jinja((base.ASSETS / name).read_text(), MSGS, None, reasoning_effort=level)
    assert out.count(line) == 1 and out.index(line) > out.index("And tomorrow?")


def test_effort_guidance_only_when_the_request_asks():
    fam = QwenFamily(_Tok(), "", template=(base.ASSETS / "qwen38-template-effort.jinja").read_text(), defaults={"reasoning_effort": "medium"})
    asked = fam.render({"messages": MSGS, "chat_template_kwargs": {"effort_guidance": True}}).prompt
    assert "Reasoning effort is set to medium. Match the depth of your work" in asked
    for kw in ({}, {"chat_template_kwargs": {"effort_guidance": False}}):
        assert "Match the depth of your work" not in fam.render({"messages": MSGS, **kw}).prompt
    glm = GlmFamily(_Tok(), "", None, {})
    assert "Match the depth of your work" not in glm.render({"messages": MSGS, "tools": [_WEATHER]}).prompt
