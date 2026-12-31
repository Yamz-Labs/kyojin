"""A response_format schema is shown to the families whose own format has a place for it (Muse's template, DeepSeek V4.1's system message). CPU, no model."""
import importlib.util
from pathlib import Path

import pytest

from kyojin_core.chat.ds41 import Ds41Family
from kyojin_core.chat.ds41_render import render_chat
from kyojin_core.chat.muse import MuseFamily
from kyojin_core.chat.qwen import GenericFamily, QwenFamily

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
RF = {"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMA}}
U = [{"role": "user", "content": "hi"}]
# the line of the Muse pack's own chat_template.jinja
MUSE = ("{%- if response_format is defined and response_format is mapping and response_format.get('type') == 'json_schema' "
        "and response_format.get('json_schema') is mapping and response_format.json_schema.get('schema') is mapping -%}"
        "[schema: {{ response_format.json_schema.schema | tojson }}]{%- endif -%}{% for m in messages %}{{ m.content }}{% endfor %}")


@pytest.mark.parametrize("family", [MuseFamily, QwenFamily, GenericFamily])
def test_a_template_that_reads_response_format_gets_it(family):
    fam = family(None, ".", template=MUSE)
    assert '"required": ["a"]' in fam.render({"messages": U, "response_format": RF}).prompt
    for rf in (None, {"type": "json_object"}, {"type": "text"}):
        assert "schema" not in fam.render({"messages": U, "response_format": rf}).prompt


def test_a_template_without_it_is_unchanged():
    fam = QwenFamily(None, ".", template="{% for m in messages %}{{ m.content }}{% endfor %}")
    assert fam.render({"messages": U, "response_format": RF}).prompt == fam.render({"messages": U}).prompt


def _reference():
    path = Path(__file__).parents[1] / "contract" / "data" / "enc1214.py"
    spec = importlib.util.spec_from_file_location("enc1214_schema", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("tools", [None, [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]])
def test_ds41_writes_the_reference_block(tools):
    fam = Ds41Family()
    msgs = [{"role": "system", "content": "S"}, *U]
    r = fam.render({"messages": msgs, "response_format": RF, "tools": tools})
    block = _reference().response_format_template.format(schema='{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}')
    plain = fam.render({"messages": msgs, "tools": tools}).prompt
    at = r.prompt.index(block)
    assert r.prompt[:at - 2] + r.prompt[at + len(block):] == plain           # one block added to the system message, nothing else moves
    assert r.cut_texts and all(r.prompt.startswith(t) for t in r.cut_texts) and block in r.cut_texts[0]


def test_ds41_without_a_system_message_and_without_a_schema():
    with_schema = render_chat(U, response_format=RF)
    assert "## Response Format:" in with_schema and with_schema.endswith(render_chat(U)[-20:])
    assert render_chat(U, response_format={"type": "json_object"}) == render_chat(U)
