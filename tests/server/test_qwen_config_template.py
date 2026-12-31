"""QwenFamily finds the chat template in tokenizer_config.json when the pack ships neither chat_template.jinja nor a tokenizer-level template
(Qwen3-30B-A3B EXL3: the template lives only in tokenizer_config.json["chat_template"])."""
import json

import pytest

from kyojin_core.chat.base import ChatError
from kyojin_core.chat.qwen import QwenFamily, config_chat_template


class _Tok:
    chat_template = None


def _pack(tmp_path, ct):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": ct} if ct is not None else {}))
    return str(tmp_path)


def test_string_template_from_tokenizer_config(tmp_path):
    d = _pack(tmp_path, "{{ messages[0]['content'] }}")
    assert QwenFamily(_Tok(), d).template == "{{ messages[0]['content'] }}"


def test_named_list_prefers_default(tmp_path):
    d = _pack(tmp_path, [{"name": "tool_use", "template": "T"}, {"name": "default", "template": "D"}])
    assert config_chat_template(d) == "D"
    assert config_chat_template(_pack(tmp_path, [{"name": "rag", "template": "R"}])) == "R"


def test_jinja_file_and_tokenizer_template_still_win(tmp_path):
    d = _pack(tmp_path, "CFG")
    tok = _Tok()
    tok.chat_template = "TOK"
    assert QwenFamily(tok, d).template == "TOK"
    (tmp_path / "chat_template.jinja").write_text("JINJA")
    assert QwenFamily(_Tok(), d).template == "JINJA"


def test_no_template_anywhere_is_still_an_error(tmp_path):
    with pytest.raises(ChatError):
        QwenFamily(_Tok(), _pack(tmp_path, None))
