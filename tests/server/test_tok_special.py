# SPDX-License-Identifier: MIT
"""The served tokenizer names its BOS / EOS (tokenizer_config.json): a template that prints {{ bos_token }} / {{ eos_token }} puts their ids in the
prompt, since a rendered prompt is encoded without special tokens."""
import json

import pytest

tokenizers = pytest.importorskip("tokenizers")
pytest.importorskip("jinja2")

from kyojin_core.chat.qwen import GenericFamily, JinjaFamily  # noqa: E402
from kyojin_core.server.tok import Tok  # noqa: E402

TEMPLATE = "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{{ eos_token }}{% endfor %}"


def _model_dir(tmp_path, **config):
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0, "hi": 1, "yo": 2}, unk_token="[UNK]"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    t.add_special_tokens(["<s>", "</s>"])                              # ids 3, 4
    t.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": TEMPLATE, **config}))
    return str(tmp_path)


@pytest.mark.parametrize("family", [JinjaFamily, GenericFamily])
@pytest.mark.parametrize("stored", [str, lambda s: {"content": s, "__type": "AddedToken"}])
def test_a_template_prints_the_bos_and_eos_of_the_pack(tmp_path, family, stored):
    d = _model_dir(tmp_path, bos_token=stored("<s>"), eos_token=stored("</s>"))
    tok = Tok(d)
    assert (tok.bos_token, tok.eos_token) == ("<s>", "</s>")
    assert tok.special_tokens_map == {"bos_token": "<s>", "eos_token": "</s>"}
    prompt = family(tok, d).render({"messages": [{"role": "user", "content": "hi"}]}).prompt
    assert prompt == "<s>hi</s>" and list(tok.encode(prompt)) == [3, 1, 4]          # one BOS, not stripped, not doubled


@pytest.mark.parametrize("config", [None, "not json", "[]", '{"bos_token": null}'])
def test_a_tokenizer_without_named_specials_names_none(tmp_path, config):
    d = _model_dir(tmp_path)
    if config is None:
        (tmp_path / "tokenizer_config.json").unlink()
    else:
        (tmp_path / "tokenizer_config.json").write_text(config)
    tok = Tok(d)
    assert (tok.bos_token, tok.eos_token, tok.special_tokens_map) == (None, None, {})
