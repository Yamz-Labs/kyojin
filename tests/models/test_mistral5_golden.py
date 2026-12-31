"""Mistral 5 (tekken v15) exactness against mistral_common 1.13.1: tests/models/data/mistral5_golden.json (regenerate with data/gen_mistral5_golden.py).
Chat render: prompt text of every golden request, no tokenizer needed. Token ids (chat + 215 mixed strings: unicode, code, tool JSON, numbers, whitespace)
need the NemoChonk tekken.json (KYOJIN_TEKKEN or the model directory under ~/models): skipped without it."""
import json
import os
from pathlib import Path

import pytest

from kyojin_core.chat import registry
from kyojin_core.chat.base import ChatError

GOLDEN = json.loads((Path(__file__).parent / "data" / "mistral5_golden.json").read_text(encoding="utf-8"))
_TEKKEN = os.environ.get("KYOJIN_TEKKEN") or str(Path("~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL/tekken.json").expanduser())


def _family():
    return registry.get_family("mistral5", None, "")


def _case_id(c):
    return c["name"]


@pytest.mark.parametrize("case", GOLDEN["chat"], ids=_case_id)
def test_chat_text_matches_reference(case):
    fam = _family()
    body = dict(case["request"])
    if "error" in case:                                   # the reference refuses it: the "(invalid)" ones are refused here too, the others (a lenient superset) render or raise ChatError
        if "(invalid)" in case["name"] and "effort medium" not in case["name"]:     # medium: the reference refuses it, here it maps to high (OpenAI clients send it by default)
            with pytest.raises(ChatError):
                fam.render(body)
        else:
            try:
                fam.render(body)
            except ChatError:
                pass
        return
    r = fam.render(body)
    assert str(r.prompt) == case["text"]


@pytest.fixture(scope="module")
def tok():
    if not os.path.isfile(_TEKKEN):
        pytest.skip("no tekken.json")
    pytest.importorskip("tokenizers")
    from kyojin_core.server import tok_dir
    from kyojin_core.server.graph_engine import Tok
    return Tok(tok_dir.tekken_tokenizer_dir(_TEKKEN))


@pytest.mark.parametrize("case", [c for c in GOLDEN["chat"] if "error" not in c], ids=_case_id)
def test_chat_tokens_match_reference(tok, case):
    r = _family().render(dict(case["request"]))
    assert tok.encode(r.prompt) == case["tokens"]


def test_tokenizer_ids_match_reference(tok):
    from kyojin_core.chat.ds41_render import _Prompt, tokenize_prompt
    bad = []
    for c in GOLDEN["tokenizer"]:
        if tokenize_prompt(_Prompt(c["text"]), tok) != c["ids"]:     # literal text: a "[INST]" typed in text is plain text, as in the reference
            bad.append(c["text"][:40])
    assert not bad, bad
    assert len(GOLDEN["tokenizer"]) >= 200
