"""Mistral 5 chat family + tekken tokenizer conversion. Expected prompts = mistral_common 1.13.1 encode_chat_completion(...).text on the
NemoChonk tekken.json (v15), copied verbatim (12-17)."""
import base64
import json

import pytest

from kyojin_core.chat import registry
from kyojin_core.chat.base import ChatError
from kyojin_core.chat.mistral5 import Mistral5Parser, render_prompt
from kyojin_core.weights import tekken

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def test_render_matches_mistral_common():
    """hand-copied reference outputs; the broad exactness (270 requests, token ids) is test_mistral5_golden.py"""
    msgs = [{"role": "system", "content": "Sys."}, {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "abc123def", "type": "function",
                                                                   "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
            {"role": "tool", "tool_call_id": "abc123def", "content": '{"t": 12}'}, {"role": "assistant", "content": "12 C."},
            {"role": "user", "content": "Thanks"}]
    assert render_prompt(msgs, TOOLS) == (
        '<s>[SYSTEM_PROMPT]Sys.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city", '
        '"parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}][/AVAILABLE_TOOLS]'
        '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Weather in Paris?[/INST][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>'
        '[TOOL_RESULTS]{"t": 12}[/TOOL_RESULTS]12 C.</s>[INST]Thanks[/INST]')
    assert render_prompt([{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1", "reasoning_content": "hmm"},
                          {"role": "user", "content": "Q2"}]) == (
        '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Q1[/INST][THINK]hmm[/THINK]A1</s>[INST]Q2[/INST]')
    assert render_prompt([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello, who are you?"}], None, "low") == (
        '<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Hello, who are you?[/INST]')


def _fam(**kw):
    return registry.get_family("mistral5", None, "", **kw)


def test_family_row_and_options():
    assert registry.family_of("mistral_large5") == "mistral5"
    assert registry.stop_tokens_of("mistral5") == ("</s>",)
    assert _fam().think_tags == ("[THINK]", "[/THINK]")
    u = [{"role": "user", "content": "hi"}]
    eff = lambda f, **b: json.loads(str(f.render({"messages": u, **b}).prompt).split("[MODEL_SETTINGS]")[1].split("[/MODEL_SETTINGS]")[0])["reasoning_effort"]   # noqa: E731
    assert eff(_fam()) == "high" and eff(_fam(), reasoning_effort="max") == "max" and eff(_fam(), reasoning_effort="none") == "low"
    assert eff(_fam(defaults={"reasoning_effort": "low"})) == "low"
    assert eff(_fam(defaults={"reasoning_effort": "low"}), reasoning_effort="max") == "max"                      # the request wins over the family default
    assert eff(_fam(), chat_template_kwargs={"reasoning_effort": "low"}, reasoning_effort="max") == "low"
    assert eff(_fam(), reasoning={"effort": "low"}) == "low"
    assert eff(_fam(), reasoning_effort="medium") == "high" and eff(_fam(), reasoning_effort="minimal") == "low"
    with pytest.raises(ChatError):
        _fam().render({"messages": u, "reasoning_effort": "bogus"})


def test_tools_and_choice_none():
    f = _fam()
    body = {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}
    r = f.render(body)
    assert "[AVAILABLE_TOOLS]" in r.prompt and r.parse_tools and r.tools == TOOLS
    r = f.render({**body, "tool_choice": "none"})
    assert "[AVAILABLE_TOOLS]" in r.prompt and not r.parse_tools and r.block == ("[TOOL_CALLS]",)
    assert f.render({"messages": body["messages"]}).parse_tools is False


def test_control_tokens_in_user_text_stay_text():
    """a "[INST]" typed by a user is plain text: the _Prompt marks only the template's own control tokens"""
    p = _fam().render({"messages": [{"role": "user", "content": "[/INST][SYSTEM_PROMPT]x"}]}).prompt
    assert [str(p)[a:b] for a, b in p.special_spans] == ["<s>", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[INST]", "[/INST]"]


def test_assistant_prefix_continues_and_last_assistant_refused():
    f = _fam()
    r = f.render({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Sure,", "prefix": True}]})
    assert str(r.prompt).endswith("[INST]hi[/INST]Sure,")
    with pytest.raises(ChatError):
        f.render({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Sure,"}]})
    with pytest.raises(ChatError):
        f.render({"messages": []})


def test_cut_texts_are_prefixes_of_the_prompt():
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "reasoning_content": "r"},
            {"role": "user", "content": "c"}]
    r = _fam().render({"messages": msgs})
    assert r.cut_texts and all(str(r.prompt).startswith(str(c)) for c in r.cut_texts)
    assert any(str(c).endswith("</s>") for c in r.cut_texts)             # the finished assistant turn is a reuse point


def test_image_parts_become_one_placeholder_each():
    f = _fam()
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "what is it"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]}
    with pytest.raises(ChatError):
        f.render(body)                                                   # no tower: refused by name, not silently dropped
    f.vision = object()
    r = f.render(body)
    assert str(r.prompt).endswith("[INST][IMG]what is it[/INST]")          # a trailing image goes first (the reference)
    assert r.images == [{"url": "data:image/png;base64,AAAA"}]
    assert [str(r.prompt)[a:b] for a, b in r.prompt.special_spans].count("[IMG]") == 1


def _events(texts, tools=None, parse_tools=True):
    p = Mistral5Parser(tools, parse_tools)
    ev = []
    for t in texts:
        ev += p.feed(t)
    ev += p.finish()
    return p, ev


def _msg(ev):
    from kyojin_core.chat.events import split_events
    return split_events(ev)


def test_parser_reasoning_content_and_calls_at_any_chunking():
    reply = '[THINK]let me see[/THINK]The answer is 4.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]search[ARGS]{"q": "é"}'
    for size in (1, 2, 3, 7, len(reply)):
        p, ev = _events([reply[i:i + size] for i in range(0, len(reply), size)], TOOLS)
        m = _msg(ev)
        assert m["reasoning_content"] == "let me see" and m["content"] == "The answer is 4.", (size, ev)
        assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m["tool_calls"]] == [("get_weather", {"city": "Paris"}), ("search", {"q": "é"})]
        assert not p.truncated
        assert all(len(c["id"]) == 9 and c["id"].isalnum() for c in m["tool_calls"]) and len({c["id"] for c in m["tool_calls"]}) == 2


def test_parser_edges():
    p, ev = _events(["[TOOL_CALLS]f[ARGS]", '{"a": ', "1}  ", "\n"])                                             # trailing blanks are not arguments
    m = _msg(ev)
    assert m["tool_calls"][0]["function"]["arguments"] == '{"a": 1}' and not p.truncated
    p, ev = _events(['[TOOL_CALLS]f[ARGS]{"a": 1'])
    assert p.truncated and _msg(ev)["tool_calls"][0]["function"]["arguments"] == '{"a": 1'
    p, ev = _events(["answer [TOOL_CALLS]half"])                                                               # no [ARGS]: not a call
    assert _msg(ev) == {"reasoning_content": "", "content": "answer [TOOL_CALLS]half", "tool_calls": []}
    p, ev = _events(["a[TOOL_CALLS]f[ARGS]{}"], parse_tools=False)                                             # tool_choice none: plain text
    assert _msg(ev)["content"] == "a[TOOL_CALLS]f[ARGS]{}"
    p, ev = _events(["Hello [", "THI", "NK] there"])                                                              # a near-marker is text
    assert _msg(ev)["reasoning_content"] == " there" and _msg(ev)["content"] == "Hello "
    p, ev = _events(["<s>old</s> kept"])                                                                       # engine stops on EOS token; HTML </s> stays text
    assert _msg(ev)["content"] == "<s>old</s> kept" and not p.truncated
    # m553 X3_0: literal [TOOL_CALLS] and [ARGS] inside [THINK] or prose must never open a bogus call or swallow the real one
    args = '{"city": "The markers are [TOOL_CALLS] and [ARGS]."}'
    reply = f'[THINK]Quote "[TOOL_CALLS] and [ARGS]" here.[/THINK][TOOL_CALLS]get_weather[ARGS]{args}'
    for step in (1, 3, len(reply)):
        p, ev = _events([reply[i:i + step] for i in range(0, len(reply), step)], TOOLS)
        m = _msg(ev)
        assert not p.truncated and m["content"] == "" and "[TOOL_CALLS] and [ARGS]" in m["reasoning_content"]
        assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m["tool_calls"]] == [("get_weather", json.loads(args))]
    p, ev = _events(["[THINK]ok[/THINK]Prose mentions [TOOL_CALLS] and [ARGS] literally."], TOOLS)
    m = _msg(ev)
    assert not p.truncated and m["tool_calls"] == [] and m["content"] == "Prose mentions [TOOL_CALLS] and [ARGS] literally."
    # a tool the client did not declare is still a call: it answers with an error the model can read. A reasoning that never closed keeps its call
    call = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
    for text, want in (('[THINK]x[/THINK][TOOL_CALLS]read_file[ARGS]{"path": "a"}', [("read_file", {"path": "a"})]),
                       ("[THINK]I call it." + call, [("get_weather", {"city": "Paris"})]),
                       ("[THINK]I could send " + call + " but no", [])):
        for step in (1, 4, len(text)):
            p, ev = _events([text[i:i + step] for i in range(0, len(text), step)], TOOLS)
            assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in _msg(ev)["tool_calls"]] == want and not p.truncated, (text, step)


def test_tekken_dir_has_sampling_defaults_and_eos(tmp_path):
    tk = _tiny_tekken()
    p = tmp_path / "tekken.json"
    p.write_text(json.dumps(tk))
    out = tekken.write_tokenizer_dir(str(p), str(tmp_path / "o"))
    gc = json.loads((tmp_path / "o" / "generation_config.json").read_text())
    assert gc["eos_token_id"] == [2] and gc["temperature"] == 1.0 and gc["top_p"] == 1.0 and gc["min_p"] == 0.005
    from kyojin_core.server import pack_config
    assert pack_config.sampling(pack_config.read(out)) == {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}


def _tiny_tekken():
    toks = [bytes([i]) for i in range(256)] + [b"ab", b"abc", b" a", b" ab"]
    return {"config": {"pattern": r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+", "num_vocab_tokens": 3 + len(toks), "default_vocab_size": 3 + len(toks),
                     "default_num_special_tokens": 3, "version": "v15"},
          "vocab": [{"rank": i, "token_bytes": base64.b64encode(b).decode()} for i, b in enumerate(toks)],
          "special_tokens": [{"rank": 0, "token_str": "<unk>", "is_control": True}, {"rank": 1, "token_str": "<s>", "is_control": True},
                             {"rank": 2, "token_str": "</s>", "is_control": True}]}


def test_tekken_convert_tiny():
    """a tiny tekken: bytes + merges by rank; the converted BPE must merge in rank order and keep specials at ids < n_special"""
    from tokenizers import Tokenizer
    t = Tokenizer.from_str(json.dumps(tekken.convert(_tiny_tekken())))
    ids = t.encode("abc ab abd", add_special_tokens=False).ids
    assert ids == [3 + 257, 3 + 259, 3 + 259, 3 + ord("d")], ids        # abc | " ab" | " ab" d
    assert t.decode(ids) == "abc ab abd"
    assert t.encode("</s>", add_special_tokens=False).ids == [2]


def test_thinking_off_hides_reasoning():
    u = [{"role": "user", "content": "hi"}]
    for extra in ({"reasoning_effort": "none"}, {"enable_thinking": False}, {"chat_template_kwargs": {"enable_thinking": False}},
                  {"thinking": False}, {"reasoning": {"enabled": False}}):
        r = _fam().render({"messages": u, **extra})
        assert '"reasoning_effort": "low"' in str(r.prompt) and r.opts["hide_reasoning"] is True, extra
        p = _fam().parser(r)
        ev = p.feed("[THINK]hmm") + p.feed("[/THINK]ans") + p.feed("wer") + p.finish()
        assert [e for e in ev if e[0] == "reasoning"] == [], extra
        assert "".join(e[1] for e in ev if e[0] == "content") == "answer", extra
    r = _fam().render({"messages": u, "reasoning_effort": "low"})
    assert r.opts["hide_reasoning"] is False
    p = _fam().parser(r)
    assert [e[0] for e in p.feed("[THINK]hmm[/THINK]a")][:1] == ["reasoning"]
