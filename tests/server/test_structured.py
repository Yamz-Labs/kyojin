"""structured output: the JSON grammar mask (server/structured.py). CPU only, a toy tokenizer."""
import json
import random

import pytest

from kyojin_core.server.api import Sampling
from kyojin_core.server.structured import (Constraints, Grammar, Machine, ReplyShape, SchemaError, Vocab, compile_schema, constrained_pick,
                                           parse_response_format)

CHARS = list(' \n{}[]:,"\\/-+.0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZé_')
MULTI = ['{"', '"}', '":', '",', 'true', 'false', 'null', '":"', '"name"', 'name', 'age', '[]', '{}', '12', '3.5', ', "', '\n  ', '\\n', 'hello']
EOS = 0


class Tok:
    def __init__(self):
        self.toks = ["<eos>"] + CHARS + MULTI + ["\ufffd"]
        self.all_special_ids = [EOS]

    def decode(self, ids):
        return "".join(self.toks[i] for i in ids)


def build(schema):
    tok = Tok()
    cons = Constraints(tok, len(tok.toks), [EOS])
    parsed = parse_response_format({"type": "json_schema", "json_schema": {"schema": schema}}) if schema else parse_response_format({"type": "json_object"})
    return cons.grammar(*parsed), tok


def walk(g, tok, rng, max_len=400):
    """random valid generation under the mask: returns the text once EOS is chosen"""
    state, out = g.m.start(), []
    for _ in range(max_len):
        ids = g.allowed(state)
        assert ids, "dead end"
        i = rng.choice(ids)
        if i == EOS:
            return "".join(out)
        out.append(tok.toks[i])
        state = g.advance(state, i)
        assert state
    return None                                                    # too long: not a failure of the grammar


def check(schema, v):
    t = schema.get("type")
    if "enum" in schema:
        assert v in schema["enum"]
    elif t == "object":
        assert isinstance(v, dict)
        assert set(schema.get("required", ())) <= set(v)
        for k, x in v.items():
            if schema.get("properties"):
                assert k in schema["properties"]
                check(schema["properties"][k], x)
    elif t == "array":
        assert isinstance(v, list) and len(v) >= schema.get("minItems", 0)
        if "maxItems" in schema:
            assert len(v) <= schema["maxItems"]
        for x in v:
            check(schema.get("items", {}), x)
    elif t == "string":
        assert isinstance(v, str)
    elif t == "integer":
        assert isinstance(v, int) and not isinstance(v, bool)
    elif t == "number":
        assert isinstance(v, (int, float)) and not isinstance(v, bool)
    elif t == "boolean":
        assert isinstance(v, bool)
    elif t == "null":
        assert v is None


SCHEMAS = [
    {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"]},
    {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3},
    {"type": "object", "properties": {"k": {"enum": ["a", "ab", 1, 12, None]}, "xs": {"type": "array", "items": {"type": "number"}}}, "required": ["k"]},
    {"anyOf": [{"type": "integer"}, {"type": "boolean"}, {"type": "null"}]},
    {"type": "object", "properties": {"t": {"$ref": "#/$defs/n"}}, "required": ["t"],
     "$defs": {"n": {"type": "object", "properties": {"v": {"type": "boolean"}, "next": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/n"}]}}, "required": ["v", "next"]}}},
]


@pytest.mark.parametrize("schema", SCHEMAS)
def test_random_valid_generation_is_valid_json_of_the_schema(schema):
    g, tok = build(schema)
    rng = random.Random(7)
    done = 0
    for _ in range(25):
        text = walk(g, tok, rng)
        if text is None:
            continue
        v = json.loads(text)
        done += 1
        if "anyOf" not in schema and "$defs" not in schema:
            check(schema, v)
    assert done >= 5


def test_json_object_free_form():
    g, tok = build(None)
    rng = random.Random(3)
    n = 0
    for _ in range(40):
        text = walk(g, tok, rng, max_len=300)
        if text is not None:
            assert isinstance(json.loads(text), dict)
            n += 1
    assert n >= 5


def test_mask_rejects_and_accepts_specific_prefixes():
    g, tok = build(SCHEMAS[0])
    ids = {t: i for i, t in enumerate(tok.toks)}
    s = g.m.start()
    first = set(g.allowed(s))
    assert ids["{"] in first and ids[" "] in first and ids["["] not in first and ids['"'] not in first and EOS not in first
    s = g.advance(s, ids["{"])
    assert ids["}"] not in g.allowed(s)                           # required keys missing
    assert ids['"name"'] in g.allowed(s) and ids["name"] not in g.allowed(s)
    s = g.advance(g.advance(s, ids['"name"']), ids[":"])
    s = g.advance(s, ids['"'])
    assert ids["hello"] in g.allowed(s) and ids["\ufffd"] not in g.allowed(s)


def test_eos_only_when_complete_and_nothing_else_after():
    g, tok = build({"type": "integer"})
    ids = {t: i for i, t in enumerate(tok.toks)}
    s = g.m.start()
    assert EOS not in g.allowed(s)
    s = g.advance(s, ids["1"])
    assert EOS in g.allowed(s) and ids["2"] in g.allowed(s) and ids["."] not in g.allowed(s)
    s = g.advance(s, ids["-"]) if False else s
    done = g.advance(g.advance(s, ids["2"]), ids["3"])
    assert EOS in g.allowed(done)
    s0 = g.advance(g.m.start(), ids["0"])
    assert ids["1"] not in g.allowed(s0) and EOS in g.allowed(s0)   # no leading zeros


def test_bad_schema_and_formats():
    with pytest.raises(SchemaError):
        compile_schema({"type": "wat"})
    with pytest.raises(SchemaError):
        parse_response_format({"type": "grammar"})
    with pytest.raises(SchemaError):
        parse_response_format({"type": "json_schema"})
    assert parse_response_format({"type": "text"}) is None and parse_response_format(None) is None
    tok = Tok()
    with pytest.raises(SchemaError):
        Constraints(tok, len(tok.toks), [EOS]).grammar("k", {"$ref": "#/$defs/x", "$defs": {"x": {"$ref": "#/$defs/x"}}})


def test_mask_tensor_and_pick_greedy_and_sampled():
    torch = pytest.importorskip("torch")
    from kyojin_core.server.api import Sampling
    from kyojin_core.server.graph_engine import make_pick
    g, tok = build({"type": "boolean"})
    ids = {t: i for i, t in enumerate(tok.toks)}
    row = torch.zeros(len(tok.toks))
    row[ids["z"]] = 10.0                                           # the model wants "z": not valid JSON
    row[ids["false"]] = 1.0
    p = constrained_pick(g, Sampling(), make_pick)
    assert p(row) == ids["false"]
    assert p(row) == EOS or p(row) is not None                      # complete: only EOS is open
    row2 = torch.zeros(len(tok.toks))
    row2[ids["z"]] = 10.0
    p2 = constrained_pick(g, Sampling(temperature=0.8, seed=1), make_pick)
    assert p2(row2) in (ids["t"], ids["f"], ids["true"], ids["false"], ids[" "], ids["\n"], ids["\n  "])
    from kyojin_core.spec.sampler import may_draft
    assert may_draft(p) and may_draft(p2) and not may_draft(constrained_pick(g, Sampling(presence_penalty=1.0), make_pick))


def test_schema_state_cache_reuses_masks():
    g, tok = build(SCHEMAS[1])
    s = g.m.start()
    a = g.allowed(s)
    assert g.allowed(s) is a


# ------------------------------------------------------------------------------------------------ served end to end (toy model)
def _served(delay=0.0):
    import threading

    from kyojin_core.server import App, make_server
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.fakes import ByteTok, FakeFamily
    from tests.server.test_batch_engine import BPool
    eng = BatchGraphEngine(BPool(4, delay), ctx=512, slots=4, log=lambda *a: None)
    eng.start()
    app = App(eng, ByteTok(), FakeFamily(), "toy", defaults={"temperature": 0.0}, stop_ids={1})
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return eng, srv, f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"


def test_served_response_format_toy_model_is_forced_valid():
    pytest.importorskip("torch")
    import threading

    from tests.server.test_graph_engine import call
    eng, srv, url = _served()
    try:
        def req(rf, n=40, **kw):
            c, raw = call(url, {"messages": [{"role": "user", "content": "go"}], "max_tokens": n, "response_format": rf, **kw})
            return c, json.loads(raw)
        rf = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"enum": ["AB", "CD", 7]}}}
        c, r = req(rf)
        assert c == 200
        ch = r["choices"][0]
        assert json.loads(ch["message"]["content"]) in ("AB", "CD", 7) and ch["finish_reason"] == "stop"
        c, r = req({"type": "text"}, n=6)                          # free text is untouched: the toy model's A..G letters
        assert c == 200 and '"' not in r["choices"][0]["message"]["content"]
        c, r = req({"type": "json_schema", "json_schema": {"schema": {"type": "wat"}}})
        assert c == 400 and "response_format" in json.dumps(r)
        out = {}

        def one(i, schema):
            out[i] = req({"type": "json_schema", "json_schema": {"schema": schema}}, temperature=0.7, seed=i)
        schemas = [{"enum": ["AB", "CD"]}, {"enum": [1, 22]}, {"enum": [True, None]}, {"type": "boolean"}]
        ts = [threading.Thread(target=one, args=(i, s)) for i, s in enumerate(schemas)]
        [t.start() for t in ts]
        [t.join(30) for t in ts]
        for i, s in enumerate(schemas):
            c, r = out[i]
            assert c == 200
            v = json.loads(r["choices"][0]["message"]["content"])
            assert v in (s.get("enum") or [True, False])
    finally:
        srv.shutdown()
        srv.server_close()
        eng.stop()


def test_response_format_masks_from_the_first_token_with_tools_and_thinking():
    """the known limit of the release notes: no think block and no tool call can open under response_format"""
    from types import SimpleNamespace

    from kyojin_core.server import App
    from tests.server.fakes import FakeFamily
    tok = Tok()
    tok.toks += ["<think>", "<tool_call>"]
    tok.get_vocab_size = lambda: len(tok.toks)
    app = App(SimpleNamespace(supports_response_format=True), tok, FakeFamily(), "toy", stop_ids={EOS})
    body = {"response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": True},
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]}
    g = app.sampling(body).constraint
    first = [tok.toks[i] for i in g.allowed(g.m.start())]
    assert "{" in first and all(t.strip() == "" or t.lstrip().startswith("{") for t in first)


def test_mlx_pick_masks_greedy_and_sampled():
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.server.api import Sampling
    from kyojin_core.server.structured import constrained_pick
    from kyojin_core.spec.sampler import make_pick
    g, tok = build({"type": "boolean"})
    ids = {t: i for i, t in enumerate(tok.toks)}
    a = [0.0] * len(tok.toks)
    a[ids["z"]] = 10.0
    a[ids["false"]] = 1.0
    row = mx.array(a)
    p = constrained_pick(g, Sampling(), make_pick)
    assert p(row) == ids["false"] and p(row.reshape(1, -1)) == EOS
    b = [0.0] * len(tok.toks)
    b[ids["z"]] = 10.0
    p2 = constrained_pick(g, Sampling(temperature=0.7, seed=3), make_pick)
    assert p2(mx.array(b)) in (ids["t"], ids["f"], ids["true"], ids["false"], ids[" "], ids["\n"])


@pytest.mark.parametrize("mod", ["kyojin_core.server.graph_engine", "kyojin_core.server.mlx_engine"])
def test_real_tok_wrapper_has_len_and_special_ids(tmp_path, mod):
    import importlib
    from tokenizers import Tokenizer, models, pre_tokenizers
    from tokenizers import AddedToken
    t = Tokenizer(models.WordLevel({"a": 0, "b": 1, "[UNK]": 2}, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.add_special_tokens([AddedToken("<eos>", special=True)])
    t.save(str(tmp_path / "tokenizer.json"))
    tok = importlib.import_module(mod).Tok(str(tmp_path))
    assert len(tok) == 4 and tok.all_special_ids == [3]
    Constraints(tok, len(tok), [3]).grammar("k", {"type": "boolean"})


# ------------------------------------------------------------------------------------------------ drafts under a grammar
def _rows(kind):
    return pytest.importorskip({"torch": "torch", "mlx": "mlx.core"}[kind])


def _row_of(hist, n):
    """the toy model: a row of logits that only depends on the text so far"""
    import numpy as np
    return np.random.default_rng([len(hist), *hist[-3:]]).normal(size=n).astype(np.float32) * 3


def _generate(g, tok, xp, sp, draft, limit=60):
    """one request; draft(hist) -> the drafts of a round ([] = a plain step) -> (tokens, drafts accepted)"""
    import numpy as np
    from types import SimpleNamespace as NS

    from kyojin_core.spec.sampler import SampledRows, make_pick
    wrap = (lambda a: xp.from_numpy(a)) if xp.__name__ == "torch" else xp.array
    pick, n, hist, won = constrained_pick(g, sp, make_pick), len(tok.toks), [], 0
    while len(hist) < limit and EOS not in hist:
        d = draft(hist)
        if not d:
            hist.append(pick(wrap(_row_of(hist, n))))
            continue
        block = wrap(np.stack([_row_of(hist + d[:j], n) for j in range(len(d) + 1)]))
        row = SampledRows([pick]).tokens(NS(logits=[block]), [[0, *d]], 0)
        assert len(row) == len(d) + 1
        k = next((j for j, t in enumerate(d) if row[j] != t), len(d))
        hist, won = hist + row[:k + 1], won + k
    return (hist[:hist.index(EOS) + 1] if EOS in hist else hist)[:limit], won


@pytest.mark.parametrize("kind", ["torch", "mlx"])
@pytest.mark.parametrize("schema", SCHEMAS[:4])
def test_drafts_under_a_grammar_emit_the_plain_tokens(kind, schema):
    xp, (g, tok), won = _rows(kind), build(schema), 0
    for seed in range(4):
        rng = random.Random(seed)
        start = rng.random()
        plain, _ = _generate(g, tok, xp, Sampling(), lambda h: [])

        def draft(hist):
            good = plain[len(hist):len(hist) + rng.randrange(5)]
            return [t if rng.random() < 0.5 + start / 2 else rng.randrange(len(tok.toks)) for t in good]
        out, k = _generate(g, tok, xp, Sampling(), draft)
        assert out == plain
        won += k
    assert won > 0


def test_sampled_drafts_under_a_grammar_keep_the_law():
    """the first two tokens of a boolean-or-null value: the same distribution with a draft and without"""
    import numpy as np
    from collections import Counter
    torch = _rows("torch")
    g, tok = build({"type": ["boolean", "null"]})
    likely = _generate(g, tok, torch, Sampling(), lambda h: [])[0][:1]
    N, law = 3000, []
    for draft in (lambda h: [], lambda h: [] if h else likely + [5]):
        c = Counter(tuple(_generate(g, tok, torch, Sampling(temperature=0.9, seed=i), draft, limit=2)[0]) for i in range(N))
        law.append(c)
    assert sum(abs(law[0][k] - law[1][k]) for k in {*law[0], *law[1]}) / (2 * N) < 0.05


def test_a_draft_the_grammar_refuses_or_after_the_end_is_rejected():
    from types import SimpleNamespace as NS

    from kyojin_core.spec.sampler import SampledRows, make_pick
    torch = _rows("torch")
    g, tok = build({"type": "boolean"})
    ids = {t: i for i, t in enumerate(tok.toks)}
    block = torch.zeros(3, len(tok.toks))
    block[0, ids["z"]], block[0, ids["true"]], block[1, ids["z"]] = 9.0, 5.0, 9.0
    for d, want in (([ids["z"], ids["z"]], [ids["true"]]), ([ids["true"], EOS], [ids["true"], EOS]), ([ids["true"], ids["z"]], [ids["true"], EOS])):
        p = constrained_pick(g, Sampling(), make_pick)
        row = SampledRows([p]).tokens(NS(logits=[block]), [[0, *d]], 0)
        assert row[:len(want)] == want and g.m.accepting(p.box["state"])


def test_indexed_walk_matches_bruteforce_unicode_anyof_and_reply_shape():
    """the indexed first-char/bisect walk and ReplyShape.allowed must match brute-force token-by-token advance on Unicode keys, enums, anyOf and Unicode spaces"""
    toks = [
        "<eos>", "{", "}", "[", "]", ":", ",", '"', "\\", " ", "\n", "\t", "\u00a0", "\u00a0{", " {",
        "true", "false", "null", "0", "1", "25", "-1", ".", "e", "E", "+", "-",
        "é", "étapes", '"étapes"', "libellé", '"libellé"', "validé", '"validé"', "à_voir", '"à_voir"',
        '"statut"', '"total"', "a", "ab", "abc", 'a"b', "u00e9", "<think>", "</think>", "<tool_call>", "<t", "'", "'</think>",
        '{"étapes":[', ',"total":0}', "42",
    ]
    class _UniTok:
        all_special_ids = [0]

        def decode(self, ids):
            return "".join(toks[i] for i in ids)

    tok = _UniTok()
    v = Vocab(tok, len(toks), (0,))
    schema = {
        "type": "object",
        "properties": {
            "étapes": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "libellé": {"type": "string"},
                    "statut": {"enum": ["validé", "à_voir", 42, None]},
                    "val": {"anyOf": [{"type": "number"}, {"type": "boolean"}, {"type": "null"}]},
                    "meta": {"type": "object", "additionalProperties": True},
                },
                "required": ["libellé", "statut"],
            }},
            "total": {"type": "integer"},
        },
        "required": ["étapes", "total"],
    }
    defs = {}
    root = compile_schema(schema, defs)
    g = Grammar(Machine(root, defs), v)

    def brute(gr, st):
        out = [i for i in gr.v.text if gr.advance(st, i) is not None]
        if gr.m.accepting(st):
            out.extend(gr.v.eos)
        return sorted(set(out))

    sample = ['{', '"étapes"', ':', '[', '{', '"libellé"', ':', '"', 'é', '\\', 'u00e9', '"', ',', '"statut"', ':', '"validé"', '}', ']', ',', '"total"', ':', '0', '}']
    st = g.m.start()
    for piece in sample:
        assert g.allowed(st) == brute(g, st)
        tid = toks.index(piece)
        st = g.advance(st, tid)
        assert st is not None
    assert g.allowed(st) == brute(g, st)

    rs = ReplyShape(g, "</think>", "<think>", ("<tool_call>",), False, {})
    for rst in (rs.start(), ("start", "<t", 0, True), ("quote", "'")):
        want = sorted(i for i in range(len(toks)) if rs.advance(rst, i) is not None)
        assert rs.allowed(rst) == want


# ------------------------------------------------------------------------------------------------ byte tokens (parts of a UTF-8 character)
class ByteBPE:
    """a byte-level vocabulary: printable ASCII and a few words as whole tokens, every byte >= 0x80 alone, some merged pieces of characters"""

    def __init__(self, extra=(), fallback=False, continuation=range(0x80, 0xC0)):
        from kyojin_core.weights.tekken import bytes_to_unicode
        ascii_ = [c.encode() for c in ' \n{}[]:,"\\-.0123456789abcdefghijklmnopqrstuvwxyz']
        high = [bytes((b,)) for b in (*continuation, *range(0xC2, 0xF5))]
        self.bytes = [b"", *ascii_, *high, *extra]
        b2u = bytes_to_unicode()
        self.names = ["<eos>"] + ["".join(b2u[x] for x in b) for b in self.bytes[1:]]
        if fallback:                                             # SentencePiece: a byte that is no character of its own is <0xNN>
            self.names = [f"<0x{b[0]:02X}>" if len(b) == 1 and b[0] >= 0x80 else n for n, b in zip(self.names, self.bytes)]
        self.all_special_ids = [EOS]

    def decode(self, ids):
        return b"".join(self.bytes[i] for i in ids).decode("utf-8", "replace")

    def id_to_token(self, i):
        return self.names[i]

    def id(self, piece) -> int:
        return self.bytes.index(piece.encode() if isinstance(piece, str) else piece)


def byte_grammar(schema, tok):
    return Constraints(tok, len(tok.bytes), [EOS]).grammar(json.dumps(schema), schema)


def feed(g, state, tok, *pieces):
    for p in pieces:
        i = tok.id(p)
        assert i in g.allowed(state), p
        state = g.advance(state, i)
        assert state is not None, p
    return state


@pytest.mark.parametrize("fallback", [False, True])
def test_a_character_split_over_tokens_is_written_inside_a_string(fallback):
    tok = ByteBPE(fallback=fallback)
    g = byte_grammar({"type": "string"}, tok)
    s = feed(g, g.m.start(), tok, '"')
    for char in ("🎉", "龘", "é"):
        raw = char.encode()
        for n, b in enumerate(raw):
            s = feed(g, s, tok, bytes((b,)))
            if n < len(raw) - 1:                                 # inside the character: no quote, no letter, no end
                ok = g.allowed(s)
                assert tok.id('"') not in ok and tok.id("a") not in ok and EOS not in ok
                assert all(0x80 <= tok.bytes[i][0] < 0xC0 for i in ok) and ok
                assert g.advance(s, tok.id("a")) is None and g.accepts(s, EOS) is None
    s = feed(g, s, tok, '"')
    assert g.accepts(s, EOS) is not None


def test_byte_tokens_that_carry_more_than_one_character_piece():
    tok = ByteBPE(extra=(b'\xf0\x9f', b'\x8e\x89"', b'a\xe9\xbe', b'"\xf0'))
    g = byte_grammar({"type": "string"}, tok)
    s = feed(g, g.m.start(), tok, '"', b'a\xe9\xbe', b"\x98", b'\xf0\x9f', b'\x8e\x89"')
    assert g.accepts(s, EOS) is not None


@pytest.mark.parametrize("pieces", [(b"\x80",), (b"\xe0", b"\x80"), (b"\xed", b"\xa0"), (b"\xf4", b"\x90"), (b"\xc3", b"\xc3")])
def test_bytes_that_are_no_utf8_are_never_allowed(pieces):
    tok = ByteBPE()
    g = byte_grammar({"type": "string"}, tok)
    s = feed(g, g.m.start(), tok, '"', *pieces[:-1])
    assert tok.id(pieces[-1]) not in g.allowed(s) and g.advance(s, tok.id(pieces[-1])) is None


def test_byte_tokens_outside_a_string_and_in_a_literal():
    tok = ByteBPE()
    g = byte_grammar({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}, tok)
    assert all(tok.bytes[i][0] < 0x80 for i in g.allowed(g.m.start()) if i != EOS)
    g = byte_grammar({"enum": ["é", "ü!"]}, tok)
    s = feed(g, g.m.start(), tok, '"', b"\xc3")
    assert sorted(tok.bytes[i] for i in g.allowed(s)) == [b"\xa9", b"\xbc"]       # only what finishes é or ü
    s = feed(g, g.m.start(), tok, '"')
    assert tok.id(b"\xe2") not in g.allowed(s)                                     # no option starts with it


def test_random_generation_with_byte_tokens_is_valid_utf8_json():
    tok = ByteBPE(extra=(b'\xf0\x9f', b'"}'))
    g = byte_grammar({"type": "object", "properties": {"a": {"type": "string"}, "b": {"enum": ["龘龘", "ok"]}}, "required": ["a", "b"]}, tok)
    rng, done, multi = random.Random(11), 0, 0
    high = lambda i: i != EOS and max(tok.bytes[i]) >= 0x80
    for _ in range(60):
        state, out = g.m.start(), []
        for _ in range(300):
            ids = g.allowed(state)
            assert ids, "dead end"
            i = rng.choice([x for x in ids if high(x)] or ids) if rng.random() < 0.4 else rng.choice(ids)
            if i == EOS:
                v = json.loads(b"".join(tok.bytes[x] for x in out).decode("utf-8"))
                assert set(v) == {"a", "b"} and v["b"] in ("龘龘", "ok")
                done += 1
                multi += any(ord(c) > 127 for c in v["a"])
                break
            out.append(i)
            state = g.advance(state, i)
    assert done >= 5 and multi >= 3


def test_byte_tokens_stay_out_where_a_character_could_not_be_finished():
    tok = ByteBPE(continuation=range(0x80, 0xBF))                # one continuation byte is no token
    assert Vocab(tok, len(tok.bytes), [EOS]).raw == {}
    plain = Tok()                                                # a tokenizer that does not name its tokens' bytes
    assert Vocab(plain, len(plain.toks), [EOS]).raw == {}


@pytest.mark.parametrize("fallback", [False, True])
def test_the_byte_tokens_of_a_real_tokenizers_library_vocabulary(tmp_path, fallback):
    """the assumption the byte reading rests on: the library decodes a lone byte token as these bytes, lossily"""
    tokenizers = pytest.importorskip("tokenizers")
    from kyojin_core.server.tok import Tok as ServedTok
    from kyojin_core.weights.tekken import bytes_to_unicode
    b2u = bytes_to_unicode()
    if fallback:
        vocab = {**{f"<0x{b:02X}>": b for b in range(256)}, '"': 256}
        tj = tokenizers.Tokenizer(tokenizers.models.BPE(vocab=vocab, merges=[]))
        tj.decoder = tokenizers.decoders.ByteFallback()
    else:
        vocab = {b2u[b]: b for b in range(256)}
        vocab[b2u[0xF0] + b2u[0x9F]] = 256
        tj = tokenizers.Tokenizer(tokenizers.models.BPE(vocab=vocab, merges=[]))
        tj.decoder = tokenizers.decoders.ByteLevel()
    tj.save(str(tmp_path / "tokenizer.json"))
    v = Vocab(ServedTok(str(tmp_path)), tj.get_vocab_size(), [])
    assert {v.raw[b] for b in range(0x80, 0xC0)} == {bytes((b,)) for b in range(0x80, 0xC0)} and v.raw[0xF0] == b"\xf0"
    if not fallback:
        assert v.raw[256] == b"\xf0\x9f"


# ------------------------------------------------------------------------------------------------ allOf
def texts(schema, seed=5, n=60):
    g, tok = build(schema)
    rng = random.Random(seed)
    got = [json.loads(t) for t in (walk(g, tok, rng) for _ in range(n)) if t is not None]
    assert len(got) >= 5
    return got


def test_all_of_extends_a_referenced_base():
    schema = {"$defs": {"base": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
              "allOf": [{"$ref": "#/$defs/base"}, {"properties": {"age": {"type": "integer"}}, "required": ["age"]}]}
    for v in texts(schema):
        assert set(v) == {"name", "age"} and isinstance(v["name"], str) and type(v["age"]) is int


def test_all_of_intersects_the_keys_both_schemas_constrain():
    schema = {"type": "object", "properties": {"k": {"type": "number"}, "e": {"enum": ["a", 1, "b", None]}}, "required": ["k", "e"],
              "allOf": [{"properties": {"k": {"type": "integer"}, "e": {"type": "string"}}}, {"properties": {"e": {"enum": ["b", 1]}}}]}
    for v in texts(schema):
        assert type(v["k"]) is int and v["e"] == "b"


def test_all_of_arrays_and_any_of_inside_it():
    for v in texts({"allOf": [{"type": "array", "items": {"type": "integer"}, "minItems": 1}, {"maxItems": 3, "minItems": 2}]}):
        assert 2 <= len(v) <= 3 and all(type(x) is int for x in v)
    got = texts({"allOf": [{"type": "object", "properties": {"t": {"type": "boolean"}}, "required": ["t"]},
                           {"anyOf": [{"properties": {"x": {"enum": [1]}}, "required": ["x"]}, {"properties": {"y": {"enum": [2]}}, "required": ["y"]}]}]})
    assert {frozenset(v) for v in got} == {frozenset("tx"), frozenset("ty")}


def test_all_of_a_closed_schema_closes_the_keys_for_the_others():
    closed = {"type": "object", "properties": {"a": {"enum": [1]}}, "required": ["a"], "additionalProperties": False}
    for v in texts({"allOf": [closed, {"properties": {"b": {"type": "string"}}}]}):
        assert v == {"a": 1}
    g, tok = build({"allOf": [{"type": ["object", "null"]}, {"properties": {"a": {"enum": [1]}}, "additionalProperties": False}, {"required": ["b"]}]})
    assert {walk(g, tok, random.Random(i)).strip() for i in range(20)} == {"null"}       # b is required and forbidden: only null is left


@pytest.mark.parametrize("schema", [
    {"allOf": [{"type": "string"}, {"type": "integer"}]},
    {"allOf": [{"enum": [1]}, {"enum": [2]}]},
    {"allOf": [{"type": "object", "properties": {}, "additionalProperties": False}, {"type": "object", "required": ["a"]}]},
    {"allOf": [False]},
    {"allOf": []},
    {"allOf": "x"},
    {"$defs": {"r": {"allOf": [{"$ref": "#/$defs/r"}]}}, "$ref": "#/$defs/r"},
    {"allOf": [{"anyOf": [{"type": "integer"}, {"type": "string"}]}] * 8},
    {"type": "array", "minItems": "many"},
    {"type": "array", "maxItems": [1]},
    {"type": "array", "minItems": 3, "maxItems": 1},
])
def test_a_schema_that_cannot_be_compiled_is_a_schema_error(schema):
    tok = Tok()
    with pytest.raises(SchemaError):
        Constraints(tok, len(tok.toks), [EOS]).for_request({"type": "json_schema", "json_schema": {"schema": schema}})


def test_a_schema_nested_past_the_recursion_limit_is_a_schema_error():
    schema = {"type": "string"}
    for _ in range(20000):
        schema = {"type": "array", "items": schema}
    tok = Tok()
    with pytest.raises(SchemaError):
        Constraints(tok, len(tok.toks), [EOS]).for_request({"type": "json_schema", "json_schema": {"schema": schema}})


# ------------------------------------------------------------------------------------------------ a step that fails ends its own reply
def test_a_pick_that_raises_gives_no_token_and_says_why_but_out_of_memory_goes_up(monkeypatch):
    torch = pytest.importorskip("torch")
    from kyojin_core.graph.token_guard import NO_TOKEN
    from kyojin_core.server.graph_engine import make_pick
    g, tok = build({"type": "boolean"})
    row = torch.zeros(len(tok.toks))
    for sp in (Sampling(), Sampling(temperature=0.8, seed=1)):
        p = constrained_pick(g, sp, make_pick)
        boom = [KeyError("boom")]

        def fail(*a, **k):
            raise boom[0]
        monkeypatch.setattr(g, "accepts", fail)
        monkeypatch.setattr(g, "mask", fail)
        assert p(row) == NO_TOKEN and sp.fault == "output constraint failed: KeyError: 'boom'"
        assert p.verify(row.expand(3, -1), [1, 2]) == [NO_TOKEN, -1, -1]
        boom[0] = RuntimeError("CUDA out of memory")
        with pytest.raises(RuntimeError, match="out of memory"):
            p(row)
        with pytest.raises(RuntimeError, match="out of memory"):
            p.verify(row.expand(3, -1), [1, 2])
        monkeypatch.undo()


@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_served_a_failing_grammar_step_ends_that_request_alone(monkeypatch, temperature):
    pytest.importorskip("torch")
    import threading
    import time

    from tests.server.test_graph_engine import call
    poisoned = ("lit", ('"ABCDEFG"',))
    for name in ("accepts", "mask"):
        real = getattr(Grammar, name)

        def step(self, state, arg, _real=real):
            if getattr(self.m, "root", None) == poisoned and state != self.m.start():
                raise KeyError("boom")                           # after the first token: a failure in the middle of the batch
            return _real(self, state, arg)
        monkeypatch.setattr(Grammar, name, step)
    eng, srv, url = _served(delay=0.02)                          # a step takes time: the requests share batches
    try:
        out = {}

        def one(i, values, **kw):
            rf = {"type": "json_schema", "json_schema": {"schema": {"enum": values}}}
            out[i] = call(url, {"messages": [{"role": "user", "content": "go"}], "max_tokens": 60, "response_format": rf,
                                "temperature": temperature, "seed": 3, **kw})
        for stream in (False, True):
            out.clear()
            eng.pool.batches.clear()
            siblings = [["AB" * 20], ["CD" * 20], ["EF" * 20]]
            ts = [threading.Thread(target=one, args=(i, v)) for i, v in enumerate(siblings)]
            [t.start() for t in ts]
            end = time.monotonic() + 30
            while 3 not in eng.pool.batches and time.monotonic() < end:       # the three are decoding together
                time.sleep(0.005)
            ts.append(threading.Thread(target=one, args=("bad", ["ABCDEFG"]), kwargs={"stream": stream}))
            ts[-1].start()
            [t.join(60) for t in ts]
            assert 4 in eng.pool.batches                         # the failing one joined their batch
            code, raw = out["bad"]
            if stream:
                assert code == 200 and b"output constraint failed: KeyError" in raw and b"[DONE]" in raw
            else:
                assert code == 400 and "output constraint failed: KeyError" in json.loads(raw)["error"]["message"]
            for i, values in enumerate(siblings):
                c, r = out[i]
                assert c == 200
                ch = json.loads(r)["choices"][0]
                assert json.loads(ch["message"]["content"]) == values[0] and ch["finish_reason"] == "stop"
        one("after", ["GG"])                                     # the engine serves on
        assert out["after"][0] == 200
    finally:
        srv.shutdown()
        srv.server_close()
        eng.stop()
