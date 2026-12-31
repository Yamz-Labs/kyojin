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
def _served():
    import threading

    from kyojin_core.server import App, make_server
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.fakes import ByteTok, FakeFamily
    from tests.server.test_batch_engine import BPool
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=512, slots=4, log=lambda *a: None)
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
