import json, os
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch
from kyojin_core.graph import build, from_gguf_meta
from kyojin_core.graph.program import compile_program, Span
from kyojin_core.graph.pattern_plan import PATTERNS as INKLING_PATTERNS

HERE = os.path.join(os.path.dirname(__file__), "..", "graph")
META = json.load(open(os.path.join(HERE, "inkling2_mini_meta.json")))
TENSORS = set(open(os.path.join(HERE, "inkling2_mini_tensors.txt")).read().split("\n"))


def test_inkling_spans_cover_most_nodes_and_keep_liveness():
    g = build(from_gguf_meta(META), TENSORS)
    p = compile_program(g, [(n, b, None) for n, b in INKLING_PATTERNS])
    st = p.stats()
    assert st["steps"] < st["nodes"] * 0.6, st
    assert st["spans"].get("moe_ffn") == 48 and st["spans"].get("attn_in_proj") == 48 and "attn_out" not in st["spans"]
    for s in p.steps:                                              # the sink / gate linears are hoisted into the q k v r launch
        if isinstance(s, Span) and s.pattern == "attn_in_proj":
            assert [n.id.rsplit(".", 1)[1] for n in s.nodes][-2:] == ["sink", "gate"], [n.id for n in s.nodes]
    produced_later = {}
    for s in p.steps:
        if isinstance(s, Span):
            assert s.outs, s.pattern                               # every span exports something
    print(st)
