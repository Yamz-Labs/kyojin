"""The Inkling graph cut into steps with the block-pattern table the served lanes fuse (docs/catalog/step_patterns_inkling.md):
every application matches each pattern exactly once, and the program with identity (fallback) fns equals the plain Executor."""
import json, os
import pytest
from kyojin_core.graph import build, from_gguf_meta
from kyojin_core.graph.program import compile_program, Span

HERE = os.path.dirname(__file__)
META = json.load(open(os.path.join(HERE, "inkling2_mini_meta.json")))
TENSORS = set(open(os.path.join(HERE, "inkling2_mini_tensors.txt")).read().split("\n"))

PATTERNS = [
    ("attn_in_proj", ("linear+",), None),
    ("kv_conv_clip", ("short_conv", "short_conv", "head_norm_clip+"), None),
    ("attn_out", ("linear", "sigmoid_gate", "linear", "short_conv", "add*"), None),
    ("moe_ffn", ("rmsnorm", "moe_route", "moe_experts", "short_conv", "add"), None),
]


def test_each_application_matches_every_pattern_once():
    g = build(from_gguf_meta(META), TENSORS)
    p = compile_program(g, PATTERNS)
    st = p.stats()
    n_app = META["inkling2.block_count"]
    assert st["spans"]["kv_conv_clip"] == n_app and st["spans"]["attn_out"] == n_app and st["spans"]["moe_ffn"] == n_app
    assert st["spans"]["attn_in_proj"] >= n_app
    assert st["steps"] < len(g.nodes) // 2                          # 1475 nodes -> a few hundred steps
    for s in p.steps:
        if isinstance(s, Span):                                     # a span exports only what is read later
            assert set(s.outs) <= {o for n in s.nodes for o in n.outs}


def test_program_with_fallback_equals_executor():
    torch = pytest.importorskip("torch")
    from kyojin_core.graph import Executor
    from kyojin_core.graph.program import ProgramExecutor
    g = build(from_gguf_meta(META), TENSORS)
    calls = []

    class Fake:
        name = "fake"
    two = {"moe_route": 2}
    for b in g.required_blocks():
        def mk(b):
            def f(*ins, **kw):
                calls.append(b)
                n = kw["n_query"] if b == "depth_mix" else two.get(b, 1)
                v = tuple(float(len(calls)) for _ in range(n))
                return v if n > 1 else v[0]
            return f
        setattr(Fake, b, staticmethod(mk(b)))
    w, ns = (lambda name: object()), (lambda s, spec: {})
    a = Executor(g, Fake(), w, new_state=ns).run(tokens=[1], pos=[0])
    calls.clear()
    b = ProgramExecutor(compile_program(g, PATTERNS), Fake(), w, new_state=ns).run(tokens=[1], pos=[0])
    assert a == b
