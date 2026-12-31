import json, os
from kyojin_core.graph import build, from_gguf_meta
from kyojin_core.graph.program import compile_program, Span, ProgramExecutor

HERE = os.path.dirname(__file__)
META = json.load(open(os.path.join(HERE, "inkling2_mini_meta.json")))
TENSORS = set(open(os.path.join(HERE, "inkling2_mini_tensors.txt")).read().split("\n"))
PAT = [("attn_in_proj", ("linear+",)), ("attn_out", ("linear", "attn_gqa_bias_sink", "linear", "sigmoid_gate", "linear", "short_conv")),
       ("moe_ffn", ("depth_mix", "loop_control*", "rmsnorm", "moe_route", "moe_experts", "short_conv", "add"))]


def test_spans_and_liveness_on_inkling():
    g = build(from_gguf_meta(META), TENSORS)
    p = compile_program(g, [(n, b, None) for n, b in PAT])
    st = p.stats()
    assert st["spans"] == {"attn_in_proj": 48, "attn_out": 48, "moe_ffn": 48}, st
    assert st["steps"] < st["nodes"]
    for s in p.steps:
        if isinstance(s, Span):
            assert s.outs
            read_later = {v for n in g.nodes[g.nodes.index(s.nodes[-1]) + 1:] for v in n.ins} | set(g.outputs)
            assert set(s.outs) <= read_later                          # exports only what is read later
            assert not set(s.ins) & {o for n in s.nodes for o in n.outs}


def test_no_patterns_is_the_executor_node_list():
    g = build(from_gguf_meta(META), TENSORS)
    p = compile_program(g, [])
    assert p.steps == g.nodes


def test_hoist_moves_later_readers_of_the_run_inputs_and_keeps_topological_order():
    """'linear+^': the sink / gate linears (inputs = the q stream only) join the q k v r run; every node still reads values produced before it"""
    g = build(from_gguf_meta(META), TENSORS)
    p = compile_program(g, [("attn_in_proj", ("linear+^",), None)])
    spans = [s for s in p.steps if isinstance(s, Span)]
    assert len(spans) == 48 and all(len(s.hoisted) == 2 for s in spans)
    assert {n.id.rsplit(".", 1)[1] for s in spans for n in s.nodes if n.id in s.hoisted} == {"sink", "gate"}
    order = [n for s in p.steps for n in (s.nodes if isinstance(s, Span) else [s])]
    assert sorted(n.id for n in order) == sorted(n.id for n in g.nodes)
    seen = set(g.inputs) if hasattr(g, "inputs") else set()
    seen |= {v for n in g.nodes for v in n.ins} - {o for n in g.nodes for o in n.outs}
    for n in order:
        assert set(n.ins) <= seen, n.id
        seen |= set(n.outs)
    assert compile_program(g, [("attn_in_proj", ("linear+",), None)]).stats()["spans"] == {"attn_in_proj": 144}   # without hoisting: sink and gate are one launch each
    assert all(not s.hoisted for s in compile_program(g, [("attn_in_proj", ("linear+",), None)]).steps if isinstance(s, Span))


def test_span_does_not_export_a_value_whose_name_is_produced_again():
    """Inkling names the attention output and the o-proj output alike ('{t}.o'): the postconv reads the o-proj one, so a span ending at sigmoid_gate
    must not export the attention value (a fused attention + gate may then skip writing it)"""
    g = build(from_gguf_meta(META), TENSORS)
    p = compile_program(g, [("attn_in_proj", ("linear+^",), None), ("attn_gate", ("attn_gqa_bias_sink", "sigmoid_gate"), None)])
    spans = [s for s in p.steps if isinstance(s, Span) and s.pattern == "attn_gate"]
    assert len(spans) == 48
    for s in spans:
        a, sg = s.nodes
        assert s.outs == (sg.outs[0],), s.outs
        assert sum(a.outs[0] in n.outs for n in g.nodes) == 2                 # the name really is produced twice (else this test proves nothing)
