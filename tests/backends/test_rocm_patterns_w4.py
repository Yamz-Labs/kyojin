"""The fused spans of the Strix table (graph/pattern_plan.py walked by graph/span_walk.py) on the REAL Inkling graph: fused fn vs the per-node run
(the oracle) on the same inputs and the same starting state, over prefill-size and decode steps through the same ring. attn_in_proj: the .so is HIP
only, so its test runs the real plane / segment building with a fake launcher that multiplies the dequantised planes."""
import json
import os

import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.graph import build, from_gguf_meta
from kyojin_core.graph.exec import run_nodes
from kyojin_core.graph.program import Span, compile_program
from kyojin_core.backends.torch_rocm import Raw, TorchRocmBackend
from kyojin_core.backends.torch_ref import new_state
from kyojin_core.backends import torch_patterns as AIP

HERE = os.path.join(os.path.dirname(__file__), "..", "graph")
META = json.load(open(os.path.join(HERE, "inkling2_mini_meta.json")))
TENSORS = set(open(os.path.join(HERE, "inkling2_mini_tensors.txt")).read().split("\n"))
D = 2304
NEED_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="the glue kernels need a GPU")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def graph_and_program():
    g = build(from_gguf_meta(META), TENSORS)
    return g, compile_program(g, TorchRocmBackend("cpu").fused_patterns())


def first_spans(prog, pattern):
    """one span per distinct block-sequence variant of `pattern`"""
    seen, out = set(), []
    for s in prog.steps:
        if isinstance(s, Span) and s.pattern == pattern:
            key = tuple((n.block, n.params.get("mode"), n.params.get("n_query"), n.params.get("dynamic")) for n in s.nodes)
            if key not in seen:
                seen.add(key); out.append(s)
    return out


OUT_DIM = {"attn_q": 3072, "attn_k": 1024, "attn_v": 1024, "attn_rel": 384, "attn_k_conv_proj": 32, "attn_v_conv_proj": 32, "attn_sink_proj": 24, "attn_gate": 3072}


def make_weight_fn(span, g, gen, raw_q8=False):
    cache = {}

    def shape_of(node, role, name):
        b = node.block
        if b == "depth_mix": return (node.params["n_query"], D)
        if b == "rmsnorm": return (D,)
        if b == "loop_control": return {"down": (64, 2 * D), "gain": (D, 64), "forget": (D, 64)}[role]
        if b == "short_conv": return (node.params["channels"], 4)
        if b == "head_norm_clip": return (node.params["dim"],)
        if b == "rel_bias_table": return (node.params["extent"], 16)
        if b == "linear": return (OUT_DIM[name.split(".", 2)[2].rsplit(".", 1)[0]], D)
        raise KeyError(b)

    def weight(name):
        if name not in cache:
            node, role = next((n, r) for n in span.nodes for r, nm in n.weights.items() if nm == name)
            sh = shape_of(node, role, name)
            t = torch.randn(*sh, generator=gen) * (0.02 if node.block == "linear" else 1.0)
            if role == "scale": t = 1 + 0.1 * t
            if role in ("down", "gain", "forget"): t = t * 0.05
            if role == "query": t = t * 0.1
            cache[name] = t.to(DEV)
        return cache[name]
    return weight


def make_inputs(span, T, gen, pos0):
    vals = {}
    for v in span.ins:
        suf = v.rsplit(".", 1)[-1]
        if v == "pos": vals[v] = torch.arange(pos0, pos0 + T)
        elif suf in ("q", "Qn"): vals[v] = torch.randn(T, 3072, generator=gen) * 3
        elif suf in ("k", "v"): vals[v] = torch.randn(T, 1024, generator=gen)
        elif suf == "r": vals[v] = torch.randn(T, 384, generator=gen)
        elif suf in ("dk", "dv"): vals[v] = torch.randn(T, 32, generator=gen) * 0.3
        else: vals[v] = torch.randn(T, D, generator=gen)
    return {k: t.to(DEV) for k, t in vals.items()}


def states_for(g):
    return {s: new_state(s, spec) for s, spec in g.states.items()}


def cmp(a, b, name, cos=0.9999):
    a, b = a.float().flatten(), b.float().flatten()
    c = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    assert c >= cos, (name, c, float((a - b).abs().max()))


@NEED_GPU
def test_mix_pair_equals_two_blocks_bitwise():
    g, prog = graph_and_program()
    spans = first_spans(prog, "mix_pair")
    assert spans
    for span in spans:
        gen = torch.Generator().manual_seed(0)
        w = make_weight_fn(span, g, gen)
        be = TorchRocmBackend(DEV)
        fn = {n: f for n, _, f in be.fused_patterns()}["mix_pair"]
        for T in (1, 3, 8, 12):
            vals = make_inputs(span, T, gen, 0)
            ref, got = run_nodes(be, span, vals, w, {}), fn(be, span, vals, w, {})
            assert all(torch.equal(got[o], ref[o]) for o in span.outs), (T, max(float((got[o] - ref[o]).abs().max()) for o in span.outs))
        assert be.span_walker.fires.get("mix_pair"), be.span_walker.fires


@NEED_GPU
@pytest.mark.parametrize("pattern,direct", [("kv_conv_clip", True), ("mix_ctl_norm", True), ("mix_ctl_norm", False)])
def test_fused_equals_per_node(pattern, direct, monkeypatch):
    from kyojin_core.backends.torch_kernels import ROCM as K
    if not direct:                                                           # True: zero-copy mix kernel (states read in place), False: the bank path
        monkeypatch.setattr(K._kern("glue_depth_mix"), "direct_ok", lambda *a, **k: False)
    g, prog = graph_and_program()
    for span in first_spans(prog, pattern):
        gen = torch.Generator().manual_seed(0)
        w = make_weight_fn(span, g, gen)
        be, ref_be = TorchRocmBackend(DEV), TorchRocmBackend(DEV)
        fn = {n: f for n, _, f in be.fused_patterns()}[pattern]
        st_a, st_b = states_for(g), states_for(g)
        pos0 = 0
        for T in (1, 1, 3, 1):                                               # decode / verify rows through the same ring
            vals = make_inputs(span, T, gen, pos0)
            be._cur_pos = ref_be._cur_pos = torch.arange(pos0, pos0 + T, device=DEV)
            ref = run_nodes(ref_be, span, vals, w, st_a)
            got = fn(be, span, vals, w, st_b)
            assert set(got) == set(span.outs)
            for o in span.outs:
                assert got[o].shape == ref[o].shape, (pattern, o)
                cmp(got[o], ref[o], f"{pattern}:{o}")
            pos0 += T
        fired = be.span_walker.fires                                         # the kernels really ran (not the per-block fallback)
        if pattern == "kv_conv_clip":
            assert fired.get("qr_clip") and any(k.startswith("conv") for k in fired), fired
        else:
            assert any(k.startswith("mix") for k in fired) and any(k.startswith("rms_w") or k == "mix_norm" for k in fired), fired


def q8_bytes(N, K, gen):
    """random Q8_0 matrix: GGUF bytes uint8 [N, K/32*34] and its dequantised fp32"""
    q = torch.randint(-127, 128, (N, K // 32, 32), generator=gen, dtype=torch.int8)
    d = (torch.rand(N, K // 32, generator=gen) * 0.01 + 0.001).half()
    raw = torch.cat([d.view(torch.uint8).reshape(N, K // 32, 2), q.view(torch.uint8)], -1).reshape(N, -1)
    return raw, (q.float() * d.float()[..., None]).reshape(N, K)


@NEED_GPU
def test_attn_in_proj_is_one_launch_over_stored_planes(monkeypatch):
    g, prog = graph_and_program()
    launched = []

    def fake_launch(be_, segs, xs, T):                                      # what the .so does: out = x[xi] @ W.T over the stored planes
        launched.append([s.name for s in segs])
        for s in segs:
            W = (s.w.float().reshape(s.rows, -1, 32) * s.sc.float()[..., None]).reshape(s.rows, -1) if s.sc is not None else s.w.float()
            s.out = (xs[s.xi] @ W.T)
    monkeypatch.setattr(AIP, "launch", fake_launch)
    monkeypatch.setattr(TorchRocmBackend.K, "segmented", lambda K, T=1: True)     # planes() asks for the HIP library: it has no CUDA build
    for span in first_spans(prog, "attn_in_proj"):
        gen = torch.Generator().manual_seed(2)
        dense, raws = {}, {}
        for n in span.nodes:
            nm = n.weights["weight"]
            N = OUT_DIM[nm.split(".", 2)[2].rsplit(".", 1)[0]]
            raw, dq = q8_bytes(N, D, gen)
            raws[nm], dense[nm] = Raw(raw.to(DEV), "q8_0"), dq.to(DEV)
        vals = make_inputs(span, 4, gen, 0)
        be = TorchRocmBackend(DEV)
        fn = {n: f for n, _, f in be.fused_patterns()}["attn_in_proj"]
        ref = run_nodes(be, span, vals, lambda n: dense[n], {})
        got = fn(be, span, vals, lambda n: raws[n], {})
        assert launched[-1] == [n.outs[0] for n in span.nodes]              # ONE launch, all segments
        for o in span.outs:
            cmp(got[o], ref[o], f"attn_in_proj:{o}", cos=0.99999)


def test_attn_gate_span_and_backend_gate_equal_attention_then_sigmoid_gate(monkeypatch):
    """attn_gate: one span per attention application (the gate linear is hoisted out of the way); the backend's gate= path equals attention then
    sigmoid_gate (CPU = the per-block fallback inside the method); the span fn passes the gate value, and falls back per block on round_sigmoid / off switch"""
    from kyojin_core.graph import span_fns as SF
    g, prog = graph_and_program()
    spans = [s for s in prog.steps if isinstance(s, Span) and s.pattern == "attn_gate"]
    assert len(spans) == 48 and all([n.block for n in s.nodes] == ["attn_gqa_bias_sink", "sigmoid_gate"] for s in spans)
    be = TorchRocmBackend("cpu")
    nh, nkv, hd, ext, T = 4, 2, 64, 16, 3
    gen = torch.Generator().manual_seed(5)
    q, k, v = torch.randn(T, nh, hd, generator=gen), torch.randn(T, nkv, hd, generator=gen), torch.randn(T, nkv, hd, generator=gen)
    tab, sinks, pos, gt = torch.randn(T, nh, ext, generator=gen), torch.randn(T, nh, generator=gen), torch.arange(T), torch.randn(T, nh * hd, generator=gen)
    kw = dict(n_head=nh, n_kv=nkv, head_dim=hd, glob=True, window=0, ext=ext)
    ref = be.sigmoid_gate(be.attn_gqa_bias_sink(q, k, v, tab, sinks, pos, state={}, **kw), gt)
    got = be.attn_gqa_bias_sink(q, k, v, tab, sinks, pos, state={}, gate=gt, **kw)
    assert torch.equal(got, ref)
    span = spans[0]
    a, sg = span.nodes
    seen = []

    class Fake:
        def attn_gqa_bias_sink(self, *ins, state, gate=None, **p):
            seen.append(("attn", gate is not None))
            return ins[0] * 2
        def sigmoid_gate(self, x, g, round_sigmoid=False):
            seen.append(("sg", round_sigmoid))
            return x + g
    vals = {v_: torch.full((1, 4), float(i)) for i, v_ in enumerate(span.ins)}
    st = {a.state: {}}
    out = SF.attn_gate(Fake(), span, vals, lambda n: None, st)
    assert seen == [("attn", True)] and set(out) == {sg.outs[0]}
