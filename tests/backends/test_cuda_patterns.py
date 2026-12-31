"""CUDA step-compiler patterns: span fn == per-node fallback, on a reduced real-shape Inkling graph (D 2304, 24 heads, hd 128, looped core, global + sliding layers).
Both arms run the SAME backend; the only difference is the compiled Program (patterns) vs the plain node list. MoE route/experts are stubbed identically on both arms (they are served
kernels called by the backend, not by the patterns). Skipped without CUDA + the served kernel directory."""
import copy
import json
import os

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_kernels import CUDA as blocks  # noqa: E402
pytestmark = pytest.mark.skipif(not blocks.available(), reason="no CUDA device / served kernels")

from kyojin_core.backends.cuda.backend import CudaBackend
from kyojin_core.backends.torch_ref import new_state
from kyojin_core.graph import build, from_gguf_meta
from kyojin_core.graph.program import ProgramExecutor, Span, compile_program
from kyojin_core.graph.spec import Graph

HERE = os.path.join(os.path.dirname(__file__), "..", "graph")
META = json.load(open(os.path.join(HERE, "inkling2_mini_meta.json")))
D, NH, NKV, HD, NREL, EXT = 2304, 24, 8, 128, 16, 1024


class StubMoe(CudaBackend):
    """route / experts identical on both arms (torch, deterministic); everything else is the real CudaBackend"""
    def moe_route(self, x, *, top_k, score, norm, scale, router, bias=None, eps=1e-20):
        return self.ref.moe_route(x, top_k=top_k, score=score, norm=norm, scale=scale, router=router, bias=bias, eps=eps)

    def moe_experts(self, x, sel, w, *, act, n_expert, down, gate_up=None, **kw):
        return (x @ down) * w.sum(-1, keepdim=True) * 0.01


def small_graph():
    m = copy.deepcopy(META)
    m["inkling2.block_count"] = 6
    m["inkling2.num_loops"] = 2
    m["inkling2.loop.core_start"], m["inkling2.loop.core_end"] = 1, 3
    m["inkling2.attention.head_count"], m["inkling2.attention.head_count_kv"] = [NH] * 6, [NKV] * 6
    m["inkling2.attention.sliding_window_pattern"] = [True, False, True, False, True, False]
    m["inkling2.attn_res.block_size"] = 2
    m["inkling2.expert_count"] = 128
    g = build(from_gguf_meta(m), None)
    nodes = [n for n in g.nodes if n.block not in ("embed", "lm_head")]
    return Graph("inkling2", g.config, ("emb", "pos"), ("hidden",), nodes, g.states)


def make_weights(g, dev):
    torch.manual_seed(0)
    W = {}
    for n in g.nodes:
        for role, name in n.weights.items():
            if name in W:
                continue
            leaf = name.split(".", 2)[-1] if name.startswith("blk.") else name
            if n.block == "linear":
                shp = {"attn_q": (NH * HD, D), "attn_k": (NKV * HD, D), "attn_v": (NKV * HD, D), "attn_rel": (NH * NREL, D), "attn_k_conv_proj": (NKV * 4, D),
                       "attn_v_conv_proj": (NKV * 4, D), "attn_sink_proj": (NH, D), "attn_gate": (NH * HD, D), "attn_output": (D, NH * HD)}[leaf.split(".")[0]]
                W[name] = torch.randn(shp, device=dev) * 0.02
            elif n.block == "depth_mix":
                W[name] = torch.randn(64, D, device=dev) * 0.5
            elif n.block == "loop_control":
                W[name] = torch.randn({"down": (64, 2 * D), "gain": (D, 64), "forget": (D, 64)}[role], device=dev) * 0.05
            elif n.block == "short_conv":
                W[name] = torch.randn(n.params["channels"], 4, device=dev) * 0.4
            elif n.block == "rmsnorm":
                W[name] = 1.0 + 0.2 * torch.randn(D, device=dev)
            elif n.block == "head_norm_clip":
                W[name] = 1.0 + 0.2 * torch.randn(n.params["dim"], device=dev)
            elif n.block == "rel_bias_table":
                W[name] = torch.randn(EXT, NREL, device=dev) * 0.3
            elif n.block == "moe_route":
                W[name] = torch.randn(128, D, device=dev) * 0.05 if role == "router" else torch.randn(128, device=dev) * 0.01
            elif n.block == "moe_experts":
                W[name] = torch.randn(D, D, device=dev) * 0.02 if role == "down" else None
            else:
                raise AssertionError((n.block, name))
    return W


def cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(a @ b / (a.norm() * b.norm()))


def run_arms(chunks, patterns=True):
    dev = "cuda"
    g = small_graph()
    W = make_weights(g, dev)
    be = StubMoe(dev)
    prog = compile_program(g, be.fused_patterns())
    plain = compile_program(g, [])
    ea = ProgramExecutor(prog, be, W.get, new_state=new_state)
    eb = ProgramExecutor(plain, be, W.get, new_state=new_state)
    torch.manual_seed(1)
    pos, res = 0, []
    for T in chunks:
        x = torch.randn(T, D, device=dev)
        p = torch.arange(pos, pos + T, device=dev)
        a = ea.run(emb=x, pos=p)["hidden"]
        b = eb.run(emb=x, pos=p)["hidden"]
        pos += T
        res.append((T, cos(a, b), float((a - b).abs().max()), bool(torch.equal(a, b))))
    return prog, res, be.span_walker.fires


def _hidden(chunks, fires):
    g = small_graph()
    W = make_weights(g, "cuda")
    be = StubMoe("cuda")
    ex = ProgramExecutor(compile_program(g, be.fused_patterns()), be, W.get, new_state=new_state)
    torch.manual_seed(1)
    pos, out = 0, []
    for T in chunks:
        x = torch.randn(T, D, device="cuda")
        out.append(ex.run(emb=x, pos=torch.arange(pos, pos + T, device="cuda"))["hidden"].clone())
        pos += T
    fires.update(be.span_walker.fires)
    return out


def test_program_has_the_five_spans():
    g = small_graph()
    prog = compile_program(g, StubMoe("cuda").fused_patterns())
    spans = prog.stats()["spans"]
    assert {"attn_in_proj", "attn_gate", "moe_ffn", "kv_conv_clip"} <= set(spans), spans       # the attention output now fires as attn_gate
    print(prog.stats())


def test_span_fns_equal_per_node_prefill_then_decode():
    prog, res, fires = run_arms([5, 1, 1, 1, 3, 1])
    print("FIRES", fires)
    for k in ("mix_norm", "control", "conv_add", "conv_l2clip", "conv_rms", "proj_cat"):                        # the bare `conv` span is folded into conv_add / conv_l2clip / conv_rms
        assert fires.get(k), (k, fires)
    assert fires.get("rms_w") or fires.get("rms_w_multi"), fires
    assert fires.get("mix_pair"), fires                       # the looped core's message mixes (same states) share one launch
    for T, c, mx, eq in res:
        print("T", T, "cos", c, "max_abs", mx, "bit_exact", eq)
        assert c >= 0.9999, (T, c)
    assert any(isinstance(s, Span) for s in prog.steps)


def test_fallback_rows_gt_8_and_back():
    _, res, _ = run_arms([6, 12, 1, 1, 9, 1])          # T > 8 leaves the kernel contract: ring <-> hist conversion
    for T, c, mx, eq in res:
        print("T", T, "cos", c, "max_abs", mx)
        assert c >= 0.9999, (T, c)
