"""bit-identity of moe_experts_coop_shared with its shared expert on the side stream vs the serial reference (the previous code path, rebuilt
here from the same EK pieces on the current stream), eager and captured in a CUDA graph, on the first moe_shared layer of a real pack.
usage: python tools/moe_shared_side_parity.py PACK [--rows 1,2,4,8]"""
import argparse
import os
import sys

sys.path.insert(0, os.getcwd())
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--rows", default="1,2,4,8")
a = ap.parse_args()
from kyojin_core.backends import exl3_kernels as EK  # noqa: E402
from kyojin_core.backends import linear_merge as LMC  # noqa: E402
from kyojin_core.ext import load_ext  # noqa: E402
from kyojin_core.graph.exec import run_node  # noqa: E402
from kyojin_core.graph.program import Span, compile_program  # noqa: E402
from kyojin_core.graph.spec import Graph  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402

pk = load_pack(a.pack, "cuda", None)
be, W, g = pk.backend, pk.weights, pk.graph
prog = compile_program(g, be.fused_patterns())
span = next(s for s in prog.steps if isinstance(s, Span) and s.pattern.startswith("moe_shared"))
ex, sh_n = span.nodes[0], span.nodes[1]
gl = span.nodes[2] if len(span.nodes) == 5 else None
route = next(n for n in g.nodes if n.block == "moe_route" and set(n.outs) == set(ex.ins[1:]))
sub = Graph(g.model_type, g.config, (ex.ins[0],), tuple(span.outs), [route] + list(span.nodes))
LMC.plan_graph(sub, W, be, sliced=True)
H = int(W(ex.weights["down"]).shape[-2])
kw = dict(gate=W(ex.weights["gate"]), up=W(ex.weights["up"]), down=W(ex.weights["down"]), sh_gate=W(sh_n.weights["gate"]),
          sh_up=W(sh_n.weights["up"]), sh_down=W(sh_n.weights["down"]), sh_scalar=W(gl.weights["weight"]) if gl is not None else None)
print(f"layer pattern {span.pattern} H {H}", flush=True)


def serial(x, sel, w):                                  # the previous moe_experts_coop_shared body (everything on the current stream)
    ext = load_ext()
    st = EK._state(be)
    stk = EK.get_expert_stack(be, kw["gate"], kw["up"], kw["down"], purpose="dec")
    x2 = x.reshape(-1, H)
    sel2 = sel.reshape(-1, sel.shape[-1])
    R, topk = x2.shape[0], sel2.shape[1]
    og, ou, od = EK._op(be, kw["sh_gate"]), EK._op(be, kw["sh_up"]), EK._op(be, kw["sh_down"])
    gw = EK._half_vec(be, kw["sh_scalar"], H) if kw["sh_scalar"] is not None else None
    xh = x2.to(torch.float16).contiguous()
    g_, u_ = og(xh, st), ou(xh, st)
    from kyojin_core.ext import portable_glue
    a_ = portable_glue.swiglu(g_, u_, out_dtype=torch.float16)
    sh = od.inner.forward(a_.contiguous(), {}, torch.float32)
    _, _, bufs = EK._ws(stk.dev)
    y = EK.moe_experts_coop(ext, stk, xh, sel2.to(torch.long).contiguous(), w.reshape(R, topk).to(torch.float16).contiguous(), bufs, 0.0,
                            sh_out=sh.contiguous(), sh_gate_w=gw, out_dtype=x.dtype)
    return y.view(*x.shape)


def side(x, sel, w):
    y = EK.moe_experts_coop_shared(be, x, sel, w, **kw)
    assert y is not None
    return y


def graphed(fn, *args):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(*args)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        out = fn(*args)
    gr.replay()
    torch.cuda.synchronize()
    return out.clone(), gr


ok = True
torch.manual_seed(0)
for R in [int(r) for r in a.rows.split(",")]:
    for trial in range(3):
        x = torch.randn(R, H, device="cuda", dtype=torch.float32) * (1 + trial)
        vals = {ex.ins[0]: x}
        run_node(be, route, vals, W, {})
        sel, w = vals[ex.ins[1]], vals[ex.ins[2]]
        ys = serial(x, sel, w).clone()
        ye = side(x, sel, w).clone()
        yg, gr = graphed(side, x, sel, w)
        ysg, gr2 = graphed(serial, x, sel, w)
        e1, e2, e3 = torch.equal(ys, ye), torch.equal(ys, yg), torch.equal(ys, ysg)
        ok &= e1 and e2 and e3
        print(f"R={R} trial {trial}: eager side == serial {e1}, graph side == serial {e2}, graph serial == serial {e3}, "
              f"|y| {float(ys.abs().max()):.3f}, maxabs side-serial {float((ye - ys).abs().max()):.3e}", flush=True)
        del gr, gr2
print("PARITY_OK" if ok else "PARITY_FAIL", flush=True)
