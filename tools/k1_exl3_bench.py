"""K1: EXL3 binding parity (rel err vs the dequantised reference) + microbench (us) on real weights. Runner job; args: <model_dir> [max_shapes=6].
Reference = kyojin_core.ref.exl3 oracle dequant (independent of the served kernels) + fp32 matmul. Microbench: core binding vs the served LinearEXL3.forward called
directly on the same parts (the served engine's own call) vs a dense fp16 matmul on the dequantised weight."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch
from kyojin_core.add import source, wire
from kyojin_core.backends import exl3_kernels as K

torch.set_grad_enabled(False)
path = os.path.expanduser(sys.argv[1])
maxn = int(sys.argv[2]) if len(sys.argv) > 2 else 6
config = source.read_config(path, source.detect_format(path))
ws = wire.open_ws(path, config)


class Owner:
    dev = torch.device("cuda")


def bench(fn, n=60):
    for _ in range(8):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / n


seen, picks = set(), []
cand = []
for n in ws.names():
    try:
        t = ws.get(n)
    except Exception:
        continue
    if getattr(t, "fmt", None) == "exl3" and len(t.shape) == 2:
        cand.append((t.shape[0] * t.shape[1], n))
cand.sort()                                            # smallest first: the CPU oracle dequant is the slow part
for _, n in cand[::max(1, len(cand) // (maxn * 3))]:
    try:
        t = ws.get(n)
    except Exception:
        continue
    if getattr(t, "fmt", None) == "exl3" and tuple(t.shape) not in seen and len(t.shape) == 2:
        seen.add(tuple(t.shape))
        picks.append(t)
    if len(picks) >= maxn:
        break
print("K1 backend", "hip" if getattr(torch.version, "hip", None) else "cuda", "served_tree", K.served_tree(), "shapes", [tuple(t.shape) for t in picks], flush=True)
res = []
o = Owner()
kind = "rocm" if getattr(torch.version, "hip", None) else "cuda"
from kyojin_core.backends import registry
be = registry.composed(kind)("cuda")                       # the registry-composed backend of the device: Exl3Mixin must be in front of the chain
print("K1 composed", kind, [c.__name__ for c in type(be).__mro__][:3], flush=True)
for t in picks:
    nout, kin = t.shape
    op = K._op(o, t)
    r = {"name": t.name, "shape": [nout, kin], "kernel": op.inner is not None, "err": op.err}
    Wd = op.dense().float().cuda()                            # [nout, kin] oracle
    ref_inner = None
    try:
        ref_inner = K.served_linear()(None, kin, nout, suh=op.parts.get("suh"), svh=op.parts.get("svh"), trellis=op.parts["trellis"], mcg=op.parts.get("mcg"),
                                       mul1=op.parts.get("mul1"), bias=None, key="direct")
    except Exception as e:
        r["direct_err"] = repr(e)
    for rows in (1, 8, 64, 512):
        g = torch.Generator(device="cuda").manual_seed(rows)
        x = torch.randn(rows, kin, device="cuda", generator=g).half()
        y = be.linear(x, weight=t)                             # through the registry-composed backend (mixin -> served kernels)
        yr = x.float() @ Wd.T
        c = {"rel_err": float((y.float() - yr).norm() / yr.norm()), "core_us": bench(lambda: K.linear(o, x, t))}
        if ref_inner is not None:
            c["served_us"] = bench(lambda: ref_inner.forward(x, {}, torch.float16))
        Wh = Wd.half()
        c["dense_fp16_us"] = bench(lambda: x @ Wh.T)
        r["rows%d" % rows] = c
        print("K1 %s rows %d %s" % (t.name, rows, json.dumps(c)), flush=True)
    res.append(r)
# MoE binding (grouped by expert) on one real gate / up / down triple used as 4 synthetic experts, vs a dense reference
tri = None
for n in ws.names():
    if n.endswith("mlp.gate.weight"):
        b = n[:-len("gate.weight")]
        try:
            g, u, d = ws.get(b + "gate.weight"), ws.get(b + "up.weight"), ws.get(b + "down.weight")
        except Exception:
            continue
        if g.fmt == "exl3":
            tri = (g, u, d)
            break
moe = None
if tri:
    g, u, d = tri
    E, T, top = 4, 16, 2
    sel = torch.stack([torch.randperm(E, device="cuda")[:top] for _ in range(T)])
    wt = torch.rand(T, top, device="cuda")
    x = torch.randn(T, g.shape[1], device="cuda").half()
    f = lambda: K.moe_experts(o, x, sel, wt, act="silu", n_expert=E, expert=lambda e: (g, u, d))
    y = f()
    Wg, Wu, Wdn = (K._op(o, q).dense().float().cuda() for q in (g, u, d))
    h = torch.nn.functional.silu(x.float() @ Wg.T) * (x.float() @ Wu.T)
    yr = (h.half().float() @ Wdn.T) * wt.sum(-1, keepdim=True)
    moe = {"rel_err": float((y.float() - yr).norm() / yr.norm()), "us": bench(f, 20)}
    print("K1 moe", json.dumps(moe), flush=True)
print("K1_RESULT", json.dumps({"linear": res, "moe": moe, "stats": K.stats(o), "be_stats": K.stats(be), "kind": kind}))
