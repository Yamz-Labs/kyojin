import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "decensor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import adapters
M = adapters.load("qwen38", sys.argv[1], "cuda"); be = M.backend
g = torch.Generator(device="cuda").manual_seed(1)
def rel(a, b): return float((a.double() - b.double()).norm() / b.double().norm())
for name in ["layers.3.attn.q.weight", "layers.3.attn.k.weight", "layers.3.attn.o.weight", "layers.0.gdn.qkv.weight", "layers.0.gdn.z.weight", "layers.0.gdn.a.weight", "layers.0.gdn.b.weight", "layers.0.gdn.o.weight", "layers.0.mlp.gate.weight", "layers.0.mlp.down.weight", "head.weight"]:
    w = M.weights(name); print(name, w.fmt, tuple(w.shape), flush=True)
    if w.fmt != "exl3": continue
    L = be.L(w); kin = L.in_features
    x = (torch.randn(8, kin, device="cuda", generator=g) * 0.5).half()
    y8 = L(x).float(); y1 = torch.cat([L(x[i:i + 1]).float() for i in range(8)])
    out = {"T8_vs_T1": round(rel(y8, y1), 5)}
    if name != "head.weight":
        dq = L.dequant(torch.float16); out["dq"] = tuple(dq.shape)
        out["vs_dense"] = round(rel(y8, (x @ dq.T if dq.shape[1] == kin else x @ dq).float()), 5)
        del dq
    print(out, flush=True)
