"""Normal error of the 1.x multi-expert MoE kernel on a REAL Qwen3-30B-A3B EXL3 layer (SiLU, E=128, topk 8): grouped kernel vs per-expert K1 chain vs fp64 dequant reference.
usage: moe_real_chk_qwen.py <model dir> <layer> <out.json>"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
tree = os.environ.get("KYOJIN_SERVED_TREE")
if tree:
    sys.path.insert(0, tree)
import torch
from safetensors import safe_open
from kyojin_core.backends import exl3_kernels as K
from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.ref.exl3 import CB_MCG, CB_MUL1, CB_PLAIN, dequant

mdir, L, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
dev = "cuda"
topk = int(sys.argv[4]) if len(sys.argv) > 4 else 8
t = {}
PRE = None
for f in sorted(glob.glob(os.path.join(mdir, "*.safetensors"))):
    with safe_open(f, "pt", device="cpu") as h:
        for k in h.keys():
            for pre in (f"model.layers.{L}.mlp.experts.", f"model.language_model.layers.{L}.mlp.experts."):
                if k.startswith(pre):
                    PRE = pre
                    t[k] = h.get_tensor(k)
E = 1 + max(int(k[len(PRE):].split(".")[0]) for k in t)
H = t[PRE + "0.gate_proj.suh"].shape[0]
I = t[PRE + "0.down_proj.suh"].shape[0]
print("tensors", len(t), "E", E, "H", H, "I", I, flush=True)


class Be(K.Exl3Mixin, TorchRef):
    pass


be = Be(dev)
be.dev = dev


class Mat:
    fmt = "exl3"

    def __init__(self, name, nin, nout):
        self.n_experts, self.n_in, self.c = E, nin, {}
        self.ex = []
        for e in range(E):
            p = {s: t[f"{PRE}{e}.{name}.{s}"].to(dev) for s in ("trellis", "suh", "svh", "mul1", "mcg") if f"{PRE}{e}.{name}.{s}" in t}
            self.ex.append(K.Exl3Bound(be, p, nout, nin, f"{name}{e}", torch.float16))

    def get(self, e):
        return self.ex[e]

    def mm(self, e, x):
        return self.ex[e](x)


class Dense:
    def __init__(self, m):
        self.m, self.c, self.n_in = m, {}, m.n_in

    def mm(self, e, x):
        if e not in self.c:
            if len(self.c) >= 16:
                self.c.pop(next(iter(self.c)))
            p = self.m.get(e).op.parts
            cb = CB_MUL1 if "mul1" in p else (CB_MCG if "mcg" in p else CB_PLAIN)
            self.c[e] = dequant(p["trellis"].cpu(), p["suh"].cpu(), p["svh"].cpu(), cb, torch.float32).double().to(dev)
        return x.double() @ self.c[e]


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


gate, up, down = Mat("gate_proj", H, I), Mat("up_proj", H, I), Mat("down_proj", I, H)
ref = TorchRef(dev)
g = torch.Generator(device=dev).manual_seed(3)
res = {"model": os.path.basename(mdir), "layer": L, "E": E, "topk": topk, "K": t[PRE + "0.gate_proj.trellis"].shape[-1] // 16, "H": H, "I": I, "cases": []}
for T in (1, 4):
    for scale in (1.0, 0.25):
        x = (torch.randn(T, H, device=dev, generator=g) * scale).half()
        sel = torch.rand(T, E, device=dev, generator=g).topk(topk, dim=-1).indices
        w = torch.softmax(torch.randn(T, topk, device=dev, generator=g), -1)
        before = K._state(be)["kernel"]
        yg = K.moe_experts_dec(be, x, sel, w, gate=gate, up=up, down=down, beta=0.0, linear_beta=0.0).double()
        used = K._state(be)["kernel"] > before
        yo = ref.moe_experts(x.float(), sel, w, act="silu", n_expert=E, gate=gate, up=up, down=down).double()
        r64 = ref.moe_experts(x.double(), sel, w.double(), act="silu", n_expert=E, gate=Dense(gate), up=Dense(up), down=Dense(down))
        r = {"T": T, "x_scale": scale, "kernel_used": bool(used), "grouped_vs_fp64": rel(yg, r64), "per_expert_vs_fp64": rel(yo, r64), "grouped_vs_per_expert": rel(yg, yo)}
        print(json.dumps(r), flush=True)
        res["cases"].append(r)
json.dump(res, open(outp, "w"), indent=1)
print("DONE")
