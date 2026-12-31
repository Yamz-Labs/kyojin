"""Parity + microbench of the grouped SiTU EXL3 MoE kernels (Exl3Mixin.moe_experts, stacked experts) vs the per-expert TorchRef loop (3 K1 calls per expert).
Synthetic EXL3 weights in the converter layout (trellis int16 [in/16, out/16, 16K], suh [in], svh [out], mul1 marker), mixed K per expert allowed.
usage: python tools/bench_moe_situ.py out.json [E=512] [H=4096] [I=2048] [topk=10]    (needs a served tree with the SiTU ext: KYOJIN_SERVED_TREE, EXL3_PORT_DEC=1 on CUDA)"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
tree = os.environ.get("KYOJIN_SERVED_TREE")
if tree:
    sys.path.insert(0, tree)
from kyojin_core.backends import exl3_kernels as K  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402

dev = "cuda"
BETA, LB = 4.0, 25.0


class _Obj:
    pass


class FakeMat:
    """stands for Exl3ExpertMat: .fmt / .n_experts / .get(e) -> bound op / .mm(e, x)"""
    fmt = "exl3"

    def __init__(self, owner, nin, nout, ks, g):
        self.owner, self.n_experts, self.n_in = owner, len(ks), nout if nin > nout else nin
        self.ex = []
        for e, k in enumerate(ks):
            parts = {"trellis": torch.randint(-32768, 32767, (nin // 16, nout // 16, 16 * k), dtype=torch.int16, device=dev, generator=g),
                     "suh": (torch.randint(0, 2, (nin,), device=dev, generator=g).half() * 2 - 1),
                     "svh": (torch.randint(0, 2, (nout,), device=dev, generator=g).half() * 2 - 1) * 0.03,
                     "mul1": torch.tensor([0x83DCD12D - (1 << 32)], dtype=torch.int32, device=dev)}
            self.ex.append(K.Exl3Bound(owner, parts, nout, nin, "e%d" % e, torch.float16))

    def get(self, e):
        return self.ex[e]

    def mm(self, e, x):
        return self.ex[e](x)


def tm(f, n):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def run(tag, ks, H, I, topk, rows, res, Ts=(1, 4, 64, 128, 512)):
    g = torch.Generator(device=dev).manual_seed(7)
    class B(K.Exl3Mixin, TorchRef):
        pass
    be = B(dev)
    be.dev = dev
    gate, up, down = FakeMat(be, H, I, ks, g), FakeMat(be, H, I, ks, g), FakeMat(be, I, H, ks, g)
    down.n_in = I
    ref = TorchRef(dev)
    ref.dev = dev
    for T in Ts:
        x = torch.randn(T, H, device=dev, generator=g).half()
        sel = torch.rand(T, len(ks), device=dev, generator=g).topk(topk, dim=-1).indices
        w = torch.rand(T, topk, device=dev, generator=g)
        w = w / w.sum(-1, keepdim=True)
        before = K._state(be)["kernel"]
        y = be.moe_experts(x, sel, w, act="situ", n_expert=len(ks), gate=gate, up=up, down=down, beta=BETA, linear_beta=LB)
        used = K._state(be)["kernel"] > before
        yr = ref.moe_experts(x.float(), sel, w, act="situ", n_expert=len(ks), gate=gate, up=up, down=down, beta=BETA, linear_beta=LB)
        rel = ((y.float() - yr).norm() / yr.norm()).item()
        if T == 1:                                  # where the 1e-2 comes from: weights rounded to fp16 (kernel takes half weights) / silu instead of situ
            yr16 = ref.moe_experts(x.float(), sel, w.half().float(), act="situ", n_expert=len(ks), gate=gate, up=up, down=down, beta=BETA, linear_beta=LB)
            res.append({"case": tag, "T": 1, "diag": "rel_err_vs_ref_with_fp16_weights", "rel_err": ((y.float() - yr16).norm() / yr16.norm()).item()})
            ys = K.moe_experts_dec(be, x, sel, w, gate=gate, up=up, down=down, beta=0.0, linear_beta=0.0)
            yrs = ref.moe_experts(x.float(), sel, w.half().float(), act="silu", n_expert=len(ks), gate=gate, up=up, down=down)
            res.append({"case": tag, "T": 1, "diag": "silu_kernel_vs_silu_ref_fp16_weights", "rel_err": ((ys.float() - yrs).norm() / yrs.norm()).item()})
            print(json.dumps(res[-2:]), flush=True)
        nref = 3 if T >= 2048 else 10
        ms_new = tm(lambda: be.moe_experts(x, sel, w, act="situ", n_expert=len(ks), gate=gate, up=up, down=down, beta=BETA, linear_beta=LB), 20 if T < 64 else 5)
        ms_ref = tm(lambda: ref.moe_experts(x.float(), sel, w, act="situ", n_expert=len(ks), gate=gate, up=up, down=down, beta=BETA, linear_beta=LB), nref)
        r = {"case": tag, "T": T, "kernel_used": bool(used), "rel_err": rel, "ms_ref": round(ms_ref, 4), "ms_new": round(ms_new, 4), "speedup": round(ms_ref / ms_new, 2)}
        print(json.dumps(r), flush=True)
        res.append(r)


if __name__ == "__main__":
    out = sys.argv[1]
    E, H, I, topk = [int(a) for a in sys.argv[2:6]] + [512, 4096, 2048, 10][len(sys.argv[2:6]):]
    print("situ_supported", K.dec_moe_supported(need_beta=True), flush=True)
    res = []
    run("K3_uniform", [3] * E, H, I, topk, 0, res)
    torch.cuda.empty_cache()
    run("K2_uniform", [2] * E, H, I, topk, 0, res)
    torch.cuda.empty_cache()
    run("mixed_K2K3_E64", [2 if i % 6 == 0 else 3 for i in range(64)], H, I, topk, 0, res, Ts=(1, 4, 64, 128))
    json.dump(res, open(out, "w"), indent=1)
    print("DONE")
