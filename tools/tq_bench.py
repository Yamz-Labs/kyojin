"""Fused TQ attention vs fp16 sdpa: ms per call at ctx 8K/32K/128K (B=1, T=1). Random pools (any bit pattern is a valid pool). Also prints the KV budget table."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn.functional as Fn
from kyojin_core.graph.block_math import tq_decode
from kyojin_core.kv import tq_torch as TT

def tms(fn, n=30):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n): fn()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / n

def pool(B, Hk, L, D, bits):
    w = torch.randint(-2**31, 2**31 - 1, (B, Hk, L, D // 32 * bits), dtype=torch.int32, device="cuda")
    s = (torch.rand(B, Hk, L, device="cuda") * 0.2 + 0.05).half()
    return w, s

def main():
    res = []
    for name, Hk, Hq, D in (("Hk4_Hq24_D256", 4, 24, 256), ("Hk8_Hq32_D128", 8, 32, 128)):
        for L in (8192, 32768, 131072):
            torch.manual_seed(0)
            q = torch.randn(1, Hq, 1, D, device="cuda").half()
            k = torch.randn(1, Hk, L, D, device="cuda").half(); v = torch.randn(1, Hk, L, D, device="cuda").half()
            base = tms(lambda: Fn.scaled_dot_product_attention(q, k, v, enable_gqa=True))
            row = dict(cfg=name, L=L, sdpa_fp16_ms=round(base, 4))
            del k, v
            for bits in (6, 5):
                kp, vp = pool(1, Hk, L, D, bits), pool(1, Hk, L, D, bits)
                sink = (torch.randn(1, Hk, 4, D, device="cuda").half(),) * 2
                ring = (torch.randn(1, Hk, 336, D, device="cuda").half(),) * 2
                for W, tag in ((256, "w256"), (0, "w0")):
                    kw = dict(length=L, scale=D ** -0.5, window=W, sink_n=4, kbits=bits, vbits=bits)
                    r = ring if W else None
                    row[f"tq{bits}_{tag}_ms"] = round(tms(lambda: tq_decode(TT, q, kp, vp, sink, r, **kw)), 4)
                if bits == 6 and L == 8192:
                    a = tq_decode(TT, q, kp, vp, sink, ring, **dict(kw, window=256)); b = TT.attn_fallback(q, kp, vp, sink, ring, **dict(kw, window=256))
                    row["rel_vs_dense_8k"] = float((a.float() - b.float()).abs().max() / b.float().abs().max())
                del kp, vp
            print(json.dumps(row), flush=True); res.append(row)
            del q
            torch.cuda.empty_cache()

    # KV budget: 24 GB card (24576 MiB), 16 GiB weights, 2 GiB headroom, 16 full-attention layers
    def per_tok(Hk, D, bits=None, layers=16):
        if bits is None: return layers * 2 * Hk * D * 2
        return layers * 2 * Hk * (D // 32 * bits * 4 + 2)
    free = (24576 - 16384 - 2048) * 2**20
    for name, Hk, D in (("Qwen3.8-27B Hk4 D256", 4, 256), ("Hk8 D128", 8, 128)):
        for lab, bits in (("fp16", None), ("tq6", 6), ("tq5", 5)):
            pt = per_tok(Hk, D, bits)
            print(f"BUDGET {name} {lab}: {pt} B/token (16 layers), max ctx {int(free // pt)}")
    json.dump(res, open(os.path.join(os.path.dirname(__file__), "..", "tq_bench.json"), "w"))


if __name__ == '__main__':
    main()
