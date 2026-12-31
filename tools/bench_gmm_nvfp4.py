import torch, time, sys
from kyojin_core.backends import gguf_nvfp4_moe as m
E, topk, T = int(sys.argv[1]) if len(sys.argv) > 1 else 128, 8, int(sys.argv[2]) if len(sys.argv) > 2 else 8192
def t(f, n=10):
    f(); torch.cuda.synchronize(); s = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.perf_counter() - s) / n
for (N, K, nm) in ((2304, 2304, "gate_up"), (2304, 1152, "down")):
    NB = K // 64
    p = torch.softmax(torch.randn(E, device="cuda") * .7, 0)
    cnt = torch.multinomial(p, T * topk, replacement=True).bincount(minlength=E).tolist(); R = sum(cnt)
    raw = torch.randint(0, 256, (E, N, NB * 36), dtype=torch.uint8, device="cuda")
    sc = raw.view(E, N, NB, 36)[..., :4]; sc.copy_(torch.randint(0x30, 0x40, sc.shape, dtype=torch.uint8, device="cuda"))
    x = (torch.randn(R, K, device="cuda") * .5).bfloat16()
    ids = [e for e in range(E) if cnt[e]]; cs = [cnt[e] for e in ids]
    wd = torch.empty(E, N, K, dtype=torch.bfloat16, device="cuda")
    def ref():
        m.dequant_gguf_nvfp4_experts(raw, torch.tensor(ids, dtype=torch.int32, device="cuda"), wd)
        o = torch.empty(R, N, dtype=torch.bfloat16, device="cuda"); a = 0
        for k, c in enumerate(cs): torch.mm(x[a:a + c], wd[k].t(), out=o[a:a + c]); a += c
        return o
    fl = 2 * R * N * K; tr = t(ref); r = ref()
    print(f"{nm} R={R} ref dequant+mm: {tr*1e3:.2f} ms ({fl/tr/1e12:.1f} TF eff)")
    out = torch.empty(R, N, dtype=torch.bfloat16, device="cuda")
    for BM, BN, nw, ns in ((128, 128, 8, 3), (128, 128, 4, 3), (128, 256, 8, 3), (64, 128, 4, 3), (128, 128, 8, 2)):
        try: s = t(lambda: m.grouped_mm_nvfp4(x, raw, ids, cs, out, BM, BN, nw, ns))
        except Exception as ex: print("fail", BM, BN, nw, ns, str(ex)[:80]); continue
        d = ((out.float() - r.float()).abs().max() / r.float().abs().max()).item()
        print(f"  fused {BM}x{BN} w{nw} s{ns}: {s*1e3:.2f} ms {fl/s/1e12:.1f} TF relmaxdiff {d:.1e}")
