"""Compare two --save dirs of exl3_gemv_bench: python tools/exl3_gemv_cmp.py DIR_A DIR_B -> per shape: bitwise equal? max |diff|, #elements differing"""
import os, sys, torch
a, b = sys.argv[1:3]
for f in sorted(os.listdir(a)):
    xa, xb = torch.load(os.path.join(a, f)), torch.load(os.path.join(b, f))
    d = max(float((p.float() - q.float()).abs().max()) for p, q in zip(xa, xb))
    n = sum(int((p != q).sum()) for p, q in zip(xa, xb))
    print(f"{f[:-3]:12s} {'IDENT' if n == 0 else 'DIFF'} maxdiff {d:.3e} differing {n} / {sum(p.numel() for p in xa)} scale {float(xa[0].float().abs().max()):.3f}")
