"""Q8_0 x q8_1 multi-row GEMV (spec verify M=2..16): time + output digest per (N,K,M). Compare the digests of two builds (must be equal)."""
import hashlib, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from kyojin_core import ext as E
ext = E.load_ext()
torch.manual_seed(0)
dev = torch.device("cuda")
for N, K in ((4096, 4096), (8192, 4096), (4096, 12288), (2048, 3000 // 32 * 32)):
    nb = K // 32
    w = torch.randint(-127, 128, (N, nb, 34), dtype=torch.int8, device=dev).view(torch.uint8)
    d = (torch.rand(N, nb, device=dev) * 0.02 + 0.001).half().view(torch.uint8).view(N, nb, 2)
    w[:, :, :2] = d
    for M in (2, 3, 5, 6, 7, 8):
        x = torch.randn(M, K, device=dev, dtype=torch.float16)
        qb = ext.fq_q8_scratch(0, M, K)
        ext.fq_quant_q8_1_rows(x, qb)
        out = torch.empty(M, N, device=dev, dtype=torch.float32)
        for _ in range(3): ext.fq_gemv_q8_0_q8(qb, w, out)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(50): ext.fq_gemv_q8_0_q8(qb, w, out)
        e.record(); torch.cuda.synchronize()
        ms = s.elapsed_time(e) / 50
        Wf = w[:, :, 2:].view(torch.int8).float() * w[:, :, :2].contiguous().view(torch.float16).float()
        qbv = qb.view(M, nb, 36)
        Af = qbv[:, :, 4:].contiguous().view(torch.int8).float() * qbv[:, :, :2].contiguous().view(torch.float16).float()
        ref = torch.einsum("mbk,nbk->mn", Af.double(), Wf.double()).float()
        err = ((out - ref).norm() / ref.norm()).item()
        gb = N * nb * 34 / 1e9
        print(f"N{N} K{K} M{M}: {ms*1000:.1f} us  {gb/ms*1000:.0f} GB/s  rel_err={err:.1e}  {hashlib.md5(out.cpu().numpy().tobytes()).hexdigest()[:8]}", flush=True)
