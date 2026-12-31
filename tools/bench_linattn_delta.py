"""Synthetic microbench of the linear-attention prefill op (ext/fla/hip/linattn_delta: chunked gated delta rule, one block per value head).
No model load. Real shapes: Qwen3.8-27B / yamz-v2 GDN layers (16 qk heads, 48 value heads, 128 x 128 state), v a view of the conv output
row (pitch 2 * H * 128 + HV * 128), T 2048-row chunks (entry state carried) and one 8192 call. Floor = the 3 per-chunk 16 x 128 x 128 GEMMs
(K S0, Q S0, K^T U) per value head at 50 TF/s, plus q / k / v / o traffic at 220 GB/s (whichever is larger).
Usage: python tools/bench_linattn_delta.py [--H 16 --HV 48 --T 2048,8192 --reps 5]"""
import argparse, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_mla_ck_pf import _time
from kyojin_core.ext.fla.hip import linattn_delta_hip as LD
from linattn_ref import ref_delta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--HV", type=int, default=48)
    ap.add_argument("--T", default="2048,8192")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    H, HV, D, dev = a.H, a.HV, 128, "cuda"
    g0 = torch.Generator(device=dev).manual_seed(0)
    for T in (int(x) for x in a.T.split(",")):
        row = torch.randn(1, T, 2 * H * D + HV * D, device=dev, generator=g0).to(torch.bfloat16)
        v = row[..., 2 * H * D:].view(1, T, HV, D)
        qn = torch.nn.functional.normalize(torch.randn(1, T, H, D, device=dev, generator=g0), dim=-1).to(torch.bfloat16)
        kn = torch.nn.functional.normalize(torch.randn(1, T, H, D, device=dev, generator=g0), dim=-1).to(torch.bfloat16)
        g = -torch.rand(1, T, HV, device=dev, generator=g0) * 0.1
        beta = torch.rand(1, T, HV, device=dev, generator=g0)
        s0 = torch.randn(1, HV, D, D, device=dev, generator=g0) * 0.1
        assert LD.delta_ok(v, qn, kn, g, beta, s0), "delta_ok refused the bench shapes"
        if T == int(a.T.split(",")[0]):
            o1, s1 = LD.chunk_delta(v, qn, kn, g, beta, D ** -0.5, s0, True)
            o2, s2 = ref_delta(v, qn, kn, g, beta, D ** -0.5, s0)[:2] if T <= 2048 else (None, None)
            if o2 is not None:
                print(f"  rel o {((o1.double() - o2).norm() / o2.norm()).item():.1e} rel S {((s1.double() - s2).norm() / s2.norm()).item():.1e}")
        t, _ = _time(lambda: LD.chunk_delta(v, qn, kn, g, beta, D ** -0.5, s0, True), a.reps)
        fl = 3 * 2.0 * 16 * D * D * (T // 16) * HV
        by = 2 * T * (2 * H * D + 2 * HV * D)
        floor = max(fl / 50e9, by / 220e6)
        print(f"linattn_delta H{H} HV{HV} T={T}: {t:6.3f} ms floor {floor:.3f} ms ({100 * floor / t:4.1f}%) {fl / t / 1e9:5.1f} TF"
              f" {t / (T // 16) * 1e3:5.2f} us/chunk", flush=True)


if __name__ == "__main__":
    main()
