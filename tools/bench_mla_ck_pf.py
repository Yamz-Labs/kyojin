"""Synthetic microbench of the un-absorbed MLA prefill on CK fmha (attn_kernels._mla_ck_prefill), no model load.
Default shapes = Hy4 (GGUF meta): 13 full layers (32 heads) + 30 SWA layers (window 512, 64 heads), kv_lora 512, rope 64, hd = vd = 256,
prefill of --ctx tokens in --chunk rows. Prints per chunk position the whole call, the latent -> K/V decompress GEMM alone and the CK fmha alone
(ms per layer), then the --ctx total scaled by the layer counts.
Usage: python tools/bench_mla_ck_pf.py [--ctx 8192 --chunk 2048 --reps 5 --only full|swa]"""
import argparse, sys, time
from pathlib import Path
import torch
from kyojin_core.backends import attn_kernels as AK
from kyojin_core.backends import ck_mla
from kyojin_core.graph import mla_forward as F


def _time(fn, reps):
    ts = []
    for r in range(reps + 1):
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        torch.cuda.synchronize()
        if r:
            ts.append(e0.elapsed_time(e1))
    return sorted(ts)[len(ts) // 2], out


def run(H, window, n_layers, a):
    dev = "cuda"
    R, P, nope = 512, 64, 192
    g = torch.Generator(device=dev).manual_seed(0)
    kb = (torch.randn(H, R, nope, device=dev, generator=g) * 0.05).half()
    vb = (torch.randn(H, 256, R, device=dev, generator=g) * 0.05).half()
    sinks = torch.randn(H, device=dev, generator=g) if a.sinks else None
    ck = torch.randn(a.ctx, R + P, device=dev, generator=g).to(torch.bfloat16)
    tot = [0.0, 0.0, 0.0]
    for n in range(0, a.ctx, a.chunk):
        T = min(a.chunk, a.ctx - n)
        q = torch.randn(T, H, 256, device=dev, generator=g).to(torch.bfloat16)
        N = n + T
        klo = max(0, N - T - window + 1) if window else 0
        kc = ck[klo:N]
        t_all, o = _time(lambda: AK._mla_ck_prefill(q, ck[:N], kb, vb, None, sinks, n, R, P, window), a.reps)
        assert o is not None, "CK declined"
        t_dec, (kk, vv) = _time(lambda: AK._ck_kv_head_major(kc, kb, vb, nope, P), a.reps)
        qh = q.half().contiguous()
        t_f, _ = _time(lambda: ck_mla.fmha(qh, kk, vv, 1.0 / 16.0, sinks, None, window), a.reps)
        print(f"  H{H} win{window} n={n:5d} T={T} keys={N - klo}: all {t_all:7.2f} ms  dec {t_dec:6.2f}  fmha {t_f:6.2f}", flush=True)
        for i, t in enumerate((t_all, t_dec, t_f)):
            tot[i] += t
        del kk, vv
    print(f" H{H} win{window} per layer: all {tot[0]:.1f} dec {tot[1]:.1f} fmha {tot[2]:.1f} ms -> x{n_layers} layers = all {tot[0] * n_layers:.0f} "
          f"dec {tot[1] * n_layers:.0f} fmha {tot[2] * n_layers:.0f} ms", flush=True)
    return tot[0] * n_layers


def dsa_allow(n, T, kpool, n_top, g, dev):
    """a realistic DSA k-pool allow mask [T, n + T]: per query row (pos p) the top n_top of the closed pools (random scores) + its own open pool"""
    N = n + T
    pos = n + torch.arange(T, device=dev)
    npool = (N + kpool - 1) // kpool
    gend = torch.arange(npool, device=dev) * kpool + (kpool - 1)
    sc = torch.rand(T, npool, device=dev, generator=g).masked_fill(gend[None] >= pos[:, None], -1.0)
    top = sc.topk(min(n_top, npool), dim=1)
    sel = torch.zeros(T, npool, dtype=torch.bool, device=dev).scatter_(1, top.indices, top.values >= 0)
    sel |= (torch.arange(npool, device=dev)[None] == (pos // kpool)[:, None])
    am = sel.repeat_interleave(kpool, 1)[:, :N] & (torch.arange(N, device=dev)[None] <= pos[:, None])
    return am


def allow_flash(q, ck, kb, vb, am, sinks, n, R, P):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests.tools.fixtures.mla_step import static_step
    o, st = static_step(q, ck, kb, vb, n, R, P)
    return F.select_prefill(o, st, am, sinks)


def run_dsa(H, n_layers, a, P=64):
    """the full (indexer) layers: mla_forward.select_prefill vs CK fmha + the allow mask as a bias"""
    dev = "cuda"
    R, nope = 512, 256 - P
    g = torch.Generator(device=dev).manual_seed(1)
    kb = (torch.randn(H, R, nope, device=dev, generator=g) * 0.05).half()
    vb = (torch.randn(H, 256, R, device=dev, generator=g) * 0.05).half()
    sinks = torch.randn(H, device=dev, generator=g) if a.sinks else None
    ck = torch.randn(a.ctx, R + P, device=dev, generator=g).to(torch.bfloat16)
    tot = [0.0, 0.0, 0.0]
    for n in range(0, a.ctx, a.chunk):
        T = min(a.chunk, a.ctx - n)
        q = torch.randn(T, H, 256, device=dev, generator=g).to(torch.bfloat16)
        if n + T > a.ctx - a.dsa_last * a.chunk or n == 0:
            pass
        else:
            continue
        am = dsa_allow(n, T, 4, 511, g, dev)
        t_tri, o = _time(lambda: allow_flash(q, ck[:n + T], kb, vb, am, sinks, n, R, P), a.reps)
        assert o is not None, "allow flash declined"
        t_ck, o2 = _time(lambda: AK._mla_ck_prefill(q, ck[:n + T], kb, vb, am, sinks, n, R, P, 0), a.reps)
        def auto():                                       # attn_mla's order: CK (declines a too sparse mask), else the gathered path
            o = AK._mla_ck_prefill(q, ck[:n + T], kb, vb, am, sinks, n, R, P, 0)
            return o if o is not None else allow_flash(q, ck[:n + T], kb, vb, am, sinks, n, R, P)
        t_auto, _ = _time(auto, a.reps)
        err = (o.float() - o2.float()).abs().max().item() if o2 is not None else float("nan")
        print(f"  DSA H{H} n={n:5d} T={T} allowed/row {am.sum(1).float().mean().item():6.0f}: allow_flash {t_tri:7.2f} ms  ck+bias {t_ck:7.2f}  auto {t_auto:7.2f}  maxdiff {err:.2e}",
              flush=True)
        tot[0] += t_tri; tot[1] += t_ck; tot[2] += t_auto
    print(f" DSA H{H} per layer: allow_flash {tot[0]:.1f} ck+bias {tot[1]:.1f} auto {tot[2]:.1f} ms -> x{n_layers} = {tot[0] * n_layers:.0f} / {tot[1] * n_layers:.0f} / {tot[2] * n_layers:.0f} ms",
          flush=True)
    return tot[2] * n_layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--sinks", type=int, default=1)
    ap.add_argument("--dsa-h", type=int, default=32)
    ap.add_argument("--dsa-p", type=int, default=64)
    ap.add_argument("--dsa-layers", type=int, default=12)
    ap.add_argument("--dsa-last", type=int, default=99, help="DSA: only the first and the last N chunks")
    ap.add_argument("--only", default="", help="dsa|swa|full (full = dense causal CK, not the Hy4 path)")
    a = ap.parse_args()
    t0, tot = time.time(), 0.0
    if a.only in ("", "dsa"):
        tot += run_dsa(a.dsa_h, a.dsa_layers, a, P=a.dsa_p)
    if a.only == "full":
        tot += run(32, 0, 12, a)
    if a.only in ("", "swa"):
        tot += run(64, 512, 30, a)
    print(f"TOTAL attn_mla ctx {a.ctx} chunk {a.chunk}: {tot:.0f} ms  [bench {time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
