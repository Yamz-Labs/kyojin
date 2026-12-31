"""Host-build vs GPU wait of batch_step at N lanes + per-block-kind host build ms (prof _build_only).
usage: python tools/lane_wave_probe.py MODEL N1,N2,... [STEPS]"""
import os, sys, time, collections
import mlx.core as mx
from kyojin_core.engine import state_kinds  # noqa
from kyojin_core import device
device.install("mlx")
from kyojin_core.backends import mlx_batch_decode as BD
from kyojin_core.server.mlx_engine import stepper_builder
from kyojin_core.server.mlx_meta import load_meta
MODEL = sys.argv[1]; NS = [int(x) for x in sys.argv[2].split(",")]; STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 6
meta = load_meta(MODEL)
fac, _ = stepper_builder(str(meta.cfg.get("model_type")))
s0 = fac(meta.path, meta.cfg, cap=int(os.environ.get("CAP", "2048")), chunk=int(os.environ.get("CHUNK", "512")))()
lanes = [s0]
def mk(n):
    while len(lanes) < n:
        lanes.append(s0.rebuild())
    for i, l in enumerate(lanes[:n]):
        l.drafter, l.spec_depth, l.aux = None, 0, ()
        if l.n < 64:
            l.prefill([1000 + 7 * i + j for j in range(64)])
    mx.synchronize()
for N in NS:
    mk(N); L = lanes[:N]; toks = [1234] * N
    for _ in range(3):
        am, lg = BD.batch_step(L, toks); toks = [int(x) for x in am.tolist()]
    t = time.perf_counter(); seq = []
    for _ in range(STEPS):
        am, lg = BD.batch_step(L, toks); toks = [int(x) for x in am.tolist()]; seq.append(toks)
    print("TOKS", N, [list(c) for c in zip(*seq)][:4], flush=True)
    w = (time.perf_counter() - t) / STEPS * 1e3
    pr = {"_build_only": True}
    if os.environ.get("CPROF") and N == NS[-1]:
        import cProfile, pstats
        cp = cProfile.Profile(); cp.enable(); BD.batch_step(L, toks, {"_build_only": True}); cp.disable()
        pstats.Stats(cp).sort_stats("tottime").print_stats(14)
    BD.batch_step(L, toks, pr)  # one build-only pass (state advances; fine)
    tot = sum(v for k, v in pr.items() if not k.startswith(("#", "_")))
    print(f"N={N} step wall {w:.1f} ms  agg {N*1e3/w:.1f} tok/s  build-only {tot*1e3:.1f} ms", flush=True)
    for k, v in sorted(((k, v) for k, v in pr.items() if not k.startswith(("#", "_"))), key=lambda kv: -kv[1])[:8]:
        print(f"   {k:28s} {v*1e3:8.1f} ms x{pr.get('#'+k)}", flush=True)
