import sys, time, torch
from kyojin_core.backends import tokidx_stream as S, tokidx_stream_kernel as SK
from kyojin_core.graph import tokidx_plan as P
D = torch.load(sys.argv[1]); dev = "cuda"; import os; MODE = os.environ.get("MODE", "fp32")
q, ik, w, pos, ipos = (D[x].to(dev) for x in ("q", "ik", "w", "pos", "ipos")); K = int(D["K"])
T = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
q, w, pos = q[-T:], w[-T:], pos[-T:]
N = ik.shape[0]; cap = 2 * K
nv = torch.searchsorted(ipos.contiguous(), pos.contiguous(), right=True)
lo = S._bound(q, ik, w, pos, ipos, nv, K, S.SAMPLE)
ref = None
if os.environ.get("LOINF"): lo = torch.full_like(lo, float("inf"))
fl = T * N * q.shape[1] * q.shape[2] * 2
for cfg in [tuple(map(int, c.split(","))) for c in sys.argv[3:]]:
    P.SCORE_CFG[MODE], P.WARPS_32[MODE] = cfg, cfg[2]
    try:
        r = SK.collect(q, ik, w, pos, ipos, lo, cap, MODE); torch.cuda.synchronize(); t = time.time()
        for _ in range(3): r = SK.collect(q, ik, w, pos, ipos, lo, cap, MODE)
        torch.cuda.synchronize(); ms = (time.time() - t) / 3 * 1e3
        key = (r[2].sum().item(), r[0].double().sum().item())
        print(cfg, f"{ms:.1f} ms  {fl/ms/1e9:.2f} TFLOPs  cnt/score {key}", flush=True)
    except Exception as e: print(cfg, "ERR", str(e)[:80])
