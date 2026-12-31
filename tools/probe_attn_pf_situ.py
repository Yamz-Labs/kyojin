"""In-situ probe of attn_gqa_bias_sink on one model (default Inkling2): ctx chunk T, then a timed chunk T at p0 = T.
Each call: inputs evaluated first (fence), then the op alone timed. Prints per-kind totals + dtypes, dumps the first global and SWA call inputs.
usage: MODEL OUT_DIR [T=8192]"""
import collections, os, sys, time
import mlx.core as mx
os.environ.setdefault("KYOJIN_MAC_SPEC", "0")
from kyojin_core.engine import state_kinds  # noqa
from kyojin_core.server.mlx_engine import stepper_builder
from kyojin_core.server.mlx_meta import load_meta

MODEL, OUT = sys.argv[1], sys.argv[2]
T = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
os.makedirs(OUT, exist_ok=True)
meta = load_meta(MODEL); fac, _ = stepper_builder(str(meta.cfg.get("model_type")))
s = fac(meta.path, meta.cfg, cap=2 * T + 1024, chunk=T)()
be = s.ex.be
ctx_ids = [1000 + (i * 7919) % 30000 for i in range(T)]
pf_ids = [2000 + (i * 104729) % 30000 for i in range(T)]
s.prefill(ctx_ids); mx.synchronize()
snap = s.snapshot()
walls = []
for _ in range(2):
    s.restore(snap); mx.synchronize(); t0 = time.perf_counter(); s.prefill(pf_ids); mx.synchronize(); walls.append((time.perf_counter() - t0) * 1e3)
acc, cnt, info, dumped = collections.Counter(), collections.Counter(), {}, set()
orig = be.attn_gqa_bias_sink


def wrapped(q, k_new, v_new, tab, sinks, pos, **kw):
    mx.eval(q, k_new, v_new, tab, sinks, pos); mx.synchronize()
    kind = "global" if kw["glob"] else "swa"
    st = kw["state"]
    if kind not in dumped and int(pos[0].item()) > 0:
        dumped.add(kind)
        d = {"q": q, "k": k_new, "v": v_new, "tab": tab, "sinks": sinks, "pos": pos}
        for n in ("k", "v", "kpos"):
            if n in st:
                d["st_" + n] = st[n]
        mx.savez(os.path.join(OUT, f"call_{kind}.npz"), **d)
        info[kind] = {n: (tuple(a.shape), str(a.dtype)) for n, a in d.items()} | {kk: vv for kk, vv in kw.items() if kk != "state"} | {"fixed": getattr(st, "fixed", False), "cap": getattr(st, "cap", None)}
    t0 = time.perf_counter()
    r = orig(q, k_new, v_new, tab, sinks, pos, **kw)
    mx.eval(r); mx.synchronize()
    acc[kind] += (time.perf_counter() - t0) * 1e3; cnt[kind] += 1
    return r


be.attn_gqa_bias_sink = wrapped
s.restore(snap); mx.synchronize(); t0 = time.perf_counter(); s.prefill(pf_ids); mx.synchronize(); fenced = (time.perf_counter() - t0) * 1e3
print(f"unfenced chunk wall {min(walls):.1f} ms; fenced pass {fenced:.1f} ms")
for kd in acc:
    print(f"{kd}: {cnt[kd]} calls, {acc[kd]:.1f} ms total, {acc[kd] / cnt[kd]:.2f} ms/call")
for kd, v in info.items():
    print(kd, v)
