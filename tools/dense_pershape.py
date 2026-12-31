"""Per-(N,K) GPU time of dense_gemv inside a REAL verify pass at R rows (eager, cuda/hip events around each call).
usage: dense_pershape.py PACK OUT.txt [--rows 1,4] [--ctx 1024] [--reps 5]"""
import argparse, collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import spec_round_prof as S
from kyojin_core.backends import fastops_triton as ft
_orig = ft.dense_gemv
on = [False]; ev = []
def traced(x, weight, bias=None, out_dtype=None):
    if not on[0]:
        return _orig(x, weight, bias, out_dtype)
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); y = _orig(x, weight, bias, out_dtype); b.record()
    ev.append(((x.numel() // x.shape[-1], weight.shape[0], weight.shape[1], str(weight.dtype)[6:]), a, b)); return y
ft.dense_gemv = traced
ap = argparse.ArgumentParser(); ap.add_argument("pack"); ap.add_argument("out")
ap.add_argument("--rows", default="1,4"); ap.add_argument("--ctx", type=int, default=1024); ap.add_argument("--reps", type=int, default=5)
a = ap.parse_args()
from kyojin_core.server.graph_engine import load_pack
from kyojin_core.graph.sessions import SessionPool
from kyojin_core.chat import registry
out = open(a.out, "w")
def say(s): print(s, flush=True); out.write(s + "\n"); out.flush()
pk = load_pack(a.pack, "cuda", None)
fam = registry.get_family(pk.family, tokenizer=pk.tokenizer, model_dir=getattr(pk, "tok_dir", None) or a.pack)
enc = lambda s: pk.tokenizer.encode(fam.render({"messages": [{"role": "user", "content": s}]}).prompt)
text, q, n = S.corpus(), "\n\nWrite a 300-word story about a lighthouse.", a.ctx * 4
ids = enc(text[:n] + q)
while abs(len(ids) - a.ctx) > 64 and n > 100:
    n = int(n * a.ctx / len(ids)); ids = enc(text[:n] + q)
pool = SessionPool(pk.graph, pk.backend, pk.weights, pk.new_state, max_ctx=8192, max_sessions=1)
if getattr(pk, "spec_head", None) is not None: pool.spec_head = pk.spec_head
sid = pool.open(); gs = pool.decoder(sid)
if hasattr(gs, "warmup"): gs.warmup(enc("Say hello."), extra=2048)
toks = []
pool.stream(sid, ids, 6, emit=lambda tt: toks.extend(int(t) for t in tt) or len(toks) >= 4, reserve_ahead=2048)
p0 = len(ids) + 2
gs.graph = False
res = {}
for R in [int(x) for x in a.rows.split(",")]:
    tk = [1000 + i for i in range(R)]
    for _ in range(3): gs._pass(tk, p0)
    torch.cuda.synchronize(); ev.clear(); on[0] = True
    for _ in range(a.reps): gs._pass(tk, p0)
    on[0] = False; torch.cuda.synchronize()
    agg = collections.defaultdict(lambda: [0, 0.0])
    for k, s, e in ev: agg[k][0] += 1; agg[k][1] += s.elapsed_time(e)
    res[R] = {k: (v[0] / a.reps, v[1] / a.reps) for k, v in agg.items()}
    say(f"R={R}: dense_gemv total {sum(v[1] for v in res[R].values()):.2f} ms/pass (eager, event spans)")
    for k, (c, t) in sorted(res[R].items(), key=lambda kv: -kv[1][1]):
        say(f"   T={k[0]} N={k[1]} K={k[2]} {k[3]}: {c:.0f} calls/pass {t:.2f} ms ({t / c * 1e3:.1f} us/call)")
