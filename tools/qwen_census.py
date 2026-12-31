"""Kernel census of one Qwen3.8 decode step on the common CUDA backend: per block (node kind) the launches, GPU us and kernel names. Usage: PACK [OUT.txt]
Then times the whole-step CUDA graph (GraphDecode) over 64 steps and prints its tok/s."""
import collections, os, sys, time
import torch
from torch.profiler import profile, ProfilerActivity, record_function
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "decensor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kyojin_core.graph.exec import Executor
from kyojin_core.backends.cuda.graph_decode import GraphDecode
import adapters
M = adapters.load("qwen38", sys.argv[1], "cuda"); dev = "cuda"
be = M.backend
kinds = sorted({n.block for n in M.graph.nodes})


def wrap(name, f):
    def g(*a, **k):
        with record_function("B:" + name):
            return f(*a, **k)
    return g


orig = {k: getattr(be, k) for k in kinds}
ids = M.chat_ids([{"role": "user", "content": "Explain what a hash table is in two sentences."}], False)
ex = Executor(M.graph, be, M.weights, M.new_state)
run = lambda t, p0: ex.run(tokens=torch.as_tensor(t, dtype=torch.long, device=dev), pos=torch.arange(p0, p0 + len(t), device=dev), head_rows="last")["logits"]
lg = run(ids, 0); nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax()); p = len(ids)
for i in range(3): lg = run([nx], p); p += 1; nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax())
for k in kinds: setattr(be, k, wrap(k, orig[k]))
NS = 2
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for i in range(NS): lg = run([nx], p); p += 1; nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax())
    torch.cuda.synchronize()
for k in kinds: setattr(be, k, orig[k])


def kern(e, acc):
    for kk in getattr(e, "kernels", []) or []:
        acc.append((kk.name, kk.duration))
    for c in e.cpu_children:
        if not c.name.startswith("B:"):
            kern(c, acc)


per = collections.defaultdict(lambda: [0, 0, 0.0, collections.Counter(), collections.Counter()])
for e in prof.events():
    if e.name.startswith("B:"):
        acc = []; kern(e, acc); r = per[e.name[2:]]
        r[0] += 1; r[1] += len(acc); r[2] += sum(d for _, d in acc)
        for n, d in acc:
            r[3][n[:90]] += 1; r[4][n[:90]] += d
tot_k = sum(r[1] for r in per.values()) / NS; tot_t = sum(r[2] for r in per.values()) / NS
s = "census per step: kernels %d GPU us %.0f\n" % (tot_k, tot_t)
for k, r in sorted(per.items(), key=lambda kv: -kv[1][2]):
    s += "%-14s calls %4d kernels %5d  GPU us %7.0f\n" % (k, r[0] / NS, r[1] / NS, r[2] / NS)
    for n, c in r[3].most_common(14):
        s += "      %5d  %7.0f us  %s\n" % (c / NS, r[4][n] / NS, n)
ka = [e for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA]
s += "ALL device kernels per step: %d launches, %.0f us\n" % (sum(e.count for e in ka) / NS, sum(e.device_time_total for e in ka) / NS)
for e in sorted(ka, key=lambda e: -e.device_time_total)[:40]:
    s += "  %5d  %7.0f us  %s\n" % (e.count / NS, e.device_time_total / NS, e.key[:110])
# graph replay timing
gd = GraphDecode(ex); N = 64
for i in range(4): lg = gd.step(nx, p); p += 1; nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax())
torch.cuda.synchronize(); t0 = time.time()
for i in range(N): lg = gd.step(nx, p); p += 1; nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax())
torch.cuda.synchronize(); dt = (time.time() - t0) / N
s += "graph replay ms/step %.2f (%.1f tok/s)\n" % (dt * 1e3, 1 / dt)
print(s)
if len(sys.argv) > 2: open(sys.argv[2], "w").write(s)
