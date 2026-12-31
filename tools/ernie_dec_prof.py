"""Decode profile of the full ERNIE pack: per-node time (hook + sync), torch profiler kernel table, launch count.
usage: ernie_dec_prof.py <pack> <tokenizer.json> <out dir>"""
import sys, os, json, time, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from tokenizers import Tokenizer
from kyojin_core.backends.torch_ref import new_state
from kyojin_core.graph.builders import build
from kyojin_core.graph.exec import Executor
from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights
from kyojin_core.backends.torch_rocm import TorchRocmBackend
pack, tokp, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
cfg = json.load(open(pack + "/config.json")); g = build(cfg)
W = HcHybridExl3Weights(pack, cfg=cfg, dtype="f32", device="cuda", linear="k1"); B = TorchRocmBackend("cuda")
tok = Tokenizer.from_file(tokp)


def step(ex, ids, p0):
    ids = torch.as_tensor(ids, dtype=torch.long, device="cuda")
    return ex.run(tokens=ids, pos=torch.arange(p0, p0 + ids.numel(), device="cuda"))["logits"]


def nxt(lg):
    return int(lg.reshape(-1, lg.shape[-1])[-1].argmax())


agg = collections.defaultdict(float); cnt = collections.defaultdict(int); cur = [None]


def hook(n, vals):
    torch.cuda.synchronize(); now = time.perf_counter()
    if cur[0] is not None:
        k = n.block + " " + n.id.split(".", 1)[-1]
        agg[k] += (now - cur[0]) * 1e3; cnt[k] += 1
    cur[0] = time.perf_counter()


ex = Executor(g, B, W, new_state)
exh = Executor(g, B, W, new_state, hook)
ids = tok.encode("La capitale de la France est").ids
lg = step(ex, ids, 0); p = len(ids)
GID = []
for i in range(4):
    GID.append(nxt(lg)); lg = step(ex, [GID[-1]], p); p += 1
torch.cuda.synchronize(); t = time.time()
for i in range(8):
    GID.append(nxt(lg)); lg = step(ex, [GID[-1]], p); p += 1
torch.cuda.synchronize()
L = ["plain decode %.1f ms/token (short ctx)" % ((time.time() - t) / 8 * 1e3)]
L.append("greedy ids %s" % GID)
print(L[0], L[1], flush=True)
lh = step(exh, ids, 0); ph = len(ids)
for i in range(3):
    lh = step(exh, [nxt(lh)], ph); ph += 1
agg.clear(); cnt.clear(); N = 4
for i in range(N):
    torch.cuda.synchronize(); cur[0] = time.perf_counter()
    lh = step(exh, [nxt(lh)], ph); ph += 1
L += ["hooked step total %.1f ms (per-node sync)" % (sum(agg.values()) / N), "", "## per node id suffix (ms/token over all layers; count/token)"]
for k, v in sorted(agg.items(), key=lambda z: -z[1])[:45]:
    L.append("%-60s %8.2f ms  x%d" % (k, v / N, cnt[k] // N))
by = collections.defaultdict(float)
for k, v in agg.items():
    by[k.split()[0]] += v / N
L += ["", "## per block type (ms/token)"] + ["%-20s %8.2f" % kv for kv in sorted(by.items(), key=lambda z: -z[1])]
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
    for i in range(3):
        lg = step(ex, [nxt(lg)], p); p += 1
    torch.cuda.synchronize()
rows = []
for e in pr.key_averages():
    d = getattr(e, "device_time_total", None)
    if d is None:
        d = getattr(e, "cuda_time_total", 0)
    if d > 0:
        rows.append((e.key, e.count, d))
nk = sum(r[1] for r in rows) / 3
L += ["", "## device kernels: %d launches/token (name, count/token, device ms/token)" % nk]
for r in sorted(rows, key=lambda z: -z[2])[:40]:
    L.append("%-90s %6d %8.2f" % (r[0][:90], r[1] // 3, r[2] / 3e3))
open(out + "/prof.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
