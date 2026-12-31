import collections, os, sys, time, random
sys.path.insert(0, os.getcwd())
from kyojin_core.server import alloc; alloc.apply_default()
import torch
from torch.profiler import profile, ProfilerActivity
from kyojin_core.server.graph_engine import load_pack
from kyojin_core.server.batch_engine import BatchGraphEngine as GraphEngine
pk = load_pack(sys.argv[1], "cuda", None); CT = int(os.environ.get("CT", "8000")); N = 64
os.environ.setdefault("KYOJIN_SESSION_FLOOR", "max")
eng = GraphEngine.from_pack(pk, 9216 if CT < 9000 else CT + 1024, slots=1, warm_ids=pk.tokenizer.encode("Hello, world. " * 8)); eng.start(); eng.ready.wait()
words = "river stone garden light paper window market silver forest engine morning winter harbor lantern copper meadow".split()
def mk(seed):
    r = random.Random(seed); body = " ".join(r.choice(words) + ("." if r.random() < .08 else "") for _ in range(40000))
    return pk.tokenizer.encode(body)[:CT]
def run(ids, n):
    t = time.perf_counter(); h = eng.submit(ids, max_new=n)
    while h.events.get()[0] != "done": pass
    return time.perf_counter() - t
mode = os.environ.get("MODE", "pf")
a, b, c = mk(1), mk(2), mk(3)
run(a, 1)
if os.environ.get("STACKS"):
    run(c, 1)
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], with_stack=True) as pr: run(b, 1)
    agg = collections.Counter(); cn = collections.Counter()
    for e in pr.key_averages(group_by_stack_n=4):
        if e.key in ("aten::copy_", "aten::index", "aten::add", "aten::mul", "aten::cat", "aten::clone", "aten::contiguous", "aten::where", "aten::sub") and e.device_time_total > 0:
            st = [x.split("kyojin_core/")[-1] for x in (e.stack or []) if "kyojin" in x][:2]
            k = e.key + " <- " + " <- ".join(st); agg[k] += e.device_time_total; cn[k] += e.count
    for k, v in agg.most_common(int(os.environ.get("TOPN", "20"))): print(f"  STK {v/1e3:8.1f} ms n={cn[k]:5d} {k[:200]}", flush=True)
    sys.exit(0)
if os.environ.get("MEMHIST"):
    torch.cuda.memory._record_memory_history(max_entries=400000, context="all", stacks="python")
    run(c, 1); snap = torch.cuda.memory._snapshot(); torch.cuda.memory._record_memory_history(enabled=None)
    live, cur, peak, pk = {}, 0, 0, {}
    for ev in snap["device_traces"][0]:
        a = ev["action"]
        if a == "alloc":
            fr = [f for f in ev.get("frames", []) if "kyojin" in f["filename"]]
            key = f"{fr[0]['filename'].split('kyojin_core/')[-1]}:{fr[0]['line']}" if fr else "torch-internal"
            live[ev["addr"]] = (ev["size"], key); cur += ev["size"]
            if cur > peak: peak, pk = cur, dict(live)
        elif a == "free_completed" and ev["addr"] in live: cur -= live.pop(ev["addr"])[0]
    agg = collections.Counter()
    for sz, k in pk.values(): agg[k] += sz
    print("traced peak GiB (since record start)", peak / 2**30, "max_alloc", torch.cuda.max_memory_allocated() / 2**30, flush=True)
    for k, v in agg.most_common(18): print(f"  LIVE@PEAK {v/2**20:9.1f} MiB {k}", flush=True)
    sys.exit(0)
if mode == "pf":
    t = run(b, 1); print(f"prefill {CT} tok in {t:.3f}s = {CT/t:.0f} tok/s", flush=True)
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], profile_memory=bool(os.environ.get("MEMPROF"))) as pr: run(c, 1)
    d = 1
    if os.environ.get("MEMPROF"):
        print("peak alloc GiB", torch.cuda.max_memory_allocated() / 2**30, flush=True)
        for e in sorted(pr.key_averages(), key=lambda e: -e.self_device_memory_usage)[:25]: print(f"  MEM {e.self_device_memory_usage/2**20:9.1f} MiB n={e.count:5d} {e.key[:90]}", flush=True)
else:
    run(a, 1); t1 = run(a, 1); tn = run(a, N); print(f"step ms {(tn - t1) / (N - 1) * 1e3:.2f}", flush=True)
    with profile(activities=[ProfilerActivity.CUDA]) as pr: run(a, N)
    d = N
byk = collections.Counter(); cnt = collections.Counter()
for e in pr.key_averages():
    if e.self_device_time_total > 0 and not e.key.startswith("aten::"): byk[e.key[:100]] += e.self_device_time_total; cnt[e.key[:100]] += e.count
print("kernel ms/iter", sum(byk.values()) / 1e3 / d)
cat = collections.Counter()
for k, v in byk.items():
    kl = k.lower()
    c = "gemm" if ("gemm" in kl or "cutlass" in kl or "xmma" in kl or "wmma" in kl) else "attn" if "attn" in kl or "flash" in kl else "dequant" if "dequant" in kl else "elementwise/copy" if ("elementwise" in kl or "copy" in kl or "gather" in kl or "memcpy" in kl) else "other-custom"
    cat[c] += v
print("categories ms/iter:", {k: round(v / 1e3 / d, 1) for k, v in cat.most_common()})
for k, v in byk.most_common(int(os.environ.get("TOPN", "22"))): print(f"  {v/1e3/d:8.2f} ms n={cnt[k]/d:7.1f} {k}")
eng.stop()
