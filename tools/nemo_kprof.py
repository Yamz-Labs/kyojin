"""NemoChonk Nano on the ROCm torch backend vs the CPU oracle (full_check.py numbers). usage: python nemo_gpu_check.py <model dir> [backend rocm|ref] [n_new]"""
import os, sys, time
import torch
D = sys.argv[1]
BK = sys.argv[2] if len(sys.argv) > 2 else "rocm"
N_NEW = int(sys.argv[3]) if len(sys.argv) > 3 else 6
from kyojin_core.chat.mistral5 import render_prompt
from kyojin_core.graph.builders import build
from kyojin_core.graph.exec import Executor
from kyojin_core.server import tok_dir
from kyojin_core.weights import params_json as MN, open_weights
from tokenizers import Tokenizer
if BK == "rocm":
    from kyojin_core.backend import get_backend
    be = get_backend("rocm")
    be = be() if isinstance(be, type) else be
else:
    from kyojin_core.backends.torch_ref import TorchRef
    be = TorchRef()
dev = "cuda"
t0 = time.time()
ws = open_weights(D, family="mistral_large5")
cfg = MN.read_params(D)
graph = build(cfg)
tok = Tokenizer.from_file(os.path.join(tok_dir.tekken_tokenizer_dir(os.path.join(D, "tekken.json")), "tokenizer.json"))
cache = {}
def dense(name):
    if name not in cache:
        from kyojin_core.graph.ops import get_ops
        from kyojin_core.weights.array_bind import tensor_f32
        cache[name] = tensor_f32(get_ops("torch"), ws.get(name), dev).to(torch.bfloat16 if False else torch.float32 if os.environ.get("F32") else torch.bfloat16)
    return cache[name]
W = MN.bind_experts(lambda n: dense(n) if n in ws else None, ws, dev, torch.bfloat16, cap=int(os.environ.get("CAP", "96")))
print(f"open {time.time()-t0:.1f}s graph {len(graph.nodes)} nodes backend {type(be).__name__}", flush=True)
from torch.profiler import profile, ProfilerActivity
PF = int(os.environ.get("PF", "0"))
ids = tok.encode("<s>The capital of France is", add_special_tokens=False).ids if not PF else (tok.encode("The quick brown fox jumps over the lazy dog near the river bank. " * 400, add_special_tokens=False).ids[:PF])
ex = Executor(graph, be, W, new_state=lambda s, spec: {})
lg = ex.run(tokens=torch.tensor(ids, device=dev), pos=torch.arange(len(ids), device=dev))["logits"][-1]
pos = len(ids)
def step():
    global pos, lg
    lg = ex.run(tokens=torch.tensor([int(lg.argmax())], device=dev), pos=torch.tensor([pos], device=dev))["logits"][-1]; pos += 1
if PF:                                                   # prefill profile: one warm pass, then one profiled pass of PF rows
    ex = Executor(graph, be, W, new_state=lambda s, spec: {})
    ex.run(tokens=torch.tensor(ids, device=dev), pos=torch.arange(len(ids), device=dev)); torch.cuda.synchronize()
    ex = Executor(graph, be, W, new_state=lambda s, spec: {})
    t = time.time()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        ex.run(tokens=torch.tensor(ids, device=dev), pos=torch.arange(len(ids), device=dev)); torch.cuda.synchronize()
    wall = time.time() - t
    ev = [e for e in prof.key_averages() if e.device_time_total > 0 and e.device_type.name == "CUDA"]
    print(f"prefill {len(ids)} rows: wall {wall:.2f}s ({len(ids)/wall:.0f} tok/s), GPU kernel time {sum(e.device_time_total for e in ev)/1e6:.2f}s")
    for e in sorted(ev, key=lambda e: -e.device_time_total)[:22]:
        print(f"{e.device_time_total/1e3:9.1f} ms {e.count:6.0f}x  {e.key[:110]}")
    sys.exit(0)
for _ in range(3): step()
torch.cuda.synchronize(); t = time.time()
for _ in range(5): step()
torch.cuda.synchronize(); wall = (time.time() - t) / 5 * 1e3
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(5): step()
    torch.cuda.synchronize()
ev = [e for e in prof.key_averages() if e.device_time_total > 0 and e.device_type.name == "CUDA"] if hasattr(prof.key_averages()[0], "device_type") else []
tot = sum(e.device_time_total for e in ev) / 5 / 1e3
print(f"wall {wall:.1f} ms/step, GPU kernel time {tot:.1f} ms/step ({sum(e.count for e in ev)/5:.0f} kernels/step)")
for e in sorted(ev, key=lambda e: -e.device_time_total)[:25]:
    print(f"{e.device_time_total/5/1e3:7.2f} ms {e.count/5:6.0f}x  {e.key[:110]}")
