"""Profile one decode step of Qwen3.8 27B on the common CUDA backend: wall ms/step, GPU busy ms, launches, top kernels + top CPU ops. Usage: PACK [OUT.txt]"""
import os, sys, time
import torch
from torch.profiler import profile, ProfilerActivity
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "decensor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kyojin_core.graph.exec import Executor
import adapters
M = adapters.load("qwen38", sys.argv[1], "cuda"); dev = "cuda"
ids = M.chat_ids([{"role": "user", "content": "Explain what a hash table is in two sentences."}], False)
ex = Executor(M.graph, M.backend, M.weights, M.new_state)
run = lambda t, p0: ex.run(tokens=torch.as_tensor(t, dtype=torch.long, device=dev), pos=torch.arange(p0, p0 + len(t), device=dev), head_rows="last")["logits"]
lg = run(ids, 0); nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax()); p = len(ids)
for i in range(4): lg = run([nx], p); p += 1; nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax())
torch.cuda.synchronize(); t0 = time.time()
for i in range(10): lg = run([nx], p); p += 1; nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax())
torch.cuda.synchronize(); wall = (time.time() - t0) / 10 * 1e3
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for i in range(5): lg = run([nx], p); p += 1; nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax())
    torch.cuda.synchronize()
ka = prof.key_averages(); gpu = sum(e.device_time_total for e in ka if e.device_type == torch.autograd.DeviceType.CUDA) / 5 / 1e3
nl = sum(e.count for e in ka if e.device_type == torch.autograd.DeviceType.CUDA) / 5
s = "wall ms/step %.1f (%.1f tok/s)  GPU busy ms/step %.1f  kernel launches/step %d\n" % (wall, 1e3 / wall, gpu, nl)
s += prof.key_averages().table(sort_by="cuda_time_total", row_limit=18, max_name_column_width=70) + "\n" + prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=12, max_name_column_width=70)
print(s)
if len(sys.argv) > 2: open(sys.argv[2], "w").write(s)
