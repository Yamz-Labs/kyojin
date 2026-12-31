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
def run(text, n_new):
    ids = tok.encode(text, add_special_tokens=False).ids
    ex = Executor(graph, be, W, new_state=lambda s, spec: {})
    t = time.time()
    lg = ex.run(tokens=torch.tensor(ids, device=dev), pos=torch.arange(len(ids), device=dev))["logits"][-1].float()
    torch.cuda.synchronize(); tp = time.time() - t
    p = lg.softmax(-1); top = torch.topk(p, 5)
    print(f"{text[:40]!r} ({len(ids)} tok, prefill {tp:.1f}s) top5: " + ", ".join(f"{tok.decode([int(i)], skip_special_tokens=False)!r} {v:.3f}" for v, i in zip(top.values.tolist(), top.indices.tolist())), flush=True)
    out, pos = [int(top.indices[0])], len(ids); t = time.time()
    for _ in range(n_new - 1):
        lg = ex.run(tokens=torch.tensor(out[-1:], device=dev), pos=torch.tensor([pos], device=dev))["logits"][-1]
        pos += 1; out.append(int(lg.argmax()))
    torch.cuda.synchronize()
    print(f"greedy ({(time.time()-t)/max(1,len(out)-1):.2f}s/tok): {tok.decode(out, skip_special_tokens=False)!r}", flush=True)
run("<s>The capital of France is", N_NEW)
run(render_prompt([{"role": "user", "content": "What is 17 * 3? Reply with the number only."}], None, "low"), N_NEW * 2)
