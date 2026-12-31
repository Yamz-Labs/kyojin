"""full-pack prefill A/B driver (Strix box): prefill tok/s at 2K / 8K / 32K, chunks of 2048, fresh state per length; a warm 2K run first (loads the experts).
usage: ernie55_prefill_ab.py <pack> <tok> <out.md> [--lens 2048 8192 32768] [--chunk 2048] (run under tools/memguard.py + flock ~/gpu.lock)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
from tokenizers import Tokenizer
from kyojin_core.graph.builders import build
from kyojin_core.graph.exec import Executor
from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights
from kyojin_core.backends.torch_rocm import TorchRocmBackend
from kyojin_core.backends.torch_ref import new_state
ap = argparse.ArgumentParser()
ap.add_argument("pack"); ap.add_argument("tok"); ap.add_argument("out")
ap.add_argument("--lens", type=int, nargs="*", default=[2048, 8192, 32768]); ap.add_argument("--chunk", type=int, default=2048)
a = ap.parse_args()
L = ["# ERNIE prefill A/B (tree %s)" % os.getcwd(), "env: " + " ".join("%s=%s" % (k, v) for k, v in os.environ.items() if k.startswith("KYOJIN_")), ""]
def rep(s):
    L.append(s); print(s, flush=True); open(a.out, "w").write("\n".join(L) + "\n")
cfg = json.load(open(os.path.join(a.pack, "config.json")))
g = build(cfg)
W = HcHybridExl3Weights(a.pack, cfg=cfg, dtype="f32", device="cuda", linear="k1")
B = TorchRocmBackend("cuda")
base = Tokenizer.from_file(a.tok).encode("The quick brown fox jumps over the lazy dog. " * 4000).ids
def run(n):
    ex = Executor(g, B, W, new_state)
    ids = base[:n]
    torch.cuda.synchronize(); t = time.time()
    for s in range(0, n, a.chunk):
        c = torch.as_tensor(ids[s:s + a.chunk], dtype=torch.long, device="cuda")
        lg = ex.run(tokens=c, pos=torch.arange(s, s + c.numel(), device="cuda"))["logits"]
    torch.cuda.synchronize()
    return time.time() - t, int(lg.reshape(-1, lg.shape[-1])[-1].argmax())
try:
    tw, _ = run(2048); rep("warm 2048 (loads experts): %.1f s" % tw)
    for n in a.lens:
        tp, nxt = run(n)
        rep("prefill %d tokens: %.1f s = %.1f tok/s (next token id %d, peak torch mem %.1f GiB)" % (n, tp, n / tp, nxt, torch.cuda.max_memory_allocated() / 2**30))
except Exception as e:
    rep("FAILED: %s: %s" % (type(e).__name__, str(e)[:500]))
