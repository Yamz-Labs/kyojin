"""probe: which served modules run stateless (params={}) on one loaded layer"""
import sys, os, json, traceback, torch
sys.path.insert(0, os.path.expanduser("~/src/kyo_nv"))
from exllamav3 import Config, Model
torch.set_grad_enabled(False)
kind, L = sys.argv[1], int(sys.argv[2])
d = os.path.expanduser("~/models/" + {"qwen": "qwen38-27b-exl3-td-sc4.0", "glm": "GLM-5.3-Flash-EXL3-Yamz"}[kind])
cfg = Config.from_directory(d)
model = Model.from_config(cfg)
dev = torch.device("cuda:0")
blk = [m for m in model.modules if type(m).__name__ == "TransformerBlock" and m.key.endswith(f".layers.{L}")][0]
blk.load(dev)
D = json.load(open(d + "/config.json"))["text_config"]["hidden_size"]
print("blk attrs", [k for k in vars(blk) if not k.startswith("_")][:40])
print("attn", type(blk.attn).__name__, "mlp", type(blk.mlp).__name__, torch.cuda.memory_allocated() // 2**20, "MiB")
for T in (1, 16):
    x = (torch.randn(1, T, D, device=dev) * 0.7).half()
    for nm in ("attn", "mlp"):
        try:
            y = getattr(blk, nm).forward(x.clone(), {})
            print(nm, T, "ok", tuple(y.shape), y.dtype, float(y.float().abs().mean()))
        except Exception as e:
            print(nm, T, "ERR", repr(e)[:200], traceback.format_exc()[-300:].replace("\n", " | "))
if kind == "glm":
    a = blk.attn
    print("attn attrs", [k for k in vars(a) if not k.startswith("_")][:60])
    print("mlp attrs", [k for k in vars(blk.mlp) if not k.startswith("_")][:50])
