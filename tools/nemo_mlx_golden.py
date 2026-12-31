"""Golden data for tests/mlx/test_mistral5_mlx.py: tiny mistral_large5 weights (routed experts = random MXFP4 bytes) + the float64 reference logits
of tests/models/test_mistral_large5.py's independent port. Run in a torch venv: python tools/nemo_mlx_golden.py tests/mlx/golden/mistral5_tiny.npz"""
import importlib.util, sys
import numpy as np
import torch

spec = importlib.util.spec_from_file_location("m5t", "tests/models/test_mistral_large5.py")
src = open("tests/models/test_mistral_large5.py").read()
src = src.replace("E, FF, LAT, HID = 8, 16, 12, 48", "E, FF, LAT, HID = 8, 16, 64, 48").replace('"expert_latent_dim": 12', '"expert_latent_dim": 64')
src = src.replace('r(FF, LAT)', 'rq(64, LAT, f"{L}.experts.{e}.w1")').replace('r(LAT, FF)', 'rq(LAT, 64, f"{L}.experts.{e}.w2")')
src = src.replace("    def norm(d):", "    def rq(n, k, key):\n        q = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)\n        s = torch.randint(122, 126, (n, k // 32), generator=g, dtype=torch.uint8)\n        Q[key] = (q.numpy(), s.numpy())\n        from kyojin_core.weights.formats import dequant_mxfp4\n        return torch.from_numpy(dequant_mxfp4(q.numpy(), s.numpy())).to(DT)\n\n    def norm(d):", 1)
src = src.replace("DT = torch.float64\n", "DT = torch.float64\nQ = {}\n", 1)
mod = type(sys)("m5t")
exec(compile(src, "m5t", "exec"), mod.__dict__)
W = mod._weights()
toks = torch.tensor([3, 17, 42, 8, 8, 1, 29, 33, 5, 11, 47, 0])
ref = mod.reference(toks, W)
out = {"tokens": toks.numpy(), "ref": ref.numpy()}
for k, v in W.items():
    if ".experts." in k and k.endswith((".w1.weight", ".w2.weight")):
        q, s = mod.Q[k[:-len(".weight")]]
        out["Q." + k] = q
        out["S." + k] = s
    else:
        out["W." + k] = v.numpy().astype(np.float32)
np.savez_compressed(sys.argv[1], **out)
print(len(out), ref.shape)
