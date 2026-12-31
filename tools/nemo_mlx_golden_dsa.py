"""Golden for the MLX DSA token_indexer: TorchRef.token_indexer (fp32) allow masks over a chunked prefill + decode (top_k small, N > top_k).
Run in a torch venv: PYTHONPATH=. python tools/nemo_mlx_golden_dsa.py tests/mlx/golden/dsa_idx.npz"""
import sys
import numpy as np
import torch
from kyojin_core.backends.torch_ref import TorchRef

g = torch.Generator().manual_seed(7)
D, H, d, K, T = 24, 4, 8, 6, 20
r = lambda *s: torch.randn(*s, generator=g) * 0.5  # noqa: E731
w = dict(q_norm=1 + r(D) * 0.1, q_norm_bias=r(D) * 0.1, wq=r(H * d, D), wk=r(d, D), k_norm=1 + r(d) * 0.1, k_norm_bias=r(d) * 0.1, wts=r(H, D))
x = r(T, D)
be, st, out = TorchRef(), {}, {}
chunks = [(0, 9), (9, 15), (15, 16), (16, 17), (17, 20)]
for i, (a, b) in enumerate(chunks):
    al = be.token_indexer(x[a:b], torch.arange(a, b), n_head=H, head_dim=d, top_k=K, eps=1e-5, state=st, **w)
    out[f"mask{i}"] = np.zeros((b - a, 0), bool) if al is None else al.numpy()
out["x"] = x.numpy()
out["chunks"] = np.array(chunks)
for k, v in w.items():
    out["W." + k] = v.numpy()
np.savez(sys.argv[1], **out)
print({k: v.shape for k, v in out.items() if k.startswith("mask")})
