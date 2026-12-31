import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, ".")
from kyojin_core.backends.torch_block_ops import TorchBlockOps  # noqa: E402
from kyojin_core.graph.qsa_allow import BlockRows  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef
dev = "cpu"
def old(top_b, q_ends, n_tot, r, block_topk):
    T = top_b.shape[0]; allow = torch.zeros(T, n_tot, dtype=torch.bool, device=dev); ar = torch.arange(r, device=dev)
    for t in range(T):
        qe = int(q_ends[t].item()); cc = (qe - 1) // r
        if cc <= block_topk: allow[t, :qe] = True
        else:
            g = top_b[t][top_b[t] < cc]
            if g.numel(): allow[t, (g[:, None] * r + ar[None]).reshape(-1)] = True
            allow[t, cc * r:qe] = True
    return allow
def test_qsa_allow_vec_equals_loop():
  ok = True
  for r, btk, n0, T in ((4, 16, 0, 300), (4, 16, 500, 200), (8, 32, 1000, 333), (16, 8, 2000, 64), (4, 64, 100, 50), (4, 16, 3000, 700)):
      n_tot = n0 + T; P = n_tot // r
      if P <= btk: continue
      q_pos = torch.arange(n0, n0 + T, device=dev); q_ends = q_pos + 1
      sc = torch.randn(T, P, device=dev); valid = torch.arange(P, device=dev)[None] < (q_pos // r)[:, None]
      sc = sc.masked_fill(~valid, float("-inf")); top_b = sc.topk(min(btk, P), -1).indices
      a = old(top_b, q_ends, n_tot, r, btk); b = BlockRows(TorchBlockOps(dev), top_b, q_ends, P, r, btk).to_dense_mask(n_tot)
      eq = bool((a == b).all()); ok &= eq; print(r, btk, n0, T, "equal", eq)
  assert ok


if __name__ == "__main__":
    test_qsa_allow_vec_equals_loop()
    print("OK")
