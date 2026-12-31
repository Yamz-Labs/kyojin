"""CPU parity of the blocks moved out of the CUDA gdn/kda file: torch_fused_rows (non-fused paths) and graph/gqa_block.attn_gqa_static."""
import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from kyojin_core.backends import torch_fused_rows as FR  # noqa: E402
from kyojin_core.backends import torch_static_store as SS  # noqa: E402
from kyojin_core.graph import gqa_block as GB  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402


class _Be:
    """a backend without fused kernels: every block takes its plain path"""
    norm_bias = 0.0
    gqa_ops, gqa_static_kern = get_ops("torch"), SS.StaticKern

    def fused_ok(self, x):
        return False


def test_split_gate():
    x = torch.randn(3, 2 * 2 * 4)
    q, g = FR.split_gate(_Be(), x, n_head=2, head_dim=4)
    xh = x.reshape(3, 2, 8)
    assert torch.equal(q, xh[..., :4].reshape(3, -1)) and torch.equal(g, xh[..., 4:].reshape(3, -1))


def test_add_and_scaled_add():
    a, b = torch.randn(3, 8), torch.randn(3, 8)
    assert torch.equal(FR.add(_Be(), a, b), a + b)
    assert torch.equal(FR.add(_Be(), a, b, scale=0.5), (a + b) * 0.5)


@pytest.mark.parametrize("chunks", [(5,), (3, 1, 1)])
def test_static_attn_matches_causal_sdpa(chunks):
    n_head, n_kv, hd, T = 4, 2, 16, sum(chunks)          # head_dim 16: the plain eager paths, no split-K / CK kernel
    torch.manual_seed(0)
    q, k, v = torch.randn(T, n_head * hd), torch.randn(T, n_kv * hd), torch.randn(T, n_kv * hd)

    def heads(x, n):
        return x.half().reshape(T, n, hd).transpose(0, 1)[None]
    ref = F.scaled_dot_product_attention(heads(q, n_head), heads(k, n_kv), heads(v, n_kv), is_causal=True, enable_gqa=True)
    ref = ref[0].transpose(0, 1).reshape(T, -1).float()
    state, out, n0 = {}, [], 0
    for n in chunks:
        r = slice(n0, n0 + n)
        out.append(GB.attn_gqa_static(_Be(), q[r], k[r], v[r], torch.arange(n0, n0 + n), n_head=n_head, n_kv=n_kv, head_dim=hd, state=state))
        n0 += n
        assert state["n"] == n0
    torch.testing.assert_close(torch.cat(out), ref, atol=2e-2, rtol=2e-2)
