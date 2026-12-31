"""Phase 2: the ERNIE-5.5 graph builder and the attention-side blocks (random tensors, no checkpoint needed)."""
import json
import math
import os

import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.graph.builders import build

CFG = os.path.expanduser("~/models/ernie55-flash/config.json")
YARN = {"factor": 16.0, "orig": 65536, "beta_fast": 32.0, "beta_slow": 1.0}


@pytest.mark.skipif(not os.path.exists(CFG), reason="needs the ERNIE config.json")
def test_builder_graph_shape():
    c = json.load(open(CFG))
    g = build(c)
    b = g.summary()["blocks"]
    mla = [i for i, r in enumerate(c["compress_ratios"]) if r == -2]
    assert mla == [7, 14, 21, 28, 35, 42]
    assert b["attn_mla"] == 6 and b["attn_swa_pool"] == 37 and b["moe_latent"] == 42 and b["dense_mlp"] == 43 and b["hc_gates"] == 86
    assert b["logit_multimax"] == 1 and b["hyper_head"] == 1 and "attn_mla_dsa" not in b
    assert all(n.params["eps_mode"] == "outside_sqrt" for n in g.nodes if n.block == "hc_gates")


def test_rope_head_norm_inverse_roundtrip_and_norm():
    be = TorchRef()
    x = torch.randn(5, 3 * 64, dtype=torch.float64)
    pos = torch.tensor([0, 1, 7, 300, 70000])
    y = be.rope_head_norm(x, pos, n_head=3, head_dim=64, rope_dim=16, base=160000.0, yarn=YARN)
    z = be.rope_head_norm(y, pos, n_head=3, head_dim=64, rope_dim=16, base=160000.0, yarn=YARN, inverse=True)
    assert torch.allclose(z, x, atol=1e-12)
    n = be.rope_head_norm(x, pos, n_head=3, head_dim=64, rope_dim=16, base=1e4, norm=True, eps=1e-6)
    h = x.reshape(5, 3, 64)
    exp = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(n.reshape(5, 3, 64)[..., :48], exp[..., :48])
    assert y.dtype == x.dtype and be.rope_head_norm(x.float(), pos, n_head=3, head_dim=64, rope_dim=16, base=1e4).dtype == torch.float32


def test_attn_swa_pool_equals_naive_and_chunking():
    torch.manual_seed(0)
    be = TorchRef()
    T, H, hd, rd, ratio, win, D = 300, 2, 32, 8, 16, 24, 20
    q, kv, x = torch.randn(T, H * hd, dtype=torch.float64), torch.randn(T, hd, dtype=torch.float64), torch.randn(T, D, dtype=torch.float64)
    w = {"sinks": torch.randn(H, dtype=torch.float64), "ckv": torch.randn(hd, D, dtype=torch.float64) * 0.3, "cgate": torch.randn(hd, D, dtype=torch.float64) * 0.3,
         "cape": torch.randn(ratio, hd, dtype=torch.float64), "cnorm": torch.rand(hd, dtype=torch.float64) + 0.5}
    kw = dict(n_head=H, head_dim=hd, rope_dim=rd, window=win, ratio=ratio, eps=1e-6, base=1e4, **w)
    pos = torch.arange(T)
    full = be.attn_swa_pool(q, kv, x, pos, state={}, **kw)
    st, parts = {}, []
    for a, b in ((0, 100), (100, 101), (101, 299), (299, 300)):                  # prefill chunk, decode steps: the state must give the same rows
        parts.append(be.attn_swa_pool(q[a:b], kv[a:b], x[a:b], pos[a:b], state=st, **kw))
    assert torch.allclose(torch.cat(parts), full, atol=1e-12)
    # naive: pool entries from complete blocks, visible when (j + 1) * ratio <= t + 1
    from kyojin_core.graph import swa_block as SB
    from kyojin_core.graph.ops import get_ops
    pool = []
    for j in range(T // ratio):
        xs = x[j * ratio:(j + 1) * ratio]
        e = ((xs @ w["ckv"].T) * ((xs @ w["cgate"].T) + w["cape"]).softmax(0)).sum(0)
        e = e * torch.rsqrt(e.square().mean() + 1e-6) * w["cnorm"]
        pool.append(SB.rope_rows(get_ops("torch"), SB.OpKit("torch"), e[None, None], torch.tensor([j * ratio]), rd, 1e4)[0, 0])
    t = 250
    keys = [kv[i] for i in range(t - win + 1, t + 1)] + [pool[j] for j in range(len(pool)) if (j + 1) * ratio <= t + 1]
    K = torch.stack(keys)
    s = torch.einsum("hd,nd->hn", q[t].reshape(H, hd), K) / math.sqrt(hd)
    p = torch.cat([s, w["sinks"][:, None]], -1).softmax(-1)[:, :-1]
    assert torch.allclose(full[t].reshape(H, hd), p @ K, atol=1e-10)


def test_hc_residual_comb_is_mhc_post():
    be = TorchRef()
    x, o = torch.randn(3, 4, 8, dtype=torch.float64), torch.randn(3, 8, dtype=torch.float64)
    post, comb = torch.rand(3, 4, dtype=torch.float64), torch.rand(3, 4, 4, dtype=torch.float64)
    ref = post[:, :, None] * o[:, None, :] + (comb.unsqueeze(-1) * x.unsqueeze(2)).sum(dim=1)            # SGLang _mhc_post_torch
    assert torch.allclose(be.hc_residual(x, post, o, comb), ref)
    xb = x.bfloat16()
    assert be.hc_residual(xb, post.float(), o.bfloat16(), comb.float()).dtype == torch.bfloat16


def test_group_linear_matches_blockdiag():
    be = TorchRef()
    x, w = torch.randn(4, 6 * 5, dtype=torch.float64), torch.randn(6 * 3, 5, dtype=torch.float64)
    ref = torch.cat([x[:, g * 5:(g + 1) * 5] @ w[g * 3:(g + 1) * 3].T for g in range(6)], 1)
    assert torch.allclose(be.group_linear(x, groups=6, weight=w), ref)
