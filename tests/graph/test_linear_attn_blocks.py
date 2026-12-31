"""The attn_gqa / gdn blocks are ONE function each, bound by the MLX and the CUDA backend; the common bodies are driven here on the torch OpTable
(functional stores and states, plain torch kernels), so they are checked without a GPU or mlx."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph import gdn_layer as GL  # noqa: E402
from kyojin_core.graph import gqa_block as QB  # noqa: E402
from kyojin_core.graph.gdn_ops import RecState  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402

NH, NKV, HD = 4, 2, 16
BLOCKS = {"attn_gqa": QB.attn_gqa, "attn_gqa_batch": QB.attn_gqa_batch, "gdn": GL.gdn, "gdn_batch": GL.gdn_batch}


def test_mlx_backend_binds_the_common_blocks():
    pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_gqa_gdn import GqaGdnBlocks
    for name, fn in BLOCKS.items():
        assert getattr(GqaGdnBlocks, name) is fn, name


def test_cuda_backend_binds_the_common_blocks():
    from kyojin_core import backend as B
    from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as M
    if "cuda-glm-qwen" not in B._REGISTRY:
        M.register()
    for name, fn in BLOCKS.items():
        assert getattr(B._REGISTRY["cuda-glm-qwen"], name) is fn, name


class _Kern(QB.Kern):
    fused = False                                       # no score kernel: the composition's dense reference runs


class _Functional:
    attn_gqa = QB.attn_gqa
    gqa_ops, kv_static = get_ops("torch"), False
    gqa_kern = staticmethod(lambda n_kv, hd: _Kern(get_ops("torch"), n_kv, hd))


class _Fixed(dict):
    fixed, cap = True, 32


class _Growing:
    k = v = None


def _ref(q, k, v):
    """rows q = the last len(q) positions of k / v, causal"""
    qh, kh, vh = (x.reshape(x.shape[0], -1, HD).transpose(0, 1) for x in (q, k, v))
    g = NH // NKV
    past = k.shape[0] - q.shape[0]
    out = torch.nn.functional.scaled_dot_product_attention(
        qh, kh.repeat_interleave(g, 0), vh.repeat_interleave(g, 0),
        attn_mask=torch.arange(k.shape[0])[None, :] <= past + torch.arange(q.shape[0])[:, None])
    return out.transpose(0, 1).reshape(q.shape[0], -1)


def test_common_attn_gqa_on_a_fixed_store():
    rng = torch.Generator().manual_seed(0)
    state, keys, vals, off = _Fixed(), torch.zeros(0, NKV * HD), torch.zeros(0, NKV * HD), 0
    for T in (12, 1, 4):
        q, k, v = (torch.randn(T, n * HD, generator=rng) * 0.5 for n in (NH, NKV, NKV))
        keys, vals = torch.cat([keys, k]), torch.cat([vals, v])
        y = _Functional().attn_gqa(q, k, v, torch.arange(off, off + T), n_head=NH, n_kv=NKV, head_dim=HD, window=0, state=state)
        torch.testing.assert_close(y, _ref(q, keys, vals))
        off += T


def test_common_attn_gqa_refusals():
    q, k, pos = torch.zeros(40, NH * HD), torch.zeros(40, NKV * HD), torch.arange(40)
    kw = dict(n_head=NH, n_kv=NKV, head_dim=HD, window=0)
    with pytest.raises(NotImplementedError):
        _Functional().attn_gqa(q, k, k, pos, sinks=object(), state=_Fixed(), **kw)
    with pytest.raises(ValueError, match="cap"):
        _Functional().attn_gqa(q, k, k, pos, state=_Fixed(), **kw)


class _Rec:
    gdn = GL.gdn
    gdn_ops, gdn_inplace = get_ops("torch"), False
    gdn_kernels = staticmethod(lambda *a, **kw: None)
    gdn_fast_ok = staticmethod(lambda n_k, n_v: False)
    _linear = staticmethod(lambda x, w: x @ w.T)
    capture = staticmethod(lambda *a: None)


def test_common_gdn_on_functional_states_matches_the_reference():
    from kyojin_core.backends.torch_ref import TorchRef
    D, nk, nv, dk, dv, ck = 12, 2, 4, 4, 4, 4
    C = 2 * nk * dk + nv * dv
    g = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g) * 0.2
    w = dict(qkv=r(C, D), z=r(nv * dv, D), a=r(nv, D), b=r(nv, D), o=r(D, nv * dv), conv=r(C, 1, ck), A_log=r(nv), dt_bias=r(nv), norm=r(dv).abs() + 0.5)
    dims = dict(n_k=nk, n_v=nv, dk=dk, dv=dv, conv_k=ck, eps=1e-6)
    ref, ms, ts = TorchRef("cpu"), RecState(), {}
    for T in (5, 1, 3):
        x = r(T, D)
        got = _Rec().gdn(x, state=ms, **dims, **w)
        np.testing.assert_allclose(got.numpy(), ref.gdn(x, state=ts, **dims, **w).numpy(), rtol=2e-3, atol=2e-4)


def test_in_place_states_refuse_the_delta_product_grid():
    class Be:
        gdn, gdn_inplace = GL.gdn, True
        gdn_kernels = staticmethod(lambda *a, **kw: None)
    none = dict.fromkeys(("qkv", "z", "a", "b", "conv", "A_log", "dt_bias", "norm", "o"))
    with pytest.raises(NotImplementedError):
        Be().gdn(torch.zeros(1, 4), n_k=1, n_v=1, dk=4, dv=4, conv_k=4, eps=1e-6, n_hh=2, state={}, **none)
