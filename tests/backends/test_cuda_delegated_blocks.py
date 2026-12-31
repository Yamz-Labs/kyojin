# SPDX-License-Identifier: MIT
"""The reference-stack blocks of the GPU device backends (CudaBackend delegates to it, ROCm inherits it): on the GPU they give the CPU reference's output (chunked prefill + T = 1 rows for the
stateful ones). GPU only."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.backends.test_engram_pf_stage import HC, HD, V, Table, params, weights  # noqa: E402
from tests.graph.test_mla_dsa_parity import CFG, D, _weights  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")

CHUNKS = (37, 91, 1, 1, 5, 1)


def _r(seed, *shape, s=1.0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)) * s


def _chunks(n=CHUNKS):
    a = 0
    for c in n:
        yield a, a + c
        a += c


def group_linear(be, to):
    return [be.group_linear(to(_r(1, T, 4 * 256)), groups=4, weight=to(_r(2, 4 * 64, 256, s=0.1))) for T in (1, 5, 70)]


def vha_postmix(be, to):
    return [be.vha_postmix(to(_r(1, T, 8 * 16)), n_head=8, U=to(_r(2, 8, 4, s=0.3)), V=to(_r(3, 8, 4, s=0.3))) for T in (1, 70)]


def logit_multimax(be, to):
    r, t = torch.tensor([-2.0, 2.5, -4.0, 5.0]), torch.tensor([0.3, -0.2, 0.05, 0.1])
    return [be.logit_multimax(to(_r(1, T, 100)), ranges=to(r), ts=to(t)) for T in (1, 9)]


def mean_streams(be, to):
    return [be.mean_streams(to(_r(1, 70, 4, 64)))]


def gated_short_conv(be, to):
    D, K, st = 64, 3, {}
    w = dict(in_proj=to(_r(1, 3 * D, D, s=0.1)), conv=to(_r(2, D, 1, K, s=0.3)), out_proj=to(_r(3, D, D, s=0.1)))
    x = _r(4, sum(CHUNKS), D)
    return [be.gated_short_conv(to(x[a:b]), k=K, state=st, **w) for a, b in _chunks()]


def attn_mla(be, to):
    H, R, P, nope, vd, st = 16, 128, 16, 48, 32, {}
    n = sum(CHUNKS)
    q, kva = _r(1, n, H * (nope + P), s=0.5), _r(2, n, R + P, s=0.5)
    w = dict(k_b=to(_r(3, H, R, nope, s=0.1)), v_b=to(_r(4, H, vd, R, s=0.1)), sinks=to(_r(5, H)))
    return [be.attn_mla(to(q[a:b]), to(kva[a:b]), to(torch.arange(a, b)), n_head=H, kv_lora=R, rope_dim=P, window=0, state=st, **w) for a, b in _chunks()]


def kda(be, to):
    H, dk, dv, K, D, st = 2, 64, 64, 4, 128, {}
    C = 3 * H * dk
    w = dict(qkv=_r(1, C, D, s=0.1), f_a=_r(2, 16, D, s=0.1), f_b=_r(3, H * dk, 16, s=0.1), g_a=_r(4, 16, D, s=0.1), g_b=_r(5, H * dv, 16, s=0.1),
             b=_r(6, H, D, s=0.1), o=_r(7, D, H * dv, s=0.1), conv=_r(8, C, K, s=0.3), A_log=_r(9, H, s=0.3), dt_bias=_r(10, H * dk, s=0.3),
             o_norm=_r(11, dv).abs() + 0.5)
    w = {k: to(v) for k, v in w.items()}
    x = _r(12, sum(CHUNKS), D)
    return [be.kda(to(x[a:b]), heads=H, dk=dk, dv=dv, conv_k=K, eps=1e-6, state=st, **w) for a, b in _chunks()]


def attn_swa_pool(be, to):
    H, hd, D, st = 16, 128, 128, {}
    n = sum(CHUNKS)
    q, kv, x = _r(1, n, H * hd), _r(2, n, hd), _r(3, n, D)
    w = dict(sinks=to(_r(4, H)), ckv=to(_r(5, hd, D, s=1 / 16)), cgate=to(_r(6, hd, D, s=1 / 16)), cape=to(_r(7, 32, hd)), cnorm=to(1 + _r(8, hd, s=0.1)))
    kw = dict(n_head=H, head_dim=hd, rope_dim=32, window=64, ratio=32, eps=1e-6, base=1e4, **w)
    return [be.attn_swa_pool(to(q[a:b]), to(kv[a:b]), to(x[a:b]), to(torch.arange(a, b)), state=st, **kw) for a, b in _chunks()]


def swa_kv_append(be, to):
    st = {}
    for a, b in _chunks((20, 1)):
        be.swa_kv_append(to(_r(a + 1, b - a, 64)), to(torch.arange(a, b)), window=16, head_dim=64, state=st)
    if "ring_buf" in st:
        from kyojin_core.graph import swa_ring as SR
        from kyojin_core.graph.ops import get_ops
        return [SR.ring_as_ref(get_ops("torch"), st, 16)["kv"]]
    return [st["kv"]]


def kpool_indexer(be, to):
    D, H, d, k, st = 32, 4, 16, 4, {}
    w = dict(attn_k=_r(1, d, D, s=0.1), attn_q_b=_r(2, H * d, D, s=0.1), k_norm=torch.ones(d), k_norm_bias=torch.zeros(d), proj=_r(3, H, D, s=0.1),
             ape=_r(4, k, d, s=0.1), gate=_r(5, d, D, s=0.1))
    w = {n: to(v) for n, v in w.items()}
    xs, qa = _r(6, sum(CHUNKS), D), _r(7, sum(CHUNKS), D)
    out = []
    for a, b in _chunks():
        al = be.kpool_indexer(to(xs[a:b]), to(qa[a:b]), n_head=H, head_dim=d, top_k=8, kpool=k, select_tail=True, rope_dim=0, rope_base=1e4, eps=1e-6, state=st, **w)
        if al is not None:
            out.append(al.to_dense_mask(b, to(xs[:1]).device) if hasattr(al, "to_dense_mask") else al)
    return out


def engram(be, to):
    st, p, out = {}, params(0), []
    w = {n: to(v) for n, v in weights(0).items()}
    ids = np.random.default_rng(7).integers(0, V, sum(CHUNKS)).tolist()
    tab = Table(0, [])
    for a, b in _chunks():
        out.append(be.engram(to(_r(a + 1, b - a, HC, 16)), to(torch.tensor(ids[a:b])), hc=HC, head_dim=HD, table=tab, state=st, **p, **w))
    return out


def attn_mla_dsa(be, to):
    from kyojin_core.backends import torch_ref
    ws = [_weights(0, True), _weights(1, True)]
    ws = [{k: to(torch.from_numpy(v)) for k, v in w.items()} for w in ws]
    st = [torch_ref.new_state(f"kv{i}", {"kind": "kv", "layer": i, "mla_dsa": CFG}) for i in range(2)]
    x, out = _r(11, sum(CHUNKS), D).half(), []
    for a, b in _chunks():
        y = to(x[a:b])
        for s, w in zip(st, ws):
            y = y + be.attn_mla_dsa(y, None, state=s, **w)
        out.append(y)
    return out


@pytest.mark.parametrize("case", [group_linear, vha_postmix, logit_multimax, mean_streams, gated_short_conv, attn_mla, kda, attn_swa_pool,
                                  swa_kv_append, kpool_indexer, engram, attn_mla_dsa], ids=lambda f: f.__name__)
def test_cuda_block_equals_cpu_reference(case):
    from kyojin_core.backends.cuda.backend import CudaBackend
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    Device = TorchRocmBackend if getattr(torch.version, "hip", None) else CudaBackend      # ROCm serves these already: the same cases hold it
    with torch.inference_mode():
        got = case(Device("cuda"), lambda t: t.cuda())
        want = case(TorchRef("cpu"), lambda t: t)
    assert len(got) == len(want) and want
    for g, w in zip(got, want):
        g, w = g.float().cpu(), w.float()
        assert g.shape == w.shape
        if case is kpool_indexer:      # prefill rows score with 16-bit operands (backends/kpool_pf): a block at the top-k cut may swap
            assert torch.equal(g.sum(-1), w.sum(-1)) and (g * w).sum() >= 0.95 * w.sum()
        else:
            assert (g - w).abs().max() <= 1e-2 * w.abs().max() + 1e-6, float((g - w).abs().max() / w.abs().max())
