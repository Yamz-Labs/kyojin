"""cuda backend static-KV attention (attn_gqa_bias_sink): a prefill chunk then T == 1 decode steps (eager and CUDA-graph captured) vs reference.attention_relbias_window
over the whole sequence. GPU + the served kernel directory only (skipped elsewhere)."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch
from tests.backends.cuda_gate import cuda_ready

from kyojin_core.backends import reference as R


pytestmark = pytest.mark.skipif(not cuda_ready(), reason="needs CUDA + served kernels")


@pytest.mark.parametrize("glob,window", [(True, 0), (False, 16)])
def test_static_attn_decode_matches_reference(glob, window):
    from kyojin_core.backends.cuda.backend import CudaBackend
    torch.manual_seed(0)
    be, dev = CudaBackend("cuda"), "cuda"
    nh, nkv, hd, ext, P, D = 24, 8, 128, 32, 40, 6
    N = P + D
    q = torch.randn(N, nh, hd, device=dev) * 0.3
    k = torch.randn(N, nkv, hd, device=dev) * 0.3
    v = torch.randn(N, nkv, hd, device=dev)
    tab = torch.randn(N, nh, ext, device=dev)
    sinks = torch.randn(N, nh, device=dev)
    kw = dict(n_head=nh, n_kv=nkv, head_dim=hd, glob=glob, window=window, ext=ext)
    st = {}
    outs = [be.attn_gqa_bias_sink(q[:P], k[:P], v[:P], tab[:P], sinks[:P], torch.arange(P, device=dev), state=st, **kw)]
    pos = torch.zeros(1, dtype=torch.long, device=dev)
    for t in range(P, N):
        pos.fill_(t)
        outs.append(be.attn_gqa_bias_sink(q[t:t + 1], k[t:t + 1], v[t:t + 1], tab[t:t + 1], sinks[t:t + 1], pos, state=st, **kw))
    got = torch.cat(outs, 0)
    ref = R.attention_relbias_window(q.half().float(), k.permute(1, 0, 2).half().float(), v.permute(1, 0, 2).half().float(), tab, sinks, 0, 0, not glob, window, ext)
    ref = ref.reshape(N, nh * hd)
    err = (got - ref).norm() / ref.norm()
    assert err < 3e-3, float(err)
    assert st["n"] == N


def test_static_attn_decode_captured():
    from kyojin_core.backends.cuda.backend import CudaBackend
    torch.manual_seed(1)
    be, dev = CudaBackend("cuda"), "cuda"
    nh, nkv, hd, ext, P = 24, 8, 128, 32, 20
    kw = dict(n_head=nh, n_kv=nkv, head_dim=hd, glob=True, window=0, ext=ext)
    q, k, v = torch.randn(P + 1, nh, hd, device=dev) * 0.3, torch.randn(P + 1, nkv, hd, device=dev) * 0.3, torch.randn(P + 1, nkv, hd, device=dev)
    tab, sinks = torch.randn(P + 1, nh, ext, device=dev), torch.randn(P + 1, nh, device=dev)
    st = {}
    be.attn_gqa_bias_sink(q[:P], k[:P], v[:P], tab[:P], sinks[:P], torch.arange(P, device=dev), state=st, **kw)
    sq, sk, sv, stab, ss = q[P:].clone(), k[P:].clone(), v[P:].clone(), tab[P:].clone(), sinks[P:].clone()
    pos = torch.full((1,), P, dtype=torch.long, device=dev)
    eager = be.attn_gqa_bias_sink(sq, sk, sv, stab, ss, pos, state=dict(st, kk=st["kk"].clone(), vv=st["vv"].clone()), **kw)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        out = be.attn_gqa_bias_sink(sq, sk, sv, stab, ss, pos, state=st, **kw)
    g.replay(); torch.cuda.synchronize()
    assert torch.allclose(out, eager, atol=1e-5, rtol=1e-5)
