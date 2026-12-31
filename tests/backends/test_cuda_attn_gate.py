"""cuda backend gated attention (the attn_gate span: attn_gqa_bias_sink(..., gate=g)): == attention then sigmoid_gate, on a prefill chunk (T > 8: separate gate)
then decode / verify rows (T <= 8: the gate rides in the attention's combine launch, no standalone sigmoid_gate launch). Global + sliding layers."""
import pytest
pytest.importorskip("torch")
import torch
from tests.backends.cuda_gate import cuda_ready


pytestmark = pytest.mark.skipif(not cuda_ready(), reason="needs CUDA + served kernels")


@pytest.mark.parametrize("glob,window", [(True, 0), (False, 16)])
def test_gate_in_attention_equals_attention_then_gate(glob, window, monkeypatch):
    from kyojin_core.backends.cuda.backend import CudaBackend
    from kyojin_core.backends.cuda import glue_small as GS
    torch.manual_seed(0)
    nh, nkv, hd, ext, P = 24, 8, 128, 32, 40
    steps = (1, 1, 4, 1)
    N = P + sum(steps)
    q = torch.randn(N, nh, hd, device="cuda") * 0.3
    k = torch.randn(N, nkv, hd, device="cuda") * 0.3
    v = torch.randn(N, nkv, hd, device="cuda")
    tab = torch.randn(N, nh, ext, device="cuda")
    sinks = torch.randn(N, nh, device="cuda")
    gate = torch.randn(N, nh * hd, device="cuda") * 2
    kw = dict(n_head=nh, n_kv=nkv, head_dim=hd, glob=glob, window=window, ext=ext)
    arms = {}
    real = GS.sigmoid_gate
    for name in ("fused", "plain"):
        be, st = CudaBackend("cuda"), {}
        calls = []
        monkeypatch.setattr(GS, "sigmoid_gate", lambda x, g, _c=calls: (_c.append(x.shape[0]), real(x, g))[1])
        outs, p0 = [], 0
        for T in (P,) + steps:
            pos = torch.arange(p0, p0 + T, device="cuda")
            sl = slice(p0, p0 + T)
            if name == "fused":
                outs.append(be.attn_gqa_bias_sink(q[sl], k[sl], v[sl], tab[sl], sinks[sl], pos, state=st, gate=gate[sl].contiguous(), **kw))
            else:
                o = be.attn_gqa_bias_sink(q[sl], k[sl], v[sl], tab[sl], sinks[sl], pos, state=st, **kw)
                outs.append(be.sigmoid_gate(o, gate[sl].contiguous()))
            p0 += T
        arms[name] = (torch.cat(outs, 0), calls)
    (a, ca), (b, cb) = arms["fused"], arms["plain"]
    assert (a - b).abs().max().item() < 1e-5, (a - b).abs().max().item()
    assert ca == [P], ca                                     # only the prefill chunk runs the standalone gate kernel
    assert len(cb) == 1 + len(steps)
