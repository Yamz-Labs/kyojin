"""plan4 P4a: gdn with fp16-kept projections (CudaBackend _k16i / _k16) gives the same values and state as the fp32-cast projections"""
import weakref
from types import SimpleNamespace

import pytest
pytest.importorskip("torch")
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="needs an NVIDIA GPU")


def _fast():
    from kyojin_core.backends.cuda.backend import _FastRef

    class F(_FastRef):
        def linear(self, x, *, weight, bias=None):         # an fp16 projection the way the EXL3 op runs it (fp16 input RTNE, fp16 output)
            w, name = getattr(weight, "w", weight), getattr(weight, "name", None)    # plain tensors: the a / b projections of the prefill rows
            y = (x.to(torch.float16).float() @ w.float().T).to(torch.float16)
            o = self.owner
            if x.dtype == torch.float32 and name in o._k16:
                o._k16_out = weakref.ref(y)
                return y
            if x.dtype == torch.float32 and name in o._k16i:
                return y
            return y.to(x.dtype)

    f = F("cuda")
    f.owner = SimpleNamespace(_k16=frozenset(), _k16i=frozenset())
    return f


@cuda
@pytest.mark.parametrize("gate_act", ["silu", "sigmoid"])
def test_gdn_fp16_kept_projections_are_bit_identical(gate_act):
    torch.manual_seed(0)
    n_k, n_v, dk, dv, D = 2, 4, 64, 64, 256
    C = 2 * n_k * dk + n_v * dv
    W = lambda name, n: SimpleNamespace(name=name, w=(torch.randn(n, D, device="cuda") * 0.05).half())
    qkv, z, o = W("qkv", C), W("z", n_v * dv), SimpleNamespace(name="o", w=(torch.randn(D, n_v * dv, device="cuda") * 0.05).half())
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=4, eps=1e-6, qkv=qkv, z=z, o=o, gate_act=gate_act,
              a=(torch.randn(n_v, D, device="cuda") * 0.05).half(), b=(torch.randn(n_v, D, device="cuda") * 0.05).half(),
              conv=torch.randn(C, 1, 4, device="cuda") * 0.3, A_log=torch.randn(n_v, device="cuda") * 0.3,
              dt_bias=torch.randn(n_v, device="cuda") * 0.3, norm=torch.randn(dv, device="cuda") * 0.3 + 1)
    xs = [torch.randn(T, D, device="cuda") for T in (12, 4, 1, 1)]          # prefill, a verify block, decode steps
    runs = []
    for keep in (False, True):
        f = _fast()
        if keep:
            f.owner = SimpleNamespace(_k16=frozenset({"o"}), _k16i=frozenset({"qkv", "z"}))
        st, ys = {}, []
        for x in xs:
            if x.shape[0] > 1 and x.shape[0] <= 8:
                st["_hrec"] = torch.zeros(8, 3, C, device="cuda")
                st["_srec"] = torch.zeros(8, n_v, dk, dv, device="cuda")
            y = f.gdn(x, state=st, **kw)
            k = getattr(f.owner, "_k16_out", None)
            ys.append(y.float() if keep and k is not None and k() is y else y)   # a kept o output: the add widens it (CudaBackend.add)
        runs.append((ys, st))
    (y0, s0), (y1, s1) = runs
    for a, b in zip(y0, y1):
        assert a.dtype == b.dtype == torch.float32 and torch.equal(a, b)
    assert s1["hist"].dtype == s0["hist"].dtype == torch.float32
    assert torch.equal(s0["hist"], s1["hist"]) and torch.equal(s0["S"], s1["S"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("sigmoid", [False, True])
def test_the_gated_norm_reads_an_fp16_gate_as_is(sigmoid):
    """no bf16 copy of the gate: the fp32 torch chain on the fp16 gate, bit for bit where the kernel is exact (ROCm), else within fp16 rounding"""
    from kyojin_core.ext.gdn_fn import GatedRMSNorm
    from kyojin_core.graph.gdn_serve import _norm_gate
    from kyojin_core.graph.ops import get_ops
    torch.manual_seed(1)
    x, z = torch.randn(1, 300, 6, 128, device="cuda").to(torch.bfloat16), (torch.randn(1, 300, 6, 128, device="cuda") * 3).half()
    n = GatedRMSNorm(None, "n", 1e-5, out_dtype=torch.half, gate_activation="sigmoid" if sigmoid else "silu")
    n.weight = torch.randn(128, device="cuda") * 0.3 + 1
    gate = _norm_gate(get_ops("torch"), SimpleNamespace(fused_ok=lambda t: t.is_cuda), z, None)
    assert gate is z
    y, g, f = n.forward(x, gate=gate), z.float(), x.float()
    ref = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + 1e-5) * n.weight * (torch.sigmoid(g) if sigmoid else torch.nn.functional.silu(g))
    if torch.version.hip is not None:
        assert torch.equal(y, ref.half())
    else:
        assert (y.float() - ref).abs().max() <= 2e-3 * ref.abs().max()
