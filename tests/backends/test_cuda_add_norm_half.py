# SPDX-License-Identifier: MIT
"""CudaBackend residual add + rmsnorm fusion and fp16 side output (the q27 kernel row's add_rmsw2 / rmsw2 / fp16 memo, generic):
- plan_graph marks residual adds feeding exactly one full-width weighted rmsnorm (node-aware only then)
- exl3_kernels.half_memo serves the producer's fp16 copy for the same unmodified elements only (CPU)
- decode rmsnorm through rmsw2 (the q27 row kernel) matches the portable rmsnorm core to an ulp; add + norm fused matches add then norm (CUDA)"""
import weakref
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import exl3_kernels as EK  # noqa: E402


def _node(id_, block, ins, outs, weights=None, **params):
    return SimpleNamespace(id=id_, block=block, ins=list(ins), outs=list(outs), weights=weights or {}, params=params, state=None)


def _cb():
    from kyojin_core.backends.cuda.backend import CudaBackend
    return CudaBackend.__new__(CudaBackend)


def test_plan_marks_only_add_feeding_one_full_width_norm():
    g = SimpleNamespace(nodes=[
        _node("a1", "add", ["h", "o"], ["r1"]),
        _node("n1", "rmsnorm", ["r1"], ["y1"], {"weight": "ln2"}, eps=1e-6),
        _node("a2", "add", ["r1", "m"], ["r2"]),                                    # feeds a split norm: no
        _node("n2", "rmsnorm", ["r2"], ["y2"], {"weight": "qn"}, eps=1e-6, split=2),
        _node("a3", "add", ["r2", "m"], ["r3"], {"scale": "s"}),                    # scaled add: no
        _node("n3", "rmsnorm", ["r3"], ["y3"], {"weight": "ln3"}, eps=1e-6),
    ], required_blocks=lambda: {"add", "rmsnorm"})
    be = _cb()
    assert be.plan_graph(g) is True and be._addn_plan == {"a1": "ln2"}
    g2 = SimpleNamespace(nodes=[_node("b", "add", ["x", "y"], ["z"])], required_blocks=lambda: {"add"})
    assert be.plan_graph(g2) is False and be._addn_plan == {"a1": "ln2"}      # a second graph on the same backend keeps the first plan



def test_plan_keeps_fp16_only_for_outputs_a_planned_add_alone_reads():
    nodes = [
        _node("o", "linear", ["h"], ["ao"], {"weight": "w.o"}),
        _node("a1", "add", ["x", "ao"], ["r1"]),
        _node("n1", "rmsnorm", ["r1"], ["y1"], {"weight": "ln1"}, eps=1e-6),
        _node("mlp", "dense_mlp", ["y1"], ["m"], {"gate": "w.g", "up": "w.u", "down": "w.d"}),
        _node("a2", "add", ["r1", "m"], ["r2"]),
        _node("n2", "rmsnorm", ["r2"], ["y2"], {"weight": "ln2"}, eps=1e-6),
        _node("gdn", "gdn", ["y2"], ["gd"], {"o": "w.go"}),
        _node("a3", "add", ["r2", "gd"], ["r3"]),
        _node("n3", "rmsnorm", ["r3"], ["y3"], {"weight": "ln3"}, eps=1e-6),
        _node("pb", "linear", ["y3"], ["pbo"], {"weight": "w.b", "bias": "w.bb"}),   # biased: the bias add would run in fp16
        _node("a4", "add", ["r3", "pbo"], ["r4"]),
        _node("n4", "rmsnorm", ["r4"], ["y4"], {"weight": "ln4"}, eps=1e-6),
        _node("tap", "linear", ["y4"], ["t"], {"weight": "w.t"}),                     # also a graph output: a second reader
        _node("a5", "add", ["r4", "t"], ["r5"]),
        _node("n5", "rmsnorm", ["r5"], ["y5"], {"weight": "ln5"}, eps=1e-6),
    ]
    be = _cb()
    be.plan_graph(SimpleNamespace(nodes=nodes, outputs=("y5", "t"), required_blocks=lambda: {"add", "rmsnorm", "linear", "dense_mlp", "gdn"}))
    assert be._k16 == {"w.o", "w.d", "w.go"}


def test_keep16_needs_fp32_rows_fp16_output_and_a_planned_weight():
    owner = SimpleNamespace(_k16=frozenset({"w.o"}))
    w, other = SimpleNamespace(name="w.o"), SimpleNamespace(name="w.x")
    x32, x16, y16, y32 = torch.zeros(1, 8), torch.zeros(1, 8).half(), torch.zeros(1, 4).half(), torch.zeros(1, 4)
    assert EK._keep16(owner, w, x32, y16)
    assert not EK._keep16(owner, other, x32, y16) and not EK._keep16(owner, w, x16, y16) and not EK._keep16(owner, w, x32, y32)
    assert not EK._keep16(SimpleNamespace(), w, x32, y16)


def test_kept_fp16_projection_plus_a_half_row_still_sums_in_fp32():
    be = _cb()
    be.ref = SimpleNamespace(add=lambda a, b, scale=None: a + b)
    a, b = torch.randn(1, 64).half(), torch.randn(1, 64).half()        # a: an fp16 embed row; b: a kept fp16 projection
    be._k16_out = weakref.ref(b)
    r = be.add(a, b)
    assert r.dtype == torch.float32 and torch.equal(r, a + b.float())   # what the fp32-cast projection gave
    c = torch.randn(1, 64).half()                                       # not a kept output: unchanged torch semantics
    assert be.add(a, c).dtype == torch.float16

def test_half_memo_hits_the_same_unmodified_elements_only():
    y = torch.randn(1, 64)
    y16 = y.half()
    owner = SimpleNamespace(_hm=(weakref.ref(y), y._version, y16))
    assert EK.half_memo(owner, y) is y16
    v = y.reshape(-1, 64)                                                       # the view linear() passes
    assert EK.half_memo(owner, v).data_ptr() == y16.data_ptr()
    other = torch.randn(1, 64)
    assert EK.half_memo(owner, other) is other
    y.add_(1.0)                                                                 # written since: the copy is stale
    assert EK.half_memo(owner, y) is y
    assert EK.half_memo(SimpleNamespace(), other) is other


cuda = pytest.mark.skipif(not torch.cuda.is_available() or bool(getattr(torch.version, "hip", None)), reason="needs an NVIDIA GPU")


@cuda
@pytest.mark.parametrize("T", [16, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_prefill_rmsnorm_widens_in_kernel_and_writes_the_fp16_copy(T, dtype):
    from kyojin_core.ext.portable_glue import try_portable_rmsnorm
    from kyojin_core.backends.torch_kernels import CUDA as B
    from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as G
    Glm = G.register()
    x = (torch.randn(T, 2048, device="cuda") * 3).to(dtype)
    w = torch.randn(2048, device="cuda")
    ref = try_portable_rmsnorm(x.float(), w, 1e-6)
    exl3be = Glm.__new__(Glm); exl3be._t = {}
    for name, be in (("cuda", _cb()), ("cuda-glm-qwen", exl3be)):
        be._t = {}
        y = be.rmsnorm(x, eps=1e-6, weight=w)
        assert y.dtype == torch.float32 and y.shape == x.shape, name
        assert (y - ref).abs().max().item() <= 1e-6 * ref.abs().max().item(), name
        assert be._hm[0]() is y and torch.equal(be._hm[2], y.half()), name
        assert EK.half_memo(be, y) is be._hm[2], name


@cuda
@pytest.mark.parametrize("C", [2048, 5120])
@pytest.mark.parametrize("T", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_decode_rmsnorm_matches_to_an_ulp_and_writes_the_fp16_copy(T, C, dtype):
    from kyojin_core.backends.torch_kernels import CUDA as B
    be = _cb()
    x = (torch.randn(T, C, device="cuda") * 3).to(dtype)
    w = torch.randn(C, device="cuda")
    y = be._rms_half(x, w, 1e-6)
    ref = B.rmsnorm(x, w, 1e-6)
    assert y.dtype == torch.float32 and y.shape == x.shape
    assert (y - ref).abs().max().item() <= 1e-6 * ref.abs().max().item()     # rmsw2 reduces in another order: an ulp, not bit for bit
    assert be._hm[0]() is y and torch.equal(be._hm[2], y.half())


@cuda
@pytest.mark.parametrize("bdt", [torch.float16, torch.float32])
def test_planned_add_then_norm_matches_the_unfused_pair(bdt):
    from kyojin_core.backends.torch_kernels import CUDA as B
    be = _cb()
    be.ref = SimpleNamespace(add=lambda a, b, scale=None: a + b)               # TorchRef.add (the unfused residual add)
    add = _node("a1", "add", ["h", "o"], ["r1"])
    norm = _node("n1", "rmsnorm", ["r1"], ["y1"], {"weight": "ln2"}, eps=1e-6)
    be.plan_graph(SimpleNamespace(nodes=[add, norm], required_blocks=lambda: {"add", "rmsnorm"}))
    w = torch.randn(5120, device="cuda")
    outs = []
    for step in range(2):                                                       # step 0 registers the norm weight, step 1 fuses
        a, b = torch.randn(1, 5120, device="cuda"), torch.randn(1, 5120, device="cuda").to(bdt)
        be._cur = add
        r = be.add(a, b)
        be._cur = norm
        y = be._rms_half(r, w, 1e-6)
        assert torch.equal(r, a + b)                                            # the residual sum is exact
        ref = B.rmsnorm(a + b, w, 1e-6)
        assert (y - ref).abs().max().item() <= 1e-5 * ref.abs().max().item()   # one launch: same math, the reduction tree may differ by an ulp
        assert torch.equal(be._hm[2], y.half())
        outs.append(getattr(be, "_addn_hits", 0))
    assert outs == [0, 1]
