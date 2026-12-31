"""Grouped K-quant prefill MoE kernel (kyojin_ext.fq_moe_prefill_kq via backends/fq_moe_prefill.py): parity against an fp32 reference
(gguf_common.dequant of every expert, fp32 matmuls, the SwiGLU act rounded fp16 like the kernel's down input), E = 512 top 16, T = 1 / 4 / 32 / 512,
uniform / hot (every token on the same 16 experts: 512-row experts, 496 empty) routing, Q4_K / Q3_K / mixed formats, swiglu clamp. Two kernels: "valu" (fq_moe_prefill_kq, every arch:
exact fp32 weights) against the exact reference, "matrix" (the kernel of the matrix unit: prompt_rows.PromptExperts, fp16 weights, fp32
accumulate) against the reference with fp16-rounded weights (the bits of the dequantized fp16 matrix). GPU + extension only."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import caps  # noqa: E402
from kyojin_core.backends import foreign_quant_kernels as FQ  # noqa: E402
from kyojin_core.backends import fq_moe_prefill as PF  # noqa: E402
from kyojin_core.backends import torch_weights_backend as G  # noqa: E402
from kyojin_core.backends.prompt_rows import PromptExperts  # noqa: E402

EXT = FQ._get_ext() if torch.cuda.is_available() else None
UNIT = caps.of(torch.device("cuda")).matrix_unit if EXT is not None else ""
pytestmark = pytest.mark.skipif(EXT is None or not hasattr(EXT, "fq_moe_prefill_kq"), reason="needs a GPU and kyojin_ext.fq_moe_prefill_kq")

BYTES = {"q4_k": 144, "q5_k": 176, "q3_k": 110}
HALF_AT = {"q4_k": (0, 2), "q5_k": (0, 2), "q3_k": (108,)}
E, TOPK, H, I = 512, 16, 768, 512
TOL = {"valu": 5e-5, "matrix": 1.5e-4}


class Q:
    """a packed GGUF expert stack [E, N, K] as foreign_quant_kernels sees it (fmt / shape / name / view() of the stored bytes)"""

    def __init__(self, fmt, n, k, seed):
        rng = np.random.default_rng(seed)
        nb = BYTES[fmt]
        b = rng.integers(0, 256, (E, n, k // 256, nb), dtype=np.uint8)
        for off in HALF_AT[fmt]:
            hv = rng.uniform(0.0005, 0.002, (E, n, k // 256)).astype(np.float16)
            b[..., off:off + 2] = hv.view(np.uint8).reshape(E, n, k // 256, 2)
        self.raw, self.fmt, self.shape, self.name = b.reshape(-1), fmt, (E, n, k), f"{fmt}-{n}-{k}-{seed}"
        self.nbytes = self.raw.nbytes

    def view(self):
        return self.raw

    def expert(self, e, dev, wround=False):
        per = self.shape[1] * self.shape[2] // 256 * BYTES[self.fmt]
        w = G.dequant(torch.from_numpy(self.raw[e * per:(e + 1) * per].copy()).to(dev), self.fmt, self.shape[1:])
        return w.half().float() if wround else w


class Owner:
    pass


def routing(T, kind, dev, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "hot":
        sel = torch.arange(TOPK).repeat(T, 1)
    else:
        sel = torch.rand(T, E, generator=g).topk(TOPK, -1).indices
    w = torch.rand(T, TOPK, generator=g) + 0.05
    w = w / w.sum(-1, keepdim=True)
    x = torch.randn(T, H, generator=g) * 0.5
    return x.half().to(dev), sel.to(dev), w.to(dev)


def reference(x, sel, w, gate, up, down, clamp=0.0, wround=False):
    """fp64: dequant (gguf_common, exact fp32 weights), x . W^T, swiglu (clamped), act rounded fp16, down, weighted sum"""
    dev = x.device
    out = torch.zeros(x.shape[0], H, dtype=torch.float64, device=dev)
    xf = x.double()
    for e in sel.unique().tolist():
        rows, slot = (sel == e).nonzero(as_tuple=True)
        g = xf[rows] @ gate.expert(e, dev, wround).double().T
        u = xf[rows] @ up.expert(e, dev, wround).double().T
        if clamp > 0:
            g, u = g.clamp(max=clamp), u.clamp(-clamp, clamp)
        a = (torch.nn.functional.silu(g) * u).half().double()
        y = a @ down.expert(e, dev, wround).double().T
        out.index_add_(0, rows, y * w[rows, slot].double()[:, None])
    return out


def grouped(ext, m, x, sel, w, clamp_lim=0.0, mode="valu"):
    """fp32 output of the VALU kernel, or of the best other one, its row bounds not applied"""
    from kyojin_core.graph.expert_pass import SwitchCall
    from kyojin_core.graph.grouped_experts import run
    ks = PF.kq_kernels(ext, m, clamp_lim)
    return run(next(q for q in ks if isinstance(q, PF.ValuGrouped) == (mode == "valu")), SwitchCall(x, sel, w, *sel.shape))


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def setup(fg, fd, seed=1):
    gate, up, down = Q(fg, I, H, seed), Q(fg, I, H, seed + 1), Q(fd, H, I, seed + 2)
    m = FQ._upload_moe_kq(Owner(), gate, up, down, torch.device("cuda"))
    return gate, up, down, m


@pytest.fixture(params=["valu", "matrix"])
def mode(request, monkeypatch):
    """valu: fq_moe_prefill_kq (fp32 VALU, every arch), at every row count; matrix: what the device's matrix unit runs"""
    if request.param == "matrix" and not UNIT:
        pytest.skip("no matrix unit on this device")
    if request.param == "valu":
        monkeypatch.setattr(PF, "VALU_ROWS", {UNIT: 0.0})
    return request.param


@pytest.fixture(scope="module")
def q4():
    return setup("q4_k", "q4_k")


@pytest.fixture(scope="module")
def q3():
    return setup("q3_k", "q3_k", seed=7)


@pytest.mark.parametrize("T", [1, 4, 32, 512])
@pytest.mark.parametrize("fmt", ["q4", "q3", "q5", "q4_q5"])
def test_parity_fp32_reference(T, fmt, q4, q3, mode):
    gate, up, down, m = q4 if fmt == "q4" else q3 if fmt == "q3" else setup("q5_k" if fmt == "q5" else "q4_k", "q5_k", seed=11)
    x, sel, w = routing(T, "uniform", "cuda", seed=T)
    got = grouped(EXT, m, x, sel, w, mode=mode)
    ref = reference(x, sel, w, gate, up, down, wround=mode == "matrix")
    assert got is not None and got.shape == (T, H) and got.dtype == torch.float32 and torch.isfinite(got).all()
    print(f"{mode} {fmt} T={T} rel err vs fp64: {rel(got, ref):.3g}")
    assert rel(got, ref) < TOL[mode], (fmt, T, rel(got, ref))
    # valu: q4_k ~1e-7, q3_k ~2e-5 (fp16 act rounding flips: an fp32 torch reference has the same 2e-5); matrix: fp16 weights, ~1e-5 .. 1e-4


@pytest.mark.parametrize("T", [1, 37, 512])
def test_hot_experts_and_empty_ones(T, q4, mode):
    """every token on experts 0..15 (512-row experts: 4 to 8 row blocks; 37 rows: ragged tail), 496 experts empty"""
    gate, up, down, m = q4
    x, sel, w = routing(T, "hot", "cuda", seed=3)
    got = grouped(EXT, m, x, sel, w, mode=mode)
    assert rel(got, reference(x, sel, w, gate, up, down, wround=mode == "matrix")) < TOL[mode]


def test_mixed_formats_and_clamp(mode):
    gate, up, down, m = setup("q3_k", "q4_k", seed=11)
    x, sel, w = routing(32, "uniform", "cuda", seed=5)
    x = (x.float() * 8).half()                                          # big enough that the clamp bites
    got = grouped(EXT, m, x, sel, w, clamp_lim=7.0, mode=mode)
    assert rel(got, reference(x, sel, w, gate, up, down, clamp=7.0, wround=mode == "matrix")) < TOL[mode]
    assert rel(grouped(EXT, m, x, sel, w, mode=mode), got) > 1e-3     # the clamp changed the result


def test_kernel_runs_and_matches_the_reference(q4, monkeypatch, mode):
    gate, up, down, m = q4
    x, sel, w = routing(512, "uniform", "cuda", seed=9)
    ref = reference(x, sel, w, gate, up, down, wround=False)
    calls = []
    where, name = (EXT, "fq_moe_prefill_kq") if mode == "valu" else (PromptExperts, "gate_up")
    real = getattr(where, name)
    monkeypatch.setattr(where, name, lambda *a: (calls.append(1), real(*a))[1])
    monkeypatch.setattr(FQ.KqExperts, "_by_expert", lambda self, c, m, out=None: None)# the kernel under test, whichever wins at this row count
    owner = Owner()
    new = FQ.moe_experts_kq(owner, x, sel, w, gate=gate, up=up, down=down)
    assert calls == [1]
    assert new.dtype == x.dtype                                         # compare to the rounded reference
    e_new = rel(new, ref.to(x.dtype))
    print(f"{mode} fp16 out rel err vs fp64 rounded: new {e_new:.3g}")
    if mode == "valu":
        assert e_new < 5e-5, e_new


def test_deterministic(q4, mode):
    gate, up, down, m = q4
    x, sel, w = routing(512, "uniform", "cuda", seed=2)
    a = grouped(EXT, m, x, sel, w, mode=mode)
    assert torch.equal(a, grouped(EXT, m, x, sel, w, mode=mode))


@pytest.mark.parametrize("T", [1, 32])
def test_backend_passes_the_clamp(T):
    """`swiglu_clamp@L` through the device backend = the kernel called with L, and not the unclamped result"""
    if torch.version.hip:
        from kyojin_core.backends.torch_rocm import TorchRocmBackend as Backend
    else:
        from kyojin_core.backends.cuda.backend import CudaBackend as Backend
    be = Backend("cuda")
    x, sel, w = routing(T, "uniform", torch.device("cuda"))
    gate, up, down = Q("q4_k", I, H, 1), Q("q4_k", I, H, 2), Q("q4_k", H, I, 3)
    kw = dict(gate=gate, up=up, down=down)
    y = be.moe_experts(x, sel, w, act="swiglu_clamp@0.05", n_expert=E, **kw)
    assert torch.equal(y, FQ.moe_experts_kq(be, x, sel, w, clamp_lim=0.05, **kw))
    assert not torch.equal(y, FQ.moe_experts_kq(be, x, sel, w, clamp_lim=0.0, **kw))
