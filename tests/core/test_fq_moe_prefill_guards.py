"""Guards of the grouped K-quant prefill MoE (graph/expert_pass.ExpertKernels.fused + kyojin_ext.fq_moe_prefill_kq): no launch when nothing is routed
(R == 0 or topk == 0: the C++ entry needs T > 0 before A % T), and the C++ entry rejects bad shapes / strides with an error instead of a
SIGFPE or an out-of-bounds launch. The Python part runs on CPU with a fake extension; the C++ part needs a GPU and the built extension."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import fq_moe_prefill as PF  # noqa: E402
from kyojin_core.graph.expert_pass import ExpertKernels, SwitchCall  # noqa: E402
from kyojin_core.graph.grouped_experts import Shape  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402


class _NoLaunch:
    def fq_moe_prefill_kq(self, *a, **k):
        raise AssertionError("kernel launched with nothing routed")


M = dict(E=8, I=256, H=256, g_fmt="q4_k", u_fmt="q4_k", d_fmt="q4_k", **{p: torch.zeros(8, dtype=torch.int64) for p in ("g_ptrs", "u_ptrs", "d_ptrs")}, g_stride=0, u_stride=0, d_stride=0, gu_at=0, d_at=0)


@pytest.mark.parametrize("R,topk", [(0, 4), (3, 0), (0, 0)])
def test_nothing_routed_returns_zeros_without_launch(monkeypatch, R, topk):
    p = ExpertKernels()
    p.o, p.grouped = get_ops("torch"), lambda c: (Shape("q4_k", "q4_k", "q4_k", 8, 256, 256, 256, c.T, c.k), PF.kq_kernels(_NoLaunch(), M, 0.0))
    out = p.fused(SwitchCall(torch.zeros(R, 256), torch.zeros(R, topk, dtype=torch.int64), torch.zeros(R, topk), R, topk))
    assert out is not None and out.shape == (R, 256) and out.dtype == torch.float32 and not out.any()


def _ext():
    if not torch.cuda.is_available():
        return None
    from kyojin_core.backends import foreign_quant_kernels as FQ
    e = FQ._get_ext()
    return e if e is not None and hasattr(e, "fq_moe_prefill_kq") else None


EXT = _ext()
gpu = pytest.mark.skipif(EXT is None, reason="needs a GPU and kyojin_ext.fq_moe_prefill_kq")


def _args(T=2, topk=2, E=4, H=256, I=256, **over):
    d = "cuda"
    A = T * topk
    a = dict(xs=torch.zeros(A, H, dtype=torch.float16, device=d), offs=torch.zeros(E + 1, dtype=torch.int64, device=d),
             inv=torch.arange(A, device=d), w=torch.zeros(A, device=d),
             g=torch.zeros(E, dtype=torch.int64, device=d), u=torch.zeros(E, dtype=torch.int64, device=d),
             dn=torch.zeros(E, dtype=torch.int64, device=d),
             act=torch.empty(A, I, dtype=torch.float16, device=d), ys=torch.empty(A, H, device=d), out=torch.empty(T, H, device=d), I=I)
    a.update(over)
    return a


def _call(a):
    EXT.fq_moe_prefill_kq(a["xs"], a["offs"], a["inv"], a["w"], a["g"], a["u"], a["dn"], 0, 0, 0, 0, 0, a["I"], a["act"], a["ys"], a["out"],
                          0.0)


@gpu
@pytest.mark.parametrize("bad", ["T0", "E0", "up_ptrs", "down_ptrs", "act_shape", "ys_shape", "out_cols", "noncontig", "offs_dtype"])
def test_cpp_entry_rejects_bad_inputs(bad):
    d = "cuda"
    if bad == "T0":
        a = _args(out=torch.empty(0, 256, device=d))
    elif bad == "E0":
        a = _args(g=torch.zeros(0, dtype=torch.int64, device=d), offs=torch.zeros(1, dtype=torch.int64, device=d))
    elif bad == "up_ptrs":
        a = _args(u=torch.zeros(3, dtype=torch.int64, device=d))
    elif bad == "down_ptrs":
        a = _args(dn=torch.zeros(5, dtype=torch.int64, device=d))
    elif bad == "act_shape":
        a = _args(act=torch.empty(4, 512, dtype=torch.float16, device=d))
    elif bad == "ys_shape":
        a = _args(ys=torch.empty(3, 256, device=d))
    elif bad == "out_cols":
        a = _args(out=torch.empty(2, 512, device=d))
    elif bad == "noncontig":
        a = _args(xs=torch.zeros(256, 4, dtype=torch.float16, device=d).T)
    else:
        a = _args(offs=torch.zeros(5, dtype=torch.int32, device=d))
    with pytest.raises(RuntimeError):
        _call(a)
