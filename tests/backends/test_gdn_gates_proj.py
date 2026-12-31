"""kda_triton.gdn_gates_proj (gated delta-net a / b projections + decay / write-strength gates in one launch) against the fp32 reference
g = -exp(A_log) * softplus(x @ wa.T + dt_bias), beta = sigmoid(x @ wb.T), and against the two-step path (gdn_gates over rounded projections)."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)
from kyojin_core.backends import kda_triton as KT  # noqa: E402

_IS_HIP = bool(getattr(torch.version, "hip", None))


def _ref(x, wa, wb, A_log, dt):
    a = x.double() @ wa.double().T
    b = x.double() @ wb.double().T
    return (-torch.exp(A_log.double()) * torch.nn.functional.softplus(a + dt.double())).float(), torch.sigmoid(b).float()


@pytest.mark.parametrize("H,D", [(32, 2048), (48, 4096), (48, 5120), (16, 1000)])
@pytest.mark.parametrize("wdt", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("xdt", [torch.float16, torch.float32])
@pytest.mark.parametrize("T", [1, 4, 8, 16])
def test_matches_fp64_reference(H, D, wdt, xdt, T):
    g0 = torch.Generator(device="cuda").manual_seed(H * 31 + D + T)
    wa = (torch.randn(H, D, device="cuda", generator=g0) * 0.03).to(wdt)
    wb = (torch.randn(H, D, device="cuda", generator=g0) * 0.03).to(wdt)
    A_log = torch.randn(H, device="cuda", generator=g0) * 0.5
    dt = torch.randn(H, device="cuda", generator=g0) * 0.5
    x = torch.randn(T, D, device="cuda", generator=g0).to(xdt)
    assert (not KT.gdn_gates_proj_ok(x, wa, wb, A_log, dt)) if _IS_HIP else KT.gdn_gates_proj_ok(x, wa, wb, A_log, dt)
    g, beta = KT.gdn_gates_proj(x, wa, wb, A_log, dt)
    rg, rb = _ref(x, wa, wb, A_log, dt)
    assert g.dtype == beta.dtype == torch.float32 and g.shape == beta.shape == (T, H)
    assert torch.allclose(g, rg, atol=2e-5, rtol=2e-5) and torch.allclose(beta, rb, atol=2e-6, rtol=1e-5)
    # the two-step path rounds a / b to the stream dtype first: the fused one is at least as close to fp64
    ga, gb2 = KT.gdn_gates((x.float() @ wa.float().T).to(xdt), (x.float() @ wb.float().T).to(xdt), A_log, dt)
    assert (g - rg).abs().max() <= (ga - rg).abs().max() + 1e-6


def test_graph_replay_and_eligibility():
    H, D = 32, 2048
    wa, wb = (torch.randn(H, D, device="cuda").half() * 0.03 for _ in range(2))
    A_log, dt = torch.randn(H, device="cuda"), torch.randn(H, device="cuda")
    x = torch.randn(1, D, device="cuda").half()
    KT.gdn_gates_proj(x, wa, wb, A_log, dt)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        g, beta = KT.gdn_gates_proj(x, wa, wb, A_log, dt)
    for _ in range(3):
        x.copy_(torch.randn(1, D, device="cuda").half())
        gr.replay()
        torch.cuda.synchronize()
        rg, rb = _ref(x, wa, wb, A_log, dt)
        assert torch.allclose(g, rg, atol=2e-5, rtol=2e-5) and torch.allclose(beta, rb, atol=2e-6, rtol=1e-5)
    assert (not KT.gdn_gates_proj_ok(x, wa, wb, A_log, dt)) if _IS_HIP else KT.gdn_gates_proj_ok(x, wa, wb, A_log, dt)
    assert not KT.gdn_gates_proj_ok(torch.zeros(17, D, device="cuda"), wa, wb, A_log, dt)      # prefill rows: GEMMs + gates
    assert not KT.gdn_gates_proj_ok(x, wa, wb[:16], A_log, dt)
    assert not KT.gdn_gates_proj_ok(x.cpu(), wa, wb, A_log, dt)
