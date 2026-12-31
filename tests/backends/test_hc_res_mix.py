"""hc_res_mix (graph/span_fns.hc_res_mix): a gated hyper-connection residual write fused into the next site's norm launch.
CPU: the step compiler finds the spans on a gated-hc graph, and the pattern fn gives the per-node outputs (or falls back per node).
GPU: fastops_triton.hc_residual_gated_mix is the portable hc_residual core + hc_gated_mix (bitwise for 16-bit streams; fp32 streams within rounding: the
compiler may contract the fused fp32 sums differently), decode and prefill rows."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_rocm import TorchRocmBackend  # noqa: E402
from kyojin_core.graph import span_fns as SF  # noqa: E402
from kyojin_core.graph.pattern_plan import PATTERNS  # noqa: E402
from kyojin_core.graph.program import Span, compile_program  # noqa: E402
from kyojin_core.graph.spec import Node  # noqa: E402

@pytest.fixture(autouse=True)
def _fresh_hc_caches():
    """the hc weight caches are keyed by data_ptr (stable for resident weights): a test's fresh tensors may reuse a freed address"""
    def clear():
        try:
            from kyojin_core.backends import fastops_triton as F
        except Exception:  # noqa: BLE001
            return
        for c in (F._HC_Q8, F._HC_U16):
            c.clear()
    clear()
    yield
    clear()


CFG = {
    "model_type": "qwen4_exp_text", "num_hidden_layers": 4, "hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4,
    "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16, "vocab_size": 64,
    "rms_norm_eps": 1e-6, "hc_num_streams": 2, "hc_use_gated_mix": True, "full_attention_interval": 4, "qsa_num_heads": 2, "qsa_head_dim": 8,
    "qsa_budget": 8, "qsa_compress_ratio": 4, "ple_layer_ids": [2], "ple_ngram_size": 3, "ple_heads_per_ngram": 2, "ple_conv_kernel_size": 2,
    "eos_token_id": 0,
}


def test_step_compiler_fuses_every_residual_that_feeds_a_mixer():
    from kyojin_core.graph.builders.hf_hybrid import build_qwen4_exp
    g = build_qwen4_exp(CFG)
    p = compile_program(g, [(n, b, None) for n, b in PATTERNS])
    spans = [s for s in p.steps if isinstance(s, Span) and s.pattern == "hc_res_mix"]
    nodes = list(g.nodes)
    want = sum(1 for a, b in zip(nodes, nodes[1:]) if a.block == "hc_residual" and b.block == "hc_gated_mix" and tuple(b.ins) == (a.outs[0],))
    assert want >= 2 * CFG["num_hidden_layers"] - 2 and len(spans) == want
    for s in spans:
        r, m = s.nodes
        assert r.outs[0] in s.outs                                  # the new stream is read by the next residual
        assert set(m.outs) <= set(s.outs)
    assert "hc_res_mix" in SF.FNS and "hc_res_mix" in [n for n, _, _ in TorchRocmBackend("cpu").fused_patterns()]


def _nodes(hc=2):
    r = Node("l0.res1", "hc_residual", ("x", "post", "o"), ("s1",), {}, {}, "", {})
    m = Node("l0.hcf", "hc_gated_mix", ("s1",), ("cur", "inj"), {"hc": hc, "eps": 1e-6, "use_combine": True},
             {"norm": "n", "down": "d", "up": "u", "inject": "i"}, "", {})
    return r, m


def _case(T=3, hc=2, D=32, R=8):
    g = torch.Generator().manual_seed(0)
    vals = {"x": torch.randn(T, hc, D, generator=g), "post": torch.rand(T, hc, generator=g), "o": torch.randn(T, D, generator=g)}
    w = {"n": 0.1 * torch.randn(hc * D, generator=g), "d": 0.1 * torch.randn(R, hc * D, generator=g), "u": 0.1 * torch.randn(hc * D, R, generator=g),
         "i": 0.1 * torch.randn(hc, hc * D, generator=g)}
    return vals, w


def test_pattern_fn_matches_the_nodes_and_falls_back():
    from kyojin_core.graph.exec import run_nodes
    from kyojin_core.backends.torch_ref import TorchRef

    class Fused(TorchRef):
        calls = 0

        def hc_residual_gated_mix(self, x, post, out, **kw):
            Fused.calls += 1
            s = self.hc_residual(x, post, out)
            return s, self.hc_gated_mix(s, **kw)

    class Declines(TorchRef):
        def hc_residual_gated_mix(self, x, post, out, **kw):
            return None

    r, m = _nodes()
    span = Span("hc_res_mix", [r, m], ("s1", "cur", "inj"), ("x", "post", "o"))
    vals, w = _case()
    ref = run_nodes(TorchRef(), span, vals, w.get, {})
    for be in (Fused(), Declines(), TorchRef()):
        got = SF.hc_res_mix(be, span, dict(vals), w.get, {})
        assert set(got) == set(span.outs)
        for k in span.outs:
            assert torch.equal(got[k], ref[k]), k
    assert Fused.calls == 1
    comb = Node("l0.res1", "hc_residual", ("x", "post", "o", "comb"), ("s1",), {}, {}, "", {})          # mHC residual: per node
    span2 = Span("hc_res_mix", [comb, m], ("s1", "cur", "inj"), ("x", "post", "o", "comb"))
    vals2 = dict(vals, comb=torch.eye(2).expand(3, 2, 2).contiguous())
    Fused.calls = 0
    got = SF.hc_res_mix(Fused(), span2, vals2, w.get, {})
    ref2 = run_nodes(TorchRef(), span2, vals2, w.get, {})
    assert Fused.calls == 0 and all(torch.equal(got[k], ref2[k]) for k in span2.outs)


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU kernel")


def _same_stream(s, s_ref):
    """the fused norm launch and the standalone residual core (portable_hc_residual_core: one fp32 fma, then the stream rounding) agree bit for bit, except that
    the ROCm Triton compiler may fold the fp32 fma into the 16-bit conversion (one rounding): a double-rounding tie, <= 1 ulp on < 5e-4 of the elements"""
    assert s.dtype == s_ref.dtype and s.shape == s_ref.shape
    if torch.equal(s, s_ref):
        return
    assert s.dtype != torch.float32
    bad = (s != s_ref)
    assert bad.float().mean().item() < 5e-4
    d = (s.float() - s_ref.float()).abs()[bad]
    r = s_ref[bad].abs()
    ulp = (torch.nextafter(r, torch.full_like(r, float("inf"))).float() - r.float())
    assert bool((d <= ulp * 1.01).all())


@gpu
@pytest.mark.parametrize("xdt", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("T,hc,D,R", [(1, 4, 2560, 320), (5, 4, 2560, 320), (8, 4, 2560, 320), (10, 4, 2560, 320), (17, 4, 2560, 320), (40, 4, 1000, 64), (3831, 4, 2560, 320)])
def test_fused_residual_norm_is_bitwise_the_two_calls(monkeypatch, xdt, T, hc, D, R):
    from kyojin_core.backends import fastops_triton as ft
    from kyojin_core.ext import portable_glue
    g = torch.Generator(device="cuda").manual_seed(T + D)
    x = (torch.randn(T, hc, D, device="cuda", generator=g) * 3).to(xdt)
    post = 2 * torch.rand(T, hc, device="cuda", generator=g)
    out = torch.randn(T, D, device="cuda", generator=g).to(xdt)
    norm = (0.1 * torch.randn(hc * D, device="cuda", generator=g)).to(torch.bfloat16)
    down = (torch.randn(R, hc * D, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    up = (torch.randn(hc * D, R, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    inj = (torch.randn(hc, hc * D, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    kw = dict(hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inj)
    odt = xdt if xdt == torch.float16 else torch.promote_types(xdt, torch.float32)
    s_ref = portable_glue.try_portable_hc_residual(x, post, out, None, odt)
    s, m = ft.hc_residual_gated_mix(x, post, out, odt, **kw)
    assert s.dtype == odt
    _same_stream(s, s_ref)
    m_ref = ft.hc_gated_mix(s, **kw)                                    # the two calls on the stream the fused launch wrote

    def same(a, b):
        assert a.dtype == b.dtype
        if odt == torch.float32:
            torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-3)
        else:
            assert torch.equal(a, b)
    for a, b in zip(m, m_ref):
        same(a, b)
    m1 = ft.hc_residual_gated_mix(x, post, out, odt, hc=hc, eps=1e-6, use_combine=False, norm=norm, down=down, up=up)[1]
    same(m1, ft.hc_gated_mix(s, hc=hc, eps=1e-6, use_combine=False, norm=norm, down=down, up=up))


@gpu
@pytest.mark.parametrize("T", [16, 3831])
def test_fp16_stream_with_fp16_exact_bf16_weights_uses_one_projection_dtype(T):
    """prefill under the fp16 stream with bf16 weights that are exact in fp16 takes fp16 GEMM operands: the norm launch's nf buffer and the
    projections must agree (the fused residual path used to hand a bf16 nf to an fp16 down projection: 'expected mat1 and mat2 to have the same dtype')"""
    from kyojin_core.backends import fastops_triton as ft
    from kyojin_core.ext import portable_glue
    hc, D, R = 4, 1000, 64
    g = torch.Generator(device="cuda").manual_seed(T)

    def w(*shape, s):
        t = torch.randn(*shape, device="cuda", generator=g) * s
        return torch.where(t.abs() < 1e-2, torch.full_like(t, 1e-2), t).to(torch.bfloat16)
    norm, down, up, inj = w(hc * D, s=0.1), w(R, hc * D, s=0.05), w(hc * D, R, s=0.1), w(hc, hc * D, s=0.05)
    assert all(ft._hc_f16_exact(t) for t in (down, up, inj)) and ft._hc_proj_dtype(torch.empty(T, hc, D, dtype=torch.float16, device="cuda"), down, up, inj, False) == torch.float16
    x = (torch.randn(T, hc, D, device="cuda", generator=g) * 3).half()
    post = 2 * torch.rand(T, hc, device="cuda", generator=g)
    out = torch.randn(T, D, device="cuda", generator=g).half()
    kw = dict(hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inj)
    s_ref = portable_glue.try_portable_hc_residual(x, post, out, None, torch.float16)
    s, m = ft.hc_residual_gated_mix(x, post, out, torch.float16, **kw)
    _same_stream(s, s_ref)
    m_ref = ft.hc_gated_mix(s, **kw)
    assert all(torch.equal(a, b) for a, b in zip(m, m_ref))


def test_cuda_backend_registers_the_pattern_and_declines_cpu_tensors():
    from kyojin_core.backends.cuda.backend import CudaBackend
    fp = {n: f for n, _, f in CudaBackend("cpu").fused_patterns()}
    assert fp["hc_res_mix"] is SF.hc_res_mix                                         # not the per-block run_span: the span fn calls be.hc_residual_gated_mix
    vals, w = _case()
    kw = dict(hc=2, eps=1e-6, use_combine=True, norm=w["n"], down=w["d"], up=w["u"], inject=w["i"])
    be = CudaBackend.__new__(CudaBackend)
    assert be.hc_residual_gated_mix(vals["x"], vals["post"], vals["o"], **kw) is None      # CPU tensors: the pattern runs the two blocks
