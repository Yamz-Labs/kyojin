"""MXFP4 routed experts (Mistral 5): Triton decode GEMV + prefill dequant vs the numpy reference dequant (weights.formats.dequant_mxfp4)."""
import dataclasses
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from kyojin_core.graph import packed_experts  # noqa: E402
from kyojin_core.graph.packed_experts import PackedExperts  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _moe(x, sel, wt, up, dn, act):
    from kyojin_core.backends.modelopt_moe import TorchPacked
    return packed_experts.run(TorchPacked(), x, sel, wt, act=act, gate_up=up, down=dn)


def _mk(E, N, K, seed):
    g = np.random.default_rng(seed)
    q = g.integers(0, 256, (E, N, K // 2), dtype=np.uint8)
    s = g.integers(120, 124, (E, N, K // 32), dtype=np.uint8)           # 2^-7 .. 2^-4
    s[0, 0, 0] = 40                                                      # a tiny block (flush-to-subnormal range)
    return q, s


def _ref(x, sel, wt, up, dn, C):
    from kyojin_core.weights.formats import dequant_mxfp4
    out = np.zeros((x.shape[0], dn[0].shape[1]), np.float64)
    for t in range(x.shape[0]):
        for k in range(sel.shape[1]):
            e = int(sel[t, k])
            u = dequant_mxfp4(up[0][e], up[1][e]).astype(np.float64) @ x[t].astype(np.float64)
            h = np.maximum(C * np.tanh(u / C), 0) ** 2
            out[t] += wt[t, k] * (dequant_mxfp4(dn[0][e], dn[1][e]).astype(np.float64) @ h)
    return out


@pytest.mark.parametrize("T", [1, 3, 20])
def test_moe_mxfp4_matches_reference(T):
    from kyojin_core.backends import mxfp4_moe as M
    E, FF, K, D, topk, C = 12, 96, 64, 64, 4, 16.0
    upq, ups = _mk(E, FF, K, 1)
    dnq, dns = _mk(E, D, FF, 2)
    g = np.random.default_rng(3)
    x = (g.standard_normal((T, K)) * 2).astype(np.float32)
    sel = np.stack([g.permutation(E)[:topk] for _ in range(T)]).astype(np.int64)
    wt = g.random((T, topk)).astype(np.float32)
    dev = "cuda"
    up = PackedExperts(torch.from_numpy(upq).to(dev), torch.from_numpy(ups).to(dev), "mxfp4")
    dn = PackedExperts(torch.from_numpy(dnq).to(dev), torch.from_numpy(dns).to(dev), "mxfp4")
    y = _moe(torch.from_numpy(x).to(dev), torch.from_numpy(sel).to(dev), torch.from_numpy(wt).to(dev), up, dn, act="relu2_clamp@16").float().cpu().numpy()
    ref = _ref(x, sel, wt, (upq, ups), (dnq, dns), C)
    tol = 2e-2 if T > 8 else 1e-4                                         # prefill GEMMs run in bf16
    assert np.abs(y - ref).max() <= tol * max(1.0, np.abs(ref).max()), (np.abs(y - ref).max(), np.abs(ref).max())


@pytest.mark.parametrize("D,FF", [(768, 1024), (1024, 1536)])
def test_verify_rows_have_the_bits_of_the_one_row_step(D, FF):
    """2 to 8 rows of routed experts, on a stack of narrow and of wide columns: every row == that row alone (a draft is accepted on the text of the plain decode)"""
    E, topk, dev = 24, 6, "cuda"
    up, dn = (_packed(*_mk(E, n, k, seed)) for n, k, seed in ((FF, D, 8), (D, FF, 9)))
    g = np.random.default_rng(10)
    x = torch.tensor((g.standard_normal((8, D)) * 0.2).astype(np.float16), device=dev)
    sel = torch.tensor(np.stack([g.permutation(E)[:topk] for _ in range(8)]), device=dev)
    wt = torch.tensor(g.random((8, topk)).astype(np.float32), device=dev)
    run = lambda a, b: _moe(x[a:b], sel[a:b], wt[a:b], up, dn, act="relu2_clamp@16").clone()
    one = torch.cat([run(i, i + 1) for i in range(8)])
    assert one.abs().max() > 0
    for T in range(2, 9):
        assert torch.equal(run(0, T), one[:T]), T


def _thresholds(M, monkeypatch, **kw):
    monkeypatch.setattr(M, "PROMPT", dataclasses.replace(M.PROMPT, **kw))


@pytest.mark.parametrize("T,K,FF", [(17, 768, 1024), (70, 768, 1024), (17, 96, 160), (70, 160, 96)])
def test_prefill_grouped_gemm_matches_reference(T, K, FF):
    """the grouped in-register-dequant GEMM (T > 8) == the numpy reference, at the Nano shapes and at widths that are not multiples of 64"""
    from kyojin_core.backends import mxfp4_moe as M
    E, D, topk, C = 24, 512, 6, 16.0
    upq, ups = _mk(E, FF, K, 5)
    dnq, dns = _mk(E, D, FF, 6)
    g = np.random.default_rng(7)
    x = torch.tensor((g.standard_normal((T, K)) * 2).astype(np.float32), device="cuda").bfloat16()
    sel = torch.tensor(np.stack([g.permutation(E)[:topk] for _ in range(T)]), device="cuda")
    wt = torch.tensor(g.random((T, topk)).astype(np.float32), device="cuda")
    up = PackedExperts(torch.tensor(upq, device="cuda"), torch.tensor(ups, device="cuda"), "mxfp4")
    dn = PackedExperts(torch.tensor(dnq, device="cuda"), torch.tensor(dns, device="cuda"), "mxfp4")
    a = _moe(x, sel, wt, up, dn, act="relu2_clamp@16").float().cpu().numpy()
    ref = _ref(x.float().cpu().numpy(), sel.cpu().numpy(), wt.cpu().numpy(), (upq, ups), (dnq, dns), C)
    assert np.abs(a - ref).max() <= 2e-2 * np.abs(ref).max()


def _packed(q, s):
    import torch
    from kyojin_core.backends import mxfp4_moe as M
    E, N, Kh = q.shape
    rows = torch.cat([torch.from_numpy(q), torch.from_numpy(s)], -1).cuda().contiguous()
    mx = PackedExperts(rows[:, :, :Kh], rows[:, :, Kh:], "mxfp4")
    mx.row_ptrs = torch.arange(E, dtype=torch.int64, device="cuda") * (N * rows.shape[2]) + rows.data_ptr()
    return mx


def test_prompt_product_matches_triton_gmm(monkeypatch):
    """with a matrix unit: the prompt product == the Triton grouped GEMM (bf16 act vs fp16 WMMA: close, not bit-equal) on strided views of one rows buffer"""
    from kyojin_core.backends import mxfp4_moe as M
    if not M._caps.of(torch.device("cuda")).matrix_unit:
        pytest.skip("no matrix unit on this device")
    E, FF, K, D, topk, C, T = 16, 256, 256, 256, 4, 16.0, 700
    upq, ups = _mk(E, FF, K, 5)
    dnq, dns = _mk(E, D, FF, 6)
    ups[0, 0, 0] = dns[0, 0, 0] = 100                                            # scales the kernels take: e8m0 in [99, 128]
    g = np.random.default_rng(7)
    x = torch.from_numpy((g.standard_normal((T, K)) * 2).astype(np.float32)).cuda()
    sel = torch.from_numpy(np.stack([g.permutation(E)[:topk] for _ in range(T)]).astype(np.int64)).cuda()
    wt = torch.from_numpy(g.random((T, topk)).astype(np.float32)).cuda()
    up, dn = _packed(upq, ups), _packed(dnq, dns)
    _thresholds(M, monkeypatch, min_rows=1)
    a = _moe(x, sel, wt, up, dn, act="relu2_clamp@16")
    _thresholds(M, monkeypatch, min_rows=10 ** 9)
    b = _moe(x, sel, wt, up, dn, act="relu2_clamp@16")
    assert (a - b).abs().max() / b.abs().max() < 2e-2
    r1 = _moe(x[:3], sel[:3], wt[:3], up, dn, act="relu2_clamp@16")           # decode GEMV on the strided views
    ref = _ref(x[:3].cpu().numpy(), sel[:3].cpu().numpy(), wt[:3].cpu().numpy(), (upq, ups), (dnq, dns), 16.0)
    assert np.allclose(r1.cpu().numpy(), ref, rtol=2e-2, atol=2e-2 * np.abs(ref).max())


def _decode_old_glue(x, sel, wt, up, dn, act="relu2_clamp@16"):
    """the pre-change T <= 8 chain (int32 sel copy) on the same kernels, for a bitwise check."""
    import triton
    from kyojin_core.backends import mxfp4_moe as M
    T, topk = sel.shape
    FF, D = up.n_out, dn.n_out
    code, C = 1, float(act.split("@")[1])
    TS = T * topk
    xf = x.float().contiguous()
    sel_f = sel.reshape(-1).to(torch.int32).contiguous()
    wt_f = wt.reshape(-1).float().contiguous()
    h = torch.empty((TS, FF), dtype=torch.float32, device=x.device)
    y = torch.empty((TS, D), dtype=torch.float32, device=x.device)
    bku, bkd = M._bk(up.n_in // 2, 128), M._bk(FF // 2, 128)
    M._up_gemv2[(TS, triton.cdiv(FF, 8))](xf, sel_f, up.q, up.scales, h, topk, FF, (up.n_in // 2) // bku, xf.stride(0), up.q.stride(0),
                                          up.q.stride(1), up.scales.stride(0), up.scales.stride(1), h.stride(0), C, BLOCK_N=8, BK=bku, ACT=code, num_warps=1)
    M._dn_gemv2[(TS, triton.cdiv(D, 8))](h, sel_f, wt_f, dn.q, dn.scales, y, D, (FF // 2) // bkd, h.stride(0), dn.q.stride(0),
                                         dn.q.stride(1), dn.scales.stride(0), dn.scales.stride(1), y.stride(0), BLOCK_N=8, BK=bkd, num_warps=2)
    return y.reshape(T, topk, D).sum(dim=1).to(x.dtype)


@pytest.mark.parametrize("T", [1, 3, 8, 16])
def test_decode_glue_bitwise(T):
    """moe_mxfp4 decode (T <= PAIR_ROWS): int64 sel straight to the kernels == the old glue (int32 sel cast copy) bit for bit."""
    from kyojin_core.backends import mxfp4_moe as M
    E, FF, K, D, topk = 24, 160, 64, 768, 10
    upq, ups = _mk(E, FF, K, 11)
    dnq, dns = _mk(E, D, FF, 12)
    g = np.random.default_rng(13)
    x = torch.from_numpy((g.standard_normal((T, K)) * 2).astype(np.float32)).cuda()
    sel = torch.from_numpy(np.stack([g.permutation(E)[:topk] for _ in range(T)]).astype(np.int64)).cuda()
    wt = torch.from_numpy(g.random((T, topk)).astype(np.float32)).cuda()
    up = PackedExperts(torch.from_numpy(upq).cuda(), torch.from_numpy(ups).cuda(), "mxfp4")
    dn = PackedExperts(torch.from_numpy(dnq).cuda(), torch.from_numpy(dns).cuda(), "mxfp4")
    for xt in (x, x.half()):
        got = _moe(xt, sel, wt, up, dn, act="relu2_clamp@16")
        old = _decode_old_glue(xt, sel, wt, up, dn)
        assert got.dtype == old.dtype and torch.equal(got, old), (got - old).abs().max().item()
        assert torch.equal(got[-1:], _moe(xt[-1:], sel[-1:], wt[-1:], up, dn, act="relu2_clamp@16"))        # a row of a multi-user step keeps its solo bits


@pytest.mark.parametrize("E,D,FF,topk", [(24, 768, 4096, 10), (16, 512, 1024, 4)])
def test_down_stack_by_input(E, D, FF, topk):
    """the last stack stored by input: a prompt has the bits of the stack by output, a decode row agrees with it to fp32 rounding and has the bits of the row alone"""
    from kyojin_core.backends import mxfp4_moe as M
    up, dn = (_packed(np.random.default_rng(s).integers(0, 256, (E, n, k // 2), dtype=np.uint8), np.random.default_rng(s).integers(110, 118, (E, n, k // 32), dtype=np.uint8))
              for n, k, s in ((FF, D, 21), (D, FF, 22)))
    di = M.by_input(dn, topk)
    if di is dn:
        pytest.skip("this card reads no stack by input")
    assert di.by_input and di.shape == dn.shape and di.nbytes == dn.nbytes
    g = np.random.default_rng(23)
    x = torch.tensor((g.standard_normal((700, D)) * 0.5).astype(np.float16), device="cuda")
    sel = torch.tensor(np.stack([g.permutation(E)[:topk] for _ in range(700)]), device="cuda")
    wt = torch.tensor(g.random((700, topk)).astype(np.float32), device="cuda")
    run = lambda a, b, d: _moe(x[a:b], sel[a:b], wt[a:b], up, d, act="relu2_clamp@16").float()
    for T in (140, 700):
        assert torch.equal(run(0, T, di), run(0, T, dn)), T
    one = torch.cat([run(i, i + 1, di) for i in range(16)])
    assert one.abs().max() > 0
    for T in (1, 2, 5, 8, 16):
        assert torch.equal(run(0, T, di), one[:T]), T
        assert (run(0, T, di) - run(0, T, dn)).abs().max() <= 2e-3 * one.abs().max(), T


def test_stack_by_input_never_reaches_the_gemv_rows(monkeypatch):
    """the row kernel declines (another reason than the stack): the GEMVs, which read a down stack by output, must not take a turned one"""
    from kyojin_core.backends import fp4_rows, modelopt_moe
    monkeypatch.setattr(fp4_rows.ExpertRows, "of", staticmethod(lambda sc, c: None))
    dn = _packed(*_mk(4, 256, 256, 1))
    call = lambda: packed_experts.PackedCall(None, None, None, _packed(*_mk(4, 256, 256, 2)), dn, "relu2_clamp", 16.0, 0.0, 0.0, True, 1, 2, 256)
    assert isinstance(modelopt_moe.TorchPacked().by_row(call()), modelopt_moe.GemvRows)
    dn.by_input = True
    assert modelopt_moe.TorchPacked().by_row(call()) is None
