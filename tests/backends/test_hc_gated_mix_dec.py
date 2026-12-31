"""Native gated hyper-connection decode (ext hc_gated_mix_dec / hc_gated_mix_dec_q8: ROCm fused_elt_rocm.cu, CUDA hc_mix_cuda.cu) against
the Triton chain the dispatch falls back to (both kernels hidden), on any GPU whose ext has the symbols."""
import pytest
pytest.importorskip("torch")
import torch

if not torch.cuda.is_available():
    pytest.skip("GPU only", allow_module_level=True)


def _ext_has(name):
    try:
        from kyojin_core.ext import load_ext
        return hasattr(load_ext(), name)
    except Exception:
        return False


def _case(T, hc, D, R, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(T, hc, D, device="cuda", generator=g) * 3).to(torch.bfloat16)
    norm = (1 + 0.1 * torch.randn(hc * D, device="cuda", generator=g)).to(torch.bfloat16)
    down = (torch.randn(R, hc * D, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    up = (torch.randn(hc * D, R, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    inj = (torch.randn(hc, hc * D, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    return x, norm, down, up, inj


TRITON, BF16, INT8 = ("_hc_q8_dec", "hip"), ("_hc_q8_dec",), ()     # what each arm hides so the dispatch takes its real fall-back


def _run(monkeypatch, hidden, x, norm, down, up, inj, use_combine):
    from kyojin_core.backends import fastops_triton as F
    for c in (F._HC_Q8, F._HC_U16):
        c.clear()               # keyed by data_ptr (stable for resident weights): a test's fresh tensors may reuse a freed address
    with monkeypatch.context() as m:
        if "_hc_q8_dec" in hidden:
            m.setattr(F, "_hc_q8_dec", lambda *a: None)
        if "hip" in hidden:
            from kyojin_core.ext import portable_glue as PG
            real = PG._ext_fn
            m.setattr(PG, "_ext_fn", lambda n: None if n == "hc_gated_mix_dec" else real(n))
        out = F.hc_gated_mix(x, hc=x.shape[1], eps=1e-6, use_combine=use_combine, norm=norm, down=down, up=up, inject=inj if use_combine else None)
    torch.cuda.synchronize()
    return out if isinstance(out, tuple) else (out,)


def _cos(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-30))


def _rows_cap() -> int:
    from kyojin_core.backends import fastops_triton
    return fastops_triton._hc_decode_rows()


@pytest.mark.skipif(not _ext_has("hc_gated_mix_dec"), reason="ext without hc_gated_mix_dec")
@pytest.mark.parametrize("R", [24, 64, 256])
@pytest.mark.parametrize("use_combine", [True, False])
def test_bf16_decode_kernel_matches_the_triton_chain(monkeypatch, R, use_combine):
    x, norm, down, up, inj = _case(1, 4, 2048, R, R)
    ref = _run(monkeypatch, TRITON, x, norm, down, up, inj, use_combine)
    nat = _run(monkeypatch, BF16, x, norm, down, up, inj, use_combine)
    for a, b in zip(nat, ref):
        assert a.shape == b.shape
        torch.testing.assert_close(a.float(), b.float(), rtol=2e-2, atol=2e-2)


def _exact(x, norm, down, up, inj):
    x, norm, down, up, inj = (t.double() for t in (x, norm, down, up, inj))
    T, hc, D = x.shape
    n = x * (1 / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()) * (1 + norm.view(hc, D))
    flat = n.reshape(T, -1)
    mix = torch.nn.functional.silu(flat @ down.T / hc)
    gate = torch.sigmoid(mix @ up.T).view(T, hc, D)
    return (gate * n).sum(1) / hc, 2 * torch.sigmoid(flat @ inj.T / hc)


@pytest.mark.skipif(not _ext_has("hc_gated_mix_dec"), reason="ext without hc_gated_mix_dec")
@pytest.mark.parametrize("T", [1, 3, 8])
@pytest.mark.parametrize("R", [24, 256])
def test_fp16_weights_take_the_decode_kernel(monkeypatch, T, R):
    """the kernel serves fp16 weights as it serves bf16 ones: the same weight values give the same bits, and the result is as close to fp64 as the chain"""
    if T > _rows_cap():
        pytest.skip("rows of the decode kernel on this card")
    x, norm, down, up, inj = _case(T, 4, 2048, R, 300 + T)
    x = x.half()
    down, up, inj = (torch.where(w.half().to(w.dtype) == w, w, torch.zeros_like(w)) for w in (down, up, inj))       # values both formats hold
    a = _run(monkeypatch, BF16, x, norm, down, up, inj, True)
    b = _run(monkeypatch, BF16, x, norm, down.half(), up.half(), inj.half(), True)
    chain = _run(monkeypatch, TRITON, x, norm, down.half(), up.half(), inj.half(), True)
    assert all(torch.equal(p, q) for p, q in zip(a, b))
    ref = _exact(x, norm, down, up, inj)
    for got, old, r in zip(b, chain, ref):
        assert (got.double() - r).norm() <= 1.05 * (old.double() - r).norm() + 1e-3 * r.norm()


@pytest.mark.skipif(not _ext_has("hc_gated_mix_dec"), reason="ext without hc_gated_mix_dec")
@pytest.mark.parametrize("T", [9, 16])
@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
def test_9_to_16_rows_are_two_blocks_of_the_kernel(monkeypatch, T, dt):
    if _rows_cap() < 8:
        pytest.skip("this card serves fewer rows per launch")
    x, norm, down, up, inj = _case(T, 4, 2048, 256, 500 + T)
    x, w = x.half(), [t.to(dt) for t in (down, up, inj)]
    got = _run(monkeypatch, BF16, x, norm, *w, True)
    for a, b in ((0, 8), (8, T)):
        assert all(torch.equal(g[a:b], o) for g, o in zip(got, _run(monkeypatch, BF16, x[a:b].clone(), norm, *w, True)))


@pytest.mark.skipif(not _ext_has("hc_gated_mix_dec_q8"), reason="ext without hc_gated_mix_dec_q8")
@pytest.mark.parametrize("T", [1, 3, 8])
@pytest.mark.parametrize("R", [64, 256])
def test_int8_decode_kernel_tracks_the_triton_chain(monkeypatch, T, R):
    x, norm, down, up, inj = _case(T, 4, 2048, R, 100 + T)
    ref = _run(monkeypatch, TRITON, x, norm, down, up, inj, True)
    nat = _run(monkeypatch, INT8, x, norm, down, up, inj, True)
    assert nat[0].shape == ref[0].shape and nat[1].shape == ref[1].shape
    assert _cos(nat[0], ref[0]) > 0.999                     # per-row absmax int8 weights: a quantization error, not a wrong mix
    torch.testing.assert_close(nat[1].float(), ref[1].float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not _ext_has("hc_gated_mix_dec"), reason="ext without hc_gated_mix_dec")
@pytest.mark.parametrize("T", [1, 2, 5, 8])
@pytest.mark.parametrize("xdt", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("use_combine", [True, False])
def test_bf16_kernel_verify_rows_match_the_chain(monkeypatch, T, xdt, use_combine):
    """the spec verify rows (T <= 8) and every stream dtype the callers pass (the MTP head mixes fp16 streams)"""
    x, norm, down, up, inj = _case(T, 4, 2048, 256, 7 + T)
    if T > _rows_cap():
        pytest.skip("rows of the decode kernel on this card (KYOJIN_HC_DECODE_ROWS=8 runs them)")
    x = x.to(xdt)
    ref = _run(monkeypatch, TRITON, x, norm, down, up, inj, use_combine)
    nat = _run(monkeypatch, BF16, x, norm, down, up, inj, use_combine)
    for i, (a, b) in enumerate(zip(nat, ref)):
        assert a.shape == b.shape and (a.dtype == b.dtype or (i == 1 and a.dtype == torch.float32)), (i, a.dtype, b.dtype)   # the injection gate: fp32 (hc_residual reads fp32) as the q8 path
        torch.testing.assert_close(a.float(), b.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not _ext_has("hc_gated_mix_dec") or _ext_has("hc_gated_mix_dec_q8"), reason="needs the bf16 kernel without the int8 one (the CUDA ext)")
def test_no_int8_mixer_copies_without_the_int8_kernel(monkeypatch):
    """No int8 kernel built: the bf16 kernel runs and no int8 copy of the mixers is kept (q35: 329 MiB)"""
    from kyojin_core.backends import fastops_triton as F
    x, norm, down, up, inj = _case(1, 4, 2048, 64, 3)
    nat = _run(monkeypatch, INT8, x, norm, down, up, inj, True)
    ref = _run(monkeypatch, BF16, x, norm, down, up, inj, True)
    assert not F._HC_Q8
    for a, b in zip(nat, ref):
        assert torch.equal(a, b)


@pytest.mark.skipif(not _ext_has("hc_q8_group_sizes"), reason="ext without hc_gated_mix_dec_q8 group scales")
@pytest.mark.parametrize("T", [1, 3, 8])
@pytest.mark.parametrize("R", [64, 320])
@pytest.mark.parametrize("w_dt", [torch.bfloat16, torch.float16])
def test_int8_group_scales_match_the_dequantized_weights(monkeypatch, T, R, w_dt):
    """group-scale int8 kernel == the fp32 Triton chain fed the dequantized group-int8 weights (the quantization is the only difference: a 16-bit
    reference re-rounds the dequantized weights, the normed rows and post), and closer to the 16-bit weights than one scale per row"""
    from kyojin_core.backends import fastops_triton as F
    from kyojin_core.ext import load_ext
    gd, gu = load_ext().hc_q8_group_sizes()
    x, norm, down, up, inj = _case(T, 4, 2048, R, 300 + T + R)
    down, up, inj = down.to(w_dt), up.to(w_dt), inj.to(w_dt)
    nat = _run(monkeypatch, INT8, x, norm, down, up, inj, True)
    key = next(iter(F._HC_Q8))
    assert key[-1] == (gd, gu)
    dq, ds, uq, us = F._HC_Q8[key][1]
    assert ds.shape == (R + 4, 4 * 2048 // gd) and us.shape == (4 * 2048, R // gu)
    dw = (dq.float().reshape(R + 4, -1, gd) * ds[:, :, None]).reshape(R + 4, -1)
    uw = (uq.float().reshape(4 * 2048, -1, gu) * us[:, :, None]).reshape(4 * 2048, -1)
    deq = _run(monkeypatch, TRITON, x.float(), norm, dw[:R].contiguous(), uw.contiguous(), dw[R:].contiguous(), True)
    assert deq[0].dtype == torch.float32 and nat[1].dtype == torch.float32
    assert _cos(nat[0], deq[0]) > 0.99999
    torch.testing.assert_close(nat[0].float(), deq[0], rtol=1e-2, atol=1e-2)        # nat[0] is x.dtype (bf16)
    torch.testing.assert_close(nat[1], deq[1], rtol=1e-4, atol=1e-4)
    ref = _run(monkeypatch, TRITON, x, norm, down, up, inj, True)
    dq_r, ds_r = F._hc_q8_weights(down, up, inj, None)[:2]
    row_err = (dq_r.float() * ds_r[:, None] - torch.cat([down, inj]).float()).norm()
    grp_err = (dw - torch.cat([down, inj]).float()).norm()
    assert grp_err < row_err
    assert _cos(nat[0], ref[0]) > 0.999


@pytest.mark.skipif(not _ext_has("hc_q8_group_sizes"), reason="ext without hc_gated_mix_dec_q8 group scales")
def test_int8_row_scales_still_accepted(monkeypatch):
    """the launcher keeps the per-row layout (1-D scales): same result as the dequantized per-row weights"""
    from kyojin_core.backends import fastops_triton as F
    from kyojin_core.ext import load_ext
    x, norm, down, up, inj = _case(4, 4, 2048, 64, 77)
    F._HC_Q8.clear()
    dq, ds, uq, us = F._hc_q8_weights(down, up, inj, None)
    assert ds.dim() == 1 and us.dim() == 1
    T, hc, D = x.shape
    nf = x.float()
    n32 = (nf * torch.rsqrt(nf.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-6) * norm.float().reshape(hc, D)).contiguous()
    act = torch.empty((T, 64), dtype=torch.float32, device="cuda")
    mixed = torch.empty((T, D), dtype=torch.float32, device="cuda")
    inj_f = torch.empty((T, hc), dtype=torch.float32, device="cuda")
    load_ext().hc_gated_mix_dec_q8(n32, dq, ds, uq, us, act, mixed, inj_f, True)
    dw = dq.float() * ds[:, None]
    ref = torch.nn.functional.silu(n32.reshape(T, -1) @ dw[:64].T / hc)              # the down launch writes the activated rows
    torch.testing.assert_close(act, ref, rtol=1e-3, atol=1e-3 / hc)
    gate = torch.sigmoid(ref @ (uq.float() * us[:, None]).T).reshape(T, hc, D)
    torch.testing.assert_close(mixed, (gate * n32).mean(1), rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not _ext_has("hc_gated_mix_dec_q8"), reason="ext without hc_gated_mix_dec_q8")
@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("groups", [(128, 64), None])
def test_int8_rows_keep_their_bits_at_any_row_count(dt, groups):
    from kyojin_core.backends import fastops_triton as F
    from kyojin_core.ext import load_ext
    x, norm, down, up, inj = _case(8, 4, 1024, 128, 78)
    F._HC_Q8.clear()
    q, n = F._hc_q8_weights(down, up, inj, groups), (x.float() * 0.3).contiguous()

    def run(v):
        T = v.shape[0]
        out = torch.empty((T, 128), device="cuda"), torch.empty((T, 1024), dtype=dt, device="cuda"), torch.empty((T, 4), device="cuda")
        load_ext().hc_gated_mix_dec_q8(v, *q, *out, True)
        return out
    one = [torch.cat(v) for v in zip(*(run(n[t:t + 1]) for t in range(8)))]
    for T in range(2, 9):
        assert all(torch.equal(a, b[8 - T:]) for a, b in zip(run(n[8 - T:]), one)), T


def test_int8_mixers_follow_the_live_weights():
    """new mixers at the address of freed ones get their own int8 copies"""
    from kyojin_core.backends import fastops_triton as F
    for seed in range(12):
        x, norm, down, up, inj = _case(1, 4, 256, 64, seed)
        dq, ds, _, _ = F._hc_q8_weights(down, up, inj, None)
        err = (dq.float() * ds[:, None] - torch.cat([down, inj]).float()).abs().amax(1)
        assert bool((err <= ds * 0.51).all()), seed
        del x, norm, down, up, inj, dq, ds
