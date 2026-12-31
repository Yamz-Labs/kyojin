"""Batched decode rows (8 < T <= _HC_DEC_MAX) through the int8 hc decode kernel (ext hc_gated_mix_dec_q8) in 8-row blocks: every row equals the
same row computed alone in its block (bitwise) and stays close to the one-row call; T past _HC_DEC_MAX keeps the prefill path."""
import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.graph import glue_ops as GO

if not torch.cuda.is_available():
    pytest.skip("GPU only", allow_module_level=True)


def _ext_has(name):
    try:
        from kyojin_core.ext import load_ext
        return hasattr(load_ext(), name)
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _ext_has("hc_gated_mix_dec_q8"), reason="ext without hc_gated_mix_dec_q8")
HC, D, R = 4, 2560, 320


def _w(seed):
    from kyojin_core.backends import fastops_triton as ft
    for c in (ft._HC_Q8, ft._HC_U16):
        c.clear()               # keyed by data_ptr: a test's fresh weights may reuse a freed address
    g = torch.Generator(device="cuda").manual_seed(seed)
    return dict(norm=(1 + 0.1 * torch.randn(HC * D, device="cuda", generator=g)).to(torch.bfloat16),
                down=(torch.randn(R, HC * D, device="cuda", generator=g) * 0.02).to(torch.bfloat16),
                up=(torch.randn(HC * D, R, device="cuda", generator=g) * 0.05).to(torch.bfloat16),
                inject=(torch.randn(HC, HC * D, device="cuda", generator=g) * 0.02).to(torch.bfloat16))


def _call(ft, x, w, use_combine):
    out = ft.hc_gated_mix(x, hc=HC, eps=1e-6, use_combine=use_combine, norm=w["norm"], down=w["down"], up=w["up"],
                          inject=w["inject"] if use_combine else None)
    torch.cuda.synchronize()
    return out if isinstance(out, tuple) else (out,)


@pytest.mark.parametrize("xdt", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_combine", [True, False])
@pytest.mark.parametrize("T", [9, 10, 16, 17, 32])
def test_batched_rows_take_the_decode_kernel(monkeypatch, xdt, use_combine, T):
    from kyojin_core.backends import fastops_triton as ft
    monkeypatch.setattr(ft, "_hc_cut_mm", lambda w, dt: False)           # the cut products would take the rows past 12
    w = _w(T)
    g = torch.Generator(device="cuda").manual_seed(100 + T)
    x = (torch.randn(T, HC, D, device="cuda", generator=g) * 3).to(xdt)
    called = []
    real = GO.hc_norm
    monkeypatch.setattr(GO, "hc_norm", lambda *a, **k: called.append(not k["rs_only"]) or real(*a, **k))
    got = _call(ft, x, w, use_combine)
    assert called == [True]                                             # decode buffers (fp32 normed rows), not the prefill rms-only ones
    blocks = [_call(ft, x[a:a + 8].contiguous(), w, use_combine) for a in range(0, T, 8)]
    for i, gt in enumerate(got):
        assert torch.equal(gt, torch.cat([b[i] for b in blocks]))        # rows are independent: bitwise the 8-row block calls
    rows = [_call(ft, x[t:t + 1].contiguous(), w, use_combine) for t in range(T)]
    for i, gt in enumerate(got):
        one = torch.cat([r[i] for r in rows]).float()
        assert (gt.float() - one).abs().max().item() <= 1e-2 * one.abs().max().item() + 1e-3


def test_past_the_cutoff_keeps_the_prefill_path(monkeypatch):
    from kyojin_core.backends import fastops_triton as ft
    w = _w(1)
    x = torch.randn(ft._HC_DEC_MAX + 1, HC, D, device="cuda").to(torch.float16)
    called = []
    real = GO.hc_norm
    monkeypatch.setattr(GO, "hc_norm", lambda *a, **k: called.append(not k["rs_only"]) or real(*a, **k))
    _call(ft, x, w, True)
    assert called == [False]


def test_no_q8_kernel_keeps_the_prefill_path(monkeypatch):
    from kyojin_core.backends import fastops_triton as ft
    monkeypatch.setattr(ft, "_hc_q8_dec", lambda *a: None)
    w = _w(2)
    x = torch.randn(10, HC, D, device="cuda").to(torch.float16)
    called = []
    real = GO.hc_norm
    monkeypatch.setattr(GO, "hc_norm", lambda *a, **k: called.append(not k["rs_only"]) or real(*a, **k))
    _call(ft, x, w, True)
    assert called == [False]


def test_the_cut_products_take_the_rows_the_int8_blocks_lose(monkeypatch):
    from types import SimpleNamespace as NS
    from kyojin_core.backends import fastops_triton as ft
    site = lambda T, K, R: (torch.empty(T, 4, K // 4, device="meta", dtype=torch.float16), torch.empty(R, K, device="meta", dtype=torch.bfloat16), None, None)
    monkeypatch.setattr(ft, "_hc_proj_dtype", lambda x, down, *a: down.dtype)
    monkeypatch.setattr(ft, "_hc_cut_mm", lambda w, dt: True)
    rows = lambda K, R: next(T for T in range(1, 40) if T > ft._hc_dec_max(*site(T, K, R)))
    assert [rows(8192, 256), rows(8192, 128), rows(12288, 256), rows(4096, 64)] == [13, 13, 13, 9]
    monkeypatch.setattr(ft, "_hc_cut_mm", lambda w, dt: False)
    assert rows(12288, 256) == ft._HC_DEC_MAX + 1


@pytest.mark.parametrize("wdt", [torch.float32, torch.float16, torch.bfloat16])
def test_the_cut_products_are_exact_on_every_weight_dtype(wdt):
    """13..64 rows where the card has the matrix-unit product: closer to fp64 than the int8 blocks, a row does not depend on the rows beside it"""
    from kyojin_core.backends import fastops_triton as ft
    w = {k: v.to(torch.bfloat16 if k == "norm" else wdt) for k, v in _w(5).items()}
    g = torch.Generator(device="cuda").manual_seed(6)
    x = torch.randn(64, HC, D, device="cuda", generator=g).half()
    if not ft._hc_cut_mm(w["down"], torch.float16):
        pytest.skip("no matrix-unit product on this card")
    xd, no, dn, up, inj = x.double(), *(w[k].double() for k in ("norm", "down", "up", "inject"))
    v = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + no.reshape(HC, D))
    raw = v.reshape(64, HC * D) @ dn.T / HC
    ref = (torch.sigmoid(torch.nn.functional.silu(raw) @ up.T).reshape(64, HC, D) * v).mean(1)
    for T in (13, 16, 33, 64):
        mixed, gate = _call(ft, x[:T].contiguous(), w, True)
        few, fgate = _call(ft, x[:13].contiguous(), w, True)
        assert torch.equal(mixed[:13], few) and torch.equal(gate[:13], fgate), T
        err = lambda y: ((y.double() - ref[:T]).norm() / ref[:T].norm()).item()
        print(T, wdt, err(mixed))
        assert err(mixed) <= (4e-4 if wdt != torch.bfloat16 else 1e-3)
