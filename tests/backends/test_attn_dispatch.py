import pytest

from kyojin_core import attn_dispatch as AD


def test_coverage_has_every_op_on_every_backend():
    for op in ("attn_gqa_bias_sink", "attn_swa_pool", "attn_mla", "attn_gqa"):
        for be in ("rocm", "cuda", "mlx"):
            assert (op, be) in AD.COVERAGE and AD.COVERAGE[(op, be)]


@pytest.mark.parametrize("kw,exp", [
    (dict(op="swa_pool_decode", heads=64, dim=512, n_pool=100, post_between=False, pool_dec_ext=True), "ds41_hip"),
    (dict(op="swa_pool_decode", heads=64, dim=512, n_pool=2000, post_between=False, pool_dec_ext=True), "triton"),
    (dict(op="swa_pool_decode", heads=64, dim=512, n_pool=100, post_between=True, pool_dec_ext=True), "triton"),
    (dict(op="swa_pool_decode", heads=64, dim=512, n_pool=100, post_between=False, pool_dec_ext=False), "triton"),
    (dict(op="mla_decode", device="cpu"), "torch"),
])
def test_impl_is_by_attrs(kw, exp):
    op = kw.pop("op")
    assert AD.attn_impl(op, **kw) == exp


def test_forced(monkeypatch):
    monkeypatch.setenv("KYOJIN_ATTN_IMPL", "torch")
    assert AD.attn_impl("mla_decode") == "torch"
