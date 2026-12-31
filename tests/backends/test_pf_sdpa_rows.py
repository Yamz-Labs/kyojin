"""masked_prefill_sdpa: the row-blocked masked prefill attention (rows=) matches the single masked SDPA call; rows=0 is that call."""
import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from kyojin_core.backends.torch_sdpa_prefill import masked_prefill_sdpa  # noqa: E402

DEVS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _case(dev, T=37, n0=50, H=8, n_kv=2, hd=32, extra=11):
    g = torch.Generator().manual_seed(0)
    dt = torch.float16 if dev == "cuda" else torch.float32
    qh = torch.randn(H, T, hd, generator=g).to(dev, dt)
    K = torch.randn(n_kv, n0 + T + extra, hd, generator=g).to(dev, dt)        # a static store: rows past n0 + T are unused capacity
    V = torch.randn(n_kv, n0 + T + extra, hd, generator=g).to(dev, dt)
    return qh, K, V, n0


def _one_call(qh, K, V, n0):
    T = qh.shape[1]; need = n0 + T
    m = torch.arange(need, device=qh.device)[None, :] <= (n0 + torch.arange(T, device=qh.device))[:, None]
    return F.scaled_dot_product_attention(qh[None], K[None, :, :need], V[None, :, :need], attn_mask=m, enable_gqa=True)[0]


@pytest.mark.parametrize("dev", DEVS)
def test_rows_zero_is_the_single_call(dev):
    qh, K, V, n0 = _case(dev)
    tol = 2e-3 if dev == "cuda" else 1e-5                        # the bool-mask path groups the heads by kv head (gqa_sdpa): same sums, other order
    assert torch.allclose(masked_prefill_sdpa(qh, K, V, n0, rows=0, lr=False), _one_call(qh, K, V, n0), atol=tol, rtol=tol)


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("rows", [1, 8, 16, 36, 37, 64])
def test_row_blocks_match_the_single_call(dev, rows):
    qh, K, V, n0 = _case(dev)
    tol = 2e-3 if dev == "cuda" else 1e-5
    assert torch.allclose(masked_prefill_sdpa(qh, K, V, n0, rows=rows), _one_call(qh, K, V, n0), atol=tol, rtol=tol)


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("rows", [0, 16])
def test_lower_right_bias_matches_the_bool_mask(dev, rows):
    pytest.importorskip("torch.nn.attention.bias")
    qh, K, V, n0 = _case(dev)
    tol = 2e-3 if dev == "cuda" else 1e-5
    assert torch.allclose(masked_prefill_sdpa(qh, K, V, n0, rows=rows, lr=True), _one_call(qh, K, V, n0), atol=tol, rtol=tol)


@pytest.mark.parametrize("rows", [0, 16])
def test_window_never_takes_lr(monkeypatch, rows):
    import kyojin_core.backends.torch_sdpa_prefill as M
    called = []
    monkeypatch.setattr(M, "causal_bias", lambda r, k: called.append((r, k)))
    qh, K, V, n0 = _case("cpu")
    T, W = qh.shape[1], 24
    out = masked_prefill_sdpa(qh, K, V, n0, rows=rows, lr=True, window=W)
    assert called == []                                                  # a sliding window is not lower-right causal: bool mask only
    qp = (n0 + torch.arange(T))[:, None]; kp = torch.arange(n0 + T)[None, :]
    ref = F.scaled_dot_product_attention(qh[None], K[None, :, :n0 + T], V[None, :, :n0 + T], attn_mask=(kp <= qp) & (kp > qp - W), enable_gqa=True)[0]
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(out, _one_call(qh, K, V, n0), atol=1e-3)   # the window really changes the result


def test_lr_taken_without_window(monkeypatch):
    import kyojin_core.backends.torch_sdpa_prefill as M
    called = []
    monkeypatch.setattr(M, "causal_bias", lambda r, k: called.append((r, k)))   # returns None -> bool fallback, but the LR path was asked
    qh, K, V, n0 = _case("cpu")
    masked_prefill_sdpa(qh, K, V, n0, rows=0, lr=True)
    assert called == [(qh.shape[1], n0 + qh.shape[1])]


def test_short_kv_raises():
    qh, K, V, n0 = _case("cpu")
    with pytest.raises(ValueError):
        masked_prefill_sdpa(qh, K[:, :n0], V[:, :n0], n0)


def test_lr_knob(monkeypatch):
    from kyojin_core.backends.torch_sdpa_prefill import pf_sdpa_lr
    monkeypatch.delenv("KYOJIN_PF_SDPA_LR", raising=False)
    assert pf_sdpa_lr() is True                                       # lower-right causal bias by default (flash with GQA)
    monkeypatch.setenv("KYOJIN_PF_SDPA_LR", "0")
    assert pf_sdpa_lr() is False


def test_lr_off_switch(monkeypatch):
    import kyojin_core.backends.torch_sdpa_prefill as M
    called = []
    monkeypatch.setattr(M, "causal_bias", lambda r, k: called.append((r, k)))
    monkeypatch.setenv("KYOJIN_PF_SDPA_LR", "0")
    qh, K, V, n0 = _case("cpu")
    masked_prefill_sdpa(qh, K, V, n0)
    assert called == []
    monkeypatch.setenv("KYOJIN_PF_SDPA_LR", "1")
    masked_prefill_sdpa(qh, K, V, n0)
    assert called == [(qh.shape[1], n0 + qh.shape[1])]


def test_the_bias_is_loaded_with_the_module_not_inside_a_request():
    import subprocess
    import sys
    code = "import sys, kyojin_core.backends.torch_static_store; print('torch.nn.attention.bias' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120).stdout.split()[-1] == "True"
