"""KVWIN on a GPU (CUDA / ROCm): the ring variant of the packed attention must be at least as close to exact fp16 attention as the pool alone."""
import pytest
pytest.importorskip("torch")
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA / ROCm device")

N_HEAD, N_KV, HD = 16, 4, 128


def _run(monkeypatch, spec, bits, n, chunk, cold=False):
    from kyojin_core.kv import qc_static as QC
    monkeypatch.setenv("KYOJIN_KV_BITS", bits)
    if spec:
        monkeypatch.setenv("KYOJIN_KVWIN", spec)
    else:
        monkeypatch.delenv("KYOJIN_KVWIN", raising=False)
    g = torch.Generator(device="cuda").manual_seed(7)
    k = torch.randn(n + 1, N_KV * HD, device="cuda", generator=g) * 0.5
    v = torch.randn(n + 1, N_KV * HD, device="cuda", generator=g) * 0.5
    q = torch.randn(1, N_HEAD * HD, device="cuda", generator=g)
    st = {}
    QC.alloc(st, n + 1, N_KV, HD, *QC.bits(), "cuda")
    i = 0
    while i < n:
        t = min(chunk, n - i)
        QC.attend(st, torch.randn(t, N_HEAD * HD, device="cuda", generator=g), k[i:i + t], v[i:i + t], i, n_head=N_HEAD, n_kv=N_KV, head_dim=HD, past=i)
        i += t
        st["n"] = i
    if cold and st.get("_kvwin") is not None:
        st["_kvwin"].cold_until = n + 10
    o = QC.attend(st, q, k[n:n + 1], v[n:n + 1], n, n_head=N_HEAD, n_kv=N_KV, head_dim=HD, past=n)
    kk = k.view(n + 1, N_KV, HD).transpose(0, 1).float()
    vv = v.view(n + 1, N_KV, HD).transpose(0, 1).float()
    qq = q.view(N_HEAD, HD).float()
    ref = torch.stack([torch.softmax((kk[h // (N_HEAD // N_KV)] @ qq[h]) * HD ** -0.5, 0) @ vv[h // (N_HEAD // N_KV)] for h in range(N_HEAD)])
    return o.view(N_HEAD, HD), ref


@pytest.mark.parametrize("bits", ["4,4", "3,3"])
def test_ring_is_closer_to_exact_than_the_pool_alone(monkeypatch, bits):
    off, ref = _run(monkeypatch, None, bits, 700, 128)
    on, _ = _run(monkeypatch, "4:64", bits, 700, 128)
    e_off, e_on = (off - ref).abs().max().item(), (on - ref).abs().max().item()
    assert e_on <= e_off * 1.05, (e_on, e_off)


def test_cold_ring_equals_pool_alone(monkeypatch):
    off, _ = _run(monkeypatch, None, "4,4", 300, 64)
    cold, _ = _run(monkeypatch, "4:64", "4,4", 300, 64, cold=True)
    torch.testing.assert_close(cold, off, atol=0, rtol=0)


def test_window_covering_everything_is_exact_fp16(monkeypatch):
    on, ref = _run(monkeypatch, "4:512", "4,4", 300, 64)
    assert (on - ref).abs().max().item() < 5e-3
