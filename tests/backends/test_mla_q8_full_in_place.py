"""q8 MLA latent store on the full-context decode (no selection): AttnKernels.attn_mla serves decode T = 1 / verify T = 2..8 in place on the
gfx11 WMMA kernel (kpool_triton.mla_full_q8_in_place), graph-capturable; it matches the 16-bit store within the q8 error. ROCm gfx11 only."""
import pytest

torch = pytest.importorskip("torch")
_HIP = torch.cuda.is_available() and bool(getattr(torch.version, "hip", None))
pytestmark = pytest.mark.skipif(not _HIP, reason="ROCm GPU only")

H, R, NOPE, P, VD = 64, 512, 64, 64, 64
KW = dict(n_head=H, kv_lora=R, rope_dim=P, window=0, hd=NOPE + P, vd=VD)


def _be():
    from kyojin_core.backends import attn_kernels as A
    from kyojin_core.backends.torch_ref import TorchRef

    class BE(A.AttnKernels, TorchRef):
        pass
    b = BE()
    b._mla_absorb_f16 = False
    return A, b


def _need_kernel():
    from kyojin_core.backends.kpool_triton import mla_full_q8_in_place
    if not mla_full_q8_in_place(H, R, P):
        pytest.skip("gfx11 WMMA MLA decode library not available")


def _inputs(T, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = (torch.randn(T, H * (NOPE + P), device="cuda", generator=g) * 0.5).half()
    kva = (torch.randn(T, R + P, device="cuda", generator=g) * 0.5).half()
    return q, kva


def _weights():
    g = torch.Generator(device="cuda").manual_seed(1)
    return {"k_b": (torch.randn(H, R, NOPE, device="cuda", generator=g) * 0.05).half(),
            "v_b": (torch.randn(H, VD, R, device="cuda", generator=g) * 0.05).half()}


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def _prefill(be, w, st, n=40):
    q, kva = _inputs(n, 0)
    be.attn_mla(q, kva, torch.arange(n, device="cuda"), None, **KW, **w, state=st)


def test_q8_full_decode_and_verify_in_place(monkeypatch):
    _need_kernel()
    A, be = _be()
    from kyojin_core.backends import kpool_triton as KP
    w = _weights()
    st16 = {"max_ctx": 256}
    _prefill(be, w, st16)
    monkeypatch.setenv("KYOJIN_MLA_KV", "q8")
    st8 = {"max_ctx": 256}
    _prefill(be, w, st8)
    assert st8["k"].dtype == torch.int8 and "ks" in st8
    calls = []
    real = KP._mla_dec_hip
    monkeypatch.setattr(KP, "_mla_dec_hip", lambda *a: (calls.append(a[0].shape[0]) if a[-1] is not None else None) or real(*a))   # a[-1] = ks: q8 calls only
    n = 40
    for T in (1, 3, 1):
        q, kva = _inputs(T, 10 + n)
        pos = torch.arange(n, n + T, device="cuda")
        o8 = be.attn_mla(q, kva, pos, None, **KW, **w, state=st8)
        monkeypatch.delenv("KYOJIN_MLA_KV")
        o16 = be.attn_mla(q, kva, pos, None, **KW, **w, state=st16)
        monkeypatch.setenv("KYOJIN_MLA_KV", "q8")
        assert o8.shape == o16.shape and not torch.isnan(o8).any()
        assert _rel(o8, o16) < 3e-2
        n += T
    assert calls == [1, 3, 1] and st8["n"] == n


def test_q8_full_decode_captures(monkeypatch):
    """a captured decode step on a q8 store (the eager fallback cannot be captured) replays to the eager result"""
    _need_kernel()
    A, be = _be()
    w = _weights()
    monkeypatch.setenv("KYOJIN_MLA_KV", "q8")
    st = {"max_ctx": 256}
    _prefill(be, w, st)
    q, kva = _inputs(1, 7)
    pos = torch.tensor([40], device="cuda")
    ref = be.attn_mla(q, kva, pos, None, **KW, **w, state=st).clone()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        be.attn_mla(q, kva, pos, None, **KW, **w, state=st)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = be.attn_mla(q, kva, pos, None, **KW, **w, state=st)
    g.replay()
    torch.cuda.synchronize()
    assert _rel(out, ref) < 1e-3


def test_q8_full_in_place_shape_guards_and_triton_fallback(monkeypatch):
    """invalid shapes keep the eager fp16 copy path; without the WMMA lib, valid shapes stay in place via Triton Q8"""
    from kyojin_core.backends import kpool_triton as KP
    from kyojin_core.backends.rocm.kernels import mla_dec_wmma as MW
    assert not KP.mla_full_q8_in_place(H, R, 32)                       # q8 rope tail: 64 or 128 values
    assert not KP.mla_full_q8_in_place(24, R, P)
    assert not KP.mla_full_q8_in_place(H, 384, P)
    monkeypatch.setattr(MW, "_LIB", [None])
    assert KP.mla_full_q8_in_place(H, R, P)                            # Triton Q8 full decode covers it
    A, be = _be()
    q = torch.zeros(1, H * (NOPE + P), device="cuda")
    assert A._in_place("full", True, q, H, R, P, None)
    assert not A._in_place("full", True, q, H, R, 32, None)
