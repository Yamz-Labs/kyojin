import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch
from kyojin_core.backend import get_backend
from kyojin_core.backends.torch_ref import TorchRef, new_state
from kyojin_core.backends.torch_rocm import TorchRocmBackend


def test_registered_and_is_the_reference_on_cpu():
    b = get_backend("rocm")
    assert isinstance(b, TorchRocmBackend) and isinstance(b, TorchRef)
    assert {"attn_gqa_bias_sink", "moe_experts"} <= set(b.blocks())


def test_attention_state_two_chunks_and_window_trim_equal_reference():
    torch.manual_seed(3)
    T, nh, nkv, hd, ext = 11, 4, 2, 16, 8
    q, k, v = torch.randn(T, nh, hd), torch.randn(T, nkv, hd), torch.randn(T, nkv, hd)
    tab, sk = torch.randn(T, nh, ext), torch.randn(T, nh)
    kw = dict(n_head=nh, n_kv=nkv, head_dim=hd, ext=ext)
    for glob, win in ((True, 0), (False, 6)):
        ref, st = TorchRef(), new_state("kv", {})
        ro = torch.cat([ref.attn_gqa_bias_sink(q[a:b], k[a:b], v[a:b], tab[a:b], sk[a:b], torch.arange(a, b), glob=glob, window=win, state=st, **kw) for a, b in ((0, 5), (5, 6), (6, 11))])
        rb, st2 = TorchRocmBackend("cpu"), new_state("kv", {})
        o = torch.cat([rb.attn_gqa_bias_sink(q[a:b], k[a:b], v[a:b], tab[a:b], sk[a:b], torch.arange(a, b), glob=glob, window=win, state=st2, **kw) for a, b in ((0, 5), (5, 6), (6, 11))])
        assert torch.allclose(o, ro, atol=3e-3), (glob, (o - ro).abs().max())


def test_short_conv_ring_equals_reference_over_chunks():
    torch.manual_seed(5)
    C, k, T = 256, 4, 23
    x, taps, dy = torch.randn(T, C), torch.randn(C, k), torch.randn(T, 2 * k)
    spec = {"kind": "conv", "channels": 2 * C, "k": k}
    for dynamic in (False, True):
        ref, rb = TorchRef(), TorchRocmBackend("cpu")
        s1, s2 = {"spec": spec}, {"spec": spec}
        for off in (0, C):                                                         # two streams in one state
            s1, s2 = ({"spec": spec}, {"spec": spec}) if off == 0 else (s1, s2)
            pos = 0
            for n in (1, 3, 2, 9, 8):
                xs, ds = x[pos:pos + n], dy[pos:pos + n]
                a = ref.short_conv(xs, *([ds] if dynamic else []), k=k, channels=C, dynamic=dynamic, off=off, heads=2, taps=taps, state=s1)
                b = rb.short_conv(xs, *([ds] if dynamic else []), k=k, channels=C, dynamic=dynamic, off=off, heads=2, taps=taps, state=s2)
                assert torch.allclose(a, b, atol=1e-5), (dynamic, off, n, (a - b).abs().max())
                pos += n
