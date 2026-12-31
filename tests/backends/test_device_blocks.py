"""The block bodies the two device backends share (graph/device_blocks.py): ring short-conv and static-KV windowed attention against the
torch reference over one sequence (a prefill chunk, decode rows, a mid-size chunk). GPU only (CUDA or ROCm)."""
import pytest

pytest.importorskip("torch")
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA / ROCm device")

_CHUNKS = (24, 1, 1, 1, 5, 40, 1)


def _backends():
    from kyojin_core.backends.torch_ref import TorchRef
    if getattr(torch.version, "hip", None):
        from kyojin_core.backends.torch_rocm import TorchRocmBackend
        return TorchRocmBackend("cuda"), TorchRef("cuda")
    from kyojin_core.backends.cuda.backend import CudaBackend
    return CudaBackend("cuda"), TorchRef("cuda")


@pytest.mark.parametrize("device_pos", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
def test_short_conv_ring_matches_reference(device_pos, dynamic):
    torch.manual_seed(0)
    be, ref = _backends()
    heads, C, k = 4, 256, 4
    spec = {"spec": {"channels": 2 * C}}
    taps = torch.randn(C, k, device="cuda") * 0.3
    st, st_ref, pos = dict(spec), dict(spec), 0
    for T in _CHUNKS:
        x = torch.randn(T, C, device="cuda")
        dyn = (torch.randn(T, heads * k, device="cuda") * 0.1,) if dynamic else ()
        be._cur_pos = torch.arange(pos, pos + T, device="cuda") if device_pos else None
        kw = dict(k=k, channels=2 * C, dynamic=dynamic, off=C, heads=heads, taps=taps)
        got, want = be.short_conv(x, *dyn, state=st, **kw), ref.short_conv(x, *dyn, state=st_ref, **kw)
        pos += T
        assert torch.allclose(got.float(), want, atol=2e-5, rtol=2e-5), (T, pos, float((got.float() - want).abs().max()))
        assert st["p"][C] == pos


@pytest.mark.parametrize("glob,window", [(True, 0), (False, 32)])
def test_static_kv_attention_matches_reference(glob, window):
    from kyojin_core.backends import reference as R
    torch.manual_seed(0)
    be, _ = _backends()
    nh, nkv, hd, ext = 8, 4, 128, 16
    N = sum(_CHUNKS) + 1100                          # past one ring capacity (window + 1024) so the SWA ring wraps
    chunks = _CHUNKS + (1100,)
    q = torch.randn(N, nh, hd, device="cuda") * 0.3
    k = torch.randn(N, nkv, hd, device="cuda") * 0.3
    v = torch.randn(N, nkv, hd, device="cuda")
    tab, sinks = torch.randn(N, nh, ext, device="cuda"), torch.randn(N, nh, device="cuda")
    st, outs, p = {}, [], 0
    for T in chunks + (1, 1):
        if p + T > N:
            break
        s = slice(p, p + T)
        outs.append(be.attn_gqa_bias_sink(q[s], k[s], v[s], tab[s], sinks[s], torch.arange(p, p + T, device="cuda"), n_head=nh, n_kv=nkv,
                                          head_dim=hd, glob=glob, window=window, ext=ext, state=st).float())
        p += T
    got = torch.cat(outs, 0).reshape(p, nh * hd)
    want = R.attention_relbias_window(q[:p].half().float(), k[:p].permute(1, 0, 2).half().float(), v[:p].permute(1, 0, 2).half().float(),
                                      tab[:p], sinks[:p], 0, 0, not glob, window, ext).reshape(p, nh * hd)
    err = float((got - want).norm() / want.norm())
    assert err < 3e-3, err
    assert st["n"] == p
