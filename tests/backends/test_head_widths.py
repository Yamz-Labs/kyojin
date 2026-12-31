# SPDX-License-Identifier: MIT
"""The device GQA paths at head widths no shipped list named (16, 32, 512) against the fp32 reference: prompt, decode, verify rows, pool blocks, packed KV."""
import math

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import caps  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU")
WIDTHS = (16, 32, 128, 512)


def test_a_tile_is_a_power_of_two():
    assert [d for d in range(0, 1100) if caps.tile_width(d)] == [16, 32, 64, 128, 256, 512] and not caps.tile_width(None)


def ref(q, K, V, pos):
    """q [T, H, D], K / V [n_kv, N, D] by position, causal, fp32"""
    r = q.shape[1] // K.shape[0]
    k, v = (t.float().repeat_interleave(r, 0) for t in (K, V))
    s = torch.einsum("thd,hnd->htn", q.float(), k) / math.sqrt(q.shape[-1])
    s = s.masked_fill(torch.arange(K.shape[1], device=q.device)[None, None] > pos[None, :, None], -math.inf)
    return torch.einsum("htn,hnd->thd", torch.softmax(s, -1), v)


@gpu
@pytest.mark.parametrize("bits", [None, "8,8"])
@pytest.mark.parametrize("hd", WIDTHS)
def test_prompt_then_decode_then_verify(hd, bits, monkeypatch):
    from kyojin_core.backends.attn_kernels import AttnKernels
    from kyojin_core.backends.torch_ref import TorchRef
    if bits:
        monkeypatch.setenv("KYOJIN_KV_BITS", bits)

    class Be(AttnKernels, TorchRef):
        pass

    be, H, nkv, st = Be(), 8, 2, {}
    assert AttnKernels.static_kv_ok(type("B", (), {"dev": "cuda:0"})(), H, nkv, hd)
    g = torch.Generator("cuda").manual_seed(hd)
    mk = lambda T, h: torch.randn(T, h * hd, generator=g, device="cuda").half()                     # noqa: E731
    Ks, Vs, n = [], [], 0
    for T in (200, 1, 1, 4):
        q, k, v = mk(T, H), mk(T, nkv), mk(T, nkv)
        Ks.append(k); Vs.append(v)
        pos = torch.arange(n, n + T, device="cuda")
        out = be.attn_gqa(q, k, v, pos, n_head=H, n_kv=nkv, head_dim=hd, window=0, state=st)
        K, V = (torch.cat(t).reshape(-1, nkv, hd).transpose(0, 1) for t in (Ks, Vs))
        want = ref(q.reshape(T, H, hd), K, V, pos)
        err = float((out.float().reshape(T, H, hd) - want).norm() / want.norm())
        assert err < (3e-2 if bits else 4e-3), (T, err)
        n += T


@gpu
@pytest.mark.parametrize("T", [1, 4])
@pytest.mark.parametrize("hd", WIDTHS)
def test_a_recorded_step_replays_the_eager_rows(hd, T):
    """one row: the bits; several: within the tolerance (an eager verify pass may take the one-row kernel per row, a recorded one the split-K launch)"""
    from kyojin_core.backends.attn_kernels import AttnKernels
    from kyojin_core.backends.torch_ref import TorchRef

    class Be(AttnKernels, TorchRef):
        pass

    be, H, nkv, n0 = Be(), 8, 2, 300
    g = torch.Generator("cuda").manual_seed(hd + T)
    mk = lambda n, h: torch.randn(n, h * hd, generator=g, device="cuda").half()                     # noqa: E731
    first, rows, kw = (mk(n0, H), mk(n0, nkv), mk(n0, nkv)), (mk(T, H), mk(T, nkv), mk(T, nkv)), dict(n_head=H, n_kv=nkv, head_dim=hd, window=0)
    eager, rec = {}, {}
    for s in (eager, rec):
        be.attn_gqa(*first, torch.arange(n0, device="cuda"), state=s, **kw)
    pos = torch.arange(n0, n0 + T, device="cuda")
    want = be.attn_gqa(*rows, pos, state=eager, **kw).clone()
    be.attn_gqa(*rows, pos, state=rec, **kw)                                  # kernels compiled, the store at its size
    rec["n"], graph = n0, torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = be.attn_gqa(*rows, pos, state=rec, **kw)
    for name in ("kk", "vv"):
        rec[name][:, n0:n0 + T] = 0
    graph.replay()
    assert torch.equal(out, want) if T == 1 else float((out.float() - want.float()).norm() / want.float().norm()) < 4e-3


@gpu
@pytest.mark.parametrize("ratio", [0, 4])
@pytest.mark.parametrize("hd", [64, 128, 512])
def test_window_and_pool_steps_match_the_reference(hd, ratio):
    from kyojin_core.backends.attn_kernels import AttnKernels, _SwaRingKit
    from kyojin_core.backends.torch_ref import TorchRef

    class Be(AttnKernels, TorchRef):
        pass

    H, X, W, rd = 16, 96, 32, 32
    g = torch.Generator("cuda").manual_seed(hd + ratio)
    r = lambda *s: torch.randn(*s, generator=g, device="cuda")                                       # noqa: E731
    kw = dict(n_head=H, head_dim=hd, rope_dim=rd, window=W, ratio=ratio, eps=1e-6, base=1e4, sinks=r(H))
    if ratio:
        kw.update(ckv=r(hd, X) * X ** -0.5, cgate=r(hd, X) * X ** -0.5, cape=r(ratio, hd), cnorm=torch.ones(hd, device="cuda"))
    dev, refb, a, b, n, fired = Be(), TorchRef(), {}, {}, 0, []
    real = _SwaRingKit.device_step
    _SwaRingKit.device_step = lambda self, *x: (fired.append(1), real(self, *x))[1]
    try:
        for T in (70, 1, 1, 1, 1, 1):
            q, kv, x = r(T, H * hd), r(T, hd), r(T, X)
            pos = torch.arange(n, n + T, device="cuda")
            y = dev.attn_swa_pool(q.half(), kv.half(), x, pos, state=a, **kw)
            want = refb.attn_swa_pool(q.half().float(), kv.half().float(), x, pos, state=b, **kw)
            assert float((y.float() - want.float()).norm() / want.float().norm()) < 6e-3, T
            n += T
    finally:
        _SwaRingKit.device_step = real
    assert len(fired) == 5


@gpu
@pytest.mark.parametrize("hd", [64, 128])
def test_a_recorded_window_and_pool_step_replays_the_eager_bits(hd):
    from kyojin_core.backends.attn_kernels import AttnKernels
    from kyojin_core.backends.torch_ref import TorchRef

    class Be(AttnKernels, TorchRef):
        pass

    H, X, n0 = 16, 96, 70
    g = torch.Generator("cuda").manual_seed(hd)
    r = lambda *s: torch.randn(*s, generator=g, device="cuda")                                       # noqa: E731
    kw = dict(n_head=H, head_dim=hd, rope_dim=32, window=32, ratio=4, eps=1e-6, base=1e4, sinks=r(H), ckv=r(hd, X) * X ** -0.5, cgate=r(hd, X) * X ** -0.5,
              cape=r(4, hd), cnorm=torch.ones(hd, device="cuda"))
    be, eager, rec = Be(), {}, {}
    first, row = (r(n0, H * hd).half(), r(n0, hd).half(), r(n0, X)), [(r(1, H * hd).half(), r(1, hd).half(), r(1, X)) for _ in range(2)]
    pos = [torch.tensor([n0 + i], device="cuda") for i in range(2)]
    for s in (eager, rec):
        be.attn_swa_pool(*first, torch.arange(n0, device="cuda"), state=s, **kw)
        be.attn_swa_pool(*row[0], pos[0], state=s, **kw)                      # kernels compiled, ring and pool allocated
    want = be.attn_swa_pool(*row[1], pos[1], state=eager, **kw).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = be.attn_swa_pool(*row[1], pos[1], state=rec, **kw)
    graph.replay()
    assert torch.equal(out, want)
