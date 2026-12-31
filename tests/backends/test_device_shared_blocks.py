"""Blocks both GPU backends serve from one body: routed experts on the stored bytes (graph/device_moe.stored_bytes), short_conv over N sessions."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph.weight_cache import Raw  # noqa: E402
from kyojin_core.weights.expert_cache import RawExperts  # noqa: E402

HIP = bool(getattr(torch.version, "hip", None))
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _backend():
    if HIP:
        from kyojin_core.backends.torch_rocm import TorchRocmBackend
        return TorchRocmBackend("cuda")
    from kyojin_core.backends.cuda.backend import CudaBackend
    return CudaBackend("cuda")


@gpu
@pytest.mark.parametrize("dynamic", [False, True])
def test_short_conv_batch_matches_per_session(dynamic):
    """short_conv_batch (ONE conv_fused launch over N sessions, PTAB ring table) = N per-session short_conv calls, bitwise: outputs, every ring,
    position counters; sessions at different positions (one past the 16-row ring wrap); rings in separate allocations. 2 rows per session go through
    the same launch (up to 8; an extension without batched rows declines). Declines (None) past 8 rows and without device positions."""
    be = _backend()
    g = torch.Generator(device="cpu").manual_seed(7 + dynamic)
    C, CH, off, heads = 256, 1024, 256, 2
    kw = dict(k=4, channels=C, dynamic=dynamic, off=off, heads=heads, taps=(torch.randn(C, 4, generator=g) * 0.5).cuda())
    warm = [1, 3, 5, 18]
    states = [{"spec": {"channels": CH}} for _ in warm]
    be._cur_pos = None
    for st, w in zip(states, warm):                                       # history: w decode rows through the per-session path (host counters)
        for _ in range(w):
            d = (torch.randn(1, heads * 4, generator=g).cuda(),) if dynamic else ()
            be.short_conv(torch.randn(1, C, generator=g).cuda(), *d, state=st, **kw)
        torch.empty(1 << 20, device="cuda")                               # keep the rings apart
    N = len(states)
    x = torch.randn(N, C, generator=g).cuda()
    d = (torch.randn(N, heads * 4, generator=g).cuda(),) if dynamic else ()
    pos = torch.tensor(warm, device="cuda")
    ref = [{"spec": st["spec"], "ring": st["ring"].clone(), "p": dict(st["p"])} for st in states]
    want = []
    for b, st in enumerate(ref):
        be._cur_pos = pos[b:b + 1]
        want.append(be.short_conv(x[b:b + 1], *(t[b:b + 1] for t in d), state=st, **kw))
    be._cur_pos = None
    be._batch_pos = pos
    got = be.short_conv_batch(x, *d, states=states, rows=1, **kw)
    assert got is not None
    assert torch.equal(got, torch.cat(want, 0))
    for st, rf in zip(states, ref):
        assert torch.equal(st["ring"], rf["ring"]) and st["p"] == rf["p"]
    x2 = torch.randn(2 * N, C, generator=g).cuda()                        # the next 2 rows of every session
    d2 = (torch.randn(2 * N, heads * 4, generator=g).cuda(),) if dynamic else ()
    pos2 = torch.tensor([w + 1 + i for w in warm for i in range(2)], device="cuda")
    be._batch_pos = pos2
    if be.K._kern("glue_short_conv").batch_rows_supported():
        ref = [{"spec": st["spec"], "ring": st["ring"].clone(), "p": dict(st["p"])} for st in states]
        want = []
        for b, st in enumerate(ref):
            be._cur_pos = pos2[2 * b:2 * b + 2]
            want.append(be.short_conv(x2[2 * b:2 * b + 2], *(t[2 * b:2 * b + 2] for t in d2), state=st, **kw))
        be._cur_pos = None
        got = be.short_conv_batch(x2, *d2, states=states, rows=2, **kw)
        assert got is not None and torch.equal(got, torch.cat(want, 0))
        for st, rf in zip(states, ref):
            assert torch.equal(st["ring"], rf["ring"]) and st["p"] == rf["p"]
    else:
        assert be.short_conv_batch(x2, *d2, states=states, rows=2, **kw) is None
    assert be.short_conv_batch(x.repeat(9, 1), *(t.repeat(9, 1) for t in d), states=states, rows=9, **kw) is None
    be._batch_pos = None
    assert be.short_conv_batch(x, *d, states=states, rows=1, **kw) is None


D, FF = 2304, 1152


class _Stored:
    def __init__(self, name, fmt, shape, data):
        self.name, self.fmt, self.shape, self._d = name, fmt, shape, data

    def view(self):
        return self._d


def _bytes(E, rows, cols, q8, seed):
    r = np.random.default_rng(seed)
    if q8:
        b = r.integers(1, 256, (E, rows, cols // 32, 34), dtype=np.uint8)
        b[..., :2] = np.frombuffer(np.float16(0.004).tobytes(), np.uint8)
    else:
        b = r.integers(0, 256, (E, rows, cols // 64, 36), dtype=np.uint8)
        b[..., :4] = r.integers(0x30, 0x40, b[..., :4].shape, dtype=np.uint8)
    return b.reshape(E, rows, -1)


@gpu
@pytest.mark.parametrize("q8", [False, True])
def test_stored_experts_every_form_and_row_count(q8):
    """a stored tensor, a Raw wrapper and a RawExperts holder give the same bits; T <= 8 = one decode launch, T <= slice_rows = its 8-row slices, more =
    the grouped prefill"""
    be, fmt = _backend(), "q8_0" if q8 else "nvfp4"
    K, E = be.K, 12
    gn, dn = _bytes(E, 2 * FF, D, q8, 1), _bytes(E, D, FF, q8, 2)
    g, d = torch.from_numpy(gn).cuda(), torch.from_numpy(dn).cuda()
    sg, sd = (torch.rand(E, device="cuda") + 0.5 for _ in range(2))
    forms = {"stored": (_Stored("g", fmt, (E, 2 * FF, D), gn), _Stored("d", fmt, (E, D, FF), dn), dict(gate_up_scale=sg, down_scale=sd)),
             "raw": (Raw(g, fmt), Raw(d, fmt), dict(gate_up_scale=sg, down_scale=sd)),
             "holder": (RawExperts(g, sg, q8, D, None), RawExperts(d, sd, q8, FF, None), {})}
    for T in (1, 8, 20, 48):
        x = torch.randn(T, D, device="cuda") * 0.3
        sel = torch.stack([torch.randperm(E, device="cuda")[:8] for _ in range(T)])
        w = torch.rand(T, 8, device="cuda")
        a = (g, d, sg, sd, 8.0, 6.0, q8)
        if T <= max(8, K.slice_rows):
            want = torch.cat([K.moe_experts_decode(x[i:i + 8], sel[i:i + 8], w[i:i + 8], *a) for i in range(0, T, 8)], 0)
        else:
            want = K.moe_experts_prefill(x, sel.int(), w, *a)
        assert torch.isfinite(want).all() and float(want.abs().max()) > 0
        for name, (gu, dw, kw) in forms.items():
            got = be.moe_experts(x, sel, w, act="situ", n_expert=E, gate_up=gu, down=dw, beta=8.0, linear_beta=6.0, **kw)
            assert torch.equal(got, want), (name, T, float((got - want).abs().max()))


@pytest.mark.parametrize("k,C", [(3, 256), (4, 96), (5, 256), (17, 64), (21, 64)])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=gpu)])
def test_short_conv_outside_the_kernel_is_the_reference(k, C, dynamic, dev):
    """any k / width: the shared ring state gives the bits of the reference on its own history, chunk after chunk"""
    from kyojin_core.backends.torch_ref import TorchRef
    if HIP:
        from kyojin_core.backends.torch_rocm import TorchRocmBackend as B
    else:
        from kyojin_core.backends.cuda.backend import CudaBackend as B
    be, ref, heads = B(dev), TorchRef(dev), 4
    torch.manual_seed(k)
    taps = torch.randn(k, C, device=dev)
    spec = {"channels": C, "k": k}
    s_new, s_ref = {"spec": spec}, {"spec": spec}
    for T in (5, 1, 1, 12, 3):
        x = torch.randn(T, C, device=dev)
        dyn = (torch.randn(T, heads * k, device=dev),) if dynamic else ()
        kw = dict(k=k, channels=C, dynamic=dynamic, off=0, heads=heads, taps=taps)
        got, want = be.short_conv(x, *dyn, state=s_new, **kw), ref.short_conv(x, *dyn, state=s_ref, **kw)
        assert torch.equal(got.float(), want.float()), (T, float((got.float() - want.float()).abs().max()))


@pytest.mark.parametrize("q8", [False, True])
def test_row_count_picks_the_measured_kernel(q8, monkeypatch):
    """CUDA raw stacks: one decode launch, its 8-row slices up to 40 rows, the grouped kernel up to GROUPED_PREFILL_ROWS, then one expert at a time"""
    import sys
    from types import ModuleType, SimpleNamespace as NS

    from kyojin_core.backends import caps, torch_kernels as TK
    from kyojin_core.graph import device_moe as DM, moe_plan as MP
    seen = []

    def kernel(name):
        return lambda x, *a, **k: (seen.append(name), x)[1]

    loop = ModuleType("kyojin_core.backends.gguf_nvfp4_moe")
    loop.moe_prefill_gguf, loop.moe_prefill_gguf_triton = kernel("loop"), kernel("grouped")
    loop.moe_prefill_raw = lambda *a, **k: None             # no matrix unit
    monkeypatch.setitem(sys.modules, loop.__name__, loop)
    monkeypatch.setattr(sys.modules["kyojin_core.backends"], "gguf_nvfp4_moe", loop, raising=False)
    monkeypatch.setattr(caps, "on_accel", lambda x: True)
    monkeypatch.setattr(TK.CUDA, "moe_experts_decode", kernel("decode"), raising=False)
    monkeypatch.setattr(TK.CUDA, "available", lambda: True, raising=False)
    D, FF, E, k = 512, 256, 3, 4
    val, size = (32, 34) if q8 else (64, 36)
    gu, dn = (NS(raw=torch.zeros(E, r, c // val * size, dtype=torch.uint8), scale=torch.ones(E), q8=q8) for r, c in ((2 * FF, D), (D, FF)))
    monkeypatch.setattr(TK.CUDA, "expert_rows", lambda *a: 8, raising=False)
    be = NS(K=TK.CUDA, xp=torch)
    top = MP.GROUPED_PREFILL_ROWS[MP.FMT_GGUF_Q8_0 if q8 else MP.FMT_GGUF_NVFP4]
    for rows, want in ((8, ["decode"]), (40, ["decode"] * 5), (41, ["grouped"]), (top, ["grouped"]), (top + 1, ["loop"])):
        seen.clear()
        x = torch.zeros(rows, D)
        out = DM.stored_bytes(NS(be=be, act="situ", gate_up=gu, down=dn, x=x, sel=torch.zeros(rows, k), w=torch.zeros(rows, k),
                                 beta=8.0, linear_beta=6.0, gate_up_scale=None, down_scale=None, n_expert=E))
        assert seen == want and out.shape == x.shape
    last = MP.PROMPT_EXPERT_ROWS[MP.FMT_GGUF_Q8_0 if q8 else MP.FMT_GGUF_NVFP4]
    loop.moe_prefill_raw = kernel("prompt")                 # with one: every row count up to PROMPT_EXPERT_ROWS
    for rows, want in ((41, "prompt"), (top + 1, "prompt"), (last, "prompt"), (last + 1, "loop")):
        seen.clear()
        x = torch.zeros(rows, D)
        TK.CUDA.moe_experts_prefill(x, torch.zeros(rows, k), torch.zeros(rows, k), gu.raw, dn.raw, None, None, 8.0, 6.0, q8=q8)
        assert seen == [want]
