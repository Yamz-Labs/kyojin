"""Decode glue without copies: depth_mix through the zero-copy kernel equals the bank path to fp32 ulp level (mixed fp16 / fp32 states), and the
short-conv kernel gives the same output for an int64 or int32 device position. GPU (CUDA + Triton); skipped elsewhere."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)

from kyojin_core.backends.torch_kernels import CUDA as CB  # noqa: E402

MX = CB._kern("glue_depth_mix")
CV = CB._kern("glue_short_conv")


def mix_ref(blocks, cur, query, eps=1e-6):
    """torch reference of the depth mix"""
    rms = lambda x: x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    states = rms(torch.stack(list(blocks) + [cur], 0))
    scores = torch.einsum("qd,std->qts", query, states) / cur.shape[1] ** 0.5
    return torch.einsum("qts,std->qtd", torch.softmax(scores, -1), states)


def _states(nb, T, D, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = []
    for i in range(nb + 1):
        dt = torch.float16 if i % 3 == 1 else torch.float32
        out.append(torch.randn(T, D, device="cuda", generator=g).to(dt))
    return out


@pytest.mark.parametrize("nb", [0, 1, 4, 8, 9])
@pytest.mark.parametrize("T,Q", [(1, 1), (4, 2), (8, 1)])
def test_mix_in_place_equals_copies(nb, T, Q, monkeypatch):
    D = 2304
    st = _states(nb, T, D, 7 * nb + T)
    q = torch.randn(Q, D, device="cuda")
    monkeypatch.setattr(MX, "_mix_cfg", lambda nb: (MX._mix_direct_kernel, 4))   # one per-state step order (par2: test_mix_par2_*)
    assert MX.direct_ok(st, q)
    got = CB.depth_mix_fused(st, q)
    assert (got - MX.mix([s.float().contiguous() for s in st], q)).abs().max().item() <= 2e-6           # fp32 ulp level: fp16 loads widened in registers
    r2 = mix_ref([s.float() for s in st[:-1]], st[-1].float(), q)
    assert torch.allclose(got, r2, atol=1e-4, rtol=1e-4)


def test_mix_direct_rejects_non_unit_stride():
    D = 256
    st = _states(2, 2, 2 * D, 1)
    st[0] = st[0][:, ::2]
    st[1] = st[1][:, :D]
    st[2] = st[2][:, :D]
    assert not MX.direct_ok(st, torch.randn(1, D, device="cuda"))


@pytest.mark.parametrize("T,pos", [(1, 0), (1, 37), (4, 1000), (8, 5)])
def test_conv_int64_position(T, pos):
    C = 1024
    x = torch.randn(T, C, device="cuda")
    w = torch.randn(C, 4, device="cuda")
    outs = []
    for dt in (torch.int32, torch.int64):
        ring = torch.randn(16, C, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3))
        o = torch.empty(T, C, device="cuda")
        CB._kern("glue_short_conv").conv_fused(x, ring, w, torch.tensor([pos], dtype=dt, device="cuda"), o)
        outs.append((o, ring))
    assert torch.equal(outs[0][0], outs[1][0])
    assert torch.equal(outs[0][1], outs[1][1])


@pytest.mark.parametrize("nb", [0, 3, 9])
@pytest.mark.parametrize("T,Q,per_q", [(1, 1, False), (4, 2, True), (8, 2, False)])
def test_mix_norm_epilogue_in_place_equals_copies(nb, T, Q, per_q, monkeypatch):
    """mix(nw=...) (the mix+norm and moe_ffn spans): one launch, no state copy, the values of the fp32 copies"""
    monkeypatch.setattr(MX, "_mix_cfg", lambda nb: (MX._mix_direct_kernel, 4))
    D = 2304
    st = _states(nb, T, D, 11 * nb + T)
    q = torch.randn(Q, D, device="cuda")
    nw = torch.randn(Q, D, device="cuda") if per_q else torch.randn(D, device="cuda")
    assert MX.direct_ok(st, q)
    got = MX.mix(st, q, out=torch.empty(Q, T, D, device="cuda"), nw=nw, eps_n=1e-5, decode=True)
    cop = MX.mix([s.float().contiguous() for s in st], q, out=torch.empty(Q, T, D, device="cuda"), nw=nw, eps_n=1e-5)
    assert (got - cop).abs().max().item() <= 1e-5 * max(1.0, cop.abs().max().item())
    ref = _ref64(st, q, nw)
    assert (got.double() - ref).abs().max().item() <= 1e-5 * max(1.0, ref.abs().max().item())


def _ref64(st, q, nw, eps=1e-6, eps_n=1e-5):
    s = torch.stack([x.double() for x in st], 0)
    s = s * torch.rsqrt(s.square().mean(-1, keepdim=True) + eps)
    o = torch.einsum("qts,std->qtd", torch.softmax(torch.einsum("qd,std->qts", q.double(), s) / s.shape[-1] ** 0.5, -1), s)
    if nw is not None:
        o = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + eps_n) * nw.double().view(-1, 1, s.shape[-1])
    return o


def _mix(st, q, nw, par):
    from unittest import mock
    kern = MX._mix_par2_kernel if par == "2" else MX._mix_direct_kernel
    with mock.patch.object(MX, "_mix_cfg", lambda nb: (kern, 4)):
        Q, (T, D) = q.shape[0], st[-1].shape
        return MX.mix(st, q, out=torch.empty(Q, T, D, device="cuda"), nw=nw, eps_n=1e-5, decode=True)


@pytest.mark.parametrize("nb", [0, 1, 2, 5, 9])
@pytest.mark.parametrize("T,Q,nwk", [(1, 1, None), (1, 2, "per_q"), (4, 2, "shared"), (8, 1, "per_q")])
def test_mix_par2_as_close_to_fp64_as_direct(nb, T, Q, nwk):
    """_mix_par2_kernel (all rows loaded up front, one multi-operand reduction, exact softmax) is the same math as the direct kernel: its distance
    to an fp64 reference is the direct kernel's (fp32 sum order only), with a sharp softmax (large query) and mixed fp16 / fp32 states"""
    D = 2304
    st = _states(nb, T, D, 13 * nb + T)
    q = torch.randn(Q, D, device="cuda", generator=torch.Generator(device="cuda").manual_seed(nb)) * 2.0
    nw = None if nwk is None else (torch.rand(Q, D, device="cuda") + 0.5 if nwk == "per_q" else torch.rand(D, device="cuda") + 0.5)
    ref = _ref64(st, q, nw)
    e_dir = (_mix(st, q, nw, "0").double() - ref).abs().max().item()
    e_par = (_mix(st, q, nw, "2").double() - ref).abs().max().item()
    scale = max(1.0, ref.abs().max().item())
    assert e_par <= 4e-6 * scale and e_par <= 3 * e_dir + 1e-6 * scale, (e_par, e_dir)


def test_mix_par2_tolerance_catches_a_dropped_state():
    """mutant: the same check against the mix without the oldest block state fails (the tolerance above is far below a real error)"""
    D, nb = 2304, 5
    st = _states(nb, 1, D, 5)
    q = torch.randn(1, D, device="cuda") * 2.0
    got = _mix(st, q, None, "2").double()
    assert (got - _ref64(st[1:], q, None)).abs().max().item() > 1e-3


def test_mix_cfg_default_dispatch():
    assert MX._mix_cfg(0)[0] is MX._mix_direct_kernel
    assert MX._mix_cfg(3)[0] is (MX._mix_direct_kernel if torch.version.hip else MX._mix_par2_kernel)
