"""moe_common: the one scratch buffer + triton tanh / sat16 helpers shared by every torch / triton MoE variant."""
import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")
mc = pytest.importorskip("kyojin_core.backends.moe_common")
ed = pytest.importorskip("kyojin_core.backends.expert_decode")


def test_scratch_reuse_and_shape_change():
    c = {}
    a = mc.scratch_buf(c, torch.device("cpu"), ("k", 4), (4, 3), torch.float32)
    assert mc.scratch_buf(c, torch.device("cpu"), ("k", 4), (4, 3), torch.float32) is a
    b = mc.scratch_buf(c, torch.device("cpu"), ("k", 4), (5, 3), torch.float32)
    assert b is not a and b.shape == (5, 3)


def test_scratch_not_cached_while_capturing(monkeypatch):
    monkeypatch.setattr(ed.caps, "capturing", lambda: True)
    c = {}
    mc.scratch_buf(c, torch.device("cpu"), ("k",), (2,), torch.float32)
    assert c == {}


@triton.jit
def _k(x_ptr, t_ptr, s_ptr, f_ptr, n, B: tl.constexpr):
    o = tl.program_id(0) * B + tl.arange(0, B)
    m = o < n
    v = tl.load(x_ptr + o, mask=m, other=0.0)
    tl.store(t_ptr + o, mc.tanh_f32(v), mask=m)
    tl.store(s_ptr + o, mc.sat16(v), mask=m)
    tl.store(f_ptr + o, mc.sat16_f32(v), mask=m)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a cuda / rocm device")
def test_tanh_and_sat16_on_gpu():
    x = torch.cat([torch.linspace(-12, 12, 997), torch.tensor([7e4, -7e4, 65504.0, 0.0])]).cuda()
    t, f = torch.empty_like(x), torch.empty_like(x)
    s = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    _k[(triton.cdiv(x.numel(), 256),)](x, t, s, f, x.numel(), B=256)
    assert torch.allclose(t, torch.tanh(x), atol=1e-6)
    ref = x.clamp(-65504.0, 65504.0).half()
    assert torch.equal(s, ref) and torch.equal(f, ref.float())


@triton.jit
def _act_kern(g_ptr, u_ptr, o_ptr, n, beta, lb, limit, IS_SITU: tl.constexpr, F16: tl.constexpr, B: tl.constexpr):
    o = tl.program_id(0) * B + tl.arange(0, B)
    m = o < n
    g = tl.load(g_ptr + o, mask=m, other=0.0)
    u = tl.load(u_ptr + o, mask=m, other=0.0)
    tl.store(o_ptr + o, mc.act_gu(g, u, beta, lb, limit, IS_SITU, F16), mask=m)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a cuda / rocm device")
@pytest.mark.parametrize("situ,lb,limit,f16", [(True, 0.0, 0.0, False), (True, 3.0, 0.0, False), (False, 0.0, 0.0, False),
                                               (False, 0.0, 7.0, False), (False, 0.0, 7.0, True)])
def test_act_gu_matches_torch(situ, lb, limit, f16):
    g = (torch.randn(4099) * 6).half().float().cuda()
    u = (torch.randn(4099) * 6).half().float().cuda()
    o = torch.empty_like(g)
    beta = 5.0
    _act_kern[(triton.cdiv(g.numel(), 256),)](g, u, o, g.numel(), beta, lb, limit, IS_SITU=situ, F16=f16, B=256)
    if situ:
        ref = beta * torch.tanh(g / beta) * torch.sigmoid(g) * (lb * torch.tanh(u / lb) if lb > 0 else u)
    else:
        a = torch.nn.functional.silu(g)
        a = a.half().float() if f16 else a
        if limit > 0:
            a, u = a.clamp(max=limit), u.clamp(-limit, limit)
        ref = a * u
    assert torch.allclose(o, ref, rtol=2e-3 if f16 else 1e-5, atol=1e-2 if f16 else 1e-5)    # f16: silu rounds to fp16, a 1-ulp flip at a rounding edge is allowed


@triton.jit
def _dq_kern(b_ptr, f_ptr, e_ptr, z_ptr, n, B: tl.constexpr):
    o = tl.program_id(0) * B + tl.arange(0, B)
    m = o < n
    v = tl.load(b_ptr + o, mask=m, other=0).to(tl.int32)
    tl.store(f_ptr + o, mc.fp4_to_f32(v & 15), mask=m)
    tl.store(e_ptr + o, mc.e8m0_to_f32(v), mask=m)
    tl.store(z_ptr + o, mc.e8m0_scale(v), mask=m)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a cuda / rocm device")
def test_fp4_and_e8m0_decode_all_codes():
    b = torch.arange(256, dtype=torch.uint8).cuda()
    f, e, z = (torch.empty(256, dtype=torch.float32, device=b.device) for _ in range(3))
    _dq_kern[(1,)](b, f, e, z, 256, B=256)
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    ref = torch.cat([lut, -lut]).cuda()
    assert torch.equal(f.view(16, 16)[0], ref)
    k = torch.arange(1, 256, dtype=torch.float32).cuda()
    assert torch.equal(e[1:], torch.exp2(k - 127)) and e[0] == 0.0
    assert torch.equal(z[1:], e[1:]) and z[0] == 2.0 ** -127
