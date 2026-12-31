"""Kyojin linear-attention prefill op (ext/fla/hip/linattn_delta.hip, ROCm gfx11.5): chunked gated delta rule vs its token recurrence in
fp64, several steps a row, checkpoints, a strided v view (conv-output row), state handoff, the kill flags and the CPU-side gate."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")          # kyojin_core.ext.fla imports triton at package level


from tools.linattn_ref import ref_delta  # noqa: E402


def _mod():
    from kyojin_core.ext.fla.hip import linattn_delta_hip as M
    return M


def _gpu_ok():
    if not (torch.cuda.is_available() and torch.version.hip):
        return False
    try:
        return _mod().jit.device_supported(torch.device("cuda"))
    except Exception:                                   # noqa: BLE001
        return False


gpu = pytest.mark.skipif(not _gpu_ok(), reason="linattn_delta.hip needs ROCm gfx11.5")


def _inputs(T, H, HV, seed=0, pitch_extra=0, decay=0.5):
    g = torch.Generator(device="cuda").manual_seed(seed)
    K = 128
    row = torch.randn(T, 2 * H * K + HV * K + pitch_extra, device="cuda", generator=g).bfloat16()     # conv-output style row
    q = row[:, :H * K].view(1, T, H, K)
    k = row[:, H * K:2 * H * K].view(1, T, H, K)
    v = row[:, 2 * H * K:2 * H * K + HV * K].view(1, T, HV, K)
    qn = torch.nn.functional.normalize(q.float(), dim=-1).bfloat16().contiguous()
    kn = torch.nn.functional.normalize(k.float(), dim=-1).bfloat16().contiguous()
    gl = -(torch.rand(1, T, HV, device="cuda", generator=g) * decay)
    gl[..., 0] = -1e-3                                                                    # one near-lossless head
    beta = torch.sigmoid(torch.randn(1, T, HV, device="cuda", generator=g))
    s0 = torch.randn(1, HV, K, K, device="cuda", generator=g) * 0.1
    return v, qn, kn, gl.contiguous(), beta.contiguous(), s0


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


@gpu
@pytest.mark.parametrize("T", [1, 15, 16, 17, 100, 300])
def test_matches_fp64_recurrence(T):
    M = _mod()
    v, qn, kn, gl, beta, s0 = _inputs(T, 2, 6, seed=T, pitch_extra=64)
    assert M.delta_ok(v, qn, kn, gl, beta, s0)
    o, s = M.chunk_delta(v, qn, kn, gl, beta, 128 ** -0.5, s0, True)
    ro, rs = ref_delta(v, qn, kn, gl, beta, 128 ** -0.5, s0)
    assert o.dtype == torch.bfloat16 and o.shape == (1, T, 6, 128)
    assert _rel(o, ro) < 3e-3                         # bf16 output rounding
    assert _rel(s, rs) < 2e-3                         # fp32 state, 1-piece f16 operands
    assert torch.equal(s0, _inputs(T, 2, 6, seed=T, pitch_extra=64)[5])      # entry state not written


def _check_against_recurrence(steps, dv, T):
    M, g = _mod(), torch.Generator(device="cuda").manual_seed(T)
    H, HV, n = 2, 4, lambda *s: torch.randn(*s, device="cuda", generator=g)
    unit = lambda t: torch.nn.functional.normalize(n(1, t, H, 128), dim=-1).half()
    q, k, v, s0 = unit(T), unit(T * steps), n(1, T, HV, steps, dv).half(), 0.1 * n(1, HV, 128, dv)
    gl, beta = -0.5 * torch.rand(1, T * steps, HV, device="cuda", generator=g), 2 * torch.sigmoid(n(1, T * steps, HV))
    assert M.takes(q.device, 128, dv, steps)
    o, s = M.chunk_delta(v, q, k, gl, beta, 128 ** -0.5, s0, True, steps=steps, o_dtype=torch.float32)
    S, want = s0[0].double(), []
    for t in range(T * steps):
        kt, S = k[0, t].double().repeat_interleave(HV // H, 0), S * gl[0, t].double().exp()[:, None, None]
        S = S + beta[0, t].double()[:, None, None] * kt[:, :, None] * (v[0, t // steps, :, t % steps].double() - torch.einsum("hkv,hk->hv", S, kt))[:, None]
        if t % steps == steps - 1:
            want.append(128 ** -0.5 * torch.einsum("hkv,hk->hv", S, q[0, t // steps].double().repeat_interleave(HV // H, 0)))
    errs = _rel(o.view(T, HV, dv), torch.stack(want)), _rel(s[0], S)
    assert max(errs) < 2e-3, (steps, dv, T, errs)


@gpu
@pytest.mark.parametrize("steps,dv", [(2, 64), (3, 64), (3, 128)])
@pytest.mark.parametrize("T", [1, 15, 16, 17, 100])
def test_several_steps_a_row_match_the_fp64_recurrence(steps, dv, T):
    # gated DeltaProduct: a chunk of 16 rows is several tiles of steps, solved one after the other
    _check_against_recurrence(steps, dv, T)


@gpu
@pytest.mark.parametrize("dv", range(512, 0, -16))        # widest first: a narrower one then finds shared memory full of its leftovers
def test_every_value_width_taken_matches_the_fp64_recurrence(dv):
    M = _mod()
    most = max(s for s in range(1, 17) if M.takes("cuda", 128, dv, s))        # the most steps a row whose chunk fits shared memory
    for steps in sorted({1, min(2, most), most}):
        _check_against_recurrence(steps, dv, 37)          # three chunks, the last one partial


@gpu
@pytest.mark.parametrize("steps,dv", [(3, 64), (1, 64), (3, 32), (2, 16)])
def test_helper_waves_give_the_bits_of_the_state_waves_alone(monkeypatch, steps, dv):
    M, g, T = _mod(), torch.Generator(device="cuda").manual_seed(steps * dv), 100
    n = lambda *s: torch.randn(*s, device="cuda", generator=g)
    unit = lambda t: torch.nn.functional.normalize(n(1, t, 2, 128), dim=-1).half()
    a = (n(1, T, 4, steps, dv).half(), unit(T), unit(T * steps), -0.5 * torch.rand(1, T * steps, 4, device="cuda", generator=g),
         2 * torch.sigmoid(n(1, T * steps, 4)), 128 ** -0.5, 0.1 * n(1, 4, 128, dv))
    assert M.helpers(steps, dv) > 0
    o, s = M.chunk_delta(*a, True, steps=steps, o_dtype=torch.float32)
    monkeypatch.setattr(M, "BLOCK_WAVES", 0)
    o0, s0 = M.chunk_delta(*a, True, steps=steps, o_dtype=torch.float32)
    assert torch.equal(o, o0) and torch.equal(s, s0)


def test_helper_waves_keep_a_block_inside_its_room():
    M = _mod()
    assert [M.helpers(*x) for x in ((3, 64), (1, 64), (3, 32), (1, 16), (3, 128), (1, 512))] == [4, 2, 6, 2, 0, 0]
    assert all(M.helpers(s, dv) <= max(0, M.BLOCK_WAVES - dv // 16) for s in range(1, 17) for dv in range(16, 513, 16))


def test_a_chunk_that_shared_memory_cannot_hold_is_refused(monkeypatch):
    M = _mod()
    monkeypatch.setattr(M, "enabled", lambda device: True)
    assert M.takes("cuda", 128, 64, 3) and M.takes("cuda", 128, 512) and not M.takes("cuda", 128, 64, 8) and not M.takes("cuda", 64, 64)


@gpu
def test_default_variant_stays_at_the_v1_kernel_error():
    # f16 operands: state rel error vs fp64 ~3.5e-4 at 512 rows on fn shapes (the removed V1 prefill kernel: 3.5e-4)
    M = _mod()
    v, qn, kn, gl, beta, s0 = _inputs(512, 1, 2, seed=7, decay=0.05)
    ro, rs = ref_delta(v, qn, kn, gl, beta, 128 ** -0.5, s0)
    o, s = M.chunk_delta(v, qn, kn, gl, beta, 128 ** -0.5, s0, True)
    assert _rel(o, ro) < 3e-3 and _rel(s, rs) < 2e-3


@gpu
def test_checkpoints_and_handoff_are_bitwise():
    M = _mod()
    v, qn, kn, gl, beta, s0 = _inputs(200, 2, 4, seed=3)
    cks = [{"s": torch.empty_like(s0), "chunk": c} for c in (1, 2, 3, 4)]                # 4 -> row 256 > T: dropped
    o, s = M.chunk_delta(v, qn, kn, gl, beta, 0.1, s0, True, ckpt=cks)
    assert [c.get("ok", False) for c in cks] == [True, True, True, False]
    for c in cks[:3]:
        r = 64 * c["chunk"]
        o1, s1 = M.chunk_delta(v[:, :r], qn[:, :r].contiguous(), kn[:, :r].contiguous(), gl[:, :r].contiguous(), beta[:, :r].contiguous(), 0.1, s0, True)
        assert torch.equal(c["s"], s1)
        assert torch.equal(o1, o[:, :r])
    r = 128                                                                                # split on a chunk boundary: same arithmetic
    _, sa = M.chunk_delta(v[:, :r], qn[:, :r].contiguous(), kn[:, :r].contiguous(), gl[:, :r].contiguous(), beta[:, :r].contiguous(), 0.1, s0, True)
    ob, sb = M.chunk_delta(v[:, r:], qn[:, r:].contiguous(), kn[:, r:].contiguous(), gl[:, r:].contiguous(), beta[:, r:].contiguous(), 0.1, sa, True)
    assert torch.equal(ob, o[:, r:]) and torch.equal(sb, s)
    o0, s0n = M.chunk_delta(v, qn, kn, gl, beta, 0.1, None, False)
    assert s0n is None
    assert _rel(o0, ref_delta(v, qn, kn, gl, beta, 0.1, None)[0]) < 3e-3


@gpu
def test_reads_only_its_v_columns_and_heads():
    M = _mod()
    v, qn, kn, gl, beta, s0 = _inputs(70, 2, 4, seed=5, pitch_extra=128)
    base = M.chunk_delta(v, qn, kn, gl, beta, 0.1, s0, True)
    row = torch.as_strided(v, (70, v.stride(1)), (v.stride(1), 1), 0)                     # the whole conv row (q | k | v | extra)
    row[:, 2 * 2 * 128 + 4 * 128:] = 1e4                                                  # columns after this view's heads
    again = M.chunk_delta(v, qn, kn, gl, beta, 0.1, s0, True)
    assert torch.equal(base[0], again[0]) and torch.equal(base[1], again[1])
    v2 = v.clone()
    v2[:, :, 3] += 1.0                                                                    # only head 3 moves
    o2, _ = M.chunk_delta(v2, qn, kn, gl, beta, 0.1, s0, True)
    assert torch.equal(o2[:, :, :3], base[0][:, :, :3]) and not torch.equal(o2[:, :, 3], base[0][:, :, 3])


@gpu
def test_kill_flags(monkeypatch):
    M = _mod()
    v, qn, kn, gl, beta, s0 = _inputs(20, 1, 2)
    assert M.delta_ok(v, qn, kn, gl, beta, s0)
    monkeypatch.setenv("EXL3_GDN_HF", "0")
    assert not M.delta_ok(v, qn, kn, gl, beta, s0)


def test_gate_refuses_bad_layouts_without_gpu(monkeypatch):
    M = _mod()
    monkeypatch.setattr(M.jit, "device_supported", lambda d=None: True)
    monkeypatch.setattr(M.torch.version, "hip", "6.4", raising=False)
    bf = torch.bfloat16
    T, H, HV = 5, 2, 4
    qn = torch.zeros(1, T, H, 128, dtype=bf)
    v = torch.zeros(1, T, HV, 128, dtype=bf)
    g = torch.zeros(1, T, HV)
    b = torch.zeros(1, T, HV)
    assert M.delta_ok(v, qn, qn, g, b, None)
    assert M.delta_ok(v, qn, qn, g, b, torch.zeros(1, HV, 128, 128))
    assert not M.delta_ok(v, qn, qn, g, b, torch.zeros(1, HV, 128, 128, dtype=torch.float64))
    assert not M.delta_ok(v, qn.float(), qn, g, b, None)                              # dtype
    assert not M.delta_ok(v, qn[:, :, :, :64], qn[:, :, :, :64], g, b, None)          # head width
    assert not M.delta_ok(torch.zeros(1, T, 3, 128, dtype=bf), qn, qn, torch.zeros(1, T, 3), torch.zeros(1, T, 3), None)   # HV % H
    assert not M.delta_ok(v.transpose(2, 3), qn, qn, g, b, None)                       # column stride
    assert not M.delta_ok(v, qn.transpose(1, 2).contiguous().transpose(1, 2), qn, g, b, None)   # q not contiguous
    assert not M.delta_ok(v, qn, qn, g.half(), b, None)                                 # decay dtype
    assert not M.delta_ok(v, qn, qn, g[:, :4], b, None)                                 # decay rows
    assert not M.delta_ok(torch.zeros(2, T, HV, 128, dtype=bf), torch.zeros(2, T, H, 128, dtype=bf), torch.zeros(2, T, H, 128, dtype=bf), g, b, None)


def test_ref_delta_matches_naive_loop():
    torch.manual_seed(0)
    T, H, HV, K = 6, 1, 2, 128
    qn = torch.nn.functional.normalize(torch.randn(1, T, H, K), dim=-1)
    kn = torch.nn.functional.normalize(torch.randn(1, T, H, K), dim=-1)
    v = torch.randn(1, T, HV, K)
    g = -torch.rand(1, T, HV)
    b = torch.rand(1, T, HV)
    o, S = ref_delta(v, qn, kn, g, b, 0.5)
    for h in range(HV):
        s = torch.zeros(K, K, dtype=torch.float64)
        for t in range(T):
            kt, qt, vt = kn[0, t, 0].double(), qn[0, t, 0].double(), v[0, t, h].double()
            s = g[0, t, h].double().exp() * s
            s = s + b[0, t, h].double() * torch.outer(kt, vt - s.T @ kt)
            assert torch.allclose(o[0, t, h], 0.5 * s.T @ qt, rtol=1e-5, atol=1e-6)
        assert torch.allclose(S[0, h], s, rtol=1e-5, atol=1e-6)
