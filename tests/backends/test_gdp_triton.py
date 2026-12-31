"""gated DeltaProduct Triton kernels (gdp_triton) == graph/rec_rows.gdp_rows (conv + scan + gated norm, state carried across calls; GPU only)"""
import pytest
torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("lower_bound", [None, -0.3])
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32])
def test_gdp_matches_ref(dt, lower_bound):
    from tools.gdp_call import gdp
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.graph.rec_rows import gdp_rows
    n_k = n_v = 4; dk, dv, hh, ck = 128, 64, 3, 4
    C = n_k * dk + n_k * hh * dk + n_v * hh * dv
    g = torch.Generator(device="cuda").manual_seed(7)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    conv = (r(C, ck) * 0.5).to(dt); norm = (torch.rand(n_v * dv, device="cuda", generator=g) + 0.5).to(dt)
    A_log, dtb = r(n_v).to(dt), r(n_v).to(dt)
    s1, s2 = {}, {}
    for T in (1, 7, 1, 1, 20, 70):                                   # decode and prefill rows over one carried state
        mixed, zz = r(T, C).to(dt), r(T, n_v * dv).to(dt)
        a_raw, b_raw = r(T, n_v).to(dt), r(T, n_v * hh).to(dt)
        beta = torch.sigmoid(b_raw.float()); gg = -torch.exp(A_log.float()) * torch.nn.functional.softplus(a_raw.float() + dtb.float())
        gg = gg if lower_bound is None else gg.clamp_min(lower_bound)
        ref = gdp_rows(TorchRef(), mixed, zz, gg, beta, s1, n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-5, conv=conv, norm=norm, gate_act="silu", n_hh=hh, gate_first=True, dtype=dt)
        out = gdp(mixed, zz, a_raw, b_raw, s2, n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-5, conv=conv, norm=norm, A_log=A_log, dt_bias=dtb, gate_act="silu", n_hh=hh, gate_first=True, dtype=dt,
                  lower_bound=lower_bound)
        tol = 3e-2 if dt == torch.bfloat16 else 1e-4
        assert (out.float() - ref.float()).abs().max() <= tol * ref.float().abs().max()
    assert (s1["S"] - s2["S"]).abs().max() <= (5e-2 if dt == torch.bfloat16 else 1e-4) * s1["S"].abs().max()
    assert torch.equal(s1["hist"], s2["hist"])


def test_gdp_verify_rewind():
    """a verify call of R rows leaves per-row records; rewind(keep) == having run only `keep` rows (state + the next row's output)"""
    from tools.gdp_call import gdp
    from kyojin_core.spec import state_iface as SI
    dt = torch.bfloat16
    n_k = n_v = 2; dk, dv, hh, ck = 128, 64, 3, 4
    C = n_k * dk + n_k * hh * dk + n_v * hh * dv
    g = torch.Generator(device="cuda").manual_seed(3)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    conv = (r(C, ck) * 0.5).to(dt); norm = (torch.rand(n_v * dv, device="cuda", generator=g) + 0.5).to(dt)
    A_log, dtb = r(n_v).to(dt), r(n_v).to(dt)
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-5, conv=conv, norm=norm, A_log=A_log, dt_bias=dtb, gate_act="silu", n_hh=hh, gate_first=True, dtype=dt)
    def rows(T):
        return r(T, C).to(dt), r(T, n_v * dv).to(dt), r(T, n_v).to(dt), r(T, n_v * hh).to(dt)
    pre, ver = rows(5), rows(4)
    for keep in (1, 2, 3, 4):
        sa, sb = {}, {}
        gdp(*pre, sa, **kw); gdp(*pre, sb, **kw)
        assert SI.arm_states({"x": sa}, 4) == 1
        snap = SI.snapshot_states({"x": sa}, light=True)
        gdp(*ver, sa, **kw)
        assert SI.rewind_states({"x": sa}, snap, keep, rows=4)
        gdp(*(a[:keep] for a in ver), sb, **kw)
        assert torch.equal(sa["hist"], sb["hist"]) and torch.allclose(sa["S"], sb["S"], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("hist_dt", [torch.float16, torch.bfloat16, torch.float32])
def test_gdp_block_rows_have_the_bits_of_one_row_calls(hist_dt):
    """fp32 decode rows over the history a prompt left in `hist_dt`: a block of T rows (armed as a verify or not) == the same rows one call each, output and state"""
    from tools.gdp_call import gdp
    from kyojin_core.spec import state_iface as SI
    n_k = n_v = 4; dk, dv, hh, ck = 128, 64, 3, 4
    C = n_k * dk + n_k * hh * dk + n_v * hh * dv
    g = torch.Generator(device="cuda").manual_seed(5)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    f32 = torch.float32
    conv, norm = (r(C, ck) * 0.5), torch.rand(n_v * dv, device="cuda", generator=g) + 0.5
    A_log, dtb = r(n_v), r(n_v)
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-5, conv=conv, norm=norm, A_log=A_log, dt_bias=dtb, gate_act="silu", n_hh=hh, gate_first=True)
    rows = lambda T, dt: [r(T, C).to(dt), r(T, n_v * dv).to(dt), r(T, n_v).to(dt), r(T, n_v * hh).to(dt)]
    pre = rows(5, hist_dt)
    for T in (2, 4, 6):
        ver = rows(T, f32)
        for armed in (False, True):
            sa, sb = {}, {}
            for s in (sa, sb):
                gdp(*pre, s, dtype=hist_dt, **kw)
                assert s["hist"].dtype == hist_dt
            if armed:
                assert SI.arm_states({"x": sa}, T) == 1
            many = gdp(*ver, sa, dtype=f32, **kw)
            one = torch.cat([gdp(*(a[i:i + 1] for a in ver), sb, dtype=f32, **kw) for i in range(T)])
            assert torch.equal(many, one), (T, armed, (many != one).any(1).tolist())
            assert torch.equal(sa["S"], sb["S"]) and torch.equal(sa["hist"], sb["hist"])


@pytest.mark.parametrize("dt,dv", [(torch.bfloat16, 64), (torch.float16, 64), (torch.float32, 64), (torch.bfloat16, 32), (torch.bfloat16, 128)])
def test_gdp_prompt_rule_matches_serial_rows(dt, dv):
    """prompt rows (T >= 64: the chunked rule on fp16 products) against the same rows fed in calls below 64 rows (the fp32 serial kernels): output and S within
    fp16 rounding (measured 5e-4 relative; a bf16 output rounds at 2e-3), the history bit-identical, over a carried state and a row count that is no multiple
    of the 21 rows of a chunk"""
    from tools.gdp_call import gdp
    n_k = n_v = 4; dk, hh, ck = 128, 3, 4
    C = n_k * dk + n_k * hh * dk + n_v * hh * dv
    g = torch.Generator(device="cuda").manual_seed(11)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    conv = (r(C, ck) * 0.5).to(dt); norm = (torch.rand(n_v * dv, device="cuda", generator=g) + 0.5).to(dt)
    A_log, dtb = r(n_v).to(dt), r(n_v).to(dt)
    steps = [(70, 1), (1, 1), (2100, 1), (130, 1)]
    inputs = [(r(T, C).to(dt), r(T, n_v * dv).to(dt), r(T, n_v).to(dt), r(T, n_v * hh).to(dt)) for T, _ in steps]

    def run(chunk):
        st, outs = {}, []
        for mixed, zz, a_raw, b_raw in inputs:
            parts = [gdp(mixed[i:i + chunk], zz[i:i + chunk], a_raw[i:i + chunk], b_raw[i:i + chunk], st, n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-5,
                           conv=conv, norm=norm, A_log=A_log, dt_bias=dtb, gate_act="silu", n_hh=hh, gate_first=True, dtype=dt) for i in range(0, mixed.shape[0], chunk)]
            outs.append(torch.cat(parts))
        return outs, st

    o0, s0 = run(63)
    o1, s1 = run(1 << 30)
    rel = lambda a, b: float((a.double() - b.double()).norm() / a.double().norm())
    assert max(rel(a, b) for a, b in zip(o0, o1)) <= (4e-3 if dt == torch.bfloat16 else 1.5e-3)
    assert rel(s0["S"], s1["S"]) <= 1.5e-3 and torch.equal(s0["hist"], s1["hist"])