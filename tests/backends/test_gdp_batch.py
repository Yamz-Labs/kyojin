"""gdn_batch on the torch fastops backend for gated DeltaProduct (n_hh > 1): N sessions in one call == each session solo through gdn() (bit-identical, GPU only)"""
import pytest
torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("T", [1, 3])
def test_gdp_batch_equals_solo(T):
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    be = TorchRocmBackend("cuda")
    n_k = n_v = 4; dk, dv, hh, ck, D, N = 128, 64, 3, 4, 256, 5
    C = n_k * dk + n_k * hh * dk + n_v * hh * dv
    g = torch.Generator(device="cuda").manual_seed(11)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    dt = torch.bfloat16
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-5, qkv=(r(C, D) * 0.05).to(dt), z=(r(n_v * dv, D) * 0.05).to(dt), a=(r(n_v, D) * 0.05).to(dt),
              b=(r(n_v * hh, D) * 0.05).to(dt), conv=(r(C, ck) * 0.5).to(dt), A_log=r(n_v).to(dt), dt_bias=r(n_v).to(dt), norm=(torch.rand(n_v * dv, device="cuda", generator=g) + 0.5).to(dt),
              o=(r(D, n_v * dv) * 0.05).to(dt), gate_act="silu", n_hh=hh, gate_first=True)
    solo, bat = [{} for _ in range(N)], [{} for _ in range(N)]
    for _ in range(3):
        x = r(N * T, D).to(dt)
        ref = torch.cat([be.gdn(x[i * T:(i + 1) * T], state=solo[i], **kw) for i in range(N)], 0)
        out = be.gdn_batch(x, states=bat, rows=T, **kw)
        assert out is not None and torch.equal(out, ref)
    for s1, s2 in zip(solo, bat):
        assert torch.equal(s1["S"], s2["S"]) and torch.equal(s1["hist"], s2["hist"])


@pytest.mark.parametrize("hh,act", [(3, "silu"), (1, "silu"), (1, "sigmoid")])
def test_gdn_batch_rows_of_each_session(hh, act):
    """rows = a list (prompt slices of several lengths next to decode rows): every session's rows and state are those of its own gdn() call. The
    projections run on all rows at once, so rows are compared at the rounding of one bf16 product"""
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    be = TorchRocmBackend("cuda")
    n_k = n_v = 4; dk, dv, ck, D, rows = 128, 64, 4, 256, [1, 70, 3, 149, 1]
    C = n_k * dk + n_k * hh * dk + n_v * hh * dv
    g = torch.Generator(device="cuda").manual_seed(12)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    dt = torch.bfloat16
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-5, qkv=(r(C, D) * 0.05).to(dt), z=(r(n_v * dv, D) * 0.05).to(dt), a=(r(n_v, D) * 0.05).to(dt),
              b=(r(n_v * hh, D) * 0.05).to(dt), conv=(r(C, ck) * 0.5).to(dt), A_log=r(n_v).to(dt), dt_bias=r(n_v).to(dt), norm=(torch.rand(n_v * dv if hh > 1 else dv, device="cuda", generator=g) + 0.5).to(dt),
              o=(r(D, n_v * dv) * 0.05).to(dt), gate_act=act, n_hh=hh, gate_first=hh > 1)
    solo, bat = [{} for _ in rows], [{} for _ in rows]
    for _ in range(3):
        xs = [r(n, D).to(dt) for n in rows]
        ref = torch.cat([be.gdn(x, state=s, **kw) for x, s in zip(xs, solo)], 0).float()
        out = be.gdn_batch(torch.cat(xs), states=bat, rows=rows, **kw)
        assert out is not None and (out.float() - ref).norm() <= 2 ** -7 * ref.norm()
    for s1, s2 in zip(solo, bat):
        assert (s1["S"] - s2["S"]).norm() <= 2 ** -7 * s1["S"].norm() and s1["hist"].shape == s2["hist"].shape
    assert be.gdn_batch(torch.cat(xs), states=bat, rows=[1] * len(rows), **kw) is None


@pytest.mark.parametrize("T", [1, 3])
def test_gdp_sessions_equals_per_session_loop(T):
    """one conv + scan + norm launch for N sessions == N gdp() calls, outputs and carried states bit-identical; a session that records verify rows (armed, T > 1) -> None (the caller loops)"""
    from tools.gdp_call import gdp, gdp_sessions
    n_k = n_v = 4; dk, dv, hh, ck, N = 128, 64, 3, 4, 6
    C = n_k * dk + n_k * hh * dk + n_v * hh * dv
    g = torch.Generator(device="cuda").manual_seed(5)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    dt = torch.bfloat16
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-5, conv=(r(C, ck) * 0.5).to(dt), norm=(torch.rand(n_v * dv, device="cuda", generator=g) + 0.5).to(dt),
              A_log=r(n_v).to(dt), dt_bias=r(n_v).to(dt), gate_act="silu", n_hh=hh, gate_first=True, dtype=dt)
    solo, bat = [{} for _ in range(N)], [{} for _ in range(N)]
    for _ in range(4):
        m, z, a, b = r(N * T, C).to(dt), r(N * T, n_v * dv).to(dt), r(N * T, n_v).to(dt), r(N * T, n_v * hh).to(dt)
        ref = torch.cat([gdp(m[i * T:(i + 1) * T], z[i * T:(i + 1) * T], a[i * T:(i + 1) * T], b[i * T:(i + 1) * T], solo[i], **kw) for i in range(N)], 0)
        out = gdp_sessions(m, z, a, b, bat, T, **kw)
        assert out is not None and torch.equal(out, ref)
    for s1, s2 in zip(solo, bat):
        assert torch.equal(s1["S"], s2["S"]) and torch.equal(s1["hist"], s2["hist"])
    if T > 1:
        bat[0]["_hrec"] = bat[0]["hist"].new_zeros((T, *bat[0]["hist"].shape))        # what GdpRecurrent.arm() installs
        bat[0]["_srec"] = bat[0]["S"].new_zeros((T, *bat[0]["S"].shape))
        assert gdp_sessions(m, z, a, b, bat, T, **kw) is None


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
def test_gdp_sessions_hist_stream_dtype_mixed_fp32(dt):
    """the decode dtype pair: mixed fp32 (the <= 8-row fused_proj linear returns fp32) while the hist, created by a prefill call, keeps the stream
    dtype (fp16 / bf16) - the Nano rocm-apu 8u shape where gdp_sessions used to bail and run 8 gdp() calls per layer (inc_conv x8). The conv kernel
    reads the history pointer with the history dtype: one launch per kernel for N sessions, outputs and states bit-identical to the per-session
    gdp() loop; a missing hist or any other dtype pair -> None (the caller loops)."""
    from tools.gdp_call import gdp, gdp_sessions
    n_k = n_v = 4; dk, dv, hh, ck, N = 128, 64, 3, 4, 6
    C = n_k * dk + n_k * hh * dk + n_v * hh * dv
    g = torch.Generator(device="cuda").manual_seed(7)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-5, conv=(r(C, ck) * 0.5).to(dt), norm=(torch.rand(n_v * dv, device="cuda", generator=g) + 0.5).to(dt),
              A_log=r(n_v).to(dt), dt_bias=r(n_v).to(dt), gate_act="silu", n_hh=hh, gate_first=True, dtype=dt)
    solo = [{"hist": r(ck - 1, C).to(dt), "S": r(n_v, dk, dv)} for _ in range(N)]
    bat = [{k: v.clone() for k, v in s.items()} for s in solo]
    for _ in range(3):
        m, z, a, b = r(N, C), r(N, n_v * dv), r(N, n_v), r(N, n_v * hh)              # mixed fp32, like the decode fused_proj linear
        ref = torch.cat([gdp(m[i:i + 1], z[i:i + 1], a[i:i + 1], b[i:i + 1], solo[i], **kw) for i in range(N)], 0)
        out = gdp_sessions(m, z, a, b, bat, 1, **kw)
        assert out is not None and out.dtype == dt and torch.equal(out, ref)
    for s1, s2 in zip(solo, bat):
        assert torch.equal(s1["S"], s2["S"]) and torch.equal(s1["hist"], s2["hist"])
    m, z, a, b = r(N, C), r(N, n_v * dv), r(N, n_v), r(N, n_v * hh)
    assert gdp_sessions(m, z, a, b, [{}, *bat[1:]], 1, **kw) is None              # a lane without hist mixed with filled lanes: the caller's gdp() creates it
    fresh_s, fresh_b = [{} for _ in range(N)], [{} for _ in range(N)]                # all lanes fresh (a cold decode): hist created in the mixed dtype
    out = gdp_sessions(m, z, a, b, fresh_b, 1, **kw)
    ref = torch.cat([gdp(m[i:i + 1], z[i:i + 1], a[i:i + 1], b[i:i + 1], fresh_s[i], **kw) for i in range(N)], 0)
    assert out is not None and torch.equal(out, ref) and all(torch.equal(x["hist"], y["hist"]) and torch.equal(x["S"], y["S"]) for x, y in zip(fresh_s, fresh_b))
    f32 = [{"hist": s["hist"].float(), "S": s["S"]} for s in bat]
    assert gdp_sessions(m.to(dt), z, a, b, f32, 1, **kw) is None                   # mixed in the stream dtype with an fp32 hist: unsupported pair


@pytest.mark.parametrize("mixed_fp32", [False, True])
@pytest.mark.parametrize("T", [2, 4])
def test_gdp_verify_rows_of_several_sessions_are_one_launch_a_stage(T, mixed_fp32):
    """armed sessions, T verify rows each: one conv + scan + norm writes every session's rows, state and rewind records, bit-identical to gdp() session by
    session, eager and replayed from one capture"""
    from tools.gdp_call import gdp, gdp_sessions
    n_k = n_v = 4; dk, dv, hh, ck, N = 128, 64, 3, 4, 4
    C = n_k * dk + n_k * hh * dk + n_v * hh * dv
    g = torch.Generator(device="cuda").manual_seed(13)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    dt = torch.bfloat16
    xdt = torch.float32 if mixed_fp32 else dt                       # decode rows of a half stream come as fp32 over a half history
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-5, conv=(r(C, ck) * 0.5).to(dt), norm=(torch.rand(n_v * dv, device="cuda", generator=g) + 0.5).to(dt),
              A_log=r(n_v).to(dt), dt_bias=r(n_v).to(dt), gate_act="silu", n_hh=hh, gate_first=True, dtype=xdt)

    def states():
        g.manual_seed(14)
        out = []
        for _ in range(N):
            st = {"hist": r(ck - 1, C).to(dt), "S": r(n_v, dk, dv) * 0.05}
            st["_hrec"], st["_srec"] = st["hist"].new_zeros((T, ck - 1, C)), st["S"].new_zeros((T, n_v, dk, dv))       # GdpRecurrent.arm()
            out.append(st)
        return out
    solo, bat = states(), states()
    rows = lambda: (r(N * T, C).to(xdt), r(N * T, n_v * dv).to(xdt), r(N * T, n_v).to(xdt), r(N * T, n_v * hh).to(xdt))
    p = rows()

    def check(out):
        ref = torch.cat([gdp(*(x[i * T:(i + 1) * T] for x in p), solo[i], **kw) for i in range(N)], 0)
        assert torch.equal(out, ref)
        for a, b in zip(solo, bat):
            for k in ("S", "hist", "_hrec", "_srec"):
                assert torch.equal(a[k], b[k]), k
    out = gdp_sessions(*p, bat, T, **kw)
    assert out is not None
    check(out)
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=stream):
        out = gdp_sessions(*p, bat, T, **kw)
    assert out is not None
    for _ in range(3):
        for dst, src in zip(p, rows()):
            dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
        check(out)


def test_gdp_batch_falls_back_to_one_launch_per_session(monkeypatch):
    """gdp_sessions declining (a session records verify rows): gdn_batch loops gdp() over the shared projections, same rows as solo"""
    from kyojin_core.backends import gdp_triton as G
    monkeypatch.setattr(G.KERNELS, "gather", lambda *a, **k: None)
    test_gdp_batch_equals_solo(3)
