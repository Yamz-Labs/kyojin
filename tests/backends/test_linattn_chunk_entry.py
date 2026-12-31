"""ext/fla.chunk_delta_rule (one entry for the scalar and the per-channel decay): the HIP kernels really run where they are ready, a failed one hands the
call to the Triton chain and stays off; the short conv takes a strided bf16 row."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")          # kyojin_core.ext.fla imports triton at package level
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _rows(T, per_channel, H=2, HV=4, K=128):
    g = torch.Generator(device="cuda").manual_seed(T)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    row = (r(1, T, (2 * H + HV) * K) * .5).bfloat16()
    decay = -torch.rand((1, T, HV, K) if per_channel else (1, T, HV), device="cuda", generator=g) * .1
    return row, decay, torch.sigmoid(r(1, T, HV)).bfloat16(), r(HV, K, K) * .1


@gpu
@pytest.mark.parametrize("per_channel", [False, True])
def test_failed_hip_kernel_falls_back_and_stays_off(per_channel, monkeypatch):
    from kyojin_core.ext.fla import chunk_layer_rows
    from kyojin_core.ext.fla.hip import kda_fused_h_hip, linattn_delta_hip
    M = kda_fused_h_hip if per_channel else linattn_delta_hip
    name = "chunk_kda_fwd_h_fused_hip" if per_channel else "chunk_delta"
    row, g, b, S = _rows(600, per_channel)
    calls, orig = [], getattr(M, name)
    kw = dict(n_k=2, dk=128, dv=128)
    monkeypatch.setattr(M, name, lambda *a, **k: calls.append(1) or orig(*a, **k))
    s0 = S.clone()
    o = chunk_layer_rows(row, g, b, s0, **kw)
    ready = M.OP.ready(row.device)
    assert len(calls) == int(ready) and M.OP.failed is None

    def broken(*a, **k):
        calls.append(1)
        raise RuntimeError("no module")
    monkeypatch.setattr(M, name, broken)
    monkeypatch.setattr(M.OP, "failed", None)                # restored after the test
    calls.clear()
    s1, s2 = S.clone(), S.clone()
    o1, o2 = chunk_layer_rows(row, g, b, s1, **kw), chunk_layer_rows(row, g, b, s2, **kw)
    assert len(calls) == int(ready) and (M.OP.failed is not None) == ready
    assert torch.equal(o1, o2) and torch.equal(s1, s2)
    rel = lambda x, y: ((x.double() - y.double()).norm() / y.double().norm()).item()
    assert rel(o1, o) < 1e-2 and rel(s1, s0) < 1e-2


def _marked(be, kind, T, dk):
    """run(T, marks) -> (rows, state) of a gdn / kda layer's stateful stage over the first T rows"""
    from kyojin_core.graph import rec_rows as R
    H, dev = 4, be.dev
    gen = torch.Generator().manual_seed(5)
    r = lambda *s: torch.randn(*s, generator=gen).to(dev)
    p = (r(T, 3 * H * dk).half(), r(T, H * dk).half(), -r(T, *((H, dk) if kind == "kda" else (H,))).abs() * .1, r(T, H).sigmoid())
    kw = dict(n_k=H, n_v=H, dk=dk, dv=dk, conv_k=4, eps=1e-6, conv=r(3 * H * dk, 1, 4) * .3, norm=r(dk), dtype=torch.float32,
              gate_act="sigmoid" if kind == "kda" else "silu")

    def run(n, marks=(), calls=None):
        st, ys, a = {}, [], 0
        for i, c in enumerate(calls or (n,)):
            if i == 0 and marks:
                R.delta_rows(be, tuple(t[:2] for t in p), st0 := {}, **kw)
                assert st0["_tap_ok"] == 1
                st["_tap_ok"], st["_tap_rows"] = 1, (0, tuple(marks))
            ys.append(R.delta_rows(be, tuple(t[a:a + c] for t in p), st, **kw))
            a += c
        return torch.cat(ys), st
    return run


@gpu
@pytest.mark.parametrize("kind,dk", [("gdn", 64), ("gdn", 128), ("kda", 128)])
def test_marks_hold_the_state_of_a_call_that_stops_there(kind, dk):
    from kyojin_core.backends.torch_gdn_chunk import chunk_marks
    from kyojin_core.backends.torch_ref import TorchRef
    dev = torch.device("cuda", 0)
    if kind == "gdn" and chunk_marks(torch.zeros(1, device=dev), dk):
        pytest.skip("the chunk op writes these marks itself")
    run = _marked(TorchRef(dev), kind, 400, dk)
    whole, _ = run(400)
    for calls in ((400,), (150, 250)):                               # the request goes on into the next call
        y, st = run(400, (2, 40, 197, 300), calls)
        assert sorted(st["_at"]) == [2, 40, 197, 300] and not st.get("_tap_rows")
        assert ((y - whole).norm() / whole.norm()).item() < 2e-2
        for m in (40, 197, 300):
            want = run(m)[1]
            assert torch.equal(st["_at"][m]["hist"], want["hist"])
            assert ((st["_at"][m]["S"] - want["S"]).norm() / want["S"].norm()).item() < 1e-2


@gpu
def test_the_chunk_op_writes_the_state_at_marks():
    from kyojin_core.backends.torch_gdn_chunk import chunk_marks, chunk_rows
    row, g, b, S = _rows(200, False, H=4)
    mixed, g, b = row[0], g[0], b[0].float()
    if not chunk_marks(mixed, 128):
        pytest.skip("the HIP kernel only")
    gen = torch.Generator(device="cuda").manual_seed(5)
    r = lambda *s: torch.randn(*s, device="cuda", generator=gen)
    taps, h0 = r(mixed.shape[1], 4), r(3, mixed.shape[1]).bfloat16()

    def run(T, marks=()):
        st = {"S": S.clone(), "hist": h0.clone(), "_tap_rows": (0, marks)}
        assert chunk_rows(mixed[:T], st, taps, g[:T], b[:T], 4, 4, 128, 128) is not None
        return st
    at = run(200, (64, 128))["_at"]
    assert sorted(at) == [64, 128]
    for m in at:
        want = run(m)
        assert torch.equal(at[m]["hist"], want["hist"]) and ((at[m]["S"] - want["S"]).norm() / want["S"].norm()).item() < 1e-5


@gpu
def test_short_conv_takes_a_strided_bf16_row():
    from kyojin_core.ext.gdn_fn import causal_conv1d_update
    g = torch.Generator(device="cuda").manual_seed(0)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g).bfloat16()
    x, w, st = r(2, 6, 640).transpose(1, 2), r(640, 4), r(2, 640, 4)
    slots, a, b = torch.arange(2, device="cuda", dtype=torch.int32), st.clone(), st.clone()
    y = causal_conv1d_update(x, a, slots, w, None)
    assert torch.equal(y, causal_conv1d_update(x.contiguous(), b, slots, w, None)) and torch.equal(a, b)


def test_checkpoint_slots():
    from kyojin_core.ext.fla.hip import ckpt_done, ckpt_list, ckpt_slots
    c = {"s": torch.zeros(1, 2, 4, 4), "chunk": 3}
    assert ckpt_list(None) == [] and ckpt_list(c)[0] is c and ckpt_list([c])[0] is c
    assert ckpt_slots([c], 2, (1, 2, 4, 4)) == [(c["s"].data_ptr(), 3), (0, -1)]
    with pytest.raises(AssertionError):
        ckpt_slots([c] * 3, 2, (1, 2, 4, 4))
    ckpt_done([c])
    assert c["ok"] is True


@gpu
@pytest.mark.parametrize("H,HV,K,V", [(2, 6, 128, 128), (4, 4, 64, 64), (2, 4, 96, 48), (1, 2, 256, 256)])
@pytest.mark.parametrize("T", [1, 63, 64, 130, 700])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_delta_is_the_recurrence(H, HV, K, V, T, dtype):
    """the one-launch state and output loop against the row by row rule in fp64; v is a view of a wider row"""
    import kyojin_core.ext.fla as F
    from kyojin_core.ext.fla.delta_loop import delta_fused
    from kyojin_core.ext.fla.gdn_pf import l2norm_strided
    gen = torch.Generator("cuda").manual_seed(T)
    r = lambda *s: torch.randn(*s, device="cuda", generator=gen)
    q, k = (l2norm_strided(r(1, T, H, K).to(dtype)) for _ in "qk")
    v = r(1, T, HV * V + 32).to(dtype)[..., 32:].view(1, T, HV, V)
    g, beta, S0, scale = -r(1, T, HV).abs() * .1, torch.sigmoid(r(1, T, HV)), r(1, HV, K, V) * .1, K ** -.5
    S, want, rep = S0[0].double(), [], HV // H
    for t in range(T):
        qt, kt = (x[0, t].double().repeat_interleave(rep, 0) for x in (q, k))
        S = S * g[0, t].double().exp()[:, None, None]
        S = S + kt[:, :, None] * ((v[0, t].double() - torch.einsum("hk,hkv->hv", kt, S)) * beta[0, t, :, None])[:, None]
        want.append(torch.einsum("hk,hkv->hv", qt, S) * scale)
    want, rel = torch.stack(want), lambda x, y: ((x.double() - y).norm() / y.norm()).item()
    gc = F.chunk_local_cumsum(g, chunk_size=64, scale=F.RCP_LN2)
    o, s = delta_fused(q, k, v, gc, beta, scale, S0, True, torch.float32)
    tol = 1e-3 if dtype == torch.float16 else 8e-3
    assert rel(o[0], want) < tol and rel(s[0], S) < tol


def test_fused_delta_only_where_it_fills_the_card():
    from kyojin_core.ext.fla.delta_loop import fused_pays
    assert fused_pays(8192, 48, 128, 128, 82) and fused_pays(8192, 32, 64, 64, 82) and fused_pays(512, 8, 256, 256, 82)
    assert not fused_pays(8192, 12, 96, 96, 82) and not fused_pays(8192, 8, 256, 256, 82) and not fused_pays(2048, 32, 64, 64, 128)
    assert fused_pays(8192, 8, 256, 256, 20, True) and not fused_pays(512, 8, 256, 256, 20, True) and not fused_pays(8192, 12, 96, 96, 20, True)


@gpu
@pytest.mark.parametrize("H,HV,D", [(4, 4, 32), (2, 6, 64), (2, 4, 128), (2, 2, 256)])
def test_served_prompt_rows_of_every_head_size(H, HV, D, monkeypatch):
    """rec_rows.delta_rows on the chunked rule (one call and cut calls, then a second prompt chunk from its state) against the per-token recurrence"""
    from kyojin_core.backends import torch_gdn_chunk as C
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.graph.rec_rows import delta_rows
    width, gen, took = (2 * H + HV) * D, torch.Generator("cuda").manual_seed(D), []
    r = lambda *s: torch.randn(*s, device="cuda", generator=gen)
    T, taps, norm = 1300, r(width, 4) * .5, torch.ones(D, device="cuda")
    p = r(T, width), r(T, HV * D), -r(T, HV).abs() * .1, torch.sigmoid(r(T, HV))
    kw = dict(n_k=H, n_v=HV, dk=D, dv=D, conv_k=4, eps=1e-6, conv=taps, norm=norm, gate_act="silu", dtype=torch.float32)

    class Be(TorchRef):
        @staticmethod
        def chunk_rows(*a):
            o = C.chunk_rows(*a)
            took.append(o is not None)
            return o

    def run(least, cut):
        monkeypatch.setattr(C, "min_rows", lambda dk, hip: least)
        monkeypatch.setattr(C, "CALL_ROWS_HIP", cut)
        state = {}
        return torch.cat([delta_rows(Be(), tuple(t[a:b] for t in p), state, **kw) for a, b in ((0, 700), (700, T))]), state["S"].clone()
    if torch.version.hip and D == 128:
        pytest.skip("the HIP kernel serves these heads: test_linattn_delta")
    (want, S), n = run(1 << 30, 2048), len(took)
    assert not any(took)
    for cut in (2048, 256):
        y, s = run(1, cut)
        assert all(took[n:]) and (y - want).norm() / want.norm() < 3e-3 and (s - S).norm() / S.norm() < 3e-3
