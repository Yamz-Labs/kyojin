# SPDX-License-Identifier: MIT
"""CPU unit tests for mission m287 generic C++/CUDA/ROCm kernel wiring, dispatch, fallbacks, and bindings."""
from __future__ import annotations

import ctypes
import pathlib
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. DraftView strided trellis (rows = 2..16) via exl3_dense_rows (w_n stride)
# ---------------------------------------------------------------------------
def test_dense_seg_has_wn_without_growing_struct():
    from kyojin_core.backends import exl3_rows as E

    names = [n for n, _ in E._DenseSeg._fields_]
    assert names[-1] == "w_n" and "pad" not in names
    assert ctypes.sizeof(E._DenseSeg) == 4 * ctypes.sizeof(ctypes.c_void_p) + 4 * ctypes.sizeof(ctypes.c_int)


def test_trellis_wn_and_dense_stride_plumbing(monkeypatch):
    from kyojin_core.backends import exl3_rows as E

    kin, n_full, n, bits = 256, 1024, 512, 4
    full = torch.zeros(kin // 16, n_full // 16, 16 * bits, dtype=torch.int16)
    view = full[:, : n // 16]
    assert not view.is_contiguous()
    assert E._trellis_wn(view, bits) == n_full

    with pytest.raises(ValueError, match="unsupported strided trellis"):
        E._trellis_wn(full.transpose(0, 1), bits)

    captured = []

    def fake_lib(params_ptr, b, cb, stream):
        p = ctypes.cast(params_ptr, ctypes.POINTER(E._Dense)).contents
        captured.append([(p.s[i].N, p.s[i].w_n, p.s[i].first, p.s[i].f32) for i in range(p.nseg)])
        return 0

    monkeypatch.setattr(E, "dense_lib", lambda: fake_lib)
    monkeypatch.setattr(E, "_units", lambda dev: 82)
    monkeypatch.setattr(E, "dense_reserve", lambda *a: (torch.zeros(1, dtype=torch.float16), torch.zeros(1)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=0))

    x = torch.zeros(4, kin, dtype=torch.float16)
    suh, svh = torch.ones(kin, dtype=torch.float16), torch.ones(n, dtype=torch.float16)
    y = torch.empty(4, n, dtype=torch.float16)
    contig = view.contiguous()

    # Contiguous -> w_n = 0
    E.dense(x, [(contig, suh, svh)], [y], bits, "mul1")
    assert captured[-1] == [(n, 0, 0, 0)]

    # Strided view -> inferred w_n = n_full
    E.dense(x, [(view, suh, svh)], [y], bits, "mul1")
    assert captured[-1] == [(n, n_full, 0, 0)]

    # Explicit int broadcast & explicit sequence
    E.dense(x, [(contig, suh, svh)], [y], bits, "mul1", w_n=n_full)
    assert captured[-1] == [(n, n_full, 0, 0)]
    E.dense(x, [(contig, suh, svh), (view, suh, svh)], [y, y], bits, "mul1", w_n=[0, n_full])
    assert captured[-1] == [(n, 0, 0, 0), (n, n_full, 2, 0)]

    # Validation errors
    with pytest.raises(ValueError, match="w_n length"):
        E.dense(x, [(contig, suh, svh)], [y], bits, "mul1", w_n=[0, 0])
    with pytest.raises(ValueError, match="invalid trellis stride"):
        E.dense(x, [(view, suh, svh)], [y], bits, "mul1", w_n=n - 16)
    with pytest.raises(ValueError, match="invalid trellis stride"):
        E.dense(x, [(view, suh, svh)], [y], bits, "mul1", w_n=n_full + 8)
    for bad_n in (32, 64, 96, 160):
        bad_tr = full[:, : bad_n // 16]
        with pytest.raises(ValueError, match="multiple of 128"):
            E.dense(x, [(bad_tr, suh, torch.ones(bad_n, dtype=torch.float16))], [torch.empty(4, bad_n, dtype=torch.float16)], bits, "mul1")
        assert E.dense_view_args(bad_tr, suh, torch.ones(bad_n, dtype=torch.float16), bits, "mul1", kin, bad_n) is None


def test_draft_view_routes_rows_2_to_16_through_dense_rows(monkeypatch):
    from kyojin_core.backends import exl3_rows as E
    from kyojin_core.graph import exl3_block as XB

    kin, n_full, n, bits = 256, 1024, 512, 4
    full_tr = torch.zeros(kin // 16, n_full // 16, 16 * bits, dtype=torch.int16)
    suh = torch.ones(kin, dtype=torch.float16)
    svh = torch.ones(n_full, dtype=torch.float16)
    calls = {"fwd": [], "dense": [], "full": 0}

    class FakeCudaLin:
        def __init__(self):
            self.trellis, self.suh, self.svh = full_tr, suh, svh
            self.out_features, self.in_features, self.K = n_full, kin, bits
            self.mcg, self.mul1 = False, True

        def forward(self, x, params, out_dtype):
            calls["fwd"].append(x.shape[0])
            return torch.full((x.shape[0], self.out_features), 1.0, dtype=torch.float16)

    def full_call(x):
        calls["full"] += 1
        return torch.full((x.shape[0], n_full), -1.0, dtype=torch.float16)

    monkeypatch.setattr(E, "dense_lib", lambda: object())
    monkeypatch.setattr(E, "reserve_dense_view", lambda *a: None)
    orig_dense_view_args = E.dense_view_args

    # CPU tensor fails is_cuda; patch helper only for this dispatch test
    def fake_dva(tr, su, sv, b, book, k, nn):
        assert tr.shape == (kin // 16, n // 16, 16 * bits) and not tr.is_contiguous()
        assert (b, book, k, nn) == (bits, "mul1", kin, n)
        return bits, book, n_full

    monkeypatch.setattr(E, "dense_view_args", fake_dva)

    def fake_dense(xh, weights, outs, b, book, w_n=None):
        calls["dense"].append((xh.shape[0], b, book, w_n, weights[0][0].shape))
        outs[0].fill_(2.0)

    monkeypatch.setattr(E, "dense", fake_dense)

    full = SimpleNamespace(inner=FakeCudaLin(), kin=kin, dev="cuda:0", key="head")
    dv = XB.DraftView(full, n)

    # rows=1 stays on inner.forward (keeps exl3_gemv_int8_sq)
    y1, ran1 = dv.run(torch.zeros(1, kin), lambda: full_call(torch.zeros(1, kin)))
    assert ran1 and y1.shape == (1, n) and calls["fwd"] == [1] and calls["dense"] == []

    # rows=2..16 route through exl3_rows.dense with w_n=n_full
    for r in (2, 4, 8, 16):
        xr = torch.zeros(r, kin)
        yr, ranr = dv.run(xr, lambda xr=xr: full_call(xr))
        assert ranr and yr.shape == (r, n) and float(yr[0, 0]) == 2.0
    assert [c[0] for c in calls["dense"]] == [2, 4, 8, 16]
    assert all(c[1:4] == (bits, "mul1", n_full) for c in calls["dense"])
    assert calls["fwd"] == [1] and calls["full"] == 0

    # rows=17 runs full head
    x17 = torch.zeros(17, kin)
    y17, ran17 = dv.run(x17, lambda: full_call(x17))
    assert not ran17 and y17.shape == (17, n_full) and calls["full"] == 1

    # Refusal in dense falls back and is remembered
    def failing_dense(*a, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(E, "dense", failing_dense)
    x5 = torch.zeros(5, kin)
    assert dv.run(x5, lambda: full_call(x5))[1] is False and dv._ok[5] is False and "boom" in dv.err
    assert orig_dense_view_args(full_tr[:, : n // 16], suh, svh[:n], bits, "mul1", kin, 48) is None


# ---------------------------------------------------------------------------
# 2. sigmoid_stable in router_topk.cu + router_topk.py
# ---------------------------------------------------------------------------
def test_router_topk_sigmoid_stable():
    from kyojin_core.backends.rocm.kernels import router_topk as RT

    assert RT.SCORES["sigmoid_stable"] == 3
    assert RT.takes("sigmoid_stable", 8, 64, 1024)
    assert not RT.takes("unknown_score", 8, 64, 1024)

    cu = _read("kyojin_core/ext/csrc/router_topk.cu")
    assert "SCORE_SIGMOID_STABLE = 3" in cu
    assert "score == SCORE_SIGMOID || score == SCORE_SIGMOID_STABLE" in cu
    assert "fmaxf(s, eps)" in cu

    # Formula matches fastops_triton.py:1330 (wscale / max(s, eps))
    scores = torch.tensor([1e-25, 2e-25])
    eps, wscale = 1e-20, 2.5
    s = scores.sum().item()
    got_stable = scores * (wscale / max(s, eps))
    got_plain = scores * (wscale / (s + eps))
    assert torch.allclose(got_stable, scores * (wscale / eps))
    assert not torch.equal(got_stable, got_plain)


# ---------------------------------------------------------------------------
# 3. Multi-matrix exl3_dec_gemv_r_many + SiTU in exl3_dec_moe_shared
# ---------------------------------------------------------------------------
def test_dec_launch_multi_row_via_gemv_r_many(monkeypatch):
    from kyojin_core.backends import exl3_kernels as EK
    from kyojin_core.backends import linear_merge as LM

    calls = []

    def mk_inner(nout, kin=512, k=4):
        return SimpleNamespace(
            trellis=torch.zeros(kin // 16, nout // 16, 16 * k, dtype=torch.int16),
            suh=torch.ones(kin, dtype=torch.float16),
            svh=torch.ones(nout, dtype=torch.float16),
            in_features=kin, out_features=nout, K=k, cbk=0, mcg=False,
        )

    inners = [mk_inner(512) for _ in range(6)]
    dl = LM.DecLaunch(inners, hint=1)

    # Without symbol: rows > 1 declined
    monkeypatch.setattr(LM, "_ext", lambda: SimpleNamespace())
    assert dl.takes(1) is True and dl.takes(4) is False

    # With exl3_dec_gemv_r_many: rows = 1..32 accepted, >32 declined, >DEC_COUNTERS declined
    fail_once = {"flag": True}
    ws_wide = (torch.zeros(16), torch.zeros(16, dtype=torch.int32))
    ws_main = (torch.zeros(4), torch.zeros(16384, dtype=torch.int32))

    class FakeExt:
        def exl3_dec_gemv_x(self, x, tr, su, sv, outs, sc, ct, ks, mcg, x_job_stride=0, strips_hint=0):
            calls.append(("x", x.shape[0], len(outs), strips_hint))

        def exl3_dec_gemv_r_many(self, x, tr, su, sv, outs, sc, ct, ks, mcg=0, strips_hint=0):
            if fail_once["flag"] and sc is ws_main[0]:
                fail_once["flag"] = False
                raise RuntimeError("exl3_dec_gemv_r: scratch too small")
            calls.append(("r_many", x.shape[0], len(outs), len(tr), sc.numel(), mcg, strips_hint))
            for o in outs:
                o.fill_(float(len(tr)))

    ext = FakeExt()
    monkeypatch.setattr(LM, "_ext", lambda: ext)
    monkeypatch.setattr(LM, "_workspace", lambda dev: ws_main)
    monkeypatch.setattr("kyojin_core.graph.exl3_linear.wide_scratch", lambda dev: ws_wide[0])

    assert dl.takes(1) and dl.takes(2) and dl.takes(32) and not dl.takes(33) and not dl.takes(0)
    big_dl = LM.DecLaunch([mk_inner(512 * 300) for _ in range(4)], hint=1)
    assert not big_dl.takes(16)  # 16 * 1200 = 19200 > DEC_COUNTERS (16384)

    # Row 1 still calls exl3_dec_gemv_x
    outs1 = dl.launch(torch.zeros(1, 512, dtype=torch.float16), 1)
    assert len(outs1) == 6 and calls[-1] == ("x", 1, 6, 1)

    # Row 6 chunks 6 siblings into (4, 2), forwards strips_hint, and retries wide_scratch on "scratch too small"
    calls.clear()
    outs6 = dl.launch(torch.zeros(6, 512, dtype=torch.float16), 6)
    assert [o.shape for o in outs6] == [(6, 512)] * 6
    assert calls == [
        ("r_many", 6, 4, 4, 16, 0, 1),
        ("r_many", 6, 2, 2, 4, 0, 1),
    ]
    assert float(outs6[0][0, 0]) == 4.0 and float(outs6[4][0, 0]) == 2.0

    # Wrapper sanity
    out_w = [torch.empty(2, 512, dtype=torch.float16)]
    EK.dec_gemv_r_many(torch.zeros(2, 512, dtype=torch.float16), [inners[0].trellis], [inners[0].suh], [inners[0].svh],
                       out_w, ws_main[0], ws_main[1], [4.0], 0, strips_hint=3, ext=ext)
    assert calls[-1] == ("r_many", 2, 1, 1, 4, 0, 3)

    # Persistent scratch overflow splits rows down to 1-row exl3_dec_gemv_x and never breaks LaunchGroup or allocates wide_scratch under capture
    from kyojin_core.graph import exl3_linear as EL
    from kyojin_core.graph.linear_merge_run import LaunchGroup
    from kyojin_core.graph.ops import get_ops

    calls.clear()
    wide_allocs = {"n": 0}
    cap_flag = {"on": True}
    monkeypatch.setattr(EL, "_wide_scratches", {})

    def spy_wide(dev):
        wide_allocs["n"] += 1
        return ws_wide[0]

    monkeypatch.setattr(EL, "wide_scratch", spy_wide)

    class AlwaysSmallExt:
        def exl3_dec_gemv_x(self, x, tr, su, sv, outs, sc, ct, ks, mcg, x_job_stride=0, strips_hint=0):
            calls.append(("x", x.shape[0], len(outs), strips_hint))
            for o in outs:
                o.fill_(7.0)

        def exl3_dec_gemv_r_many(self, x, tr, su, sv, outs, sc, ct, ks, mcg=0, strips_hint=0):
            raise RuntimeError("exl3_dec_gemv_r: scratch too small")

    monkeypatch.setattr(LM, "_ext", lambda: AlwaysSmallExt())
    ops_stub = get_ops("torch")
    monkeypatch.setattr(LM, "_capturing", lambda x: cap_flag["on"])
    small_dl = LM.DecLaunch(inners[:2], hint=2)
    grp = LaunchGroup([SimpleNamespace(group=None), SimpleNamespace(group=None)], small_dl, ops_stub, LM.STATS.copy())
    monkeypatch.setattr(ops_stub, "stream_capturing", lambda: cap_flag["on"])
    y = grp.take(grp.ops[0], torch.zeros(4, 512, dtype=torch.float16))
    assert grp.broken is None and wide_allocs["n"] == 0 and y is not None and float(y[0, 0]) == 7.0
    assert calls == [("x", 1, 2, 2)] * 4

    # Outside capture, wide_scratch is tried and still splits down to 1-row without breaking group
    calls.clear()
    cap_flag["on"] = False
    y2 = grp.take(grp.ops[0], torch.zeros(2, 512, dtype=torch.float16))
    assert grp.broken is None and wide_allocs["n"] >= 1 and float(y2[0, 0]) == 7.0
    assert calls == [("x", 1, 2, 2)] * 2


def test_situ_threaded_through_dec_moe_shared(monkeypatch):
    from kyojin_core.engine.moe_policy import shared_fold_fits
    from kyojin_core.graph import exl3_experts as XE
    from kyojin_core.graph import moe_shared as MS
    from kyojin_core.graph.moe_block import parse_swiglu
    from kyojin_core.graph.pattern_plan import shared_fold_act

    mk = lambda act, **p: SimpleNamespace(weights={"gate": "g", "up": "u", "down": "d"}, params={"act": act, **p})

    # pattern_plan.shared_fold_act
    assert shared_fold_act(mk("swiglu", limit=7.0), mk("swiglu", limit=7.0), parse_swiglu) == (7.0, 0.0, 0.0)
    assert shared_fold_act(mk("situ", beta=1.5, linear_beta=2.0), mk("situ", beta=1.5, linear_beta=2.0), parse_swiglu) == (0.0, 1.5, 2.0)
    assert shared_fold_act(mk("situ", beta=1.5), mk("swiglu"), parse_swiglu) is None
    assert shared_fold_act(mk("situ", beta=1.5), mk("situ", beta=2.0), parse_swiglu) is None
    assert shared_fold_act(mk("situ", beta=1.5, limit=1.0), mk("situ", beta=1.5, limit=1.0), parse_swiglu) is None

    # moe_policy.shared_fold_fits
    parts = [((32, 32), 4.0, True), ((32, 32), 4.0, True), ((32, 32), 4.0, True)]
    assert shared_fold_fits(512, 512, [(3.0, 3.0)], parts)
    assert shared_fold_fits(512, 512, [(3.0, 3.0)], parts, act_beta=1.5, act_lb=2.0)
    assert not shared_fold_fits(512, 512, [(3.0, 3.0)], parts, act_beta=-1.0)
    assert not shared_fold_fits(512, 512, [(3.0, 3.0)], parts, act_beta=0.0, act_lb=2.0)

    # moe_shared.fold threads act_beta & act_lb
    got = {}
    routed = mk("situ", beta=1.5, linear_beta=0.5)
    shared = mk("situ", beta=1.5, linear_beta=0.5)
    ek_stub = SimpleNamespace(
        shared_fold_enabled=lambda: True,
        _all_stack=lambda *a: True,
        _all_exl3=lambda *a: True,
        moe_experts_dec_shared=lambda *a, **kw: got.update(kw) or "ok",
    )
    layer = SimpleNamespace(
        routed=routed, shared=shared, gate=None, be=None, ek=ek_stub,
        x=torch.zeros(1, 512), sel=torch.zeros(1, 2, dtype=torch.int64), w=torch.ones(1, 2),
        one_row=lambda: True, stacks=lambda n: ("g", "u", "d"),
    )
    assert MS.fold(layer) == "ok"
    assert got == {"gate": "g", "up": "u", "down": "d", "sh_gate": "g", "sh_up": "u", "sh_down": "d",
                   "act_limit": 0.0, "act_beta": 1.5, "act_lb": 0.5}

    # exl3_experts.dec_shared checks __doc__ for act_beta and omits extras when 0.0
    ext_calls = []

    def old_shared(*args):
        ext_calls.append(("old", len(args)))

    old_shared.__doc__ = "exl3_dec_moe_shared(x, ..., mcg=False)"

    def new_shared(*args):
        ext_calls.append(("new", len(args), args[-2:]))

    new_shared.__doc__ = "exl3_dec_moe_shared(x, ..., mcg=False, act_beta=0.0, act_lb=0.0)"

    tr = torch.zeros(32, 32, 64, dtype=torch.int16)
    su = torch.ones(512, dtype=torch.float16)
    sv = torch.ones(512, dtype=torch.float16)
    stk = SimpleNamespace(
        H=512, I=512, dev="cpu", dec_ok=True, cbk=0, groups=[(3.0, 3.0)],
        tabs={"g": (tr, su, sv), "u": (tr, su, sv), "d": (tr, su, sv)},
    )
    st_dict = {"kernel": 0}
    ek_real = SimpleNamespace(
        shared_fold_enabled=lambda: True,
        get_expert_stack=lambda *a, **kw: stk,
        _ws=lambda dev: (torch.zeros(1), torch.zeros(1, dtype=torch.int32), {}),
        half_w=lambda w: w.half(),
        _state=lambda owner: st_dict,
        _op=lambda owner, w: SimpleNamespace(parts={"trellis": tr, "suh": su, "svh": sv, "mul1": torch.zeros(1, dtype=torch.int32)}),
    )
    monkeypatch.setattr(XE, "shared_parts", lambda *a: (tr, su, sv, 4.0, 0))
    monkeypatch.setattr(XE.kext, "load_ext", lambda: SimpleNamespace(exl3_dec_moe_shared=old_shared))
    x, sel, w = torch.zeros(1, 512), torch.zeros(1, 2, dtype=torch.int64), torch.ones(1, 2)
    assert XE.dec_shared(ek_real, None, x, sel, w, gate=None, up=None, down=None, sh_gate=None, sh_up=None, sh_down=None,
                         act_beta=1.5, act_lb=0.5, stk=stk) is None
    assert XE.dec_shared(ek_real, None, x, sel, w, gate=None, up=None, down=None, sh_gate=None, sh_up=None, sh_down=None, stk=stk) is not None
    assert ext_calls[-1] == ("old", 33)

    monkeypatch.setattr(XE.kext, "load_ext", lambda: SimpleNamespace(exl3_dec_moe_shared=new_shared))
    assert XE.dec_shared(ek_real, None, x, sel, w, gate=None, up=None, down=None, sh_gate=None, sh_up=None, sh_down=None,
                         act_beta=1.5, act_lb=0.5, stk=stk) is not None
    assert ext_calls[-1] == ("new", 35, (1.5, 0.5))


# ---------------------------------------------------------------------------
# 4. short_conv_batch (B, T) + arena_verify + T <= 32 caps
# ---------------------------------------------------------------------------
def _ensure_triton_stub(monkeypatch):
    import sys
    if "triton" in sys.modules:
        return
    try:
        import triton  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    def jit(fn=None, **kw):
        return fn if fn is not None else (lambda f: f)
    tl = types.ModuleType("triton.language")
    tl.constexpr = int
    t = types.ModuleType("triton")
    t.jit = jit
    t.language = tl
    t.cdiv = lambda a, b: (a + b - 1) // b
    monkeypatch.setitem(sys.modules, "triton", t)
    monkeypatch.setitem(sys.modules, "triton.language", tl)


def test_short_conv_batch_bt_and_arena_verify(monkeypatch):
    _ensure_triton_stub(monkeypatch)
    from kyojin_core.backends.rocm.kernels import glue_short_conv as SC
    from kyojin_core.graph import conv_ring as CR
    from kyojin_core.graph import device_policy as DP
    from kyojin_core.graph.arena import ArenaStates

    assert DP.DeviceBlocks.short_conv_batch.arena is True
    be_ok = SimpleNamespace(K=SimpleNamespace(_kern=lambda name: SimpleNamespace(batch_rows_supported=lambda: True)))
    be_old = SimpleNamespace(K=SimpleNamespace(_kern=lambda name: SimpleNamespace(batch_rows_supported=lambda: False)))
    assert DP.DeviceBlocks.short_conv_batch.arena_verify(be_ok) is True
    assert DP.DeviceBlocks.short_conv_batch.arena_verify(be_old) is False
    assert DP.DeviceBlocks.short_conv_batch.arena_verify(None) is False

    calls = []

    def fake_sc(*args, **kw):
        calls.append((args, kw))

    fake_sc.__doc__ = "portable_short_conv(..., flags, seq_t=0)"
    monkeypatch.setattr(SC.ext, "load_ext", lambda: SimpleNamespace(portable_short_conv=fake_sc))
    assert SC.batch_rows_supported() is True

    B, T, C = 3, 4, 128
    x = torch.zeros(B * T, C)
    ring = torch.zeros(16, C)
    w = torch.zeros(C, 4)
    out = torch.empty_like(x)
    pos_bt = torch.arange(B * T, dtype=torch.int64)
    slotv = torch.arange(B, dtype=torch.int32)
    ptrs = torch.arange(B, dtype=torch.int64)

    SC.conv_fused(x, ring, w, pos_bt, out, slotv=slotv, s_slot=16 * C, rows=T)
    assert calls[-1][1] == {"seq_t": 4}
    assert calls[-1][0][-1] & SC._BATCH

    SC.conv_fused(x, ring, w, pos_bt[:B], out, ring_ptrs=ptrs, rows=T)
    assert calls[-1][1] == {"seq_t": 4}
    assert (calls[-1][0][-1] & SC._BATCH) and (calls[-1][0][-1] & SC._PTAB)

    # rows=1 omits seq_t for backward compatibility
    SC.conv_fused(x[:B], ring, w, pos_bt[:B], out[:B], slotv=slotv, s_slot=16 * C, rows=1)
    assert calls[-1][1] == {}

    with pytest.raises(AssertionError):
        SC.conv_fused(torch.zeros(B * 9, C), ring, w, torch.zeros(B * 9, dtype=torch.int64), torch.zeros(B * 9, C), slotv=slotv, rows=9)

    # Old extension without seq_t reports False
    def old_sc(*args):
        pass

    old_sc.__doc__ = "portable_short_conv(..., flags)"
    monkeypatch.setattr(SC.ext, "load_ext", lambda: SimpleNamespace(portable_short_conv=old_sc))
    assert SC.batch_rows_supported() is False

    # conv_ring.batch_ring_table advances host pos by rows with pos[B*rows]
    sts = [{"ring": torch.zeros(16, C), "p": {}} for _ in range(B)]
    pos_flat = torch.tensor([10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33], dtype=torch.int64)
    CR.batch_ring_table(torch, sts, 0, pos_flat, torch.device("cpu"), capturing=False, rows=4)
    assert [s["p"][0] for s in sts] == [14, 24, 34]

    # DeviceBlocks.short_conv_batch dispatches rows > 1 on ArenaStates and plain states
    conv_calls = []

    class DummyBe(DP.DeviceBlocks):
        xp = torch
        K = SimpleNamespace(_kern=lambda name: SimpleNamespace(batch_rows_supported=lambda: True))

        @staticmethod
        def _conv8_ok(xx, rows, k, ch):
            return rows <= 8 and k == 4 and ch % 128 == 0

        def _conv_rows(self, *a, **kw):
            conv_calls.append(kw)
            return a[0]

    be = DummyBe()
    be._batch_pos = pos_flat
    arena = ArenaStates("conv_ring", {"ring": torch.zeros(4, 16, C)}, torch.tensor([0, 1, 2]))
    taps = torch.zeros(C, 4)
    assert be.short_conv_batch(x, k=4, channels=C, dynamic=False, off=0, heads=1, taps=taps, states=arena, rows=4) is not None
    assert conv_calls[-1]["rows"] == 4 and conv_calls[-1]["s_slot"] == 16 * C
    assert be.short_conv_batch(torch.zeros(B * 9, C), k=4, channels=C, dynamic=False, off=0, heads=1, taps=taps, states=arena, rows=9) is None

    # Plain states list
    be.K = SimpleNamespace(_kern=lambda name: SimpleNamespace(batch_rows_supported=lambda: False))
    assert be.short_conv_batch(x, k=4, channels=C, dynamic=False, off=0, heads=1, taps=taps, states=sts, rows=4) is None
    be.K = SimpleNamespace(_kern=lambda name: SimpleNamespace(batch_rows_supported=lambda: True))
    assert be.short_conv_batch(x, k=4, channels=C, dynamic=False, off=0, heads=1, taps=taps, states=sts, rows=4) is not None
    assert conv_calls[-1]["rows"] == 4 and "ring_ptrs" in conv_calls[-1]


def test_depth_mix_and_loop_control_t32_cap(monkeypatch):
    _ensure_triton_stub(monkeypatch)
    from kyojin_core.backends.rocm.kernels import glue_depth_mix as DM
    from kyojin_core.backends.rocm.kernels import glue_loop_control as LC

    q = torch.zeros(2, 128)
    for t, ok in ((1, True), (8, True), (16, True), (32, True), (33, False)):
        assert DM.direct_ok([torch.zeros(t, 128)], q) is ok
    assert DM.direct_ok([torch.zeros(0, 128)], q) is False

    seen = []

    class FakeKernel:
        def __getitem__(self, grid):
            def launch(*args, **kw):
                seen.append((grid, args[3].shape, args[4]))
            return launch

    monkeypatch.setattr(LC, "_down_kernel", FakeKernel())
    monkeypatch.setattr(LC, "_out_kernel", FakeKernel())
    cur, msg = torch.zeros(32, 64), torch.zeros(32, 64)
    wd, wg, wf = torch.zeros(64, 128), torch.zeros(64, 64), torch.zeros(64, 64)
    out = torch.empty_like(cur)
    LC.control_fused(cur, msg, wd, wg, wf, out)
    assert seen[0][1] == (32, 64) and seen[0][2] == 32

    with pytest.raises(AssertionError):
        LC.control_fused(torch.zeros(33, 64), torch.zeros(33, 64), wd, wg, wf, torch.empty(33, 64))
    with pytest.raises(AssertionError):
        LC.control_fused(cur, msg, wd, wg, wf, out, scratch=torch.empty(8, 64))


# ---------------------------------------------------------------------------
# 5. Bindings, headers, CUDA/ROCm source guards, and bonus KSPLIT_A default
# ---------------------------------------------------------------------------
def test_cpp_sources_bindings_and_bonus_default():
    bindings = _read("kyojin_core/ext/csrc/kyojin_bindings.cpp")
    assert 'm.def("exl3_dec_gemv_r_many"' in bindings
    assert bindings.count('py::arg("act_beta") = 0.0, py::arg("act_lb") = 0.0') == 3
    assert 'py::arg("seq_t") = 0' in bindings

    dec_h = _read("kyojin_core/ext/csrc/quant/exl3_dec.cuh")
    dec_cu = _read("kyojin_core/ext/csrc/quant/exl3_dec.cu")
    assert "void exl3_dec_gemv_r_many" in dec_h and "void exl3_dec_gemv_r_many" in dec_cu
    assert "int64_t strips_hint = 0" in dec_h and "strips_pick = strips_hint > 0" in dec_cu
    assert "py::arg(\"strips_hint\") = 0" in bindings
    assert "a.act_beta = (float) act_beta; a.act_lb = (float) act_lb;" in dec_cu

    glue_cu = _read("kyojin_core/ext/csrc/portable_glue.cu")
    assert "PORTABLE_SC_POS_PER_ROW" in glue_cu
    assert "st_rows >= 1 && st_rows <= 8" in glue_cu

    coop = _read("kyojin_core/ext/csrc/quant/exl3_moe_coop.cu")
    assert "mode = env ? atoi(env) : 2;" in coop
    assert 'std::getenv("EXL3_MOE_COOP_KSPLIT_A")' in coop

    sweep = _read("kyojin_core/ext/csrc/quant/exl3_sweep.cuh")
    assert "int w_n = 0" in sweep
    assert "static_cast<size_t>((w_n ? w_n : N) / 16) * TW" in sweep

    dense_cu = _read("kyojin_core/ext/csrc/quant/exl3_dense_rows.cu")
    assert "int N, first, f32, w_n;" in dense_cu
    assert "const int wn = g.w_n ? g.w_n : g.N;" in dense_cu
    assert "P.s[i].N % 128" in dense_cu
