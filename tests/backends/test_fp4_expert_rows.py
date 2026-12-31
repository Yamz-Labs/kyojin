"""backends/fp4_rows.ExpertRows: routed experts of a few rows in every stored format, slots grouped by expert on the device, equal the dequantized fp64 experts; a row
does not depend on the rows that run with it."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from kyojin_core.backends import caps, fp4_rows as F  # noqa: E402
from kyojin_core.backends import foreign_quant_kernels as FQ  # noqa: E402
from kyojin_core.backends.linear_route import expert_rows  # noqa: E402
from kyojin_core.backends.rocm.kernels import launch  # noqa: E402
from kyojin_core.graph import packed_experts as PX  # noqa: E402
from kyojin_core.weights.fq_formats import JOINED_FMTS, KQ_FMT_ID, ROUTED_ROWS_FMTS  # noqa: E402
from kyojin_core.weights.joined_stack import JoinedStack  # noqa: E402
from tests.backends.test_fp4_rows import weights  # noqa: E402

UNIT = caps.of(torch.device("cuda")).matrix_unit

if F.lib() is None or not UNIT:
    pytest.skip("no matrix unit kernel for this GPU", allow_module_level=True)

CODES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
E, D, FF, TOPK = 12, 640, 512, 4


def stack(mode, n, k, seed, rows="concat", factor=False, joined=False):
    r = np.random.default_rng(seed)
    q = r.integers(0, 256, (E, n, k // 2), dtype=np.uint8)
    w = np.stack([CODES[q & 15], CODES[q >> 4]], -1).reshape(E, n, k)
    if mode == "nvfp4":
        s = r.integers(8, 40, (E, n, k // 16), dtype=np.uint8)
        w = w * np.repeat((1 + (s & 7) / 8) * np.exp2((s >> 3) - 7.0), 16, 2)
    else:
        s = r.integers(118, 123, (E, n, k // 32), dtype=np.uint8)
        w = w * np.repeat(np.exp2(s - 127.0), 32, 2)
    f = r.random(E).astype(np.float32) + 0.5 if factor else None
    if factor:
        w = w * f[:, None, None].astype(np.float64)
    tq, ts = torch.from_numpy(q).cuda(), torch.from_numpy(s).cuda()
    if joined:                                                         # the scales of a row stored after its codes: rows k / 2 + k / 32 bytes apart
        both = torch.cat([tq, ts], -1).contiguous()
        tq, ts = both[:, :, :k // 2], both[:, :, k // 2:]
    return PX.PackedExperts(tq, ts, mode, None if f is None else torch.from_numpy(f).cuda(), rows), w


def activation(act, g, u):
    sig = 1 / (1 + np.exp(-g))
    if act == "situ":
        return 8 * np.tanh(g / 8) * sig * 6 * np.tanh(u / 6)
    if act == "geglu":
        return 0.5 * g * (1 + np.tanh(0.7978845608028654 * (g + 0.044715 * g ** 3))) * u
    if act.startswith("swiglu_clamp"):
        g, u = np.minimum(g, 2), np.clip(u, -2, 2)
    return g / (1 + np.exp(-g)) * u


@pytest.mark.parametrize("mode,act,rows,factor,joined", [
    ("nvfp4", "silu", "concat", False, False), ("nvfp4", "situ", "interleaved", True, False), ("nvfp4", "geglu", "concat", True, False),
    ("nvfp4", "swiglu_clamp@2", "interleaved", False, False), ("mxfp4", "relu2_clamp@8", "concat", False, False), ("mxfp4", "silu", "concat", False, False),
    ("mxfp4", "relu2_clamp@8", "concat", False, True)])
def test_equals_dequantized_experts(mode, act, rows, factor, joined, monkeypatch):
    from kyojin_core.backends.modelopt_moe import TorchPacked
    relu2 = act.startswith("relu2")
    up, wu = stack(mode, FF * (1 if relu2 else 2), D, 1, rows, factor, joined)
    dn, wd = stack(mode, D, FF, 2, factor=factor, joined=joined)
    if up.q.stride(1) % F.lib().fp4_rows_align():
        pytest.skip("this device reads rows on 16-byte steps only")
    r = np.random.default_rng(3)
    x = (r.standard_normal((64, D)) * 0.05).astype(np.float16)
    sel = np.stack([r.permutation(E)[:TOPK] for _ in range(64)])          # 256 slots on 12 experts: several groups per expert
    wt = r.random((64, TOPK)).astype(np.float32)
    h = np.einsum("tsnk,tk->tsn", wu[sel], x.astype(np.float64))
    if relu2:
        h = np.maximum(8 * np.tanh(h / 8), 0) ** 2
    else:
        g, u = (h[..., 0::2], h[..., 1::2]) if rows == "interleaved" else (h[..., :FF], h[..., FF:])
        h = activation(act, g, u)
    want = np.einsum("tsnk,tsk,ts->tn", wd[sel], h, wt.astype(np.float64))
    made, of = [], F.ExpertRows.of
    monkeypatch.setattr(F.ExpertRows, "of", staticmethod(lambda sc, c: made.append(of(sc, c)) or made[-1]))
    alone = None
    for T in (t for t in (1, 2, 3, 7, 8, 9, 17, 33, 64) if expert_rows(UNIT, t, TOPK, E, mode, width=min(D, FF))):
        for ids in (torch.int32, torch.int64):
            y = PX.run(TorchPacked(), torch.from_numpy(x[:T]).cuda().float(), torch.from_numpy(sel[:T]).cuda().to(ids), torch.from_numpy(wt[:T]).cuda(), act=act,
                       gate_up=up, down=dn, beta=8.0, linear_beta=6.0)
            assert made.pop() is not None                                  # served by the kernel under test
            assert np.abs(y.double().cpu().numpy() - want[:T]).max() <= 1e-3 * np.abs(want).max(), T
            alone = y[0].clone() if alone is None else alone
            assert torch.equal(y[0], alone), T


def gguf_stack(fmt, n, k, seed):
    """(what the loader hands to moe_experts_kq, the fp64 weights the kernel multiplies by)"""
    b, s, w, gs, _ = weights(fmt, E * n, k, seed)
    name = f"{fmt}.{n}.{k}.{seed}"
    if fmt in JOINED_FMTS:
        return JoinedStack(name, fmt, (E, n, k), lambda e: (b[e * n:(e + 1) * n], s[e * n:(e + 1) * n])), w.astype(np.float16).astype(np.float64).reshape(E, n, k) * gs
    return SimpleNamespace(fmt=fmt, shape=(E, n, k), nbytes=b.nbytes, name=name, view=lambda: b), w.astype(np.float16).astype(np.float64).reshape(E, n, k)


@pytest.mark.parametrize("gate,up,down,limit", [(f, f, f, 0.0) for f in (*KQ_FMT_ID, *sorted(ROUTED_ROWS_FMTS - {"q8_0"}))] + [("q3_k", "q4_k", "q5_k", 0.0), ("q4_k", "q4_k", "q6_k", 1.5), ("iq2_xxs", "q2_k", "iq4_nl", 1.5), ("q8_0", "q8_0", "q8_0", 0.0), ("q4_k", "q4_k", "q8_0", 1.5)])
def test_gguf_experts_equal_the_dequantized_ones(gate, up, down, limit, monkeypatch):
    H, W = 512, 768
    (g, wg), (u, wu), (d, wd) = gguf_stack(gate, W, H, 1), gguf_stack(up, W, H, 2), gguf_stack(down, H, W, 3)
    r = np.random.default_rng(4)
    x = (r.standard_normal((64, H)) * 0.05 / np.abs(wg).mean() / H ** 0.5).astype(np.float16)
    sel = np.stack([r.permutation(E)[:TOPK] for _ in range(64)])
    wt = r.random((64, TOPK)).astype(np.float32)
    a, b = (np.einsum("tsnk,tk->tsn", w[sel], x.astype(np.float64)) for w in (wg, wu))
    if limit:
        a, b = np.minimum(a, limit), np.clip(b, -limit, limit)
    want = np.einsum("tsnk,tsk,ts->tn", wd[sel], a / (1 + np.exp(-a)) * b, wt.astype(np.float64))
    made, of = [], F.ExpertRows.of_tables
    monkeypatch.setattr(F, "expert_rows", lambda *a, **k: True)               # every row count, not only the ones it is the fastest at
    monkeypatch.setattr(F.ExpertRows, "max_slots", 100 if limit else F.MAX_SLOTS)      # 64 rows: also in three slices
    monkeypatch.setattr(F.ExpertRows, "of_tables", staticmethod(lambda *k: made.append(of(*k)) or made[-1]))
    owner, alone = SimpleNamespace(), None
    for T in (1, 2, 7, 9, 17, 33, 64):
        y = FQ.moe_experts_kq(owner, torch.from_numpy(x[:T]).cuda().float(), torch.from_numpy(sel[:T]).cuda(), torch.from_numpy(wt[:T]).cuda(), gate=g, up=u, down=d, clamp_lim=limit)
        assert made.pop() is not None
        assert np.abs(y.double().cpu().numpy() - want[:T]).max() <= 1e-3 * np.abs(want).max(), T
        alone = y[0].clone() if alone is None else alone
        assert torch.equal(y[0], alone), T


@pytest.mark.parametrize("fmt", sorted(ROUTED_ROWS_FMTS))
def test_experts_only_the_matrix_unit_reads_are_served_at_every_row_count(fmt):
    """no other routed kernel reads these: few rows, a prompt, and the capture verdict; one gate format, widths both kernels take"""
    H, W, T = 512, 768, 700
    (g, wg), (u, wu), (d, wd) = (gguf_stack(fmt, n, k, s) for n, k, s in ((W, H, 1), (W, H, 2), (H, W, 3)))
    r = np.random.default_rng(6)
    x = (r.standard_normal((T, H)) * 0.05 / np.abs(wg).mean() / H ** 0.5).astype(np.float16)
    sel, wt = np.stack([r.permutation(E)[:TOPK] for _ in range(T)]), r.random((T, TOPK)).astype(np.float32)
    want = np.zeros((T, H))
    for e in range(E):
        t, s = np.nonzero(sel == e)
        a, b = x[t].astype(np.float64) @ wg[e].T, x[t].astype(np.float64) @ wu[e].T
        np.add.at(want, t, (a / (1 + np.exp(-a)) * b) @ wd[e].T * wt[t, s][:, None])
    assert FQ.can_handle_moe_kq(torch.from_numpy(x).cuda(), "silu", g, u, d)
    owner = SimpleNamespace()
    for n in (1, 5, 64, T):
        y = FQ.moe_experts_kq(owner, *(torch.from_numpy(v[:n]).cuda() for v in (x, sel, wt)), gate=g, up=u, down=d)
        assert np.abs(y.double().cpu().numpy() - want[:n]).max() <= 2e-3 * np.abs(want).max(), n
    assert not FQ.routed_ok("cuda", g, SimpleNamespace(**{**vars(u), "fmt": "q4_k", "shape": u.shape}), d)


def test_declines_scales_out_of_fp16():
    st, _ = stack("mxfp4", 8, 512, 5)
    assert F._scales_fit(st)
    st.scales[3, 2, 1] = 140
    del st._fp4_fit
    assert not F._scales_fit(st)


@pytest.mark.parametrize("slots,experts", [(1, 1), (8, 4), (31, 9), (33, 2), (80, 60), (255, 7), (257, 1), (512, 200), (1000, 3), (1024, 1000)])
@pytest.mark.parametrize("dt", [torch.int32, torch.int64])
def test_plan_groups_the_slots_of_an_expert_in_slot_order(slots, experts, dt):
    so = F.lib()
    ids = torch.randint(0, experts, (slots,), generator=torch.Generator().manual_seed(slots), dtype=dt).cuda()
    plan = torch.full((so.fp4_plan_ints(slots),), -7, dtype=torch.int32, device="cuda")
    launch(so.fp4_plan_launch, ids, int(dt == torch.int64), slots, plan)
    got, width = plan.tolist(), (16 if torch.version.hip else 8) + 2
    groups, last = [], {}
    for i, e in enumerate(ids.tolist()):
        if e not in last or len(last[e][1]) == width - 2:
            last[e] = (e, [])
            groups.append(last[e])
        last[e][1].append(i)
    assert got[0] == len(groups)
    for i, (e, s) in enumerate(groups):
        assert got[4 + i * width:][:2 + len(s)] == [e, len(s), *s]


@pytest.mark.parametrize("dt", [torch.float16, torch.float32, None])
@pytest.mark.parametrize("k", [2, 4, 8, 10])
def test_total_has_the_bits_of_the_sum_and_the_cast(k, dt):
    y = torch.randn(32, k, 2048, generator=torch.Generator().manual_seed(k)).cuda()
    kernels = F.ExpertRows.__new__(F.ExpertRows)
    kernels.out = dt
    assert torch.equal(kernels.total(y), y.sum(1).to(dt or torch.float32))
