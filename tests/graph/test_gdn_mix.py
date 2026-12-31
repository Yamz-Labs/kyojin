"""The shared gdn / kda composition (graph/gdn_block.mix + gates / front / rewind): mlx == torch, rewind == a shorter run, and the torch batch / arena
stages == the solo mixer (stand-in kernels, CPU)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph import gdn_block as GB
from kyojin_core.graph import rec_rows as RR
from kyojin_core.graph import gdn_serve as GS
from kyojin_core.graph.ops import get_ops

NK, NV, DK, DV, CK, D, T = 2, 4, 8, 8, 4, 12, 5
C = 2 * NK * DK + NV * DV


def _np(seed, *shape):
    return (np.random.RandomState(seed).randn(*shape) * 0.3).astype(np.float32)


def _weights():
    shapes = dict(qkv=(C, D), z=(NV * DV, D), a=(NV, D), b=(NV, D), conv=(C, 1, CK), A_log=(NV,), dt_bias=(NV,), o=(D, NV * DV))
    w = {n: _np(i, *s) for i, (n, s) in enumerate(shapes.items())}
    w["norm"] = np.abs(_np(20, DV)) + 0.5
    return w


def _dims():
    return dict(n_k=NK, n_v=NV, dk=DK, dv=DV, conv_k=CK, eps=1e-6)


def test_mix_runs_shared_stages_once_and_sessions_on_their_rows():
    seen = []
    out = GB.mix(get_ops("torch"), lambda: seen.append("project") or torch.arange(6), lambda p, i, sl: seen.append(i) or p[sl] * (i + 1),
                 lambda p, core: seen.append("finish") or core, n=3, rows=2)
    assert seen == ["project", 0, 1, 2, "finish"] and out.tolist() == [0, 1, 4, 6, 12, 15]


def test_gates_and_front_mlx_match_torch():
    mx = pytest.importorskip("mlx.core")
    b, a, al, dtb, f = _np(1, T, NV), _np(2, T, NV), _np(3, NV), _np(4, NV), _np(5, T, NV * DK)
    ext, conv = _np(6, CK - 1 + T, C), _np(7, C, 1, CK)

    def run(o):
        v = o.asarray
        out = [*GB.gates(o, v(b), v(a), v(al), v(dtb)), GB.kda_gates(o, v(f), v(np.tile(dtb, DK)), v(al), -5.0, NV, DK),
               *GB.front(o, v(ext), v(conv), T, CK, NK, NV, DK, DV, "float32")]
        return [o.to_numpy(t) for t in out]

    for x, y in zip(run(get_ops("torch")), run(get_ops("mlx"))):
        assert x.shape == y.shape
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-5)


def _mlx_layer(be, x, state, fast, **w):
    if fast:                                            # fp32 rows: no fused kernel set, the backend's fast rule between array ops
        return be.gdn(x, state=state, **_dims(), **w)
    return RR.gdn(RR.ValueKern(be, get_ops("mlx")), x, state=state, **_dims(), **w)


def _mlx_backend():
    import mlx.core as mx
    from kyojin_core.backends.mlx_gqa_gdn import GqaGdnBlocks

    class B(GqaGdnBlocks):
        def _linear(self, x, w):
            return mx.matmul(x, w.T, stream=mx.cpu)         # exact fp32 projections: the GPU matrix unit rounds (~1e-3), outside the composition
    return B()


@pytest.mark.parametrize("fast", [False, True])
def test_mlx_gdn_matches_torch_reference(fast):
    """one layer over two calls (state carried): both mlx rules against the torch reference backend"""
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_gqa_gdn import RecState
    from kyojin_core.backends.torch_ref import TorchRef
    if fast and not mx.metal.is_available():
        pytest.skip("no GPU")
    w, be, tr = _weights(), _mlx_backend(), TorchRef("cpu")
    mw, tw = {k: mx.array(v) for k, v in w.items()}, {k: torch.from_numpy(v) for k, v in w.items()}
    ms, ts = RecState(), {}
    for seed, rows in ((30, T), (31, 1)):
        x = _np(seed, rows, D)
        got = _mlx_layer(be, mx.array(x), ms, fast, **mw)
        want = tr.gdn(torch.from_numpy(x), state=ts, **_dims(), **tw)
        np.testing.assert_allclose(np.array(got), want.numpy(), rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("fast", [False, True])
def test_mlx_rewind_equals_a_shorter_run(fast):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.spec import kda_rec as RC
    from kyojin_core.backends.mlx_gqa_gdn import RecState
    if fast and not mx.metal.is_available():
        pytest.skip("no GPU")
    w, be = {k: mx.array(v) for k, v in _weights().items()}, _mlx_backend()
    x0, x = mx.array(_np(40, 3, D)), mx.array(_np(41, T, D))
    run = lambda rows, s: _mlx_layer(be, rows, s, fast, **w)
    a, b = RecState(), RecState()
    run(x0, a), run(x0, b)
    before = {"hist": a.hist, "S": a.S}
    be._rec_cap = []
    run(x, a)
    (state, fn, arrays), = be._rec_cap
    be._rec_cap = None
    RC.attach(state, fn, arrays)
    upd = fn(arrays, 2, before)
    run(x[:2], b)
    np.testing.assert_allclose(np.array(upd["hist"]), np.array(b.hist), rtol=1e-6)
    np.testing.assert_allclose(np.array(upd["S"]), np.array(b.S), rtol=1e-5, atol=1e-6)


class _Norm:
    def forward(self, core, params, gate=None):
        return core.float() * gate.float().reshape(core.shape)


class _Be:
    """the backend surface graph/gdn_serve uses, in plain torch (no fused kernels)"""
    def __init__(self, S):
        self.w = {k: torch.from_numpy(v) for k, v in _weights().items()}
        for v in self.w.values():
            v.fmt = "f32"
        self._t, self.S = {}, S

    T = staticmethod(lambda w: w)
    _half = staticmethod(lambda x: x)
    _taps_on = staticmethod(lambda dev: False)
    _gated_norm = staticmethod(lambda *a: _Norm())
    _run_users = staticmethod(lambda n, fn: [fn(i) for i in range(n)])
    capturing = staticmethod(lambda: False)
    fused_ok = staticmethod(lambda x: False)
    delta_kernels = staticmethod(lambda x, dk, dv: None)
    state_zeros = staticmethod(lambda dev, dk, dv: (lambda shape, rec: torch.zeros(shape)))

    def kernels(self):
        return self.S

    def linear(self, x, *, weight):
        return x @ weight.T


def _conv(mixed_qkv, conv_state, recurrent_slots, **kw):
    ids = recurrent_slots.long()
    ext = torch.cat([conv_state[ids, :, :CK - 1], mixed_qkv], -1)
    conv_state[ids, :, :CK - 1] = ext[..., -(CK - 1):]
    return sum(ext[..., j:j + mixed_qkv.shape[-1]] for j in range(CK))


def _rule(mixed_qkv, beta, g, recurrent_state, recurrent_slots, **kw):
    """order-dependent stand-in for the delta rule: S <- S * exp(g) + beta * (mean of the row's v), out = S"""
    out = []
    for r, i in enumerate(recurrent_slots.tolist()):
        rows = []
        for t in range(beta.shape[1]):
            v = mixed_qkv[r, 2 * NK * DK:, t].reshape(NV, DV).float()
            S = recurrent_state[i, 0]
            S.copy_(S * g[r, t].float().exp()[:, None, None] + beta[r, t].float()[:, None, None] * v[:, None, :])
            rows.append(S[:, 0].flatten().clone())
        out.append(torch.stack(rows))
    return torch.stack(out)


def _fused_gates(b_o, a_o, dt_bias, a_log, beta, g, scale):
    bt, gg = GB.gates(get_ops("torch"), b_o, a_o, a_log, dt_bias)
    beta.copy_(bt)
    g.copy_(gg)


def _state():
    return {"conv": torch.zeros(1, C, CK), "rec": torch.zeros(1, 1, NV, DK, DV)}


@pytest.mark.parametrize("rows", [1, 3])
def test_torch_batch_and_arena_match_the_solo_mixer(rows):
    N = 3
    be = _Be(NS(conv=_conv, rule=_rule, ext=NS(gated_delta_net_fused_op_2=_fused_gates)))
    kw = dict(be.w, **_dims())
    x = torch.from_numpy(_np(50, N * rows, D))
    solo, ss = [], [_state() | {"_K": CK} for _ in range(N)]
    for i, st in enumerate(ss):
        solo.append(GS.gdn(be, x[i * rows:(i + 1) * rows], state=st, **kw))
    want = torch.cat(solo)
    assert want.abs().sum() > 0

    bs = [_state() for _ in range(N)]
    torch.testing.assert_close(GS.gdn_batch(be, x, states=bs, rows=rows, **kw), want)
    for a, b in zip(ss, bs):
        torch.testing.assert_close(a["rec"], b["rec"])
        torch.testing.assert_close(a["conv"], b["conv"])

    if rows == 1:                                                      # the arena takes a multi-row step only in a verify pass
        A = NS(t={"conv": torch.zeros(N, C, CK), "rec": torch.zeros(N, 1, NV, DK, DV)}, slots=torch.arange(N, dtype=torch.int32))
        torch.testing.assert_close(GS.gdn_arena(be, x, A, rows, **kw), want)
        torch.testing.assert_close(A.t["rec"], torch.cat([s["rec"] for s in ss]))


def test_functional_states_match_the_in_place_ones():
    """the reference layer on functional states (the ones MLX holds) and on in-place buffers: two chunks on one state"""
    from kyojin_core.graph.gdn_ops import RecState
    from kyojin_core.backends.torch_ref import TorchRef
    tr = TorchRef("cpu")
    kern = NS(_linear=lambda x, w: x @ w.T, capture=lambda *a: None)
    w = {k: torch.from_numpy(v) for k, v in _weights().items()}
    rows = torch.from_numpy(_np(60, T, D))
    ms, ts = RecState(), {}
    for part in (rows[:3], rows[3:]):
        got = RR.gdn(RR.ValueKern(kern, get_ops("torch")), part, state=ms, **_dims(), **w)
        want = tr.gdn(part, state=ts, **_dims(), **w)
        np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("lens", [(3, 5, 4), (1, 1, 4), (4, 1, 1)])
def test_torch_batch_of_unequal_prompt_slices_matches_the_solo_mixer(lens):
    be = _Be(NS(conv=_conv, rule=_rule, ext=NS(gated_delta_net_fused_op_2=_fused_gates)))
    kw = dict(be.w, **_dims())
    x = torch.from_numpy(_np(51, sum(lens), D))
    ss, bs = ([_state() | {"_K": CK} for _ in lens] for _ in range(2))
    want = torch.cat([GS.gdn(be, part, state=st, **kw) for part, st in zip(x.split(list(lens)), ss)])
    torch.testing.assert_close(GS.gdn_batch(be, x, states=bs, rows=list(lens), **kw), want)
    for a, b in zip(ss, bs):
        torch.testing.assert_close(a["rec"], b["rec"])
        torch.testing.assert_close(a["conv"], b["conv"])


def test_torch_batch_hands_over_the_prefix_marks_of_the_solo_mixer():
    """marks asked on two of three slices: the batch gives the conv window and the state the solo layer gives, and leaves the same request behind"""
    # the kernels hand the rows over as [B, T, C]: the split of the rule at a mark cuts that axis
    be = _Be(NS(conv=lambda *a, **k: _conv(*a, **k).transpose(1, 2), rule=lambda mixed_qkv, **k: _rule(mixed_qkv.transpose(1, 2), **k), ext=NS(gated_delta_net_fused_op_2=_fused_gates), rule_sessions=lambda *a: pytest.fail("slices this unequal are not packed")))
    be._taps_on, be._chunk_ckpt = (lambda dev: True), (lambda: False)
    kw, lens = dict(be.w, **_dims()), (70, 130, 9)
    x = torch.from_numpy(_np(52, sum(lens), D)) * 0.01
    asks = [(0, (64,)), (0, (64, 128)), None]
    ss, bs = ([_state() | {"_K": CK} | ({"_tap_rows": a} if a else {}) for a in asks] for _ in range(2))
    want = torch.cat([GS.gdn(be, part, state=st, **kw) for part, st in zip(x.split(list(lens)), ss)])
    torch.testing.assert_close(GS.gdn_batch(be, x, states=bs, rows=list(lens), **kw), want)
    for a, b in zip(ss, bs):
        assert set(a) == set(b) and a.get("_tap_rows") == b.get("_tap_rows")
        torch.testing.assert_close({k: v for k, v in a.items() if torch.is_tensor(v)}, {k: v for k, v in b.items() if torch.is_tensor(v)})
    new = set(ss[1]) - set(_state()) - {"_K", "_tap_rows", "_hT", "_tap_ok"}
    assert new, "the solo layer handed over no mark: the test proves nothing"
    assert sorted(ss[0]["_at"]) == [64] and sorted(ss[1]["_at"]) == [64, 128]
    for a, b in zip(ss[:2], bs[:2]):
        torch.testing.assert_close(a["_at"], b["_at"])
