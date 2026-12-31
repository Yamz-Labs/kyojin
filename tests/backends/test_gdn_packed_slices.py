"""Prompt slices of several sessions through the recurrent layer in one chain (graph.gdn_serve._packed) on the served kernels, against the layer session by
session: outputs, conv windows, states and prefix marks. The conv windows are the same bits; the rule runs in another program of the same chain, so its
values agree to the rounding of its bf16 rows. Where one launch does the rule of one sequence (no `rule_sessions`: ROCm) the projections alone are shared, and
slices with marks are handed back to the per-session loop, their states untouched."""
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("triton")
from kyojin_core.backends.cuda.blocks_exl3_gdn_kda import served  # noqa: E402
from kyojin_core.graph import gdn_serve as GS  # noqa: E402
from kyojin_core.graph.gdn_ops import gdn_conv_width  # noqa: E402

DEV, NK, NV, DK, DV, D, K = "cuda", 8, 8, 128, 128, 1024, 4
C = 2 * NK * DK + NV * DV


class _Be:
    """the backend surface of graph/gdn_serve: plain torch products round the served kernels"""
    _half = staticmethod(lambda x: x)
    _taps_on = staticmethod(lambda dev: True)
    _chunk_ckpt = staticmethod(lambda: False)
    _run_users = staticmethod(lambda n, fn: [fn(i) for i in range(n)])
    capturing = staticmethod(lambda: False)
    fused_ok = staticmethod(lambda x: False)
    delta_kernels = staticmethod(lambda x, dk, dv: None)
    state_zeros = staticmethod(lambda dev, dk, dv: None)              # the states of the test exist already
    glue = NS(cast2_bf16=lambda a, b: (a.bfloat16(), b.bfloat16()))

    def __init__(self, S, w):
        self.S, self.w, self._t = S, w, {}

    T = staticmethod(lambda w: w)

    def kernels(self):
        return self.S

    def linear(self, x, *, weight):
        return (x.double() @ weight.T.double()).half()              # a row's product must not depend on how many rows go with it: the windows below are compared bit for bit

    def _gated_norm(self, w, eps, sigmoid):
        n = self.S.GatedRMSNorm(None, "norm", eps, out_dtype=torch.half, gate_activation="silu")
        n.device, n.weight, n._numel = torch.device(DEV), torch.nn.Parameter(w, requires_grad=False), w.numel()
        return n


def _case(seed, lens, asks, R):
    gen = torch.Generator(DEV).manual_seed(seed)
    r = lambda *s: torch.randn(*s, device=DEV, generator=gen)
    w = dict(qkv=r(C, D) / 32, z=r(NV * DV, D) / 32, a=r(NV, D) / 32, b=r(NV, D) / 32, o=r(D, NV * DV) / 32)
    for v in w.values():
        v.fmt = "f32"
    kw = dict(w, n_k=NK, n_v=NV, dk=DK, dv=DV, conv_k=K, eps=1e-6, conv=(r(C, 1, K) * 0.5).bfloat16(), A_log=torch.rand(NV, device=DEV, generator=gen),
              dt_bias=r(NV) - 3, norm=torch.rand(DV, device=DEV, generator=gen) + 0.5)
    st = [{"conv": r(1, C, gdn_conv_width(K, R)).bfloat16(), "rec": r(1, R, NV, DK, DV) * 0.1, **({"_tap_rows": a} if a else {})} for a in asks]
    copy = [{k: v.clone() if torch.is_tensor(v) else v for k, v in s.items()} for s in st]
    return kw, r(sum(lens), D).half(), st, copy


def _near(a, b, tol=8e-3):
    a, b = a.float(), b.float()
    assert torch.isfinite(a).all() and (a - b).norm() <= tol * b.norm(), float((a - b).norm() / b.norm())


@pytest.mark.parametrize("R", [1, 4])
@pytest.mark.parametrize("lens,asks", [((200, 200, 200), (None,) * 3), ((200, 203, 201, 202), ((0, (192,)), None, (0, (64, 192)), None)), ((130, 128), ((0, (128,)), (0, (128,))))])
def test_packed_slices_match_the_layer_session_by_session(lens, asks, R, monkeypatch):
    S = served()
    kw, x, a, b = _case(sum(lens), lens, asks, R)
    calls, f = [], getattr(S, "rule_sessions", None)
    if f is not None:
        monkeypatch.setattr(S, "rule_sessions", lambda *q, **k: calls.append(1) or f(*q, **k))
    be = _Be(S, None)
    if f is None and any(asks):
        assert GS.gdn_batch(be, x, states=a, rows=list(lens), **kw) is None
        assert all(torch.equal(p[k], q[k]) for p, q in zip(a, b) for k in ("conv", "rec")) and not any(p.get("_at") for p in a)
        return
    want = torch.cat([GS.gdn(be, part, state=s, **kw) for part, s in zip(x.split(list(lens)), b)])
    assert not calls
    got = GS.gdn_batch(be, x, states=a, rows=list(lens), **kw)
    assert len(calls) == (f is not None)
    _near(got, want)
    for p, q in zip(a, b):
        assert torch.equal(p["conv"], q["conv"]) and p.get("_tap_rows") == q.get("_tap_rows")
        _near(p["rec"], q["rec"])
        assert torch.equal(p["rec"][:, 1:], q["rec"][:, 1:]) and sorted(p.get("_at", {})) == sorted(q.get("_at", {}))
        for m, v in q.get("_at", {}).items():
            assert torch.equal(p["_at"][m]["conv"], v["conv"]) and p["_at"][m]["rec"].shape == v["rec"].shape
            _near(p["_at"][m]["rec"], v["rec"])
