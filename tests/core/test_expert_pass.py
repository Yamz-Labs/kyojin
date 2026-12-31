"""graph/expert_pass: one routed-expert pass, the same answer as the per-pair definition on the torch and MLX ports."""
import numpy as np
import pytest

from kyojin_core.graph.expert_pass import chunks, expert_runs

E, FF, H, T, K = 7, 24, 16, 60, 3


def _case():
    r = np.random.default_rng(0)
    g, u, d = (r.standard_normal(s).astype(np.float32) * 0.2 for s in ((E, FF, H), (E, FF, H), (E, H, FF)))
    sel = np.stack([r.permutation(E - 1)[:K] for _ in range(T)])                # expert E - 1 never gets a row
    x, w = r.standard_normal((T, H)).astype(np.float32), r.random((T, K)).astype(np.float32)
    silu = lambda v: v / (1 + np.exp(-v))
    slots = np.stack([[d[e] @ (silu(g[e] @ x[t]) * (u[e] @ x[t])) for e in sel[t]] for t in range(T)])
    return g, u, d, sel, x, w, slots


def test_plan_covers_every_row_once():
    counts = [5, 0, 1, 9, 2]
    for by_rows in (False, True):
        runs = expert_runs(counts, by_rows)
        assert sorted(runs) == [(0, 0, 5), (2, 5, 1), (3, 6, 9), (4, 15, 2)]
        cs = chunks(runs, 3)
        assert [c.lo for c in cs] == [0] + [c.hi for c in cs[:-1]] and cs[-1].hi == 17
        assert [e for c in cs for e in c.ids] == [r[0] for r in runs] and [c.first for c in cs] == [0, 3]
    assert [r[2] for r in expert_runs(counts, True)] == [1, 2, 5, 9]
    assert expert_runs([0, 0]) == [] and chunks([], 4) == []


@pytest.mark.parametrize("cap,small,scaled", [(1, False, False), (3, False, True), (32, True, False), (4, True, True)])
def test_torch_port_matches_the_definition(cap, small, scaled):
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.expert_decode import TorchExpertPass
    g, u, d, sel, x, w, slots = _case()
    mats, seen = {"gate": g, "up": u, "down": d}, []

    def fill(role, ids, ids_t, out):
        assert ids == ids_t.tolist() and len(ids) <= cap
        seen.append((role, len(ids)))
        out.copy_(torch.from_numpy(mats[role][ids]))

    scale = np.arange(1, E + 1, dtype=np.float32) if scaled else None
    p = TorchExpertPass(E, {"gate": (FF, H), "up": (FF, H), "down": (H, FF)}, fill, lambda s, c, a, b: torch.nn.functional.silu(a) * b,
                        dtype=torch.float32, cap=cap, batch_small=small, down_scale=None if scale is None else torch.from_numpy(scale))
    y = p.run(torch.from_numpy(x), torch.from_numpy(sel), torch.from_numpy(w))
    ref = (slots * (w if scale is None else w * scale[sel])[..., None]).sum(1)
    np.testing.assert_allclose(y.numpy(), ref, rtol=2e-4, atol=2e-5)
    assert sum(n for r, n in seen if r == "down") == E - 1                     # one decode per active expert
    assert p.run(torch.zeros(0, H), torch.zeros(0, K, dtype=torch.long), torch.zeros(0, K)).shape == (0, H)


@pytest.mark.parametrize("kind", ["torch", "mlx"])
@pytest.mark.parametrize("weighted", [True, False])
def test_one_expert_at_a_time_is_the_same_body_on_both_libraries(kind, weighted):
    xp = pytest.importorskip("torch" if kind == "torch" else "mlx.core")
    from kyojin_core.graph.expert_pass import OneExpertPass
    from kyojin_core.graph.ops import get_ops
    g, u, d, sel, x, w, slots = _case()
    arr = (lambda a: xp.from_numpy(a)) if kind == "torch" else xp.array
    G, U, D = arr(g), arr(u), arr(d)

    def one(e, xe):
        a = xe @ G[e].T
        return ((a / (1 + xp.exp(-a))) * (xe @ U[e].T)) @ D[e].T
    y = np.array(OneExpertPass(get_ops(kind), E, one).run(arr(x), arr(sel.astype(np.int32)), arr(w) if weighted else None))
    ref = (slots * w[..., None]).sum(1) if weighted else slots.reshape(T * K, H)
    atol, rtol = (2e-5, 2e-4) if kind == "torch" else (2e-2, 0.0)                # the Metal fp32 matmul is not exact to fp32
    np.testing.assert_allclose(y, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("whole", [True, False])
def test_mlx_port_matches_the_definition(whole, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.ext.mlx import foreign_linear as FL, foreign_pack as FP
    g, u, d, sel, x, w, slots = _case()
    dev = lambda m: FL.DevPack([FP.Pack(FL.DENSE_FMT, m.shape[1], m.shape[2], a.astype(np.float16)) for a in m])
    m = FL.ForeignSwitchGLU(dev(g), dev(u), dev(d))
    p = FL._SwitchPass(m, whole)
    assert p.cap == 1                                                            # a dense stack runs per expert
    if whole:
        p.cap = None
        monkeypatch.setattr(type(m), "_stack16", staticmethod(lambda dp: dp.w))
    y = p.run(mx.array(x).astype(mx.float16), mx.array(sel.astype(np.int32)))
    np.testing.assert_allclose(np.array(y).reshape(T, K, H), slots, atol=2e-2)
