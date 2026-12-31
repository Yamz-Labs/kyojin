"""Gated NVFP4 experts stored one tensor per expert (graph/device_moe.nvfp4_stacks): they are stacked as stored and run on the packed kernels, so a
decode step is capturable. CPU: the stacked bytes, the factors, the refusals, the capture verdict. GPU: the captured output == the dense reference."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph import device_moe as DM, device_plan as DPL
from kyojin_core.weights.gguf_common import PerExpertStack
from kyojin_core.weights.nvfp4 import dense_rows

E, N, K = 8, 512, 1024            # experts, hidden rows, latent width


class _Bytes:
    def __init__(self, a):
        self.a = a

    def view(self):
        return self.a


def _matrix(rng, gs, n, k):
    w = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
    s = rng.integers(40, 72, (n, k // 16), dtype=np.uint8)        # small e4m3 scales: no fp16 saturation
    return SimpleNamespace(fmt="nvfp4", shape=(n, k), name="m", parts={"weight": _Bytes(w), "scale": _Bytes(s),
                                                                     "weight_scale_2": _Bytes(np.array([gs], np.float32))})


def _stacks(seed=0, up_gs_off=False):
    """gate / up [E, N, K] and down [E, K, N], bound one matrix at a time as a pack of per-expert tensors"""
    rng, ws = np.random.default_rng(seed), {}
    for e in range(E):
        gs = 2.0 ** -6 * (1 + e / 16)
        ws[f"gate.{e}"], ws[f"up.{e}"] = _matrix(rng, gs, N, K), _matrix(rng, gs * (2 if up_gs_off else 1), N, K)
        ws[f"down.{e}"] = _matrix(rng, gs / 2, K, N)
    stack = lambda r: PerExpertStack(SimpleNamespace(get=lambda name: _stored(ws[name])), r + ".{E}", E, None, bind=ws.__getitem__)
    return ws, tuple(stack(r) for r in ("gate", "up", "down"))


def _stored(m):
    """the stored tensor of a matrix: its width counts bytes, not values"""
    n, k = m.shape
    return SimpleNamespace(shape=(n, k // 2), nbytes=n * k // 2)


def _room(monkeypatch, free):
    monkeypatch.setattr(DM, "get_runtime", lambda name: SimpleNamespace(mem_info=lambda dev: (free, free)))


def test_stack_keeps_the_stored_bytes_and_factors(monkeypatch):
    _room(monkeypatch, 1 << 40)
    ws, (gate, up, _) = _stacks()
    assert gate.shape[2] == K // 2                                # why the width comes from the bound matrix, not from the stack
    p = DM._nvfp4_stack(SimpleNamespace(xp=torch), (gate, up), "cpu")
    assert p.shape == (E, 2 * N, K) and p.mode == "nvfp4"
    for e in (0, E - 1):
        for i, r in enumerate(("gate", "up")):
            assert np.array_equal(p.q[e, i * N:(i + 1) * N].numpy(), ws[f"{r}.{e}"].parts["weight"].a)
            assert np.array_equal(p.scales[e, i * N:(i + 1) * N].numpy(), ws[f"{r}.{e}"].parts["scale"].a)
        assert p.factor[e].item() == ws[f"gate.{e}"].parts["weight_scale_2"].a[0]


def test_stack_refuses_two_scales_in_one_expert_and_a_full_device(monkeypatch):
    _room(monkeypatch, 1 << 40)
    _, (gate, up, down) = _stacks(up_gs_off=True)
    assert DM._nvfp4_stack(SimpleNamespace(xp=torch), (gate, up), "cpu") is None
    _room(monkeypatch, DM.NVFP4_HEADROOM)
    assert DM._nvfp4_stack(SimpleNamespace(xp=torch), (down,), "cpu") is None


def test_no_stack_is_built_inside_a_capture(monkeypatch):
    monkeypatch.setattr(DM.caps, "on_accel", lambda x: True)
    monkeypatch.setattr(DM.caps, "capturing", lambda: True)
    _, (gate, up, down) = _stacks()
    be = SimpleNamespace()
    c = SimpleNamespace(be=be, gate=gate, up=up, down=down, gate_up=None, act="swiglu", clamp=0.0, x=torch.zeros(1, K), sel=torch.zeros(1, 2))
    assert DM.nvfp4_stacks(c) is None and not be._nvfp4_packed


def test_another_format_is_declined_quietly(monkeypatch, capsys):
    monkeypatch.setattr(DM.caps, "on_accel", lambda x: True)
    monkeypatch.setattr(DM.caps, "capturing", lambda: False)
    ws, (gate, up, down) = _stacks()
    ws["gate.0"].fmt = "mxfp4"
    c = SimpleNamespace(be=SimpleNamespace(), gate=gate, up=up, down=down, gate_up=None, act="swiglu", clamp=0.0, x=torch.zeros(1, K),
                        sel=torch.zeros(1, 2))
    assert DM.nvfp4_stacks(c) is None and capsys.readouterr().out == ""


def test_capture_verdict_of_per_expert_stacks():
    _, (gate, up, down) = _stacks()
    w = {"g": gate, "u": up, "d": down}.__getitem__
    node = SimpleNamespace(weights={"gate": "g", "up": "u", "down": "d"})
    assert DPL.nvfp4_per_expert(None, node, "swiglu_clamp@10.0", 0.0, None, down, w)
    assert not DPL.nvfp4_per_expert(None, node, "relu2_clamp@6", 0.0, None, down, w)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("rows", [1, 4, 40])
def test_packed_kernels_match_the_dense_reference(rows):
    from kyojin_core.backend import get_backend
    be = get_backend("rocm" if getattr(torch.version, "hip", None) else "cuda")
    ws, (gate, up, down) = _stacks(seed=1)

    def dense(r, n):
        m = [ws[f"{r}.{e}"].parts for e in range(E)]
        return torch.stack([torch.from_numpy(dense_rows(p["weight"].a, p["scale"].a, float(p["weight_scale_2"].a[0]), 0, n)) for p in m]).cuda()
    G, U, D = dense("gate", N), dense("up", N), dense("down", K)
    torch.manual_seed(rows)
    x = torch.randn(rows, K, device="cuda", dtype=torch.float16)
    sel = torch.stack([torch.randperm(E)[:3] for _ in range(rows)]).cuda()
    w = torch.rand(rows, 3, device="cuda")
    lim = 10.0
    g = torch.einsum("tkij,tj->tki", G[sel], x.float()).clamp(max=lim)
    u = torch.einsum("tkij,tj->tki", U[sel], x.float()).clamp(-lim, lim)
    want = torch.einsum("tkij,tkj,tk->ti", D[sel], torch.nn.functional.silu(g) * u, w)
    run = lambda: be.moe_experts(x, sel, w, act=f"swiglu_clamp@{lim}", n_expert=E, gate=gate, up=up, down=down)
    got = run()
    assert be._nvfp4_packed and all(v[1] is not None for v in be._nvfp4_packed.values())
    assert torch.nn.functional.cosine_similarity(got.float().flatten(), want.flatten(), 0) > 0.999
    if rows <= 8:                                                  # a decode / verify step records and replays
        graph = torch.cuda.CUDAGraph()
        run()
        with torch.cuda.graph(graph):
            out = run()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, got)
