"""moe_shared spans (graph/moe_shared.py, route "coop") + the coop shared epilogue arguments (exl3_kernels.moe_experts_coop_shared) and the
gated delta-net qkv / z sibling roles of the CUDA merge plan. CPU only (fake extension, monkeypatched entry points); the numerical parity of the
fused path against the per-block path runs on the GPU in tools/moe_shared_micro.py (real pack weights)."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import exl3_kernels as EK  # noqa: E402
from kyojin_core.graph.exl3_experts import _half_vec as half_vec  # noqa: E402
from kyojin_core.weights.exl3_stack import CB_MUL1  # noqa: E402
from kyojin_core.backends.cuda.backend import CudaBackend  # noqa: E402
from kyojin_core.backends.torch_tables import CUDA, ROCM  # noqa: E402
from kyojin_core.graph import moe_shared as MS  # noqa: E402
from kyojin_core.graph.program import Span, compile_program  # noqa: E402
from kyojin_core.graph.spec import Graph, Node  # noqa: E402


BE = SimpleNamespace(_exl3_kernels=EK, xp=torch)
RUN = MS.span_fn(CUDA.moe_shared)


def _layer(gated=True, export_routed=False):
    n = [Node("r", "moe_route", ("x",), ("sel", "w"), {"top_k": 8, "score": "softmax", "norm": True, "scale": 1.0}, {"router": "router"}),
         Node("e", "moe_experts", ("x", "sel", "w"), ("re",), {"act": "swiglu", "n_expert": 16}, {"gate": "eg", "up": "eu", "down": "ed"}),
         Node("s", "dense_mlp", ("x",), ("sh",), {"act": "swiglu"}, {"gate": "sg", "up": "su", "down": "sd"})]
    if gated:
        n += [Node("g", "linear", ("x",), ("shg",), {}, {"weight": "gw"}),
              Node("sgate", "sigmoid_gate", ("sh", "shg"), ("shs",), {}, {}),
              Node("a", "add", ("re", "shs"), ("f",), {}, {})]
    else:
        n += [Node("a", "add", ("re", "sh"), ("f",), {}, {})]
    n += [Node("o", "add", ("f", "re" if export_routed else "x"), ("out",), {}, {})]
    return Graph("toy", {}, ("x",), ("out",), n)


def _spans(g):
    return [s for s in compile_program(g, CudaBackend("cpu").fused_patterns()).steps if isinstance(s, Span)]


def test_patterns_registered_on_cuda():
    names = {nm for nm, _, _ in CudaBackend("cpu").fused_patterns()}
    assert {"moe_shared_gated", "moe_shared"} <= names


@pytest.mark.parametrize("gated", [True, False])
def test_span_covers_the_shared_expert_sum(gated):
    sp = [s for s in _spans(_layer(gated)) if s.pattern.startswith("moe_shared")]
    assert len(sp) == 1
    s = sp[0]
    assert s.pattern == ("moe_shared_gated" if gated else "moe_shared")
    assert [n.block for n in s.nodes][0] == "moe_experts" and s.nodes[-1].block == "add"
    assert s.outs == ("f",)                                                     # routed / shared / gate values stay inside


def test_exported_routed_output_refuses(monkeypatch):
    called = []
    monkeypatch.setattr(EK, "moe_experts_coop_shared", lambda *a, **k: called.append(1) or torch.zeros(1))
    sp = [s for s in _spans(_layer(True, export_routed=True)) if s.pattern.startswith("moe_shared")]
    assert len(sp) == 1 and "re" in sp[0].outs
    assert RUN(BE, sp[0], {"x": torch.zeros(1, 8)}, lambda n: None, {}) is None and not called


def test_fused_call_arguments(monkeypatch):
    seen = {}

    def fake(owner, x, sel, w, **k):
        seen.update(k, x=x, sel=sel, w=w)
        return torch.full_like(x, 3.0)

    monkeypatch.setattr(EK, "moe_experts_coop_shared", fake)
    s = [s for s in _spans(_layer(True)) if s.pattern == "moe_shared_gated"][0]
    x = torch.zeros(2, 8)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    W = {"eg": "EG", "eu": "EU", "ed": "ED", "sg": "SG", "su": "SU", "sd": "SD", "gw": torch.ones(1, 8, dtype=torch.float16)}
    sel = torch.zeros(2, 8, dtype=torch.long)
    out = RUN(BE, s, {"x": x, "sel": sel, "w": "W"}, W.get, {})
    assert set(out) == {"f"} and float(out["f"].max()) == 3.0
    assert (seen["gate"], seen["up"], seen["down"], seen["sh_gate"], seen["sh_up"], seen["sh_down"]) == ("EG", "EU", "ED", "SG", "SU", "SD")
    assert seen["sh_scalar"] is W["gw"] and seen["act_limit"] == 0.0 and seen["sel"] is sel
    W["gw"] = torch.ones(2, 8)                                                   # not a [1, H] scalar gate: per-block path
    assert RUN(BE, s, {"x": x, "sel": sel, "w": "W"}, W.get, {}) is None
    W["gw"] = torch.ones(1, 8, dtype=torch.float16)
    big = torch.zeros(300, 8)                                                    # prefill rows: refused before any lookup
    assert RUN(BE, s, {"x": big, "sel": torch.zeros(300, 8, dtype=torch.long), "w": "W"}, W.get, {}) is None


class FakeExt:
    def __init__(self):
        self.calls = []
        self.exl3_moe_coop = self._coop

    def _coop(self, *a):
        self.calls.append(a)
        a[-4].fill_(1.0)


def test_coop_passes_the_shared_epilogue():
    t = tuple(torch.arange(8, dtype=torch.long) for _ in range(3))
    stk = SimpleNamespace(groups=[(4.0, 4.0)], H=512, I=256, cbk=CB_MUL1, tabs={"g": t, "u": t, "d": t})
    e, x = FakeExt(), torch.zeros(2, 512, dtype=torch.half)
    sh, gw = torch.zeros(2, 512), torch.zeros(512, dtype=torch.half)
    EK.moe_experts_coop(e, stk, x, torch.zeros(2, 8, dtype=torch.long), torch.ones(2, 8, dtype=torch.half), {}, 0.0, sh_out=sh, sh_gate_w=gw)
    assert e.calls[0][-3] is sh and e.calls[0][-2] is gw and e.calls[0][-1] == 0
    EK.moe_experts_coop(e, stk, x, torch.zeros(2, 8, dtype=torch.long), torch.ones(2, 8, dtype=torch.half), {}, 0.0)
    assert e.calls[1][-3:] == (None, None, 0)                                        # default: no shared term (unchanged call)
    ev = SimpleNamespace(cuda_event=1234)                                         # a recorded torch.cuda.Event: its raw handle reaches kernel B
    EK.moe_experts_coop(e, stk, x, torch.zeros(2, 8, dtype=torch.long), torch.ones(2, 8, dtype=torch.half), {}, 0.0, sh_out=sh, sh_gate_w=gw,
                        sh_event=ev)
    assert e.calls[2][-3] is sh and e.calls[2][-1] == 1234


def test_coop_shared_refuses_off_contract():
    x = torch.zeros(1, 512)                                                       # CPU tensor
    assert EK.moe_experts_coop_shared(None, x, torch.zeros(1, 8), torch.zeros(1, 8), gate=None, up=None, down=None,
                                      sh_gate=None, sh_up=None, sh_down=None) is None


def test_half_vec_cache():
    owner = SimpleNamespace(dev="cpu")
    w = torch.arange(6, dtype=torch.float32).reshape(1, 6)
    v = half_vec(EK, owner, w, 6)
    assert v.dtype == torch.float16 and v.shape == (6,) and float(v[5]) == 5.0
    assert half_vec(EK, owner, w, 6) is v
    assert half_vec(EK, owner, w, 5) is None and half_vec(EK, owner, "not a tensor", 6) is None


def test_gdn_qkv_z_are_cuda_siblings():
    from kyojin_core.graph import linear_merge_plan as LP
    g = Graph("toy", {}, ("x",), ("o",), [
        Node("d", "gdn", ("x",), ("o",), {"n_k": 1, "n_v": 1, "dk": 128, "dv": 128, "conv_k": 4, "eps": 1e-6},
             {"qkv": "qkv", "z": "z", "a": "a", "b": "b", "conv": "c", "A_log": "al", "dt_bias": "dt", "norm": "n", "o": "ow"}, state="s")])
    assert LP.sibling_sets(g) == []                                               # the shared roles (MLX / ROCm plans) are unchanged
    assert LP.sibling_sets(g, roles=LP.ROLES_GDN) == [["qkv", "z"]]


def test_rocm_gated_shared_pattern_registered_and_declines_cpu():
    import torch
    from kyojin_core.backends import exl3_kernels as EK
    assert ROCM.moe_shared == ("fold", "epilogue")
    run = MS.span_fn(ROCM.moe_shared)
    for gated in (True, False):
        s = [s for s in _spans(_layer(gated)) if s.pattern.startswith("moe_shared")][0]
        vals = {"x": torch.zeros(1, 8), "sel": torch.zeros(1, 8, dtype=torch.long), "w": torch.zeros(1, 8)}
        assert run(BE, s, vals, lambda n: None, {}) is None                       # dense weights / CPU: the executor runs the nodes
    x = torch.zeros(1, 8)
    assert EK.dense_mlp_gate_add(None, x, "swiglu", None, None, None, 0.0, torch.zeros(1, dtype=torch.float16), x.half()) is None


class _Ek:
    """kernel module recorder: every entry logs its name; `post` / `add` return a marker or None (down GEMV outside the epilogue contract)"""

    def __init__(self, answer=True, exl3=True):
        self.log, self.answer, self.exl3 = [], answer, exl3

    def shared_fold_enabled(self): return True
    def shared_fork_enabled(self): return True
    def _all_exl3(self, *w): return self.exl3
    def _all_stack(self, *w): return True

    def _say(self, name):
        self.log.append(name)
        return torch.full((1, 8), 7.0) if self.answer else None

    def moe_experts_dec_shared(self, *a, **k): return self._say("fold")
    def dense_mlp_gate_add(self, *a): return self._say("add")
    def dense_mlp_gate_post(self, *a): return self._say("post")

    def dense_mlp_gate_pre(self, *a):
        self.log.append("pre")
        return "a"

    def beside(self, owner, side, main):
        self.log.append("side")
        y = side()
        self.log.append("main")
        main()
        return y


@pytest.mark.parametrize("answer", [True, False])
@pytest.mark.parametrize("gated,capturing,want", [(False, False, ["fold"]), (True, False, ["e", "g", "add"]),
                                                  (True, True, ["side", "g", "pre", "main", "e", "post"])])
def test_fold_and_epilogue_routes(monkeypatch, gated, capturing, want, answer):
    monkeypatch.setattr(MS.caps, "on_accel", lambda x: True)
    monkeypatch.setattr(MS.caps, "capturing", lambda: capturing)
    monkeypatch.setattr(MS.EL, "side_workspace_ready", lambda dev: None)
    ek = _Ek(answer)

    def node(be, n, vals, weight, state):
        ek.log.append(n.id)
        vals[n.outs[0]] = torch.zeros(1, 8)
    monkeypatch.setattr(MS, "run_node", node)
    s = [s for s in _spans(_layer(gated)) if s.pattern.startswith("moe_shared")][0]
    vals = {"x": torch.zeros(1, 8), "sel": torch.zeros(1, 8, dtype=torch.long), "w": torch.zeros(1, 8)}
    out = MS.span_fn(ROCM.moe_shared)(SimpleNamespace(_exl3_kernels=ek), s, vals, lambda n: n, {})
    if answer:
        assert ek.log == want and float(out["f"].max()) == 7.0
    elif gated:                                                                   # the experts already ran: the route finishes the span itself, once
        assert ek.log == want + ["s", "sgate", "a"] and float(out["f"].max()) == 0.0
    else:
        assert ek.log == want and out is None
    assert set(vals) == {"x", "sel", "w"}
