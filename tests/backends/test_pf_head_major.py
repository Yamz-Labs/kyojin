"""Head-major q / output of the many-row MLA prefill on HIP (attn_kernels.pf_head_major): torch_rocm.plan_graph marks the rope_heads -> attn_mla (q)
and attn_mla -> sigmoid_gate (x) edges, the executor exposes the node being run (be._cur), the marked rope writes q head-major, the CK fmha reads it
in place and writes its output head-major, and sigmoid_gate reads that [T, H, D] view: same values as the token-major layout, no transpose pass."""
import types

import pytest

torch = pytest.importorskip("torch")
HIP = torch.cuda.is_available() and getattr(torch.version, "hip", None)


def _mla_graph(q_extra_reader=False, out_reader="sigmoid_gate", hd=256):
    from kyojin_core.graph.spec import Graph, Node
    nodes = [Node("qr", "rope_heads", ("q0", "pos"), ("q",), {"dims": 64, "base": 1e4, "head_dim": hd, "mode": "norm"}),
             Node("attn", "attn_mla", ("q", "kva", "pos"), ("a",), {"n_head": 8, "kv_lora": 512, "rope_dim": 64, "window": 0, "hd": hd, "vd": 256}, {}, "kv0")]
    if out_reader == "sigmoid_gate":
        nodes.append(Node("sg", "sigmoid_gate", ("a", "g"), ("o",)))
    else:
        nodes.append(Node("o", "linear", ("a",), ("o",), {}, {"weight": "w"}))
    if q_extra_reader:
        nodes.append(Node("qx", "linear", ("q",), ("qx",), {}, {"weight": "w"}))
    return Graph("t", {}, ("q0", "kva", "g", "pos"), ("o",) + (("qx",) if q_extra_reader else ()), nodes, {"kv0": {"kind": "kv"}})


def test_plan_marks_only_single_reader_edges():
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    be = types.SimpleNamespace()
    g = _mla_graph()
    TorchRocmBackend._mark_head_major(be, g)
    assert {n.id for n in be._hm_nodes.values()} == {"qr", "attn"}
    for kw in ({"q_extra_reader": True}, {"out_reader": "linear"}, {"hd": 192}):
        be = types.SimpleNamespace()
        g = _mla_graph(**kw)
        TorchRocmBackend._mark_head_major(be, g)
        got = {n.id for n in be._hm_nodes.values()}
        assert got == ({"attn"} if kw == {"q_extra_reader": True} else {"qr"} if kw == {"out_reader": "linear"} else set()), (kw, got)


def test_executor_exposes_the_node_only_during_its_call():
    from kyojin_core.graph.exec import Executor
    from kyojin_core.graph.spec import Graph, Node
    seen = []

    class Be:
        name = "dummy"

        def plan_graph(self, graph):
            return True

        def embed(self, tokens, *, norm_eps, table, norm=None, scale=1.0):
            seen.append((getattr(self, "_cur", None), getattr(self, "_cur_plain", None)))
            return tokens.float().unsqueeze(-1)

    g = Graph("t", {}, ("tokens", "pos"), ("h",), [Node("e", "embed", ("tokens",), ("h",), {"norm_eps": 0.0}, {"table": "t"})], {})
    be = Be()
    ex = Executor(g, be, lambda _n: torch.zeros(4, 1))
    ex.run(tokens=torch.tensor([1]), pos=torch.tensor([0]))
    assert seen[-1] == (g.nodes[0], False) and be._cur is None
    ex.capture = {"h"}                                              # the node's own output is captured: _cur stays the node, its layout stays plain
    ex.run(tokens=torch.tensor([1]), pos=torch.tensor([0]))
    assert seen[-1] == (g.nodes[0], True) and be._cur is None
    ex.capture = {"other"}
    ex.run(tokens=torch.tensor([1]), pos=torch.tensor([0]))
    assert seen[-1] == (g.nodes[0], False)
    ex.capture = set()
    ex.hook = lambda n, vals: None                                  # a debug hook reads every value: plain layouts
    ex.run(tokens=torch.tensor([1]), pos=torch.tensor([0]))
    assert seen[-1] == (g.nodes[0], True) and be._cur is None


def test_batch_exposes_the_node_with_several_sessions():
    from kyojin_core.graph.batch import run_batch
    from kyojin_core.graph.exec import Executor
    from kyojin_core.graph.spec import Graph, Node
    seen = []

    class Be:
        name = "dummy"

        def plan_graph(self, graph):
            return True

        def embed(self, tokens, *, norm_eps, table, norm=None, scale=1.0):
            seen.append((getattr(self, "_cur", None), getattr(self, "_cur_multi", None)))
            return tokens.float().unsqueeze(-1)

    g = Graph("t", {}, ("tokens", "pos"), ("h",), [Node("e", "embed", ("tokens",), ("h",), {"norm_eps": 0.0}, {"table": "t"})], {})
    be = Be()
    execs = [Executor(g, be, lambda _n: torch.zeros(4, 1)) for _ in range(2)]
    run_batch(execs, tokens=torch.tensor([1, 2]), pos=torch.tensor([3, 4]))
    assert seen[-1] == (g.nodes[0], True) and be._cur is None and not be._cur_multi
    run_batch(execs[:1], tokens=torch.tensor([1]), pos=torch.tensor([3]))
    assert seen[-1] == (g.nodes[0], False)


def _lib():
    if not HIP:
        pytest.skip("HIP GPU (CK fmha)")
    from kyojin_core.backends import ck_mla
    if not ck_mla.available():
        pytest.skip("libckmla.so missing")


def _backend():
    from kyojin_core.backends.attn_kernels import AttnKernels
    from kyojin_core.backends.torch_fuse import TorchFuse
    from kyojin_core.backends.torch_ref import TorchRef

    class B(AttnKernels, TorchFuse, TorchRef):
        pass
    return object.__new__(B)


def test_marked_rope_writes_q_head_major_same_values():
    _lib()
    g = _mla_graph()
    be = _backend()
    be._hm_nodes = {id(n): n for n in g.nodes[:2]}
    T, H, hd = 1024, 8, 256
    x = torch.randn(T, H * hd, device="cuda", dtype=torch.float16)
    pos = torch.arange(T, device="cuda")
    kw = dict(dims=64, base=1e4, head_dim=hd, mode="norm")
    be._cur = None
    ref = be.rope_heads(x, pos, **kw)
    assert ref.shape == (T, H * hd)
    be._cur = g.nodes[0]
    q = be.rope_heads(x, pos, **kw)
    assert q.shape == (T, H, hd) and q.stride() == (hd, T * hd, 1), q.stride()
    assert torch.equal(q.reshape(T, -1), ref)
    for flag in ("_cur_plain", "_cur_multi"):                      # its output read by a hook / capture, or a multi-session batch: plain layout
        setattr(be, flag, True)
        assert be.rope_heads(x, pos, **kw).shape == (T, H * hd)
        setattr(be, flag, False)
    be._cur = g.nodes[1]                                            # another block's node: plain layout
    assert be.rope_heads(x, pos, **kw).shape == (T, H * hd)


@pytest.mark.parametrize("window, masked", [(512, False), (0, True)])
def test_ck_prefill_reads_and_writes_head_major_bit_identical(monkeypatch, window, masked):
    _lib()
    from kyojin_core.backends import attn_kernels as AK
    R, P, NOPE, H, T, n = 512, 64, 192, 8, 1024, 1024
    gen = torch.Generator(device="cuda").manual_seed(0)
    q = (torch.randn(T, H, NOPE + P, device="cuda", generator=gen) * 0.3).half()
    ck = (torch.randn(n + T, R + P, device="cuda", generator=gen) * 0.3).half()
    kb = (torch.randn(H, R, NOPE, device="cuda", generator=gen) * 0.05).half()
    vb = (torch.randn(H, 256, R, device="cuda", generator=gen) * 0.05).half()
    sinks = torch.randn(H, device="cuda", generator=gen)
    am = None
    if masked:
        pos = n + torch.arange(T, device="cuda")
        am = (torch.rand(T, n + T, device="cuda", generator=gen) < 0.6) & (torch.arange(n + T, device="cuda")[None] <= pos[:, None])
        am[torch.arange(T, device="cuda"), pos] = True
    ref = AK._mla_ck_prefill(q, ck, kb, vb, am, sinks, n, R, P, window)
    q_hm = q.transpose(0, 1).contiguous().transpose(0, 1)
    o = AK._mla_ck_prefill(q_hm, ck, kb, vb, am, sinks, n, R, P, window, o_hm=True)
    assert ref is not None and o is not None
    assert o.shape == (T, H, 256) and o.stride() == (256, T * 256, 1), o.stride()
    assert torch.equal(o.reshape(T, -1), ref)


def test_sigmoid_gate_reads_a_head_major_view(monkeypatch):
    _lib()
    be = _backend()
    T, H, D = 1024, 8, 256
    x = torch.randn(H, T, D, device="cuda", dtype=torch.float16).transpose(0, 1)
    g = torch.randn(T, H * D, device="cuda", dtype=torch.float16)
    ref = be.sigmoid_gate(x.reshape(T, -1), g)
    y = be.sigmoid_gate(x, g)
    assert y.shape == (T, H * D) and torch.equal(y, ref)
