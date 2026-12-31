"""CPU tests of the sibling-linear merge (backends/linear_merge.py): the kernel's ktw choice replicated, the sibling sets of the ERNIE graph,
the launch count per token, and the runtime hand-off on a fake served ext (outputs identical to the separate single calls, misses, kill switch)."""
import json
import os

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import exl3_kernels as K
from kyojin_core.backends import linear_merge as LM
from kyojin_core.graph import linear_merge_plan as LP
from kyojin_core.graph.spec import Graph, Node
from kyojin_core.ref.exl3 import CB_MUL1, dequant

HERE = os.path.dirname(os.path.abspath(__file__))


# ---- kernel launch-shape replica -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kin,nout,kb2,ktw", [
    (4096, 1024, 10, 8),     # HCA q_a
    (4096, 512, 10, 8),      # HCA kv
    (1024, 32768, 10, 8),    # HCA q_b
    (1024, 8192, 10, 4),     # HCA gate: a different k split than q_b -> not merged in exact mode
    (1024, 16384, 10, 8),    # MLA q_b / gate
    (4096, 2048, 10, 4),     # latent fc1, shared gate / up
    (4096, 14336, 10, 16),   # layer-0 gate / up
])
def test_pick_ktw_single_calls(kin, nout, kb2, ktw):
    assert LP.pick_ktw(kin, LP.strips(nout), kb2) == ktw


def test_merged_strips_change_ktw_without_hint():
    # three (4096 -> 2048) jobs: 12 strips -> ktw 8, while each single call runs ktw 4: the hint is what keeps them exact
    assert LP.pick_ktw(4096, 12, 10) == 8
    assert LP.pick_ktw(4096, 4, 10) == 4


# ---- ERNIE graph: sibling sets and launch count --------------------------------------------------------------------------------------------
def _ernie_graph():
    from kyojin_core.graph.builders.hc_hybrid import build_hc_hybrid
    c = json.load(open(os.path.join(HERE, "..", "ernie55", "ernie_config.json")))
    return build_hc_hybrid(c), c


def _desc_ernie(c):
    """canonical weight name -> Desc, shapes / K of the shipped pack (all dense EXL3 linears K5 mul1, head K6; kv_a, o_a fp8; router bf16)"""
    ratios = c["compress_ratios"]

    def d(name):
        if name == "head.weight":
            return LP.Desc(4096, 201216, 12)
        p = name.split(".")
        if p[0] != "layers":
            return None
        mla = ratios[int(p[1])] == -2
        r = ".".join(p[2:])
        t = {"attn.q_a.weight": (4096, 1024), "attn.kv.weight": (4096, 512), "attn.q_b.weight": (1024, 16384 if mla else 32768),
             "attn.gate.weight": (1024, 16384 if mla else 8192), "attn.o_b.weight": (8192, 4096), "attn.o.weight": (16384, 4096),
             "moe.fc1": (4096, 2048), "moe.fc2": (2048, 4096), "moe.shared.gate": (4096, 2048), "moe.shared.up": (4096, 2048),
             "moe.shared.down": (2048, 4096), "mlp.gate.weight": (4096, 14336), "mlp.up.weight": (4096, 14336), "mlp.down.weight": (14336, 4096)}.get(r)
        return LP.Desc(t[0], t[1], 10) if t else None
    return d


def test_ernie_sibling_sets():
    g, c = _ernie_graph()
    sets = {tuple(s) for s in LP.sibling_sets(g)}
    assert ("layers.1.attn.q_a.weight", "layers.1.attn.kv.weight") in sets
    assert ("layers.1.attn.q_b.weight", "layers.1.attn.gate.weight") in sets
    assert ("layers.7.attn.q_a.weight", "layers.7.attn.kv_a.weight") in sets
    assert ("layers.1.moe.fc1", "layers.1.moe.shared.gate", "layers.1.moe.shared.up") in sets
    assert ("layers.0.mlp.gate.weight", "layers.0.mlp.up.weight") in sets


def test_ernie_launch_count():
    g, c = _ernie_graph()
    d = _desc_ernie(c)
    ex = LP.count_launches(g, d, exact_mode=True)
    # 37 HCA x 5 + 6 MLA x 4 + 42 MoE x 5 (fc1 fc2 shared x3) + layer-0 MLP 3 = 422 K5 launches (the profiled gemv_kernel<10,2> count) + head
    assert ex["before"] == 423
    # exact: HCA q_a+kv (37) + MLA q_b+gate (6) + fc1+shared gate+up (2 x 42) + layer-0 gate+up (1)
    assert ex["saved"] == 37 + 6 + 84 + 1 and ex["after"] == 295
    assert all(len(o) <= LP.MAXJ for o, _ in ex["groups"])
    loose = LP.count_launches(g, d, exact_mode=False)
    assert loose["saved"] == 128 + 37 and loose["after"] == 258       # + HCA q_b+gate (different k split)
    # served ext without strips_hint (exl3_dec_gemv_multi only): only groups whose summed strips keep the single ktw
    nh = LP.count_launches(g, d, exact_mode=True, hint=False)
    assert nh["saved"] == 37 + 6                                         # q_a+kv (8 -> 8), MLA q_b+gate (8 -> 8); fc1 group and L0 change ktw


# ---- runtime hand-off on a fake served ext --------------------------------------------------------------------------------------------------
def _parts(nout, kin, bits, seed):
    g = torch.Generator().manual_seed(seed)
    return {"trellis": torch.randint(-30000, 30000, (kin // 16, nout // 16, 16 * bits), generator=g, dtype=torch.int16),
            "suh": torch.randn(kin, generator=g).half(), "svh": torch.randn(nout, generator=g).half(), "mul1": torch.zeros(1, dtype=torch.int32)}


def _gemv(x, trellis, suh, svh):
    """the 'kernel' of the fakes: CPU-oracle dequant + fp32 matmul, fp16 out (one row)"""
    w = dequant(trellis, suh, svh, CB_MUL1).float()          # [in, out]
    return (x.float() @ w).half()


class FakeInner:
    """stands in for the served LinearEXL3 (single call = one dec_gemv launch)"""
    def __init__(self, parts, nout, kin, bits, log):
        self.trellis, self.suh, self.svh = parts["trellis"], parts["suh"], parts["svh"]
        self.in_features, self.out_features, self.K, self.mcg, self.dec_ok, self.bias = kin, nout, bits, False, True, None
        self.log = log

    def forward(self, x, params, dtype):
        self.log.append(("single", self.out_features))
        return _gemv(x, self.trellis, self.suh, self.svh)


class FakeExt:
    def __init__(self, log, fail=False):
        self.log, self.fail = log, fail

        def gemv_x(x, trellis, suh, svh, out, scratch, counters, K, mcg=False, x_job_stride=0, strips_hint=0):
            if self.fail:
                raise RuntimeError("exl3_dec_gemv: all matrices must share K")
            assert x.dtype == torch.float16 and x.shape[0] == 1 and len(set(K)) == 1 and 2 <= len(out) <= LP.MAXJ
            self.log.append(("multi", tuple(o.shape[-1] for o in out), strips_hint))
            for t, s, v, o in zip(trellis, suh, svh, out):
                o.copy_(_gemv(x, t, s, v))
        gemv_x.__doc__ = "exl3_dec_gemv_x(x, trellis, suh, svh, out, scratch, counters, K, mcg=False, x_job_stride=0, strips_hint=0)"
        self.exl3_dec_gemv_x = gemv_x


@pytest.fixture
def fake(monkeypatch):
    log = []
    ext = FakeExt(log)
    monkeypatch.setattr(LM, "_ext", lambda: ext)
    monkeypatch.setattr(LM, "_workspace", lambda dev: (torch.zeros(1), torch.zeros(1, dtype=torch.int32)))
    return ext, log


SHAPES = {"qa": (256, 512, 5), "kv": (128, 512, 5), "qb": (384, 256, 5), "gt": (128, 256, 5), "g": (256, 512, 5), "u": (256, 512, 5), "d": (512, 256, 5)}


def _weights(log, seed=0):
    owner = type("O", (), {})()
    bind = K.bind(owner, "cpu")
    ws = {}
    for i, (nm, (nout, kin, bits)) in enumerate(SHAPES.items()):
        p = _parts(nout, kin, bits, seed + i)
        b = bind(p, nout, kin, torch.float32, nm)
        b.op.inner = FakeInner(p, nout, kin, bits, log)           # the served kernel binding (absent on CPU)
        ws[nm] = b
    return ws


def _graph():
    nodes = [Node("qa", "linear", ("x",), ("a",), {}, {"weight": "qa"}),
             Node("kv", "linear", ("x",), ("b",), {}, {"weight": "kv"}),
             Node("qan", "rmsnorm", ("a",), ("an",), {"eps": 1e-6}, {}),
             Node("qb", "linear", ("an",), ("c",), {}, {"weight": "qb"}),
             Node("gate", "linear", ("an",), ("e",), {}, {"weight": "gt"}),
             Node("mlp", "dense_mlp", ("x",), ("f",), {"act": "silu"}, {"gate": "g", "up": "u", "down": "d"})]
    return Graph("t", {}, ("x",), ("b", "c", "e", "f"), nodes, {})


def _run(ws, x, merge):
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.graph.exec import Executor

    class B(K.Exl3Mixin, TorchRef):
        pass

    class Plain(B):
        def plan_weights(self, graph, weights):                  # the reference arm: no sibling plan, every linear is its own launch
            return None
    for w in ws.values():
        w.op.group = None
    ex = Executor(_graph(), (B if merge else Plain)("cpu"), ws.get)
    return ex.run(x=x), ex


def test_executor_merged_equals_separate(fake):
    ext, log = fake
    ws = _weights(log)
    x = torch.randn(1, 512)
    ref, _ = _run(ws, x, merge=False)
    singles = list(log)
    assert [e[0] for e in singles] == ["single"] * 7
    log.clear()
    out, ex = _run(ws, x, merge=True)
    for k in ref:
        assert torch.equal(out[k], ref[k]), k                  # bit-identical to the separate calls
    multi = [e for e in log if e[0] == "multi"]
    # q_a, kv, MLP gate, MLP up all read x (same ktw) -> one launch; q_b+gate read 256 wide (< 512: not a dec shape) -> singles
    assert [m[1] for m in multi] == [(256, 128, 256, 256)]
    assert len(log) == 7 - 3                                   # 1 merged launch replaces 4 singles
    assert all(m[2] == 1 for m in multi)                       # strips_hint = strips of one member (exact mode)


def _pair(ws):
    from kyojin_core.graph.linear_merge_run import LaunchGroup
    from kyojin_core.graph.ops import get_ops
    ops = [ws["g"].op, ws["u"].op]
    return LaunchGroup(ops, LM.DecLaunch([o.inner for o in ops], 1), get_ops("torch"), LM.STATS)


def test_stale_inputs_and_views(fake):
    ext, log = fake
    ws = _weights(log)
    g = _pair(ws)
    for o in g.ops:
        o.group = g
    st = {"kernel": 0, "fallback": 0}
    x1, x2 = torch.randn(1, 512), torch.randn(1, 512)
    yg = ws["g"].op(x1, st)
    yu_other = ws["u"].op(x2, st)                               # other input: must NOT take the output parked for x1
    assert torch.equal(yu_other, _gemv(x2.half(), *(ws["u"].op.inner.trellis, ws["u"].op.inner.suh, ws["u"].op.inner.svh)))
    assert torch.equal(yg, _gemv(x1.half(), ws["g"].op.inner.trellis, ws["g"].op.inner.suh, ws["g"].op.inner.svh))
    # in-place change of x between the two siblings: version counter differs -> new launch
    log.clear()
    ws["g"].op(x1, st)
    x1.add_(1.0)
    yu = ws["u"].op(x1, st)
    assert torch.equal(yu, _gemv(x1.half(), ws["u"].op.inner.trellis, ws["u"].op.inner.suh, ws["u"].op.inner.svh))
    assert [e[0] for e in log] == ["multi", "multi"]
    # a view of the same row (what linear() passes: x.reshape) hits the parked output
    log.clear()
    ws["g"].op(x1, st)
    ws["u"].op(x1.reshape(1, -1), st)
    assert [e[0] for e in log] == ["multi"]


def test_multi_rows_and_ext_failure_fall_back(fake):
    ext, log = fake
    ws = _weights(log)
    g = _pair(ws)
    for o in g.ops:
        o.group = g
    st = {"kernel": 0, "fallback": 0}
    x = torch.randn(3, 512)
    ws["g"].op(x, st)                                           # 3 rows: not a batch-1 GEMV, single path
    assert log[-1][0] == "single"
    ext.fail = True
    y = ws["g"].op(torch.randn(1, 512), st)                     # ext refuses: group dropped, member runs alone
    assert y is not None and log[-1][0] == "single" and ws["g"].op.group is None and ws["u"].op.group is None and g.broken


def test_plan_groups_by_k_and_cap():
    D = LP.Desc
    ms = [("a", D(4096, 2048, 10)), ("b", D(4096, 2048, 8)), ("c", D(4096, 2048, 10)), ("d", D(4096, 2048, 8)), ("e", D(4096, 100, 10)),
          ("f", D(4096, 2048, 10, dec=False))]
    gs = LP.plan_groups(ms, exact_mode=True)
    assert sorted(sorted(o) for o, _ in gs) == [["a", "c"], ["b", "d"]]          # grouped by K; N % 128 != 0 and non-dec left alone
    many = [("w%d" % i, D(4096, 2048, 10)) for i in range(11)]
    gs = LP.plan_groups(many, exact_mode=True)
    assert [len(o) for o, _ in gs] == [8, 3]


@pytest.mark.parametrize("kin,nout,kbs", [
    (2048, 8192, 1),     # q35 in_proj_qkv / q_proj: 16 strips, 16 blocks
    (2048, 4096, 2),     # in_proj_z
    (4096, 2048, 4),     # out_proj / o_proj
    (2048, 512, 16),     # k / v / shared gate / up: one strip, the k axis split to 16 blocks
    (512, 2048, 4),      # shared down
    (2048, 640, 8),      # indexer
    (6144, 5120, 2),     # 10 strips, natural launch under 64 blocks
    (5120, 17408, None),  # 34 strips: >= 64 blocks already, the default pick stays
])
def test_k8_launch_aims_at_16_blocks(kin, nout, kbs):
    # exl3_dec.cu dense_launch_kbs: K8 launches under 64 blocks are re-split for ~16 (the other kb2 keep pick_ktw's)
    nat = LP.pick_kbs(kin, LP.strips(nout), 10)                                       # kb2 10 never takes the K8 split: pick_ktw's kbs
    assert LP.pick_kbs(kin, LP.strips(nout), 16) == (kbs if kbs else nat)
    assert LP.pick_kbs(2048, 1, 10) == 128 // (8 * LP.pick_ktw(2048, 1, 10))              # another kb2: unchanged


def test_members_without_a_split_to_keep_share_one_launch():
    """members that run another kernel alone (exact=False) group whatever k split their own strips would pick; exact ones still need the same one"""
    widths = (4096, 512, 512)
    free = [(i, LP.Desc(2048, n, 6, 2, exact=False)) for i, n in enumerate(widths)]
    kept = [(i, LP.Desc(2048, n, 6, 1)) for i, n in enumerate(widths)]
    assert len({LP.pick_kbs(2048, LP.strips(n), 6) for n in widths}) == 2
    assert LP.plan_groups(free) == [([0, 1, 2], 0)]
    assert [g for g, _ in LP.plan_groups(kept)] == [[1, 2]]


def test_k8_siblings_group_but_mcg_k8_does_not():
    D = LP.Desc
    ms = [("g", D(2048, 512, 16)), ("u", D(2048, 512, 16)), ("m", D(2048, 512, 16, mcg=True)), ("x", D(2048, 512, 14))]
    gs = LP.plan_groups(ms, exact_mode=True)
    assert sorted(sorted(o) for o, _ in gs) == [["g", "u"]]


def test_no_served_ext_plans_nothing(monkeypatch):
    def boom():
        raise ImportError("no exllamav3_ext")
    monkeypatch.setattr(LM, "_ext", boom)
    assert LM.plan_graph(_graph(), lambda n: None) == []


def _n(block, ins, **w):
    return Node(id=f"n{len(ins)}{block}{sorted(w.values())}", block=block, ins=ins, outs=["o"], weights=w)


def test_sibling_sets_exact_and_gdn_roles():
    """one planner for every backend: exact=True keeps only weights whose EVERY use reads the same inputs (looped graphs); ROLES_GDN adds gdn qkv / z"""
    class G:
        nodes = [_n("linear", ["x"], weight="a"), _n("linear", ["x"], weight="b"),
                 _n("linear", ["y"], weight="a"), _n("linear", ["z"], weight="b"),      # b splits on pass 2
                 _n("gdn", ["h"], qkv="q", z="zz"), _n("dense_mlp", ["h"], gate="g", up="u")]
    loose = {tuple(s) for s in LP.sibling_sets(G, LP.ROLES_GDN)}
    assert ("a", "b") in loose or ("b", "a") in loose
    exact = {tuple(sorted(s)) for s in LP.sibling_sets(G, LP.ROLES_GDN, exact=True)}
    assert ("g", "q", "u", "zz") in exact and not any("a" in s and "b" in s for s in exact)
    assert not any("q" in s for s in LP.sibling_sets(G))                                # rocm / fq default roles: no gdn


def test_bucket_chunks_shared_planner():
    b = LP.bucket(range(7), lambda i: None if i == 3 else i % 2)
    assert dict(b) == {0: [0, 2, 4, 6], 1: [1, 5]}
    assert LP.chunks(list(range(5)), 2) == [[0, 1], [2, 3]]                       # tail singleton dropped
    assert LP.chunks(list(range(5)), 4, balance=True) == [[0, 1, 2], [3, 4]]     # the old mlx loop: no trailing singleton
    assert [len(c) for c in LP.chunks(list(range(9)), 4, balance=True)] == [4, 3, 2]
    assert LP.chunks([1], 4) == []
