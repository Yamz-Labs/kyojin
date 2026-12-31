"""MtpDrafter captured fill + chain (spec/heads/paired_mtp.py) on CPU: GraphFn replaced by an eager stub (no CUDA), so
the test checks the graph path's bookkeeping, not the capture: static buffers, positions as device tensors, the k-pool buffers taken back
inside the graph, the committed length fixed on the host after the replay. Over rounds of feed / push / propose with random accepts and
an off-round backlog, the graph arm drafts the eager arm's tokens and leaves the same layer state (KV rows, n, k-pool buffers)."""
import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.cuda import graph_decode  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec.heads import paired_mtp as gm  # noqa: E402
from kyojin_core.spec.heads.mtp_head import MTPHead  # noqa: E402

D, V = 16, 40


class ToyLayer:
    """an Executor stand-in: an append KV (k, n) attended by position, and a static k-pool (gt / ik buffers mutated by every row)"""
    def __init__(self):
        self.state = {"kv": {"k": torch.zeros(64, D), "n": 0},
                      "kp": {"pk": torch.zeros(8, D), "gt_buf": torch.zeros(4, D), "ik_buf": torch.zeros(4), "n": 0}}

    def run(self, x, pos, _fill=False):                              # Executor.run pops _fill (prompt fill: state writes only)
        kv, kp = self.state["kv"], self.state["kp"]
        out = []
        for i in range(int(x.shape[0])):
            p = int(pos[i])
            kv["k"][p] = x[i]
            att = kv["k"][:p + 1].mean(0)
            kp["gt_buf"][p % 4] = torch.tanh(x[i] + kp["gt_buf"].sum(0) * 0.1)
            kp["ik_buf"][p % 4] += 1.0
            out.append(torch.tanh(x[i] + att + 0.05 * kp["gt_buf"].sum(0)))
        kv["n"] = kp["n"] = int(pos[-1]) + 1
        return {"hidden": torch.stack(out)}


class EagerGraphFn:
    def __init__(self, fn, key_fn=None, warmups=2, states=None, pool=None):
        self.fn, self.runs = fn, 0

    def run(self):
        self.runs += 1
        return self.fn()


def drafter(seed, depth=3):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    dr = object.__new__(gm.MtpDrafter)
    head = object.__new__(MTPHead)                                # no graph build: the layer is ToyLayer
    head.be, head.eps, head.vocab, head.OPS, head.out = TorchRef(), 1e-6, V, "torch", "hidden"
    head.w = {"embed": r(V, D), "head": r(V, D), "enorm": 1 + 0.1 * r(D), "hnorm": 1 + 0.1 * r(D), "fc": 0.3 * r(D, 2 * D)}
    head.dhead, head.dvocab = head.w["head"], V
    dr.OPS = "torch"
    dr.head, dr.depth, dr.D, dr.dev = head, depth, D, "cpu"
    dr.ex = ToyLayer()
    dr.state = SimpleNamespace(n_ctx=0)
    dr.ids, dr.pend, dr.mv = [], [], 0
    dr.stats = {"calls": 0, "drafted": 0, "rows": 0, "graph_calls": 0}
    dr._g = {}
    return dr


def hid(tok, pos):
    return torch.randn(1, D, generator=torch.Generator().manual_seed(1000 * int(tok) + int(pos)))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_graph_path_equals_eager(monkeypatch, seed):
    monkeypatch.setattr(graph_decode, "GraphFn", EagerGraphFn)
    arms = {"eager": drafter(seed), "graph": drafter(seed)}
    monkeypatch.setattr(arms["graph"], "_graph_ok", lambda: True, raising=False)
    rnd = random.Random(seed)
    seq = [rnd.randrange(V) for _ in range(7)]
    for dr in arms.values():
        dr.reset(seq)
        dr.feed(torch.cat([hid(seq[j], j) for j in range(len(seq))]))
    seq.append(rnd.randrange(V))
    for dr in arms.values():
        dr.push(seq[-1:])
    pend = []
    for i in range(14):
        cooling = i in (4, 5, 6, 7, 8)                                  # off rounds: a backlog fed at once (long: the eager path, after absorb())
        if not cooling:
            k = rnd.randint(1, 3)
            outs = {}
            for name, dr in arms.items():
                if pend:
                    dr.feed(torch.cat(pend))
                    if i % 2:
                        dr.absorb()
                outs[name] = dr.propose(k)
            pend = []
            assert outs["eager"] == outs["graph"] and len(outs["eager"]) == k, (i, outs)
            a, b = arms["eager"].ex.state, arms["graph"].ex.state
            assert a["kv"]["n"] == b["kv"]["n"] == a["kp"]["n"] == b["kp"]["n"] == arms["graph"].mv, i
            n = a["kv"]["n"]
            assert torch.equal(a["kv"]["k"][:n], b["kv"]["k"][:n]), i
            assert torch.equal(a["kp"]["gt_buf"], b["kp"]["gt_buf"]) and torch.equal(a["kp"]["ik_buf"], b["kp"]["ik_buf"]), i
        n = 0 if cooling else rnd.randint(0, 2)
        p0 = len(seq) - 1
        em = [rnd.randrange(V) for _ in range(n + 1)]
        rows = torch.cat([hid(seq[p0 + j] if j == 0 else em[j - 1], p0 + j) for j in range(n + 1)])
        if cooling:
            pend.append(rows)
        else:
            for dr in arms.values():
                dr.feed(rows)
        seq += em
        for dr in arms.values():
            dr.push(em)
    assert arms["graph"].stats["graph_calls"] > 0 and arms["eager"].stats["graph_calls"] == 0


def test_flag_and_state_gate(monkeypatch):
    assert gm.graph_states_ok(ToyLayer().state)
    assert gm.graph_states_ok({"a": {"spec": {"kind": "kv"}}, "b": {"kk": 1, "vv": 1, "n": 0}})
    assert not gm.graph_states_ok({"r": {"hist": 1, "S": 1}})          # a recurrent slot: eager path


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU capture test")
@pytest.mark.parametrize("with_value", [True, False])
def test_kpool_indexer_multi_row_capture_without_grec(with_value):
    """MtpDrafter fill (T=2..8, cur_pos on GPU, no _grec/_irec) must stay on use_static_m and capture cleanly even when P > n_top."""
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.graph.qsa_allow import PoolRows

    dev = torch.device("cuda")
    be = TorchRef()
    T, D, H, d, kpool, top_k = 3, 64, 4, 32, 4, 16
    cap_p = 32  # P=24 > n_top=3..4 so prefill fallback would sync the host and fail capture
    n0 = 96
    g = torch.Generator(device="cpu").manual_seed(42 + int(with_value))
    cur = torch.randn(T, D, generator=g).to(dev)
    qa = torch.randn(T, D, generator=g).to(dev)
    attn_k = torch.randn(d, D, generator=g).to(dev) * 0.1
    attn_q_b = torch.randn(H * d, D, generator=g).to(dev) * 0.1
    k_norm = torch.ones(d, device=dev)
    proj = torch.randn(H, D, generator=g).to(dev) * 0.1
    ape = torch.zeros(kpool, d, device=dev)
    gate = torch.randn(d, d if with_value else D, generator=g).to(dev) * 0.1
    value = (torch.randn(d, d, generator=g).to(dev) * 0.1) if with_value else None
    norm = torch.ones(d, device=dev) if with_value else None

    pk0 = torch.randn(cap_p, d, generator=g).to(dev) * 0.1
    st = {
        "n": n0,
        "gt_buf": torch.zeros(kpool, d, dtype=torch.float32, device=dev),
        "ik_buf": torch.zeros(kpool, d, dtype=torch.float32, device=dev),
        "pk": pk0.clone(),
        "_gend": torch.arange(cap_p, dtype=torch.long, device=dev) * kpool + (kpool - 1),
        "_qcap": cap_p,
    }
    pos = torch.arange(n0, n0 + T, dtype=torch.long, device=dev)

    def run_once():
        be._cur_pos = pos
        try:
            return be.kpool_indexer(
                cur, qa,
                n_head=H, head_dim=d, top_k=top_k, kpool=kpool, select_tail=True,
                rope_dim=16, rope_base=10000.0, eps=1e-6,
                attn_k=attn_k, attn_q_b=attn_q_b, k_norm=k_norm, proj=proj, ape=ape, gate=gate,
                norm=norm, value=value, state=st,
            )
        finally:
            be._cur_pos = None

    # Eager warmup (no _grec/_irec) must return one PoolRows of T rows
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        out = run_once()
        assert isinstance(out, PoolRows) and out.top_p.shape[0] == T
        # Capture on the same stream (must not raise operation not permitted)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            out_g = run_once()
        cg.replay()
    torch.cuda.current_stream().wait_stream(s)
    assert isinstance(out_g, PoolRows) and out_g.top_p.shape[0] == T
