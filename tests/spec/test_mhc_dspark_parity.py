"""spec/heads/mhc_dspark on MLX and on torch: the same ring rows, block drafts and confidences from one set of toy weights."""
import functools

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.spec.heads.mhc_dspark import MhcDsparkHead  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec.heads.mtp_meta import has_mhc_dspark  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402

H, V, HC, NH, HD, W_, BLOCK, NE, QA, R = 64, 48, 4, 4, 64, 6, 4, 4, 32, 32
CFG = dict(hidden_size=H, dspark_block_size=BLOCK, dspark_noise_token_id=1, sliding_window=W_, hc_mult=HC, num_attention_heads=NH, head_dim=HD,
           qk_rope_head_dim=16, o_groups=2, vocab_size=V, dspark_n_routed_experts=NE, dspark_num_experts_per_tok=2,
           dspark_target_layer_ids=[1, 2])


def _weights(seed=0, H=H, V=V, taps=2):
    rng = np.random.default_rng(seed)
    r = lambda *s: (rng.normal(size=s) * 0.2).astype(np.float32)
    n = lambda k: 1 + 0.1 * r(k)
    w = {"embed.weight": r(V, H), "head.weight": r(V, H), "mtp.0.main_proj.weight": r(H, taps * H), "mtp.0.main_norm.weight": n(H),
         "mtp.1.norm.weight": n(H), "mtp.1.markov_head.embed.weight": r(V, R), "mtp.1.markov_head.head.weight": r(V, R),
         "mtp.1.confidence_head.proj.weight": r(1, H + R)}
    for s in range(2):
        p = f"mtp.{s}."
        for a in ("attn", "ffn"):
            w.update({p + f"{a}_norm.weight": n(H), p + f"hc.{a}.fn": r(2 * HC + HC * HC, HC * H),
                      p + f"hc.{a}.base": r(2 * HC + HC * HC), p + f"hc.{a}.scale": np.ones(3, np.float32)})
        w.update({p + "attn.sinks": r(NH), p + "attn.q_a.weight": r(QA, H), p + "attn.q_a_norm.weight": n(QA), p + "attn.q_b.weight": r(NH * HD, QA),
                  p + "attn.kv.weight": r(HD, H), p + "attn.kv_a_norm.weight": n(HD), p + "attn.o_a.weight": r(R, NH // 2 * HD),
                  p + "attn.o_b.weight": r(H, 2 * R), p + "moe.router.weight": r(NE, H), p + "moe.router.bias": r(NE),
                  p + "moe.experts.gate.weight": r(NE, 32, H), p + "moe.experts.up.weight": r(NE, 32, H), p + "moe.experts.down.weight": r(NE, H, 32),
                  p + "moe.shared.gate.weight": r(32, H), p + "moe.shared.up.weight": r(32, H), p + "moe.shared.down.weight": r(H, 32)})
    return w


class _W(dict):
    def __call__(self, n):
        return self[n]


def _source(conv, matmul_t):
    w = _W({k: conv(v) for k, v in _weights().items()})
    for s in range(2):                                                  # o_a is a grouped linear object of the pack: a callable
        m = w[f"mtp.{s}.attn.o_a.weight"]
        w[f"mtp.{s}.attn.o_a.weight"] = lambda x, m=m: matmul_t(x, m)
    return w


def test_fp8_fake_quant_matches():
    from kyojin_core.backends.mlx_act_fakequant import fake_quant_fp8_ue8m0 as mfq
    x = (np.random.default_rng(1).normal(size=(5, 96)) * np.array([[1e-6], [0.3], [7.0], [448.0], [3e4]])).astype(np.float32)
    x[1, :32] = np.linspace(-448 / 256, 448 / 256, 32)                  # block max a power-of-two boundary
    cpu = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        want = np.array(mfq(mx.array(x)))
    finally:
        mx.set_default_device(cpu)
    np.testing.assert_array_equal(get_ops("torch").fq8(torch.from_numpy(x)).numpy(), want)


def test_ring_and_block_drafts_match(monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")
    rng = np.random.default_rng(5)
    taps = (rng.normal(size=(9, 2 * H)) * 0.3).astype(np.float32)
    assert has_mhc_dspark(CFG, _weights())
    got = {}
    cpu = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        for fw, cls, be, conv, mm in (("torch", functools.partial(MhcDsparkHead, "torch"), TorchRef, torch.from_numpy, lambda x, m: x.to(m.dtype) @ m.T),
                                      ("mlx", functools.partial(MhcDsparkHead, "mlx"), MLXBackend, mx.array, lambda x, m: x.astype(m.dtype) @ m.T)):
            d = ContextDrafter(cls(CFG, be(), _source(conv, mm), conf_threshold=0.0))
            d.head.warm(2, 3)                                            # the server's warm-up runs on its own state
            d.reset([3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
            d.prefill_chunk(conv(taps[:4]), 0)
            d.feed(conv(taps[4:]))
            assert d.state.n_ctx == 9
            toks, conf = d.head.draft_conf(d.state, 12, 9)
            got[fw] = ([np.array(r.tolist()) for r in d.state.rows], toks, conf, d.propose(BLOCK))
    finally:
        mx.set_default_device(cpu)
    for a, b in zip(got["torch"][0], got["mlx"][0]):
        np.testing.assert_allclose(a, b, rtol=2e-2, atol=2e-2)
    assert got["torch"][1] == got["mlx"][1] and len(got["torch"][1]) == BLOCK
    np.testing.assert_allclose(got["torch"][2], got["mlx"][2], rtol=2e-2, atol=2e-2)
    assert got["torch"][3] == got["mlx"][3]


@pytest.mark.parametrize("policy", ["0", "1"])
def test_torch_head_drives_the_engine_loop(monkeypatch, policy):
    """the drafter contract of GraphSpec: prefill slices, n_ctx, feed of the verified rows, drafts; the text is plain greedy"""
    from tests.spec import toy_trunk as TW
    from kyojin_core.spec.graph_spec import GraphSpec

    monkeypatch.setenv("KYOJIN_SPEC_POLICY", policy)
    d = TW.D
    cfg = dict(CFG, vocab_size=TW.V, dspark_target_layer_ids=[1])
    w = _weights(H=d, V=TW.V, taps=1)                                    # the same head at the toy trunk's width and vocabulary
    src = _W({k: torch.from_numpy(v) for k, v in w.items()})
    for s in range(2):
        m = src[f"mtp.{s}.attn.o_a.weight"]
        src[f"mtp.{s}.attn.o_a.weight"] = lambda x, m=m: x.to(m.dtype) @ m.T
    head = MhcDsparkHead("torch", cfg, TorchRef("cpu"), src, conf_threshold=0.0)
    gs = GraphSpec(TW._ex(taps=True), ContextDrafter(head), ["l1.out"], depth=3, graph=False)
    assert gs.generate(TW.IDS, 30) == TW.REF[:30]
    assert gs.dr.stats["drafted"] > 0 and gs.dr.state.n_ctx > len(TW.IDS)


def test_graph_engine_binds_the_streams_head_when_asked(monkeypatch):
    from types import SimpleNamespace
    from kyojin_core.graph.spec import Graph, Node
    from kyojin_core.spec import binder as B
    nodes = [Node("embed", "embed", ("tokens",), ("e",), {"norm_eps": 0.0}, {"table": "embed.weight"}),
             Node("streams", "expand_streams", ("e",), ("x0",), {"hc": HC})]
    nodes += [Node(f"l{i}", "hc_residual", (f"l{i - 1}.out" if i else "x0", "e"), (f"l{i}.out",), {}) for i in range(3)]
    nodes += [Node("final", "mean_streams", ("l2.out",), ("hidden",)), Node("head", "lm_head", ("hidden",), ("logits",), {"vocab": V}, {"weight": "head.weight"})]

    def pack():
        return SimpleNamespace(graph=Graph("toy", {}, ("tokens",), ("logits",), nodes), backend=TorchRef(), new_state=None,
                               weights=_source(torch.from_numpy, lambda x, m: x @ m.T), path=None, tok_dir=None)
    monkeypatch.setenv("KYOJIN_SPEC_HEAD", "dspark")
    p = pack()
    mk, taps = B.bind_pool_head(p, CFG)
    d = mk()
    assert isinstance(d, ContextDrafter) and isinstance(d.head, MhcDsparkHead)
    assert taps == ["tap.l0.out", "tap.l1.out"] and p.graph.outputs == ("logits", *taps)
    at = [n.id for n in p.graph.nodes]
    assert at.index("tap.l0.out") == at.index("l0") + 1 and p.graph.nodes[at.index("tap.l0.out")].block == "mean_streams"


@pytest.mark.parametrize("device,fw", [("mlx", "mlx"), ("cuda", "torch"), ("rocm", "torch"), ("cpu", "torch")])
def test_draft_conf_flag_reaches_the_head_of_every_backend(monkeypatch, device, fw):
    """--draft-conf was dropped off MLX ("no effect") while the head, one class for both frameworks, reads the variable on torch too"""
    from types import SimpleNamespace as NS
    from kyojin_core.server import v1_flags as V
    env = {}
    V.apply(NS(device=device, k_bits=None, v_bits=None, **{V.dest("--draft-conf"): "0.9"}), env)
    monkeypatch.setenv("KYOJIN_DSPARK_CONF", env.get("KYOJIN_DSPARK_CONF", ""))
    be, conv, mm = ((TorchRef("cpu"), torch.from_numpy, lambda x, m: x.to(m.dtype) @ m.T) if fw == "torch" else
                    (MLXBackend(), mx.array, lambda x, m: x.astype(m.dtype) @ m.T))
    head = MhcDsparkHead(fw, CFG, be, _source(conv, mm))
    monkeypatch.setattr(head, "draft_conf", lambda *a: ([1, 2, 3], [0.95, 0.5, 0.99]))
    assert head.draft(None, 1, 0, 3) == [1]                              # cut at the first confidence below 0.9 (default 0.4: all three)
