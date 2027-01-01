"""graph/mrope.py: interleaved / chunked mrope for the torch trunk (Q27 = Qwen3.5, mrope_section [11, 11, 10] interleaved on 64 rotary dims),
fed through the graph input "rope_pos" (vision/mrope.py text_rows / RopeRows).
Oracles: transformers Qwen3_5TextRotaryEmbedding + apply_rotary_pos_emb (positions, cos / sin, partial rotary). Invariant: three equal axes
(text) = the 1-D rope BITWISE, through every executor path, and only rope_heads nodes see the rope positions (the KV index stays `pos`)."""
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_ref import TorchRef               # noqa: E402
from kyojin_core.graph import mrope as M                          # noqa: E402
from kyojin_core.graph.exec import Executor                       # noqa: E402
from kyojin_core.graph.program import ProgramExecutor, compile_program   # noqa: E402
from kyojin_core.graph.spec import Graph, Node                    # noqa: E402

Q27_TEXT = {"text_config": {"rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "rope_type": "default",
                                                "rope_theta": 10000000, "partial_rotary_factor": 0.25}}}


def image_positions(n_text=5, grid=(1, 6, 8), n_after=4, merge=2):
    rope_index = pytest.importorskip("kyojin_core.vision.mrope").rope_index
    t, h, w = grid
    n_img = t * (h // merge) * (w // merge)
    pos, delta = rope_index(n_text + n_img + n_after, [(n_text, grid)], merge)
    return torch.as_tensor(pos), delta


def hf_recompose(freq3, sec):
    """transformers Qwen3_5TextRotaryEmbedding, the [T, F] half before the cat: recomposition_frequencies, apply_interleaved_mrope in older releases"""
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    fake = types.SimpleNamespace(mrope_section=list(sec))
    R = hf.Qwen3_5TextRotaryEmbedding
    if not hasattr(R, "recomposition_frequencies"):
        return R.apply_interleaved_mrope(fake, freq3.clone(), list(sec))
    return R.recomposition_frequencies(fake, freq3.clone())[..., :freq3.shape[-1]]


def test_section_reads_text_config_and_flat():
    assert M.section(Q27_TEXT) == ((11, 11, 10), True)
    assert M.section({"rope_scaling": {"mrope_section": [16, 24, 24]}}) == ((16, 24, 24), False)
    assert M.section({"rope_theta": 1e6}) is None and M.section(None) is None


@pytest.mark.parametrize("sec", [(11, 11, 10), (2, 1, 1), (3, 3, 2)])
def test_interleaved_axes_match_transformers(sec):
    F = sum(sec)
    freq3 = torch.stack([torch.full((1, F), 100.0 * (a + 1)) + torch.arange(F) for a in range(3)])     # [3, 1, F]: value = axis tag + j
    ref = hf_recompose(freq3, sec)[0]
    mine = torch.stack([freq3[a, 0, j] for j, a in enumerate(M.freq_axes(sec, True, F))])
    assert torch.equal(ref, mine)


def test_chunked_axes():
    assert M.freq_axes((2, 1, 1), False, 4) == [0, 0, 1, 2]


def test_rope_pos_forms():
    p1 = torch.arange(7)
    assert M.rope_pos(p1, Q27_TEXT) is p1 and M.rope_pos(None, Q27_TEXT) is None
    ex = p1.unsqueeze(0).expand(3, -1)                                                               # text_rows: a stride-0 view
    assert M.rope_pos(ex, Q27_TEXT).data_ptr() == p1.data_ptr() and M.rope_pos(ex, Q27_TEXT).dim() == 1
    eq = torch.stack([p1, p1, p1])
    assert torch.equal(M.rope_pos(eq, Q27_TEXT), p1) and M.rope_pos(eq, Q27_TEXT).dim() == 1          # text: the 1-D fast path
    pos, _ = image_positions()
    pf = M.rope_pos(pos, Q27_TEXT)
    assert pf.shape == (pos.shape[1], 32) and torch.equal(pf[:, 0], pos[0]) and torch.equal(pf[:, 1], pos[1]) and torch.equal(pf[:, 2], pos[2])
    assert torch.equal(pf[:, 31], pos[1]) and torch.equal(pf[:, 29], pos[2]) and torch.equal(pf[:, 30], pos[0])   # 31 % 3 = 1 < 33: h
    with pytest.raises(ValueError):
        M.rope_pos(pos, {"rope_theta": 1e6})


def test_rope_heads_mrope_matches_transformers_partial_rotary():
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    hd, H, sec = 32, 2, (2, 1, 1)                                                                     # partial 0.25 -> 8 rotary dims, 4 freqs
    cfg = Qwen3_5TextConfig(head_dim=hd, hidden_size=64, num_attention_heads=H, num_key_value_heads=H, partial_rotary_factor=0.25,
                            rope_parameters={"rope_type": "default", "rope_theta": 1e4, "mrope_section": list(sec), "mrope_interleaved": True,
                                             "partial_rotary_factor": 0.25})
    pos, _ = image_positions(n_text=3, grid=(1, 4, 6), n_after=3)
    T = pos.shape[1]
    q = torch.randn(T, H * hd, generator=torch.Generator().manual_seed(0))
    rot = hf.Qwen3_5TextRotaryEmbedding(cfg)
    cos, sin = rot(q, pos[:, None, :])                                                               # [1, T, 8]
    qh = q.reshape(1, T, H, hd).transpose(1, 2)
    ref, _ = hf.apply_rotary_pos_emb(qh, qh, cos, sin)
    ref = ref.transpose(1, 2).reshape(T, H * hd)
    conf = {"rope_parameters": {"mrope_section": list(sec), "mrope_interleaved": True}}
    out = TorchRef().rope_heads(q, M.rope_pos(pos, conf), dims=8, base=1e4, head_dim=hd, mode="neox")
    assert (out - ref).abs().max() < 1e-5
    flat = TorchRef().rope_heads(q, pos[0], dims=8, base=1e4, head_dim=hd, mode="neox")              # the 1-D rope is NOT it on image rows
    assert (flat - ref).abs().max() > 1e-2


def test_per_frequency_equal_columns_bitwise_1d():
    q = torch.randn(9, 4 * 64)
    p = torch.arange(100, 109)
    a = TorchRef().rope_heads(q, p, dims=16, base=1e7, head_dim=64, mode="neox")
    b = TorchRef().rope_heads(q, p[:, None].expand(9, 8).contiguous(), dims=16, base=1e7, head_dim=64, mode="neox")
    assert torch.equal(a, b)


def tiny_graph(config):
    nodes = [Node("q.r", "rope_heads", ("x", "pos"), ("xr",), {"dims": 8, "base": 1e4, "head_dim": 32, "mode": "neox"}),
             Node("a", "attn_gqa", ("xr", "xr", "xr", "pos"), ("y",), {"n_head": 2, "n_kv": 2, "head_dim": 32, "window": 0}, state="kv0")]
    return Graph("t", config, ("x", "pos"), ("y",), nodes, {"kv0": {"kind": "kv"}})


class Rec:
    name = "rec"

    def __init__(self):
        self.rope, self.attn = [], []

    def rope_heads(self, x, pos, **kw):
        self.rope.append(pos)
        return TorchRef().rope_heads(x, pos, **kw)

    def attn_gqa(self, q, k, v, pos, **kw):
        self.attn.append(pos)
        return q


def run_both(config, **inputs):
    out = []
    for mk in (lambda be: Executor(tiny_graph(config), be, lambda n: None, new_state=lambda s, spec: {}),
               lambda be: ProgramExecutor(compile_program(tiny_graph(config), []), be, lambda n: None, new_state=lambda s, spec: {})):
        be = Rec()
        y = mk(be).run(**inputs)["y"]
        out.append((y, be))
    return out


def test_executors_route_rope_pos_to_rope_only():
    pos, delta = image_positions(n_text=3, grid=(1, 4, 6), n_after=3)
    T = pos.shape[1]
    x = torch.randn(T, 64)
    kv = torch.arange(T)
    conf = {"rope_parameters": {"mrope_section": [2, 1, 1], "mrope_interleaved": True}}
    want = TorchRef().rope_heads(x, M.rope_pos(pos, conf), dims=8, base=1e4, head_dim=32, mode="neox")
    plain = TorchRef().rope_heads(x, kv, dims=8, base=1e4, head_dim=32, mode="neox")
    for y, be in run_both(conf, x=x, pos=kv, rope_pos=pos):
        assert torch.equal(y, want) and be.attn[0] is kv                                             # the KV index stays pos
    for y, be in run_both(conf, x=x, pos=kv, rope_pos=torch.stack([kv, kv, kv])):
        assert torch.equal(y, plain)                                                                 # equal axes: bitwise the 1-D rope
    for y, be in run_both(conf, x=x, pos=kv):
        assert torch.equal(y, plain) and be.rope[0] is kv                                            # no rpos: untouched
    for y, be in run_both(conf, x=x, pos=kv, rope_pos=(kv + delta).unsqueeze(0).expand(3, -1)):  # decode / verify: text_rows(pos, delta)
        assert torch.equal(be.rope[0], kv + delta) and be.attn[0] is kv
    for y, be in run_both(conf, x=x, pos=kv, rope_pos=kv.unsqueeze(0).expand(3, -1)):
        assert torch.equal(y, plain) and be.rope[0].dim() == 1                                      # text, delta 0: bitwise the 1-D rope
    vm = pytest.importorskip("kyojin_core.vision.mrope")
    for y, be in run_both(conf, x=x, pos=kv, rope_pos=vm.text_rows(kv, 0)):
        assert torch.equal(y, plain)


def test_hf_hybrid_declares_rope_pos_only_for_mrope():
    from kyojin_core.graph.builders.blocks import inputs_of
    assert inputs_of(Q27_TEXT, "tokens", "pos") == ("tokens", "pos", "rope_pos")
    assert inputs_of({"rope_theta": 1e6}, "tokens", "pos") == ("tokens", "pos")


def test_mtp_head_ropes_at_pos_plus_delta():
    from tests.spec.test_mtp_gqa_drafter import CFG, weights
    from kyojin_core.spec.heads.mtp_head import PackMTPHead
    cfg = dict(CFG, rope_parameters={"mrope_section": [1, 1, 0], "mrope_interleaved": True})
    seen = []

    class Spy(TorchRef):
        def rope_heads(self, x, pos, **kw):
            seen.append(pos.clone())
            return super().rope_heads(x, pos, **kw)

    tok, H, p = torch.tensor([3, 4]), torch.randn(2, 32), torch.arange(10, 12)
    ref = PackMTPHead(TorchRef(), weights(), CFG).forward(tok, H, p)[0]
    m = PackMTPHead(Spy(), weights(), cfg)
    m.set_rope_delta(0)                                                                              # no buffer yet, delta 0: no-op
    m.ensure(64, "cpu")
    assert m._rdelta is not None and torch.equal(m.forward(tok, H, p)[0], ref)                       # text: bitwise the plain head
    m.reset(); m.set_rope_delta(-7); seen.clear()
    m.forward(tok, H, p)
    assert all(torch.equal(s, p - 7) for s in seen)
    plain = PackMTPHead(TorchRef(), weights(), CFG)
    plain.set_rope_delta(3)                                                                          # no mrope: a no-op
    plain.ensure(64, "cpu")
    assert plain._rdelta is None and torch.equal(plain.forward(tok, H, p)[0], ref)
    fresh = PackMTPHead(Spy(), weights(), cfg)
    fresh.set_rope_delta(-5)                                                                         # before the lazy ensure (first request of a server)
    fresh.ensure(64, "cpu"); seen.clear()
    fresh.forward(tok, H, p)
    assert seen and all(torch.equal(s, p - 5) for s in seen)


def test_grouped_mtp_heads_rope_at_their_own_deltas():
    from tests.spec.test_mtp_gqa_drafter import CFG, weights
    from kyojin_core.spec.heads.mtp_head import PackMTPHead
    cfg, be, W = dict(CFG, rope_parameters={"mrope_section": [1, 1, 0], "mrope_interleaved": True}), TorchRef(), weights()

    def heads():
        out = [PackMTPHead(be, W, cfg) for _ in range(2)]
        for m, d in zip(out, (0, -7)):
            m.ensure(64, "cpu"); m.set_rope_delta(d)
            m.forward(past, Hp, torch.arange(8), head=None)              # rows filled alone, at the session's own delta (rope is relative: an empty KV hides a wrong one)
        return out
    past, Hp = torch.arange(8), torch.randn(8, 32)
    tok, H, p = torch.tensor([3, 4, 5, 6]), torch.randn(4, 32), torch.tensor([8, 9, 8, 9])
    solo = [m.forward(tok[i:i + 2], H[i:i + 2], p[i:i + 2])[1] for m, i in zip(heads(), (0, 2))]
    group = heads()
    assert torch.allclose(group[0].forward(tok, H, p, group=group)[1], torch.cat(solo), atol=1e-5)


def test_executor_rope_delta_feeds_text_rows_only_when_nonzero():
    conf = {"rope_parameters": {"mrope_section": [2, 1, 1], "mrope_interleaved": True}}
    g = tiny_graph(conf)
    g.inputs = g.inputs + ("rope_pos",)                                                              # an mrope graph (hf_hybrid _ins)
    x, kv = torch.randn(4, 64), torch.arange(20, 24)
    for mk in (lambda be: Executor(g, be, lambda n: None, new_state=lambda s, spec: {}),
               lambda be: ProgramExecutor(compile_program(g, []), be, lambda n: None, new_state=lambda s, spec: {})):
        be = Rec(); ex = mk(be)
        ex.run(x=x, pos=kv)
        assert torch.equal(be.rope[0], kv)                                                           # delta 0 (default): the 1-D positions
        ex.rope_delta = -6
        ex.run(x=x, pos=kv)
        assert torch.equal(be.rope[1], kv - 6) and be.attn[1] is kv


def test_run_batch_and_mix_decode_per_session_delta():
    from kyojin_core.backends.cuda.graph_decode import MixGraphDecode, Round
    from kyojin_core.graph.batch import run_batch
    conf = {"rope_parameters": {"mrope_section": [2, 1, 1], "mrope_interleaved": True}}
    g = tiny_graph(conf)
    g.inputs = g.inputs + ("rope_pos",)
    be = Rec()
    execs = [Executor(g, be, lambda n: None, new_state=lambda s, spec: {}) for _ in range(2)]
    execs[0].rope_delta, execs[1].rope_delta = 0, -9
    x, pos = torch.randn(5, 64), torch.tensor([3, 4, 10, 11, 12])
    run_batch(execs, seg_lens=[2, 3], x=x, pos=pos)
    assert be.rope[-1].tolist() == [3, 4, 1, 2, 3]
    be.rope.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Round, "_eager", lambda self: (run_batch(self.execs, seg_lens=self.seg, x=x, pos=self.pos, **self._rd.feed(self.pos)), {}))
        mg = MixGraphDecode(execs, [2, 3], device="cpu")
        mg.run([1] * 5, [3, 4, 10, 11, 12])
        assert be.rope[-1].tolist() == [3, 4, 1, 2, 3] and mg._rd.on
        execs[1].rope_delta = 0
        mg.run([1] * 5, [3, 4, 10, 11, 12])
        assert be.rope[-1].tolist() == [3, 4, 10, 11, 12]                                            # the buffer follows the sessions
    plain = MixGraphDecode([Executor(tiny_graph(conf), Rec(), lambda n: None, new_state=lambda s, spec: {})], [1], device="cpu")
    assert not plain._rd.on and plain._rd.feed(torch.zeros(1)) == {}                                 # no rope_pos input: off


def test_key_ins_and_mla_slice_padded_kv_a():
    """EXL3 pads kv_a_proj_with_mqa to a multiple of 128 columns: trailing padding must never shift mRoPE or MLA keys."""
    g = torch.Generator().manual_seed(5)
    T, H, nope, R, P = 6, 2, 16, 32, 16
    kv_exact = torch.randn(T, R + P, generator=g)
    kv_pad = torch.cat([kv_exact, torch.full((T, 64), 99.0)], dim=-1)
    q = torch.randn(T, H * (nope + P), generator=g)
    pos, rpos = torch.arange(T), torch.arange(T) + 7
    node = Node("a", "attn_mla", ("q", "kva", "pos"), ("y",), {"kv_lora": R, "rope_dim": P, "rope_base": 1e4})
    got_exact = M.key_ins(node, [q, kv_exact, pos], rpos)[1]
    got_pad = M.key_ins(node, [q, kv_pad, pos], rpos)[1]
    assert got_pad.shape == (T, R + P) and torch.equal(got_pad, got_exact)
    k_b, v_b = torch.randn(H, R, nope, generator=g), torch.randn(H, nope, R, generator=g)
    be = TorchRef("cpu")
    y_exact = be.attn_mla(q, kv_exact, pos, n_head=H, kv_lora=R, rope_dim=P, window=0, k_b=k_b, v_b=v_b, state={})
    y_pad = be.attn_mla(q, kv_pad, pos, n_head=H, kv_lora=R, rope_dim=P, window=0, k_b=k_b, v_b=v_b, state={})
    assert torch.equal(y_pad, y_exact)
