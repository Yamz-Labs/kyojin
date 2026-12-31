"""WS-V0 step 4, mrope PLUMBING (vision/mrope.py + engine Session.rope + TorchGraphRunner / add.wire.GraphRunner + cache rope_delta).
  - rope_index == HF get_rope_index (Qwen3-VL) for text only, 1 image, 2 images: frozen goldens always, plus the live HF function taken
    from a transformers checkout (KYOJIN_HF_TRANSFORMERS = its package dir; ast, no import of transformers) on random prompts.
  - the delta of a prefix only depends on that prefix, so a snapshot taken before an image continues a text-only request right.
  - runners feed rope_pos only to a graph that declares it: the chunk's rows on an image prefill, pos + delta on 3 axes otherwise.
  - served through the Engine: greedy tokens of an image prompt == one reference run whose rope_pos is the HF ids, decode rows included."""
import ast
import itertools
import json
import os
import types

import numpy as np
import pytest

from kyojin_core.vision import mrope as M

torch = pytest.importorskip("torch")

HF = os.environ.get("KYOJIN_HF_TRANSFORMERS", "")

# (T, [(start, grid_thw)], merge) -> HF pos [3, T] and delta, frozen from transformers 5.24 Qwen3VLModel.get_rope_index
GOLD = {
    "text": (7, [], [[0, 1, 2, 3, 4, 5, 6]] * 3, 0),
    "one": (13, [(3, (1, 4, 6))],
            [[0, 1, 2, 3, 3, 3, 3, 3, 3, 6, 7, 8, 9], [0, 1, 2, 3, 3, 3, 4, 4, 4, 6, 7, 8, 9], [0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7, 8, 9]], -3),
    "two": (19, [(2, (1, 6, 4)), (11, (1, 4, 4))],
            [[0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 7, 8, 8, 8, 8, 10, 11, 12, 13], [0, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 8, 9, 9, 10, 11, 12, 13],
             [0, 1, 2, 3, 2, 3, 2, 3, 5, 6, 7, 8, 9, 8, 9, 10, 11, 12, 13]], -5),
}


def hf_rope_index():
    path = os.path.join(HF, "models", "qwen3_vl", "modeling_qwen3_vl.py")
    if not HF or not os.path.isfile(path):
        pytest.skip("KYOJIN_HF_TRANSFORMERS not set (a transformers package dir with models/qwen3_vl)")
    tree = ast.parse(open(path).read())
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in ("get_rope_index", "get_vision_position_ids")}
    for f in fns.values():
        f.decorator_list = []
        f.returns = None
        for a in f.args.args + f.args.kwonlyargs:
            a.annotation = None
    ns = {"torch": torch, "itertools": itertools}
    exec(compile(ast.Module(body=list(fns.values()), type_ignores=[]), path, "exec"), ns)

    def run(T, spans, merge):
        self = types.SimpleNamespace(config=types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=merge)))
        self.get_vision_position_ids = lambda *a, **k: ns["get_vision_position_ids"](self, *a, **k)
        tt = torch.zeros(1, T, dtype=torch.int)
        for s, (t, h, w) in spans:
            tt[0, s:s + t * h * w // merge ** 2] = 1
        grid = torch.tensor([g for _, g in spans], dtype=torch.long) if spans else None
        pos, d = ns["get_rope_index"](self, torch.zeros(1, T, dtype=torch.long), tt, image_grid_thw=grid)
        return pos[:, 0].numpy(), int(d.reshape(-1)[0])
    return run


@pytest.mark.parametrize("name", list(GOLD))
def test_rope_index_equals_the_frozen_hf_ids(name):
    T, spans, want, delta = GOLD[name]
    pos, d = M.rope_index(T, spans, 2)
    np.testing.assert_array_equal(pos, np.array(want))
    assert d == delta and pos.dtype == np.int64


def test_rope_index_equals_live_hf():
    hf = hf_rope_index()
    for name, (T, spans, want, delta) in GOLD.items():
        p, d = hf(T, spans, 2)
        np.testing.assert_array_equal(p, np.array(want))
        assert d == delta, name
    rng = np.random.default_rng(0)
    for _ in range(40):
        merge = int(rng.choice([1, 2]))
        spans, at = [], int(rng.integers(0, 4))
        for _ in range(int(rng.integers(0, 4))):
            g = (1, merge * int(rng.integers(1, 6)), merge * int(rng.integers(1, 6)))
            spans.append((at, g))
            at += g[1] * g[2] // merge ** 2 + int(rng.integers(1, 4))     # text between images (HF groups adjacent image rows)
        T = max(1, at + int(rng.integers(0, 3)))                          # HF needs one row at least
        p, d = hf(T, spans, merge)
        mine = M.rope_index(T, spans, merge)
        np.testing.assert_array_equal(mine[0], p)
        assert mine[1] == d


def test_prefix_delta_only_depends_on_the_prefix():
    T, spans, want, delta = GOLD["two"]
    pr = M.PromptRope(M.rope_index(T, spans, 2)[0])
    assert pr.delta_at(2) == 0 and pr.delta_at(0) == 0                       # before the first image: a text prompt's delta
    assert pr.delta_at(8) == M.rope_index(8, spans[:1], 2)[1] == -3          # after the first image == the prompt cut there
    assert pr.delta_at(T) == delta
    c = pr.chunk(5, 9)
    np.testing.assert_array_equal(c.pos, np.array(want)[:, 5:9])
    assert c.delta == pr.delta_at(9)
    with pytest.raises(ValueError):
        M.rope_index(5, [(3, (1, 4, 6))], 2)                                  # 6 rows from 3 do not fit 5


def test_text_rows_and_feed():
    p = torch.arange(4, 8)
    r = M.text_rows(p, -3)
    assert r.shape == (3, 4) and r.stride(0) == 0 and r[2].tolist() == [1, 2, 3, 4]
    n = M.text_rows(np.arange(3), 2)
    assert n.shape == (3, 3) and n[1].tolist() == [2, 3, 4]
    g1 = types.SimpleNamespace(inputs=("tokens", "pos"))
    g3 = types.SimpleNamespace(inputs=("tokens", "pos", "rope_pos"))
    assert M.feed(g1, p, 5, None, None) == {} and not M.wants_rope(g1)
    assert M.feed(g3, p, 1, None, None)["rope_pos"][0].tolist() == [5, 6, 7, 8]
    rows = M.RopeRows(np.zeros((3, 4), np.int64), -2)
    assert M.feed(g3, p, 0, rows, torch.as_tensor)["rope_pos"].shape == (3, 4)
    with pytest.raises(ValueError, match="cover 4 rows"):
        M.feed(g3, torch.arange(3), 0, rows, torch.as_tensor)


# ---------------------------------------------------------------------------------------------------- runners + engine
VOC, D, TID = 64, 16, 63


class RopeTiny:
    """a 1-layer model whose output depends on rope_pos (3 sections) and on token order (causal attention over rotated keys)"""
    name = "tiny"

    def embed(self, ids, *, norm_eps, table, norm=None):
        return table[ids]

    def linear(self, x, *, weight, bias=None):
        return x @ weight.T

    def rope_heads(self, x, pos, *, dims, base, head_dim=None, mode=None):
        assert pos.ndim == 2 and pos.shape[0] == 3, "rope_pos must be [3, n]"
        sec = D // 2 // 3
        f = base ** (-torch.arange(D // 2, dtype=torch.float32) / (D // 2))
        axis = torch.clamp(torch.arange(D // 2) // max(sec, 1), max=2)
        ang = pos[axis].T.float() * f                                         # [n, D/2]: each frequency reads its section's axis
        c, s = torch.cos(ang), torch.sin(ang)
        a, b = x[:, : D // 2], x[:, D // 2:]
        return torch.cat([a * c - b * s, a * s + b * c], -1)

    def attn_gqa(self, q, k, v, pos, *, n_head, n_kv, head_dim, window, sinks=None, state):
        state["k"] = torch.cat([state.get("k", torch.zeros(0, D)), k])
        state["v"] = torch.cat([state.get("v", torch.zeros(0, D)), v])
        s = q @ state["k"].T / D ** 0.5
        mask = torch.arange(state["k"].shape[0])[None, :] > pos[:, None]          # the causal mask stays on the 1-D sequence pos
        return torch.softmax(s.masked_fill(mask, float("-inf")), -1) @ state["v"]

    def lm_head(self, x, *, vocab, softcap, weight):
        return x @ weight[:vocab].T


def rope_graph(with_rope=True):
    from kyojin_core.graph import Graph, Node
    rp = "rope_pos" if with_rope else "pos"
    nodes = [Node("embed", "embed", ("tokens",), ("h",), {"norm_eps": 0.0}, {"table": "emb"}),
             Node("l0.q", "linear", ("h",), ("q",), {}, {"weight": "wq"}),
             Node("l0.k", "linear", ("h",), ("k",), {}, {"weight": "wk"}),
             Node("l0.v", "linear", ("h",), ("v",), {}, {"weight": "wv"}),
             Node("l0.qr", "rope_heads", ("q", rp), ("qr",), {"dims": D, "base": 100.0}, {}),
             Node("l0.kr", "rope_heads", ("k", rp), ("kr",), {"dims": D, "base": 100.0}, {}),
             Node("l0.att", "attn_gqa", ("qr", "kr", "v", "pos"), ("a",), {"n_head": 1, "n_kv": 1, "head_dim": D, "window": 0}, {}, "kv"),
             Node("head", "lm_head", ("a",), ("logits",), {"vocab": VOC, "softcap": 0}, {"weight": "wh"})]
    return Graph("rope_tiny", {}, ("tokens", "pos", "rope_pos") if with_rope else ("tokens", "pos"), ("logits",), nodes, {"kv": {"kind": "kv"}})


def W():
    g = torch.Generator().manual_seed(1)
    return {n: torch.randn(*s, generator=g) for n, s in dict(emb=(VOC, D), wq=(D, D), wk=(D, D), wv=(D, D), wh=(VOC, D)).items()}


def runner(w):
    from kyojin_core.engine.graph_runner import GraphRunner as TorchGraphRunner
    from kyojin_core.graph import Executor
    return TorchGraphRunner(Executor(rope_graph(), RopeTiny(), w.get, lambda slot, spec: {}))


def ref_logits(w, toks, pos3):
    from kyojin_core.graph import Executor
    ex = Executor(rope_graph(), RopeTiny(), w.get, lambda slot, spec: {})
    ex.state = {"kv": {}}
    return ex.run(tokens=torch.tensor(toks), pos=torch.arange(len(toks)), rope_pos=torch.as_tensor(pos3), head_rows="all")["logits"]


def test_runner_feeds_rows_then_delta_and_snapshots_keep_it():
    w = W()
    T, spans, want, delta = GOLD["one"]
    toks = list(np.random.default_rng(0).integers(1, 60, T))
    pr = M.PromptRope(M.rope_index(T, spans, 2)[0])
    r = runner(w)
    c = r.make_cache()
    for a in range(0, T, 5):
        out = r.prefill_chunk(c, toks[a:a + 5], positions=pr.chunk(a, min(T, a + 5)))
    assert c.rope_delta == delta == -3
    nxt = [7, 9]
    full = ref_logits(w, toks + nxt, np.concatenate([pr.pos, np.arange(T, T + 2)[None].repeat(3, 0) + delta], 1))
    torch.testing.assert_close(out[-1], full[T - 1], atol=1e-5, rtol=1e-5)
    snap = r.snapshot(c)
    c2 = r.restore(snap)
    assert c2.rope_delta == delta and r.fork(c).rope_delta == delta
    step = r.step([c2], torch.tensor([nxt[0]]))                               # decode row: pos + delta on 3 axes
    torch.testing.assert_close(step[0], full[T], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(r.prefill_chunk(c2, [nxt[1]])[-1], full[T + 1], atol=1e-5, rtol=1e-5)


def test_snapshot_before_the_image_continues_a_text_request():
    w = W()
    T, spans, _, _ = GOLD["one"]
    toks = list(np.random.default_rng(1).integers(1, 60, T))
    pr = M.PromptRope(M.rope_index(T, spans, 2)[0])
    r = runner(w)
    c = r.make_cache()
    r.prefill_chunk(c, toks[:3], positions=pr.chunk(0, 3))                   # the cut before the image
    snap = r.snapshot(c)
    assert snap.rope_delta == 0
    text = toks[:3] + [11, 12, 13]
    got = r.prefill_chunk(r.restore(snap), [11, 12, 13])
    ref = r.prefill_chunk(r.make_cache(), text)
    torch.testing.assert_close(got, ref)


def test_text_only_on_a_rope_graph_equals_1d_positions():
    """the trunk invariant seen from the plumbing: text rows get pos on 3 equal axes, i.e. a graph reading 1-D pos gives the same output"""
    from kyojin_core.engine.graph_runner import GraphRunner as TorchGraphRunner
    from kyojin_core.graph import Executor
    w = W()
    toks = [3, 5, 8, 13, 21, 34]
    a = runner(w).prefill_chunk(runner(w).make_cache(), toks)
    one = TorchGraphRunner(Executor(rope_graph(False), type("B", (RopeTiny,), {"rope_heads": lambda self, x, pos, **k: RopeTiny.rope_heads(self, x, pos[None].expand(3, -1), **k)})(),
                                    w.get, lambda slot, spec: {}))
    torch.testing.assert_close(a, one.prefill_chunk(one.make_cache(), toks), atol=0, rtol=0)


def test_wire_runner_feeds_the_same(tmp_path):
    from kyojin_core.add.wire import GraphRunner
    from kyojin_core.engine.graph_runner import GraphRunner as Runner
    from kyojin_core.graph import Executor
    w = W()
    T, spans, _, delta = GOLD["two"]
    toks = list(np.random.default_rng(2).integers(1, 60, T))
    pr = M.PromptRope(M.rope_index(T, spans, 2)[0])
    r = GraphRunner.__new__(GraphRunner)
    Runner.__init__(r, Executor(rope_graph(), RopeTiny(), w.get, lambda slot, spec: {}), to_dev=lambda xs: torch.as_tensor(np.asarray(xs)), output="logits")
    r.to_np = lambda t: t.detach().float().numpy()
    c = r.make_cache()
    for a in range(0, T, 4):
        out = r.prefill_chunk(c, toks[a:a + 4], positions=pr.chunk(a, min(T, a + 4)))
    assert c.rope_delta == delta and r.fork(c).rope_delta == delta
    full = ref_logits(w, toks, pr.pos)
    np.testing.assert_allclose(out[-1], full[-1].numpy(), atol=1e-5)
