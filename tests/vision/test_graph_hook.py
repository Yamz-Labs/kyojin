"""WS-V0 step 3: the ONE image hook of the common prefill (vision/graph_hook.py) on a real graph Executor, CPU. A 2-layer graph named like
the builders ("embed", "l<i>.*", "final_norm"), the toy tower with DeepStack on layers 0 and 1. Gate: logits of an image prompt prefilled in
chunks that cut the spans (TorchGraphRunner and add.wire.GraphRunner, the MLX / CPU runner) == one reference run whose embed / layer-output
patches are built by hand (image rows replace the embeddings, DeepStack rows are added after layers 0 and 1). The embedding table and
any --ablation patch survive; a text chunk runs untouched; the fused Inkling ROCm runner refuses by name."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core import vision as V                                   # noqa: E402
from kyojin_core.engine.graph_runner import GraphRunner as TorchGraphRunner        # noqa: E402
from kyojin_core.graph import Executor, Graph, Node                    # noqa: E402
from kyojin_core.vision import graph_hook as GH                        # noqa: E402

VOC, D, H, HD, TID = 64, 32, 4, 8, 63


class Tiny:
    name = "tiny"

    def embed(self, ids, *, norm_eps, table, norm=None):
        return table[ids]

    def linear(self, x, *, weight, bias=None):
        return x @ weight.T

    def rmsnorm(self, x, *, eps, weight=None):
        y = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)
        return y * weight if weight is not None else y

    def add(self, a, b, *, scale=None):
        return a + b

    def attn_gqa(self, q, k, v, pos, *, n_head, n_kv, head_dim, window, sinks=None, state):
        T = q.shape[0]
        state["k"] = torch.cat([state.get("k", torch.zeros(0, D)), k])
        state["v"] = torch.cat([state.get("v", torch.zeros(0, D)), v])
        K, Vv = state["k"].reshape(-1, n_kv, head_dim), state["v"].reshape(-1, n_kv, head_dim)
        s = torch.einsum("thd,nhd->htn", q.reshape(T, n_head, head_dim), K) / head_dim ** 0.5
        mask = torch.arange(K.shape[0])[None, :] > pos[:, None]
        return torch.einsum("htn,nhd->thd", torch.softmax(s.masked_fill(mask[None], float("-inf")), -1), Vv).reshape(T, -1)

    def lm_head(self, x, *, vocab, softcap, weight):
        return x @ weight[:vocab].T


def graph():
    nodes, h = [Node("embed", "embed", ("tokens",), ("h",), {"norm_eps": 0.0}, {"table": "emb"})], "h"
    for i in range(2):
        t = f"l{i}"
        nodes += [Node(f"{t}.an", "rmsnorm", (h,), (f"{t}.x",), {"eps": 1e-6}, {}),
                  Node(f"{t}.q", "linear", (f"{t}.x",), (f"{t}.q",), {}, {"weight": f"q{i}"}),
                  Node(f"{t}.k", "linear", (f"{t}.x",), (f"{t}.k",), {}, {"weight": f"k{i}"}),
                  Node(f"{t}.v", "linear", (f"{t}.x",), (f"{t}.v",), {}, {"weight": f"v{i}"}),
                  Node(f"{t}.att", "attn_gqa", (f"{t}.q", f"{t}.k", f"{t}.v", "pos"), (f"{t}.a",), {"n_head": H, "n_kv": H, "head_dim": HD, "window": 0}, {}, f"kv{i}"),
                  Node(f"{t}.o", "linear", (f"{t}.a",), (f"{t}.y",), {}, {"weight": f"o{i}"}),
                  Node(f"{t}.res", "add", (h, f"{t}.y"), (f"{t}.h",), {}, {})]
        h = f"{t}.h"
    nodes += [Node("final_norm", "rmsnorm", (h,), ("hn",), {"eps": 1e-6}, {}),
              Node("head", "lm_head", ("hn",), ("logits",), {"vocab": VOC, "softcap": 0}, {"weight": "wh"})]
    return Graph("tiny2", {}, ("tokens", "pos"), ("logits",), nodes, {"kv0": {"kind": "kv"}, "kv1": {"kind": "kv"}})


def weights():
    g = torch.Generator().manual_seed(0)
    shapes = {"emb": (VOC, D), "wh": (VOC, D), **{f"{p}{i}": (D, D) for p in "qkvo" for i in range(2)}}
    return {n: torch.randn(*s, generator=g) * 0.3 for n, s in shapes.items()}


def executor(W):
    return Executor(graph(), Tiny(), W.get, lambda slot, spec: {})


@pytest.fixture
def prompt(tmp_path):
    cfg = {"image_token_id": TID, "vision_config": {"model_type": "kyojin_toy", "out_hidden_size": D, "patch_size": 2, "spatial_merge_size": 2,
                                                    "temporal_patch_size": 2, "deepstack_visual_indexes": [0, 1]}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    v = V.load(str(tmp_path), "cpu", log=lambda *a: None)
    rng = np.random.default_rng(3)
    a, b = v.plan(rng.integers(0, 256, (8, 12, 3), dtype=np.uint8)), v.plan(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8))
    toks = [5, 9, TID, 11, 12, TID, 7, 8]
    ids, spans = v.expand(toks, [a, b])
    return v, v.real_ids(ids), spans


def reference(W, real, spans):
    """one run, patches built by hand: no graph_hook, no overlay helper"""
    ex = executor(W)
    emb = W["emb"][torch.tensor(real)].clone()
    ds = {0: torch.zeros(len(real), D), 1: torch.zeros(len(real), D)}
    for s in spans:
        o = s.vision.tower.encode(s.plan.prepared)
        emb[s.start:s.end] = torch.from_numpy(o.rows)
        for k, L in enumerate(o.deepstack_layers):
            ds[L][s.start:s.end] += torch.from_numpy(o.deepstack[k])
    ex.patch = {"embed": lambda out: emb.clone(), "l0.res": lambda out: out + ds[0], "l1.res": lambda out: out + ds[1]}
    ex.state = {"kv0": {}, "kv1": {}}
    return ex.run(tokens=torch.tensor(real), pos=torch.arange(len(real)), head_rows="all")["logits"]


def test_layer_outputs_from_the_graph():
    assert GH.layer_outputs(graph()) == {0: "l0.res", 1: "l1.res"}


@pytest.mark.parametrize("chunk", [3, 5, 100])
def test_chunked_image_prefill_equals_the_reference(prompt, chunk):
    v, real, spans = prompt
    W = weights()
    table = W["emb"].clone()
    ref = reference(W, real, spans)
    r = TorchGraphRunner(executor(W))
    c = r.make_cache()
    for a in range(0, len(real), chunk):
        out = r.prefill_chunk(c, real[a:a + chunk], vl=(spans, a))
        torch.testing.assert_close(out[-1], ref[min(len(real), a + chunk) - 1], atol=1e-5, rtol=1e-5)
    assert torch.equal(W["emb"], table) and r.ex.patch == {}                       # table untouched, no patch left behind
    assert v.stats["encodes"] == 2 and v.tower.released >= 1                         # encoded once each, transient tower memory released per chunk
    plain = r.prefill_chunk(r.make_cache(), real)                                    # the same ids without vl: the placeholder embeddings
    assert not torch.allclose(plain[-1], ref[-1], atol=1e-3)


def test_wire_graph_runner_takes_the_same_hook(prompt):
    from kyojin_core.add.wire import GraphRunner
    from kyojin_core.engine.graph_runner import GraphRunner as Runner
    v, real, spans = prompt
    W = weights()
    ref = reference(W, real, spans)
    r = GraphRunner.__new__(GraphRunner)
    Runner.__init__(r, executor(W), to_dev=lambda xs: torch.tensor(xs), output="logits")
    r.to_np = lambda t: t.detach().float().numpy()
    c = r.make_cache()
    for a in range(0, len(real), 4):
        out = r.prefill_chunk(c, real[a:a + 4], vl=(spans, a))
    np.testing.assert_allclose(out[-1], ref[-1].numpy(), atol=1e-5)


def test_ablation_patch_composes_and_survives(prompt):
    v, real, spans = prompt
    W = weights()
    ex = executor(W)
    seen = []
    abl = {"l0.res": lambda out: (seen.append(1), out)[1]}
    ex.patch = dict(abl)
    r = TorchGraphRunner(ex)
    r.prefill_chunk(r.make_cache(), real, vl=(spans, 0))
    assert seen == [1] and ex.patch == abl


def test_text_chunk_is_untouched_and_encodes_nothing(prompt):
    v, real, spans = prompt
    ex = executor(weights())
    with GH.applied(ex, (spans, 0), 2) as on:                                       # positions 0-1: text only
        assert on is False and ex.patch == {}
    assert v.stats["encodes"] == 0


def test_graph_without_the_needed_nodes(prompt):
    v, real, spans = prompt
    g = graph()
    g.nodes[-2] = Node("norm_x", "rmsnorm", g.nodes[-2].ins, g.nodes[-2].outs, {"eps": 1e-6}, {})   # no final norm: layer 1 has no output node
    with pytest.raises(V.VisionError, match="DeepStack layers \\[1\\]"):
        GH.patches(g, spans, 0)
    g.nodes[0] = Node("emb", "embed", ("tokens",), ("h",), {"norm_eps": 0.0}, {"table": "emb"})
    with pytest.raises(V.VisionError, match="no 'embed' node"):
        GH.patches(g, spans, 0)
