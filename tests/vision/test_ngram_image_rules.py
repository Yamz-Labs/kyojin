"""The image rule of every n-gram block (graph.spec.ImageRule), checked on the REAL graphs of the packs that take images, CPU only.
data/image_graphs.json: per pack the builder config and the tensor names its graph reads (pack headers; a table read into the config is cut to its
head). The reference rule of `engram_qk` (official inference/engram.py = mlx-vlm NgramHashState): image rows are muted and look-back stops at an
image token, so no n-gram spans it."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from kyojin_core.engine.ngram_hash import engram_compute_ids
from kyojin_core.engine.state_kinds import QkEngram
from kyojin_core.ext.mlx import engram_rows as ER
from kyojin_core.graph import builders
from kyojin_core.graph.engram_block import QkEngramState
from kyojin_core.graph.spec import CATALOG, ImageRule
from kyojin_core.vision.graph_hook import ngram_wraps

PACKS = json.load(open(os.path.join(os.path.dirname(__file__), "data", "image_graphs.json")))
# pack -> (its n-gram blocks, the nodes the image hook mutes)
NGRAM = {"ds41": ({"engram_qk"}, {"l1.engram", "l14.engram"}),
         "hy41_flash": ({"engram"}, {"l1.engram", "l11.engram", "l21.engram", "l31.engram"}),
         "qwen38_flash_next": ({"ple_ngram"}, set()),
         "qwen38_27b": (set(), set()), "muse_glimmer": (set(), set()), "nano": (set(), set())}
RULES = {"engram": ImageRule(mute=True, cut=False), "engram_qk": ImageRule(mute=True, cut=True),
         "ple_ngram": ImageRule(mute=False, cut=False), "engram_lookup": ImageRule(mute=True, cut=False)}
IMG = 129264
# 4 text rows, an image of 6 rows, 6 text rows, a second image of 2 rows, 4 text rows
PROMPT = [5, 900, 1200, 77] + [IMG] * 6 + [128, 3001, 42, 9100, 17, 650] + [IMG] * 2 + [8, 9, 10, 11]


@pytest.fixture(scope="module")
def graphs():
    return {k: builders.build(dict(v["config"]), set(v["names"])) for k, v in PACKS.items()}


def test_every_ngram_block_of_the_catalog_declares_its_rule():
    hashing = {n for n, b in CATALOG.items() if b.stateful in ("ngram", "ple") or "ngram" in n or "engram" in n}
    assert {n: b.image for n, b in CATALOG.items() if b.image} == RULES and hashing == set(RULES)


@pytest.mark.parametrize("pack", sorted(NGRAM))
def test_real_graph_mutes_what_its_blocks_declare(graphs, pack):
    g, (blocks, muted) = graphs[pack], NGRAM[pack]
    reads_ids = [n for n in g.nodes if "tokens" in n.ins and n.block != "embed"]       # whatever its name: a block fed token ids needs a rule
    assert all(CATALOG[n.block].image for n in reads_ids), [n.block for n in reads_ids]
    assert {n.block for n in reads_ids} == blocks
    assert set(ngram_wraps(SimpleNamespace(g=g), [SimpleNamespace(start=2, end=9)], 0, 16)) == muted


@pytest.mark.parametrize("pack", ["ds41", "hy41_flash"])
def test_muted_nodes_keep_their_input_on_image_rows_only(graphs, pack):
    spans = [SimpleNamespace(start=2, end=5), SimpleNamespace(start=7, end=9)]
    x = np.arange(12 * 2, dtype=np.float32).reshape(12, 2)
    for wrap in ngram_wraps(SimpleNamespace(g=graphs[pack]), spans, 0, 12).values():
        y = wrap(lambda x, tokens: x + 100, [x.copy(), None], {})
        image = np.isin(np.arange(12), [2, 3, 4, 7, 8])
        assert np.array_equal(y[image], x[image]) and np.array_equal(y[~image], x[~image] + 100)


# ---------------------------------------------------------------------------------------------------------------- look-back, engram_qk
class _State(QkEngramState):
    def rows_module(self):
        return ER


def token_map(spec):
    m = np.arange(129280) % spec["compressed_vocab_size"]
    assert m.max() + 1 == spec["compressed_vocab_size"]
    return m


def state_of(graph, node_id="l1.engram"):
    node = next(n for n in graph.nodes if n.id == node_id)
    return _State(graph.states[node.state]), int(node.params["layer"])


def reference_rows(st, tm, ids):
    """the official rule, position by position: an image token (or the start) ends the look-back, the pad id is read from there on"""
    rm, rows = st._new_map(tm), []
    for pos in range(len(ids)):
        window, dead = [], False
        for s in range(rm.spec.max_ngram_size):
            dead = dead or pos - s < 0 or ids[pos - s] == IMG
            window.append(rm.pad if dead else int(tm[ids[pos - s]]))
        per_layer = []
        for layer in range(len(rm.spec.layer_ids)):
            rolling, cols = window[0] * int(rm.mult[layer, 0]), []
            for n in range(1, rm.spec.max_ngram_size):
                rolling ^= window[n] * int(rm.mult[layer, n])
                cols += [rolling % int(p) for p in rm.primes[layer, n - 1]]
            per_layer.append(np.array(cols) + rm.offsets[layer])
        rows.append(per_layer)
    return np.array(rows)


def test_real_graph_look_back_stops_at_an_image(graphs):
    st, _ = state_of(graphs["ds41"])
    tm = token_map(st.spec["engram"])
    want = reference_rows(st, tm, PROMPT)
    got = st.row_ids(PROMPT, tm)
    assert np.array_equal(got, want)                                                 # every row, both Engram layers
    unaware = ER.RowMap(st.rowmap.spec, tm)(PROMPT)                                  # the placeholder hashed like text
    wrong = (unaware[10:13] != want[10:13]).sum(axis=(1, 2))                         # the 3 text rows after the first image
    assert (wrong > 0).all() and np.array_equal(unaware[13:16], want[13:16])


@pytest.mark.parametrize("cut", range(1, len(PROMPT)))
def test_every_way_of_reading_the_prompt_gives_the_same_rows(graphs, cut):
    st, layer = state_of(graphs["ds41"], "l14.engram")
    tm = token_map(st.spec["engram"])
    want = reference_rows(st, tm, PROMPT)
    a, b = PROMPT[:cut], PROMPT[cut:]
    st.prepare(a, tm)                                                                # the read-ahead of a pass: prepared, then peeked
    peeked = st.peek(b, tm)
    assert np.array_equal(np.concatenate([st.row_ids(a, tm), peeked]), want)
    assert np.array_equal(st.row_ids(b, tm), want[cut:])
    QkEngram().cut(st, cut)                                                          # a rewind, then the tail again
    assert np.array_equal(st.row_ids(b, tm), want[cut:])
    col = st.spec["engram"]["layer_ids"].index(layer)
    assert np.array_equal(st.reader(PROMPT, tm, layer)(cut, len(PROMPT)), want[cut:, col])      # the warm-up reader


def test_text_prompts_are_bit_identical(graphs):
    st, _ = state_of(graphs["ds41"])
    tm = token_map(st.spec["engram"])
    text = [t for t in PROMPT if t != IMG]
    got = st.row_ids(text, tm)
    assert np.array_equal(got, ER.RowMap(st.rowmap.spec, tm)(text))


def test_a_look_back_without_cut_reads_the_image_id(graphs):
    """`engram`: cut=False, its hash keeps reading the placeholder of an image like any id"""
    hp = next(n for n in graphs["hy41_flash"].nodes if n.block == "engram").params
    img = PACKS["hy41_flash"]["config"]["image_token_id"]
    kw = {k: hp[k] for k in ("ngram", "heads", "mult", "primes", "offs", "token_map", "pad_id")}
    a, _ = engram_compute_ids([5, 6, img, img, 7, 8], {}, **kw)
    b, _ = engram_compute_ids([5, 6, 42, 42, 7, 8], {}, **kw)
    assert not CATALOG["engram"].image.cut and (a[4] != b[4]).any() and np.array_equal(a[:2], b[:2])


def test_look_back_equals_mlx_vlm(graphs, mlx_cpu):
    RE = pytest.importorskip("mlx_vlm.models.deepseek_v41.engram")
    import mlx.core as mx
    from mlx_vlm.models.deepseek_v41.config import ModelConfig
    st, _ = state_of(graphs["ds41"])
    tm = token_map(st.spec["engram"])
    mc = ModelConfig.from_dict(dict(PACKS["ds41"]["config"]))
    ref = RE.NgramHashState(mc, RE.EngramLayout.from_config(mc), token_map=tm.tolist())
    ids = mx.array([PROMPT])
    want = np.array(ref(ids, 0, SimpleNamespace(engram=None), ids != IMG))[0]
    assert np.array_equal(st.row_ids(PROMPT, tm), want)


def test_engram_qk_block_in_the_executor_on_an_image_prompt(graphs, mlx_cpu):
    """the real node of the graph, its MLX block and state, the hook's wrap: image rows keep their input and the table is asked for the rows of the
    reference rule (a small stand-in table and weights)"""
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_engram import QkEngramState as Served
    from kyojin_core.graph.exec import Executor
    from kyojin_core.graph.spec import Graph

    real = graphs["ds41"]
    node = next(n for n in real.nodes if n.id == "l1.engram")
    spec, layer = real.states[node.state], int(node.params["layer"])
    T, hc, D, hd, cols = len(PROMPT), 4, 8, 4, 24
    asked = []

    def read_rows(ids):
        asked.append(np.array(ids))
        return mx.array(((ids[:, :, None] + np.arange(hd)) % 97 / 97.0).astype(np.float32))

    table = SimpleNamespace(token_map=token_map(spec["engram"]), group=[], layer_id=layer, read_rows=read_rows)
    w = {"q": mx.ones((hc, D)), "k": mx.ones((hc, D)), "kv": mx.random.normal((hc * D + D, cols * hd)), "table": table}
    g = Graph("one_node", {}, (node.ins[0], "tokens"), node.outs, [node], {node.state: spec})
    ex = Executor(g, MLXBackend(), {name: w[role] for role, name in node.weights.items()}.get, lambda slot, s: Served(s))
    x = mx.random.normal((T, hc, D))
    ex.around = ngram_wraps(ex, [SimpleNamespace(start=4, end=10), SimpleNamespace(start=16, end=18)], 0, T)
    y = np.array(ex.run(**{node.ins[0]: x, "tokens": mx.array(PROMPT)})[node.outs[0]])
    image = np.array(PROMPT) == IMG
    assert np.array_equal(y[image], np.array(x)[image]) and (np.abs(y - np.array(x))[~image].max(axis=(1, 2)) > 0).all()
    st, _ = state_of(real)
    col = spec["engram"]["layer_ids"].index(layer)
    assert len(asked) == 1 and np.array_equal(asked[0], reference_rows(st, table.token_map, PROMPT)[:, col])
