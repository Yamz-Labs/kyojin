"""CPU unit tests for MLX prefill-taps cleanup/tail-slicing, Executor span fusion with capture,
Hy4 MTP clamp indexing, MlxEngine.warmup() for non-_c_draft drafters, and Hy4 engram prefetch."""
from __future__ import annotations

from kyojin_core.engine.state_iface import DraftHeadIface
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_ngram_engram import NgramEngramBlocks
from kyojin_core.backends.mlx_stepper import Stepper
from kyojin_core.graph.builders.mla_moe import build_mla_moe_mtp
from kyojin_core.graph.exec import Executor
from kyojin_core.graph.spec import Graph, Node
from kyojin_core.engine.request import Handle, Session
from kyojin_core.server.api import Sampling
from kyojin_core.server.mlx_engine import MlxEngine
from kyojin_core.server.mlx_lone import _Solo


class _TinyStreamBackend:
    """Minimal pure-MLX CPU backend producing deterministic 3D [T, S, D] and 2D [T, D] activations."""

    def __init__(self, *, vocab=16, streams=4, dim=8, ced_cap: int | None = None):
        self.vocab = vocab
        self.streams = streams
        self.dim = dim
        self.ced_cap = ced_cap
        self.capture_seen: list[set] = []

    def embed(self, tokens, *, norm_eps=0.0, table):
        return mx.take(table, tokens, axis=0)

    def expand_streams(self, x, *, hc):
        # Distinct values per stream so mean(1) is non-trivial
        s = mx.arange(1, hc + 1, dtype=x.dtype).reshape(1, hc, 1)
        return x[:, None, :] * s

    def add(self, a, b, *, scale=None):
        n = min(int(a.shape[0]), int(b.shape[0]))
        y = a[-n:] + b[-n:]
        if self.ced_cap is not None and int(y.shape[0]) > self.ced_cap:
            y = y[-self.ced_cap:]
        return y if scale is None else y * float(scale)

    def lm_head(self, x, *, vocab, softcap=0.0, weight):
        h = x.mean(1) if x.ndim == 3 else x
        return h.astype(mx.float32) @ weight.astype(mx.float32).T


def _tiny_stream_graph(hc=4, vocab=16):
    nodes = [
        Node("emb", "embed", ("tokens",), ("e",), {"norm_eps": 0.0}, {"table": "emb"}),
        Node("exp", "expand_streams", ("e",), ("s0",), {"hc": hc}, {}),
        Node("l0", "add", ("s0", "s0"), ("l0.out",), {}, {}),
        Node("l1", "add", ("l0.out", "s0"), ("l1.out",), {"scale": 0.5}, {}),
        Node("head", "lm_head", ("l1.out",), ("logits",), {"vocab": vocab, "softcap": 0.0}, {"weight": "head"}),
    ]
    return Graph("tiny_stream", {}, ("tokens", "pos"), ("logits",), nodes, {})


def _tiny_weights(vocab=16, dim=8, seed=0):
    rng = np.random.default_rng(seed)
    w = {
        "emb": mx.array(rng.standard_normal((vocab, dim)).astype(np.float16)),
        "head": mx.array(rng.standard_normal((vocab, dim)).astype(np.float16)),
    }
    return lambda name: w[name]


def test_cap_vals_cleared_after_run_and_on_error():
    g = _tiny_stream_graph()
    be = _TinyStreamBackend()
    ex = Executor(g, be, _tiny_weights())
    st = Stepper(ex, chunk=8, compile=False, aux=("l0.out", "l1.out"))

    ids = list(range(12))
    st.prefill(ids)
    assert st.cap_vals == {}

    st.step([1, 2], rows="all")
    assert st.cap_vals == {}

    # Force an error AFTER l0.out and l1.out are captured (at lm_head)
    def boom(*a, **kw):
        raise RuntimeError("injected lm_head failure")

    be.lm_head = boom
    with pytest.raises(RuntimeError, match="injected"):
        st._run(mx.array([1, 2], dtype=mx.int32), mx.array([0, 1], dtype=mx.int32))
    assert st.cap_vals == {}

    # Error with tail_keep=0 must also restore ex.capture
    with pytest.raises(RuntimeError, match="injected"):
        st._run(mx.array([1, 2], dtype=mx.int32), mx.array([0, 1], dtype=mx.int32), tail_keep=0)
    assert st.cap_vals == {}
    assert ex.capture == {"l0.out", "l1.out"}


@pytest.mark.parametrize("chunk,tap_window", [
    (64, 16),   # single chunk, T > tap_window (DS4.1 8K chunk, 128 window)
    (16, 10),   # multi-chunk, tap_window < chunk (early chunks skip capture)
    (16, 24),   # multi-chunk, chunk < tap_window < T (spans 2 tail chunks)
    (16, 64),   # full window == T
    (16, 128),  # full window > T (Hy4/GLM/Inkling tap_window=cap)
])
def test_prefill_tail_slicing_matches_full_reduction(chunk, tap_window):
    g = _tiny_stream_graph()
    w = _tiny_weights(seed=7)
    ids = [i % 16 for i in range(64)]

    # Reference: no tap_window (full reduction on every chunk)
    st_ref = Stepper(Executor(g, _TinyStreamBackend(), w), chunk=chunk, compile=False, aux=("l0.out", "l1.out"))
    lg_ref = st_ref.prefill(ids)
    taps_ref = mx.concatenate(st_ref.aux_rows, axis=0)

    # Under test: tap_window set on Stepper
    ex = Executor(g, _TinyStreamBackend(), w)
    cap_sizes = []
    orig_run = ex.run

    def spy_run(**kw):
        cap_sizes.append(len(ex.capture))
        return orig_run(**kw)

    ex.run = spy_run
    st = Stepper(ex, chunk=chunk, compile=False, aux=("l0.out", "l1.out"))
    st.tap_window = tap_window
    lg = st.prefill(ids)

    assert st.cap_vals == {}
    mx.eval(lg, lg_ref, taps_ref)
    assert np.allclose(np.asarray(lg), np.asarray(lg_ref), atol=0.0, rtol=0.0)

    got = mx.concatenate(st.aux_rows, axis=0) if len(st.aux_rows) > 1 else st.aux_rows[0]
    exp_len = min(len(ids), tap_window)
    assert int(got.shape[0]) == exp_len
    if tap_window < len(ids):
        # Coalesced so aux_rows[-1] holds the full contiguous tail (MlxEngine._feed_prompt contract)
        assert len(st.aux_rows) == 1
    # Early chunks strictly before the tail window must have skipped capture completely
    n_chunks = (len(ids) + chunk - 1) // chunk
    expected_skipped = sum(1 for a in range(0, len(ids), chunk) if len(ids) - min(len(ids), a + chunk) >= tap_window)
    assert cap_sizes.count(0) == expected_skipped
    assert len(cap_sizes) == n_chunks

    mx.eval(got)
    ref_tail = taps_ref[-exp_len:]
    mx.eval(ref_tail)
    assert np.array_equal(np.asarray(got), np.asarray(ref_tail))


def test_prefill_ced_internal_truncation_keeps_last_chunk_tail():
    g = _tiny_stream_graph()
    w = _tiny_weights(seed=3)
    # CED trims l0.out / l1.out to 6 rows per chunk of 16
    be = _TinyStreamBackend(ced_cap=6)
    st = Stepper(Executor(g, be, w), chunk=16, compile=False, aux=("l1.out",))
    st.tap_window = 16
    st.prefill([i % 16 for i in range(32)])
    assert len(st.aux_rows) == 1
    assert int(st.aux_rows[0].shape[0]) == 6


@pytest.mark.parametrize("tap_window", [10, 24, 128])
def test_engine_feed_prompt_tap_tail_exact(tap_window):
    g = _tiny_stream_graph()
    w = _tiny_weights(seed=19)
    ids = [i % 16 for i in range(50)]

    # Reference full-chunk taps
    st_ref = Stepper(Executor(g, _TinyStreamBackend(), w), chunk=16, compile=False, aux=("l0.out", "l1.out"))
    st_ref.prefill(ids)
    full_taps = mx.concatenate(st_ref.aux_rows, axis=0)
    mx.eval(full_taps)

    # Engine _feed_prompt with Stepper.tap_window
    st = Stepper(Executor(g, _TinyStreamBackend(), w), chunk=16, compile=False, aux=("l0.out", "l1.out"))
    st.tap_window = tap_window
    eng = MlxEngine(lambda: st, ctx=128, chunk=16, log=lambda *a, **kw: None)
    eng.st = st
    eng.empty = st.snapshot()
    sess = Session(0, list(ids), 4, Sampling(), frozenset(), Handle(eng))
    eng._feed_prompt(_Solo(eng, sess), lambda: None)

    base, chunks, tot = eng._tap_tail_chunks()
    exp_len = min(len(ids), tap_window)
    assert tot == exp_len
    assert base + tot == len(ids)
    got = mx.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
    mx.eval(got)
    assert np.array_equal(np.asarray(got), np.asarray(full_taps[-exp_len:]))


def test_executor_prog_span_fusion_with_capture():
    fused_calls = []

    class _SpanBe:
        def embed(self, tokens, *, norm_eps=0.0, table):
            return mx.take(table, tokens, axis=0)

        def add(self, a, b, *, scale=None):
            return a + b

        def rmsnorm(self, x, *, eps=1e-5, weight, split=None, head_dim=None, scale=1.0, weight_offset=0.0):
            return x * weight

        def lm_head(self, x, *, vocab, softcap=0.0, weight):
            return x @ weight.T

        def fused_patterns(self):
            def _fuse(be, span, vals, weight, state):
                a, n = span.nodes
                fused_calls.append(a.id)
                h = vals[a.ins[0]] + vals[a.ins[1]]
                y = h * weight(n.weights["weight"])
                out = {a.outs[0]: h, n.outs[0]: y}
                return {o: out[o] for o in span.outs}

            return [("add_rms", ("add", "rmsnorm"), _fuse)]

    nodes = [
        Node("emb", "embed", ("tokens",), ("e",), {"norm_eps": 0.0}, {"table": "emb"}),
        Node("a0", "add", ("e", "e"), ("h0",), {}, {}),
        Node("n0", "rmsnorm", ("h0",), ("y0",), {"eps": 1e-5}, {"weight": "w0"}),
        Node("a1", "add", ("y0", "y0"), ("h1",), {}, {}),
        Node("n1", "rmsnorm", ("h1",), ("y1",), {"eps": 1e-5}, {"weight": "w1"}),
        Node("head", "lm_head", ("y1",), ("logits",), {"vocab": 8, "softcap": 0.0}, {"weight": "head"}),
    ]
    g = Graph("span_cap", {}, ("tokens", "pos"), ("logits",), nodes, {})
    rng = np.random.default_rng(11)
    weights = {
        "emb": mx.array(rng.standard_normal((8, 4)).astype(np.float32)),
        "w0": mx.array(rng.standard_normal((4,)).astype(np.float32)),
        "w1": mx.array(rng.standard_normal((4,)).astype(np.float32)),
        "head": mx.array(rng.standard_normal((8, 4)).astype(np.float32)),
    }
    ex = Executor(g, _SpanBe(), weights.__getitem__)
    assert ex._prog is not None
    toks = mx.array([0, 1, 2], dtype=mx.int32)
    pos = mx.array([0, 1, 2], dtype=mx.int32)

    # 1. Capturing non-span output ("e") keeps BOTH spans fused
    fused_calls.clear()
    ex.capture, ex.captured = {"e"}, {}
    out1 = ex.run(tokens=toks, pos=pos)["logits"]
    assert fused_calls == ["a0", "a1"]
    assert "e" in ex.captured

    # 2. Capturing span external output ("y1") keeps BOTH spans fused AND captures y1
    fused_calls.clear()
    ex.capture, ex.captured = {"y1"}, {}
    out2 = ex.run(tokens=toks, pos=pos)["logits"]
    assert fused_calls == ["a0", "a1"]
    assert "y1" in ex.captured
    mx.eval(out1, out2, ex.captured["y1"])
    assert np.allclose(np.asarray(out1), np.asarray(out2), atol=1e-6)

    # 3. Capturing strictly internal span output ("h0") falls back ONLY for span 0; span 1 stays fused
    fused_calls.clear()
    ex.capture, ex.captured = {"h0"}, {}
    out3 = ex.run(tokens=toks, pos=pos)["logits"]
    assert fused_calls == ["a1"]
    assert "h0" in ex.captured
    mx.eval(out3, ex.captured["h0"])
    assert np.allclose(np.asarray(out1), np.asarray(out3), atol=1e-6)


def _hy4_min_cfg(*, block_count=4, nextn=2, clamp=None):
    return {
        "block_count": block_count,
        "nextn_predict_layers": nextn,
        "attention.layer_norm_rms_epsilon": 1e-5,
        "attention.head_count": [4] * block_count,
        "attention.kv_lora_rank": 16,
        "rope.dimension_count": 8,
        "attention.key_length_mla": 16,
        "attention.value_length_mla": 16,
        "rope.freq_base": 10000.0,
        "attention.indexer.head_count": 2,
        "attention.indexer.key_length": 8,
        "attention.indexer.top_k": 4,
        "attention.indexer.kpool": 2,
        "attention.indexer.kpool_select_tail": True,
        "expert_used_count": 2,
        "expert_weights_norm": True,
        "expert_weights_scale": 1.0,
        "expert_count": 4,
        "swiglu_clamp_exp": clamp,
    }


@pytest.mark.parametrize("block_count,nextn,clamp,expected_act", [
    (4, 2, [1.0, 2.0, 7.5, 9.0], "swiglu_clamp@7.5"),  # n=2 -> clamp[2], NOT clamp[-1]
    (4, 1, [1.0, 2.0, 3.0, 6.25], "swiglu_clamp@6.25"),
    (4, 2, [1.0, 4.5], "swiglu_clamp@4.5"),            # len(clamp) <= n -> fallback clamp[-1]
    (4, 1, 5.0, "swiglu_clamp@5.0"),                   # scalar clamp
    (4, 1, None, "swiglu"),
    (4, 1, [], "swiglu"),
])
def test_hy4_mtp_clamp_indexing(block_count, nextn, clamp, expected_act):
    cfg = _hy4_min_cfg(block_count=block_count, nextn=nextn, clamp=clamp)
    g = build_mla_moe_mtp(cfg)
    exp_nodes = [nd for nd in g.nodes if nd.block == "moe_experts"]
    assert len(exp_nodes) == 1
    assert exp_nodes[0].params["act"] == expected_act


def test_mlx_engine_warmup_warms_non_c_draft_drafter():
    g = _tiny_stream_graph()
    st = Stepper(Executor(g, _TinyStreamBackend(), _tiny_weights()), chunk=8, compile=False, aux=("l1.out",), aux_mean=True)
    st.tap_window = 64

    events = []

    class _FakeHead(DraftHeadIface):
        dim = 8  # Note: no _c_draft attribute (like PackMTPHead / MlxBlockHead)

    class _FakeDrafter:
        name = "mtp"
        needs_taps = True

        def __init__(self):
            self.head = _FakeHead()
            self.ids = []

        def reset(self, ids):
            self.ids = list(ids)
            events.append(("reset", list(ids)))

        def feed(self, taps, pos0=None):
            events.append(("feed", tuple(int(d) for d in taps.shape), pos0))

        def push(self, toks):
            self.ids.extend(toks)
            events.append(("push", list(toks)))

        def propose(self, depth):
            events.append(("propose", depth, len(self.ids)))
            return [0] * depth

    dr = _FakeDrafter()
    st.drafter = dr
    st.spec_depth = 4

    eng = MlxEngine(lambda: st, ctx=64, chunk=8, warm_ids=[1, 2, 3, 4], log=lambda *a, **kw: None)
    eng.st = st
    eng.drafter = dr
    eng.spec_depth = 4
    eng.empty = st.snapshot()

    eng.warmup()

    assert events[0] == ("reset", [1, 2])
    assert events[1] == ("feed", (2, 8), 0)
    assert events[2][0] == "push" and len(events[2][1]) == 1
    assert events[3] == ("propose", 2, 3)
    assert events[4] == ("reset", [])
    assert dr.ids == []


def test_stepper_prefetch_hy4_engram_matches_rows_and_preserves_state():
    class _Hy4EngramBe(NgramEngramBlocks):
        def linear(self, x, *, weight):
            return x @ weight.T

        def embed(self, tokens, *, norm_eps=0.0, table):
            return mx.take(table, tokens, axis=0)

        def expand_streams(self, x, *, hc):
            return mx.broadcast_to(x[:, None, :], (int(x.shape[0]), hc, int(x.shape[1])))

        def lm_head(self, x, *, vocab, softcap=0.0, weight):
            return x.mean(1) @ weight.T

    vocab, D, hc, head_dim = 16, 4, 2, 4
    ngram, heads = 3, 2
    n_cols = (ngram - 1) * heads
    primes = [7, 11, 13, 17]
    offs = [0, 7, 18, 31]
    table_rows = 48
    token_map = list(range(vocab))
    params = {
        "ngram": ngram,
        "heads": heads,
        "hc": hc,
        "head_dim": head_dim,
        "mult": [3, 5, 7],
        "primes": primes,
        "offs": offs,
        "token_map": token_map,
        "pad_id": 0,
    }
    nodes = [
        Node("emb", "embed", ("tokens",), ("e",), {"norm_eps": 0.0}, {"table": "emb"}),
        Node("exp", "expand_streams", ("e",), ("x0",), {"hc": hc}, {}),
        Node(
            "l1.engram", "engram", ("x0", "tokens"), ("x1",), params,
            {r: f"e.{r}" for r in ("kv", "kv_b", "lookup_norm", "gate", "hc_scale", "pre_gamma")} | {"table": "ptbl"},
            state="ngram1",
        ),
        Node("head", "lm_head", ("x1",), ("logits",), {"vocab": vocab, "softcap": 0.0}, {"weight": "head"}),
    ]
    g = Graph("tiny_hy4_engram", {}, ("tokens", "pos"), ("logits",), nodes, {"ngram1": {"kind": "ngram", "n": ngram, "heads": heads}})

    rng = np.random.default_rng(42)
    table_data = rng.standard_normal((table_rows, head_dim)).astype(np.float32)

    class _MockSsdTable:
        def __init__(self, with_prefetch: bool):
            self.prefetched: list[np.ndarray] = []
            self.read_log: list[np.ndarray] = []
            self._with_prefetch = with_prefetch

        def rows(self, ids):
            arr = np.asarray(ids, dtype=np.int64)
            self.read_log.append(arr.copy())
            return mx.array(table_data[arr])

        def prefetch(self, ids):
            arr = np.asarray(ids, dtype=np.int64)
            if not any(np.array_equal(arr, p) for p in self.prefetched[len(self.read_log):]):       # still pending: one request (SsdRowTable.prefetch)
                self.prefetched.append(arr.copy())

    class _MockRamTable:
        def rows(self, ids):
            return mx.array(table_data[np.asarray(ids, dtype=np.int64)])

    base_w = {
        "emb": mx.array(rng.standard_normal((vocab, D)).astype(np.float32)),
        "head": mx.array(rng.standard_normal((vocab, D)).astype(np.float32)),
        "e.kv": mx.array(rng.standard_normal(((hc + 1) * D, n_cols * head_dim)).astype(np.float32)),
        "e.kv_b": mx.array(rng.standard_normal((hc + 1, D)).astype(np.float32)),
        "e.lookup_norm": mx.array(np.ones((n_cols, head_dim), dtype=np.float32)),
        "e.gate": mx.array(np.ones((hc, D), dtype=np.float32)),
        "e.hc_scale": mx.array(np.zeros((hc, 1), dtype=np.float32)),
        "e.pre_gamma": mx.array(np.ones((D,), dtype=np.float32)),
    }

    ssd_tbl = _MockSsdTable(with_prefetch=True)
    ram_tbl = _MockRamTable()

    st_ssd = Stepper(Executor(g, _Hy4EngramBe(), (base_w | {"ptbl": ssd_tbl}).__getitem__, lambda s, sp: {}), chunk=4, compile=False)
    st_ram = Stepper(Executor(g, _Hy4EngramBe(), (base_w | {"ptbl": ram_tbl}).__getitem__, lambda s, sp: {}), chunk=4, compile=False)

    prompt = [1, 3, 5, 7, 9, 2, 4]
    lg_ssd = st_ssd.prefill(prompt)
    lg_ram = st_ram.prefill(prompt)
    mx.eval(lg_ssd, lg_ram)
    assert np.allclose(np.asarray(lg_ssd), np.asarray(lg_ram), atol=1e-6)

    # Verify decode step also prefetches exact row ids before executing engram
    lg_ssd2 = st_ssd.step([6])
    lg_ram2 = st_ram.step([6])
    mx.eval(lg_ssd2, lg_ram2)
    assert np.allclose(np.asarray(lg_ssd2), np.asarray(lg_ram2), atol=1e-6)

    assert len(ssd_tbl.prefetched) == len(ssd_tbl.read_log) == 3  # 2 prefill chunks + 1 decode step
    for pf, rd in zip(ssd_tbl.prefetched, ssd_tbl.read_log):
        assert np.array_equal(pf, rd)
    assert st_ssd.ex.state["ngram1"]["toks"].tolist() == st_ram.ex.state["ngram1"]["toks"].tolist() == [4, 6]
