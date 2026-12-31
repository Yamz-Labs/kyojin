"""MLA-DSA inside compiled steps: the compiled decode / verify / batched round against the eager one, on synthetic weights through the real Stepper,
CompiledRounds and kv-disk. `python tests/mlx/test_m292_fixed_mla_dsa_compile.py` prints the eager / compiled timings."""
import time
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)

from kyojin_core.backends import mlx_batch_decode as BD  # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state_fixed  # noqa: E402
from kyojin_core.backends.mlx_mla_dsa import MlaDsaState  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.engine import kv_disk, kv_disk_adapters, state_kinds  # noqa: E402,F401
from kyojin_core.graph.exec import Executor  # noqa: E402
from kyojin_core.graph.spec import Graph, Node  # noqa: E402
from kyojin_core.server import mlx_meta  # noqa: E402
from kyojin_core.spec.state_iface import snapshot_states  # noqa: E402

V, D, QR, H, HD, G, GO, TOL = 64, 256, 128, 16, 512, 4, 128, 1e-3
ROUNDS = BD.ROUNDS


def config(ratios=(0, 1, 4, 4, 4), sources=(1, 2, 3), cand=2, topk=16):
    return {"compress_ratios": list(ratios), "kv_source_layer_ids": list(sources), "index_source_layer_ids": list(sources), "num_attention_heads": H,
            "head_dim": HD, "o_groups": G, "sliding_window": 32, "qk_rope_head_dim": 64, "rms_norm_eps": 1e-6, "compress_rope_theta": 10000.0,
            "rope_theta": 10000.0, "rope_scaling": None, "index_n_heads": 32, "index_head_dim": 128, "index_topk": topk,
            "candidate_source_layer_id": cand, "candidate_top_k_blocks": 6, "candidate_block_size": 8}


class Backend(MLXBackend):
    calls = 0                                            # Python runs of the attention block: a replayed program makes none

    def attn_mla_dsa(self, x, pos, **kw):
        type(self).calls += 1
        return super().attn_mla_dsa(x, pos, **kw)

    def embed(self, tok, *, table, **kw):
        return table[tok]

    def add(self, a, b):
        return a + b * 0.25

    def lm_head(self, x, *, weight, **kw):
        return x @ weight.T


class Model:
    def __init__(self, cfg=None, proj_dtype=np.float16):
        cfg = cfg or config()
        rng = np.random.default_rng(7)

        def f(*s, sc=0.04, t=np.float16):
            return mx.array((rng.standard_normal(s) * sc).astype(t))
        weights = {"emb": f(V, D, sc=0.3), "head": f(V, D, sc=0.2)}
        nodes = [Node("embed", "embed", ("tokens",), ("h0",), {"norm_eps": 0.0}, {"table": "emb"}, "", {})]
        states = {}
        for i, ratio in enumerate(cfg["compress_ratios"]):
            w = {"q_a": f(QR, D), "q_a_norm": mx.ones((QR,), dtype=mx.float16), "q_b": f(H * HD, QR, sc=0.02), "kv": f(HD, D),
                 "kv_a_norm": mx.ones((HD,), dtype=mx.float16), "sinks": f(H, sc=0.1, t=np.float32), "o_a": f(G, GO, H // G * HD, sc=0.004),
                 "o_b": f(D, G * GO, sc=0.02), "compressor_kv": f(HD, D, t=np.float32), "compressor_gate": f(HD, D, t=np.float32),
                 "compressor_norm": mx.ones((HD,), dtype=mx.float16), "indexer_k": f(128, HD), "indexer_k_norm": mx.ones((128,), dtype=mx.float16),
                 "indexer_proj": f(32, D, t=proj_dtype), "indexer_q_b": f(32 * 128, QR, sc=0.02)}
            weights.update({f"l{i}.{k}": v for k, v in w.items()})
            params = {"n_head": H, "head_dim": HD, "rope_dim": 64, "window": 32, "ratio": ratio, "eps": 1e-6}
            nodes += [Node(f"a{i}", "attn_mla_dsa", (f"h{i}", "pos"), (f"o{i}",), params, {k: f"l{i}.{k}" for k in w}, f"kv{i}", {}),
                      Node(f"r{i}", "add", (f"h{i}", f"o{i}"), (f"h{i + 1}",), {}, {}, "", {})]
            states[f"kv{i}"] = {"kind": "kv", "layer": i, "mla_dsa": cfg}
        nodes.append(Node("head", "lm_head", (f"h{len(states)}",), ("logits",), {"vocab": V, "softcap": 0.0}, {"weight": "head"}, "", {}))
        self.graph = Graph("dsa", {"vocab_size": V}, ("tokens", "pos", "head_rows"), ("logits",), nodes, states)
        self.weights, self.be = weights, Backend()
        self.w = lambda name: weights[name]              # one object for every lane, as the engine's factories

    def stepper(self, compile, prompt_rows=0, seed=1, **kw):
        """the eager one is what the engine ran before: compile off, segments of stateless nodes compiled"""
        s = Stepper(Executor(self.graph, self.be, self.w, new_state_fixed(8192)), chunk=64, compile=compile, **kw)
        s.ex.seg_compile = mlx_meta._eager_segments(self.graph, compile)
        if prompt_rows:
            s.prefill(prompt(prompt_rows, seed))
        return s

    def pair(self, prompt_rows, **kw):
        return self.stepper(True, prompt_rows, **kw), self.stepper(False, prompt_rows, **kw)


def prompt(n, seed=1):
    return [int(t) for t in np.random.default_rng(seed).integers(0, V, n)]


def err(a, b):
    a, b = (np.array(x.astype(mx.float32)) for x in (a, b))
    assert a.shape == b.shape
    return float(np.abs(a - b).max())


def cache_of(s):
    return s.ex.state["kv0"].cache


def state_rows(s):
    """what a later step can read of a sequence: the rings, the open compressor groups, the stored pool and key rows"""
    c, n = cache_of(s), s.ex.state["kv0"].n
    out = [w for w in c.window if w is not None]
    for i, ratio in enumerate(c.compress_ratios):
        if ratio > 1 and c.kv_state[i] is not None:
            out += [c.kv_state[i][:, :n % ratio], c.score_state[i][:, :n % ratio]]
    for slots in (c.compress, c.keys):
        for i in range(len(slots)):
            e = slots.raw_get(i)
            if e is not None:
                out += [e.codes[:, :e.n], e.scales[:, :e.n]] if hasattr(e, "codes") else [e]
    return out


def assert_same(compiled, eager):
    assert compiled.ex.state["kv0"].n == eager.ex.state["kv0"].n
    a, b = state_rows(compiled), state_rows(eager)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        x, y = (np.array(v.astype(mx.float32)) for v in (x, y))
        assert x.shape == y.shape and np.allclose(x, y, rtol=0, atol=TOL, equal_nan=True)


def decode(compiled, eager, steps, seed=2):
    for t in prompt(steps, seed):
        assert err(compiled.step([t]), eager.step([t])) < TOL
    assert_same(compiled, eager)


def assert_compiled(s):
    assert s.progs and not s._eager_progs


@pytest.fixture(autouse=True)
def _gpu(monkeypatch):
    before = mx.default_device()                         # other modules of this folder run on the CPU
    mx.set_default_device(mx.gpu)
    monkeypatch.setattr(ROUNDS, "COMPILE", True)
    monkeypatch.setattr(ROUNDS, "COMPILE_AFTER", 0)
    monkeypatch.setattr(ROUNDS, "_speed_note", lambda *a, **k: None)
    caches = (ROUNDS._PROGS, ROUNDS._VPROGS, ROUNDS._SEEN, ROUNDS._VSEEN, ROUNDS._NO_COMPILE, ROUNDS._VNO)
    for c in caches:
        c.clear()
    yield
    for c in caches:
        c.clear()
    mx.set_default_device(before)


@pytest.fixture(scope="module")
def model():
    before = mx.default_device()
    mx.set_default_device(mx.gpu)
    m = Model()
    mx.set_default_device(before)
    return m


# ------------------------------------------------------------------ gate
def test_gate(model):
    assert mlx_meta._all_states_fixed(model.graph)
    assert mlx_meta._eager_segments(model.graph, True)
    engram = types.SimpleNamespace(states={**model.graph.states, "ngram1": {"kind": "ngram", "engram": {}}})
    assert not mlx_meta._all_states_fixed(engram)        # a host-read state still keeps the whole graph eager
    plain = types.SimpleNamespace(states={"kv0": {"kind": "kv"}})
    assert not mlx_meta._eager_segments(plain, True) and mlx_meta._eager_segments(plain, False)


# ------------------------------------------------------------------ one sequence
@pytest.mark.parametrize("rows", [1, 3, 40, 150])
def test_solo_decode(model, rows):
    a, b = model.pair(rows)
    decode(a, b, 12)
    calls = Backend.calls
    for t in (1, 2, 3, 4):                               # every phase of ratio 4 has its program by now
        a.step([t])
    assert Backend.calls == calls
    assert_compiled(a)


def test_capacity_growth(model):
    a, b = model.pair(1010)                              # the ratio 1 stores pass 1024 slots
    decode(a, b, 30)
    assert_compiled(a)
    assert cache_of(a).compress.raw_get(1).codes.shape[1] < 4096


@pytest.mark.parametrize("rows", [2, 4, 5, 6])
def test_verify_rewind_resume(model, rows):
    a, b = model.pair(130)
    decode(a, b, 1)
    for keep in range(rows + 1):
        ids = prompt(rows, 100 + rows * 10 + keep)
        assert err(a.verify_rows(ids), b.verify_rows(ids)) < TOL
        k = a.n - rows + keep
        a.rewind(k)
        b.rewind(k)
        decode(a, b, 3, keep)
    assert_compiled(a)


def test_rows_past_the_program_width_stay_eager(model):
    a, b = model.pair(100)
    ids = prompt(12, 3)
    assert err(a.step(ids, rows="all"), b.step(ids, rows="all")) < TOL
    assert not a.progs
    decode(a, b, 6)
    assert_compiled(a)


def test_snapshot_restore_prefill(model):
    a, b = model.pair(130)
    decode(a, b, 6)
    sa, sb = a.snapshot(), b.snapshot()
    decode(a, b, 12, 4)
    a.restore(sa)
    b.restore(sb)
    decode(a, b, 8, 5)
    for s in (a, b):
        s.prefill(prompt(70, 6))                         # eager appends over buffers the compiled steps wrote
    decode(a, b, 8, 7)
    a.restore(sa)                                        # the snapshot is as it was taken
    b.restore(sb)
    decode(a, b, 8, 8)
    assert_compiled(a)


def test_kv_disk_roundtrip(model):
    a, b = model.pair(130)
    decode(a, b, 9)
    skeleton, blobs = kv_disk.encode(kv_disk_adapters.mlx_dump(a.snapshot())[0])
    fresh = model.stepper(True, 4)
    template = kv_disk_adapters.mlx_dump(fresh.snapshot())[0]
    loaded = kv_disk.decode(skeleton, dict(blobs), template)
    fresh.restore(kv_disk_adapters.mlx_restore(loaded))
    assert type(cache_of(fresh).compress) is list        # kv-disk brings the pool and keys back as dense rows: compiled reads those too
    for t in prompt(12, 3):
        assert err(fresh.step([t]), b.step([t])) < TOL
    ids = prompt(5, 4)
    assert err(fresh.verify_rows(ids), b.verify_rows(ids)) < TOL
    fresh.rewind(fresh.n - 3)
    b.rewind(b.n - 3)
    for t in prompt(8, 5):
        assert err(fresh.step([t]), b.step([t])) < TOL
    assert_compiled(fresh)


@pytest.mark.parametrize("cfg,proj", [
    (config(cand=-1), np.float16),                                                             # no candidate source
    (config(), np.float32),                                                                    # fp32 head weights: the exact scoring form
    (config(ratios=(0, 4, 4, 4, 4), sources=(1, 2, 3), cand=1, topk=8), np.float16),           # a layer that only reads another's pool
    (config(ratios=(0, 0, 2, 2, 2, 2, 1, 1, 0), sources=(2, 4, 6), cand=6, topk=512), np.float16),   # ratios 2 then 1, few source layers
    (config(topk=1024), np.float16),                                                           # the widest list of the one-launch attention
])
def test_layouts(cfg, proj):
    m = Model(cfg, proj)
    a, b = m.pair(150)
    decode(a, b, 10)
    ids = prompt(5, 3)
    assert err(a.verify_rows(ids), b.verify_rows(ids)) < TOL
    a.rewind(a.n - 2)
    b.rewind(b.n - 2)
    decode(a, b, 6, 4)
    assert_compiled(a)


def test_topk_past_the_fused_kernel_stays_eager():
    """traced, such a list would run the composed attention where the eager step runs the fused one (2e-3 apart)"""
    a, b = Model(config(topk=1025)).pair(150)
    decode(a, b, 8)
    assert not a.progs


@pytest.mark.parametrize("ratios,cand", [((0, 1, 2, 1, 2), -1), ((0, 2, 2, 2, 2), 2)])     # a candidate source serves its own ratio only
def test_more_keys_than_topk(ratios, cand):
    """more visible compressed rows than index_topk: the selection is a real one, on both sides"""
    a, b = Model(config(ratios=ratios, sources=(1, 2, 3, 4), cand=cand, topk=512)).pair(1400)
    decode(a, b, 8)
    ids = prompt(5, 3)
    assert err(a.verify_rows(ids), b.verify_rows(ids)) < TOL
    a.rewind(a.n - 2)
    b.rewind(b.n - 2)
    decode(a, b, 6, 4)
    assert_compiled(a)


def test_dense_stores(model, monkeypatch):
    from kyojin_core.kv import packed_slots as PS
    monkeypatch.setattr(PS.PackedSlots, "_enc", lambda self, v, packed=None: v)          # the form of a layer whose rows left the fp4 grid
    a, b = model.pair(150)
    assert isinstance(cache_of(a).compress.raw_get(2), mx.array)
    decode(a, b, 12)
    ids = prompt(5, 3)
    assert err(a.verify_rows(ids), b.verify_rows(ids)) < TOL
    a.rewind(a.n - 3)
    b.rewind(b.n - 3)
    decode(a, b, 8, 4)
    assert_compiled(a)


def test_drafter_taps(model):
    a, b = model.pair(60, aux=("h3",))
    for t in prompt(6, 2):
        (la, ta), (lb, tb) = a.step([t]), b.step([t])
        assert err(la, lb) < TOL and err(ta, tb) < TOL
    assert_compiled(a)


def test_pipelined_launch(model):
    a, b = model.pair(150)
    tok, want = a.launch_argmax(3), b.step_argmax([3])
    for _ in range(8):
        tok, want = a.launch_argmax(tok), b.step_argmax([want])
    assert int(tok.item()) == want
    assert_same(a, b)
    assert_compiled(a)


def test_failed_trace_leaves_the_state(model, monkeypatch):
    from kyojin_core.graph import mla_dsa as MD
    real = MD.DsaLayer._compress_traced

    def broken(self, *args):
        real(self, *args)
        raise ValueError("not traceable")
    monkeypatch.setattr(MD.DsaLayer, "_compress_traced", broken)
    a, b = model.pair(150)
    decode(a, b, 6)
    ids = prompt(4, 3)
    assert err(a.verify_rows(ids), b.verify_rows(ids)) < TOL
    a.rewind(a.n - 2)
    b.rewind(b.n - 2)
    decode(a, b, 4, 4)
    assert a._eager_progs and not a.progs
    assert cache_of(a).live is None


# ------------------------------------------------------------------ sessions
LENS = (37, 90, 151, 222)


def lanes(model, compile):
    return [model.stepper(compile, n, 20 + i) for i, n in enumerate(LENS)]


def test_batched_default_stays_eager(model):
    ls = lanes(model, True)
    for _ in range(3):
        ROUNDS.batch_step(ls, [5] * 4)
    assert not ROUNDS._PROGS and not ROUNDS._NO_COMPILE
    assert [s.ex.state["kv0"].n for s in ls] == [n + 3 for n in LENS]


@pytest.mark.parametrize("topk,n_lanes", [(16, 2), (1025, 1)])     # more sessions than program_lanes; one that is not program_ready
def test_refused_launch_is_not_warming(topk, n_lanes):
    """no program can ever serve these lanes: `warming` would hold the store's plain stretch open and speculation would never come back"""
    ls = lanes(Model(config(topk=topk)), True)[:n_lanes]
    for _ in range(3):
        assert ROUNDS.batch_launch(ls, [5] * n_lanes) is None
        assert not ROUNDS.warming and not ROUNDS._SEEN
    assert [s.ex.state["kv0"].n for s in ls] == list(LENS[:n_lanes])


def test_batched_step_launch_verify(model, monkeypatch):
    """N sessions in one program equal each session alone. (The eager batched pass joins the projections of the sessions and differs from a lone
    session by about 1e-2 on this model, so it is not the reference.)"""
    monkeypatch.setattr(MlaDsaState, "program_lanes", 4)
    ls, solo = lanes(model, True), lanes(model, False)
    toks = [5] * 4

    def steps(k):
        nonlocal toks
        for _ in range(k):
            _, logits = ROUNDS.batch_step(ls, toks)
            want = mx.concatenate([s.step([t]) for s, t in zip(solo, toks)], 0)
            assert err(logits, want) < TOL
            toks = mx.argmax(want, -1).tolist()

    steps(8)
    assert ROUNDS._PROGS and not ROUNDS._NO_COMPILE
    for rows in (2, 4, 5, 6):
        ids = [prompt(rows, 60 + i + rows) for i in range(4)]
        for s, t in zip(ls, ids):
            s._mark = (s.ex.state, snapshot_states(s.ex.state, light=True), s.n, list(t))
        got, _ = ROUNDS.batch_verify(ls, ids, greedy=False)
        for s, x, t in zip(solo, got, ids):
            assert err(x, s.verify_rows(t)) < TOL
        for i, (a, b) in enumerate(zip(ls, solo)):       # each session keeps its own prefix
            a.rewind(a.n - rows + i % (rows + 1))
            b.rewind(b.n - rows + i % (rows + 1))
        steps(3)
    assert ROUNDS._VPROGS and not ROUNDS._VNO
    launched, tok = [], toks
    for _ in range(6):
        tok = ROUNDS.batch_launch(ls, tok)
        assert tok is not None
        launched.append(tok)
    for got in launched:
        want = [s.step_argmax([t]) for s, t in zip(solo, toks)]
        assert got.tolist() == want
        toks = want
    for a, b in zip(ls, solo):
        assert_same(a, b)


# ------------------------------------------------------------------ timings (manual)
def bench(layers=40):
    mx.set_default_device(mx.gpu)

    def paired(eager, compiled, n=12, blocks=6):
        es, cs = [], []
        for _ in range(blocks):
            for fn, out in ((eager, es), (compiled, cs)):
                t0 = time.perf_counter()
                fn(n)
                out.append((time.perf_counter() - t0) * 1e3 / n)
        e, c = np.median(es), np.median(cs)
        return f"eager {e:6.2f} ms  compiled {c:6.2f} ms  x{e / c:.2f}"

    def waited(s):
        return lambda n: [s.step_argmax([3]) for _ in range(n)]

    def verified(s):
        def run(n):
            for _ in range(n):
                mx.eval(s.verify_rows([1, 2, 3, 4]))
                s.rewind(s.n - 3)
        return run

    def batched(group, on):
        def run(n):
            ROUNDS.COMPILE = on
            for _ in range(n):
                ROUNDS.batch_step(group, [3] * 4)
        return run

    for name, cfg in (("window only", config(ratios=(0,) * layers, sources=(), cand=-1)),
                      ("ratios 1/2, topk 512", config(ratios=(0,) * 4 + (1, 2) * ((layers - 4) // 2), sources=tuple(range(4, layers)), cand=-1,
                                                      topk=512)),
                      ("4 window + ratio 4", config(ratios=(0,) * 4 + (4,) * (layers - 4), sources=tuple(range(4, layers)), cand=8, topk=64))):
        m = Model(cfg)
        for rows in (3000, 16384):
            a, b = m.pair(rows)

            def piped(n):
                tok = a.launch_argmax(3)
                for _ in range(n - 1):
                    tok = a.launch_argmax(tok)
                mx.eval(tok)
            for s in (a, b):
                waited(s)(8)
                verified(s)(8)
            piped(8)
            print(f"{name}, {layers} layers, {rows} rows")
            print("  step, waited        ", paired(waited(b), waited(a)))
            print("  step, pipelined     ", paired(waited(b), piped), "(eager has no pipeline)")
            print("  verify 4 rows       ", paired(verified(b), verified(a)))
            if cfg["compress_ratios"][-1]:
                ls, es = [a] + lanes(m, True)[:3], [b] + lanes(m, False)[:3]
                MlaDsaState.program_lanes = 4
                batched(ls, True)(8)
                print("  batch of 4, forced  ", paired(batched(es, False), batched(ls, True)), "(default: eager)")
                MlaDsaState.program_lanes = 1


if __name__ == "__main__":
    bench()
