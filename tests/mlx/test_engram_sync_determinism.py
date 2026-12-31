"""Eager decode of a graph with host-row blocks (engram_qk) through the graph executor's submit points: the same prompt run
N times from an empty state gives bit-identical logits, tokens and row-id history, equal to a pass without submit points.

The rows of a step are read by the block that needs them, during the build, from the step's own host token, so a submit point (here on a device
that runs each submitted value at once, the worst case) never runs a value ahead of the rows it reads. A pipelined variant that built the step
before its token was on the host and wrote the rows afterwards ran the layers past the block on the rows of an earlier step (or request) at its
submit points: the same prompt decoded differently from one request to the next. CPU stream: no Metal needed."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

HC, D, V, NCOL = 2, 8, 64, 4


@pytest.fixture(autouse=True)
def _cpu():
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(old)


class _Rows:
    """SsdRowTable stand-in: row r = e4m3 bytes (r * 7 + j) % 120 (finite) and scale 127 (e8m0 = 1.0): distinct rows per id"""

    def read(self, rows, out=None):
        r = np.asarray(rows, np.int64).reshape(-1)
        w = ((r[:, None] * 7 + np.arange(256)[None]) % 120).astype(np.uint8)
        s = np.full((len(r), 8), 127, np.uint8)
        if out is None:
            return {"weight": w, "scale": s}
        out["weight"][:len(r)] = w
        out["scale"][:len(r)] = s
        return {"weight": out["weight"][:len(r)], "scale": out["scale"][:len(r)]}

    def prefetch(self, rows):
        return None


class _State:
    """QkEngramState stand-in (one per engram layer, as the graph builder's state slots): the row ids of a token depend on the token history"""

    def __init__(self, layer=1):
        self.layer_ids, self.hist, self._prepared = [layer], [], None

    def row_ids(self, tokens, token_map):
        self.hist += [int(t) for t in np.asarray(tokens).reshape(-1)]
        h = self.hist[-2:]
        base = (h[-1] * 31 + (h[0] if len(h) > 1 else 0) * 17 + self.layer_ids[0] * 101) % 997
        return np.array([[[base * NCOL + c for c in range(NCOL)]]], np.int64)       # [T=1, n_layers=1, n_cols]


class _Dev:
    """a device whose async_eval runs the submitted values at once (what a GPU idle at the submit point does)"""

    def __init__(self):
        self.submits = 0

    def async_eval(self, *a):
        self.submits += 1
        mx.eval(*a)


def _backend():
    from kyojin_core.backends import mlx as _mlx  # noqa: F401  (import order: mlx_engram is loaded by the backend module)
    from kyojin_core.backends.mlx_engram import MlxEngramQk

    class Be(MlxEngramQk):
        device = _Dev()
        fused_patterns = None                                  # the per-node path (no compiled program): the one that has the submit points

        def embed(self, tokens, *, norm_eps, table, norm=None):
            return table[tokens.reshape(-1)].reshape(-1, HC, D)

        def linear(self, x, *, weight, bias=None):
            return mx.tanh(x.astype(mx.float32) @ weight.T)

        def add(self, a, b, *, scale=None):
            return a + b

        def lm_head(self, x, *, vocab, softcap, weight):
            return x.reshape(x.shape[0], -1) @ weight.T

    return Be()


def _graph(n_eng=1):
    """emb -> pre -> engram_qk (layer 1) -> 6 x (linear + add) -> head; n_eng=2 puts a second engram_qk (layer 2, its own state, as ds41's
    layers 1 and 14) after the third linear + add: submit points before, between and past the two blocks"""
    from kyojin_core.graph import Graph, Node
    nodes = [Node("emb", "embed", ("tokens",), ("h0",), {"norm_eps": 1e-6}, {"table": "emb"}),
             Node("pre", "linear", ("h0",), ("h1",), {}, {"weight": "w_pre"}),
             Node("eng1", "engram_qk", ("h1", "tokens"), ("h2",), {"layer": 1, "eps": 1e-6}, {"q": "q", "k": "k", "kv": "kv", "table": "tab1"}, state="ng1")]
    h = "h2"
    for i in range(6):                                                              # the layers past the engram block: submit points fall here
        nodes.append(Node(f"l{i}", "linear", (h,), (f"m{i}",), {}, {"weight": f"w{i}"}))
        nodes.append(Node(f"r{i}", "add", (h, f"m{i}"), (f"a{i}",)))
        h = f"a{i}"
        if i == 2 and n_eng == 2:
            nodes.append(Node("eng2", "engram_qk", (h, "tokens"), ("e2",), {"layer": 2, "eps": 1e-6}, {"q": "q", "k": "k", "kv": "kv", "table": "tab2"}, state="ng2"))
            h = "e2"
    nodes.append(Node("head", "lm_head", (h,), ("logits",), {"vocab": V, "softcap": 0.0}, {"weight": "head"}))
    return Graph("test", {}, ("tokens", "pos"), ("logits",), nodes, {f"ng{k + 1}": {"kind": "ngram"} for k in range(n_eng)})


def _states(s, spec):
    return _State(int(s[2:]))


def _weights():
    from kyojin_core.backends.mlx_engram import SsdEngramTable
    rng = np.random.default_rng(0)
    W = {"emb": rng.standard_normal((V, HC, D)), "w_pre": rng.standard_normal((D, D)) * 0.5,
         "q": rng.standard_normal((HC, D)), "k": rng.standard_normal((HC, D)), "kv": rng.standard_normal((HC * D + D, NCOL * 256)) * 0.05,
         "head": rng.standard_normal((V, HC * D))}
    W.update({f"w{i}": rng.standard_normal((D, D)) * 0.5 for i in range(6)})
    W = {k: mx.array(v.astype(np.float32)) for k, v in W.items()}
    for lay in (1, 2):
        tb = SsdEngramTable(_Rows(), lay, [])
        tb.token_map = None
        W[f"tab{lay}"] = tb
    return W


def _request(ex, be, prompt, steps):
    """one request from an empty state: a step on the prompt token, then `steps` greedy decode steps (host token known, as Stepper.step)
    -> (tokens, logits per step, row-id history per engram state)"""
    names = sorted(k for k in ex.g.states if k.startswith("ng"))
    for k in names:
        ex.state[k] = _State(int(k[2:]))
    toks, lgs, t = [], [], prompt
    for i in range(steps + 1):
        be._host_tokens = [t]
        lg = ex.run(tokens=mx.array([t], dtype=mx.int32), pos=mx.array([i], dtype=mx.int32), head_rows="all")["logits"]
        am = mx.argmax(lg[-1])
        mx.eval(am, lg)
        t = int(am.item())
        toks.append(t)
        lgs.append(np.array(lg))
    return toks, lgs, [list(ex.state[k].hist) for k in names]


from kyojin_core.graph import Executor as _Ex

_ORIG_SUBMITTER = _Ex._submitter       # captured once: a second patch must not wrap the first


def _submit_every(monkeypatch, every):
    from kyojin_core.graph import Executor
    orig = _ORIG_SUBMITTER
    monkeypatch.setattr(Executor, "_submitter", lambda self, every_=4: orig(self, every))


@pytest.mark.parametrize("n_eng", [1, 2])
@pytest.mark.parametrize("every", [1, 4])
def test_same_prompt_n_requests_bit_exact_with_submit_points(monkeypatch, every, n_eng):
    from kyojin_core.graph import Executor
    be, W = _backend(), _weights()
    _submit_every(monkeypatch, 0)
    ex0 = Executor(_graph(n_eng), be, lambda n: W.get(n), _states)
    ref = _request(ex0, be, 5, 6)                                                   # no submit point: one evaluation per step
    _submit_every(monkeypatch, every)
    ex = Executor(_graph(n_eng), be, lambda n: W.get(n), _states)
    be.device.submits = 0
    for r in range(10):
        toks, lgs, hist = _request(ex, be, 5, 6)
        assert hist == ref[2], f"request {r}: row-id history"
        for i, (a, b) in enumerate(zip(lgs, ref[1])):
            assert np.array_equal(a, b), f"request {r} step {i}: logits differ from the pass without submit points (max {np.abs(a - b).max()})"
        assert toks == ref[0], f"request {r}: tokens"
    assert be.device.submits > 0                                                    # the submit points ran, past the engram blocks too


def test_submit_points_past_an_engram_block_see_this_steps_rows(monkeypatch):
    """a submit point past the engram block runs on the rows of the step being built: the rows are read when the block is built"""
    from kyojin_core.graph import Executor
    _submit_every(monkeypatch, 1)
    be, W = _backend(), _weights()
    ex = Executor(_graph(2), be, lambda n: W.get(n), _states)
    _request(ex, be, 5, 0)
    hist_at = []
    orig = be.device.async_eval
    be.device.async_eval = lambda *a: (hist_at.append(tuple(len(ex.state[k].hist) for k in ("ng1", "ng2"))), orig(*a))
    be._host_tokens = [7]
    ex.run(tokens=mx.array([7], dtype=mx.int32), pos=mx.array([1], dtype=mx.int32), head_rows="all")
    assert hist_at == sorted(hist_at)                                              # the row ids of a block advance when it is built, in order
    assert {(1, 1), (2, 1), (2, 2)} <= set(hist_at)                                # submits before block 1, between the blocks and past block 2
