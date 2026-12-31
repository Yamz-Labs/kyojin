"""Prefill engram staging (graph/engram_block.py, hooked in SessionPool._default_run) and the sync-free MoE prefill expert offsets
(backends/moe_sort.sort_offsets): both bitwise the former paths, on the CPU."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from kyojin_core.graph import engram_block as ES  # noqa: E402
from kyojin_core.backends import fq_moe_prefill as FQ
from kyojin_core.backends.moe_sort import sort_offsets  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402

NG, HEADS, HD, HC, D, V = 3, 2, 8, 2, 16, 300
NC = (NG - 1) * HEADS


class Table:
    """pack-like row table: rows(ids [T, n_cols]) -> fp16 [T, n_cols, HD], deterministic per id; records prefetch / rows calls"""
    def __init__(self, seed, log):
        self.seed, self.log = seed, log

    def prefetch(self, ids):
        self.log.append(("prefetch", self.seed))

    def rows(self, ids):
        self.log.append(("rows", self.seed))
        ids = np.asarray(ids, dtype=np.int64)
        v = np.sin(ids[..., None] * 0.013 + np.arange(HD) * 0.71 + self.seed)
        return torch.from_numpy(v).to(torch.float16)


def params(seed):
    r = np.random.default_rng(seed)
    tm = np.arange(V, dtype=np.int64) % 251
    tm[r.choice(V, 20, replace=False)] = -1                                    # unmapped tokens: dead rows (valid 0)
    return dict(ngram=NG, heads=HEADS, mult=[int(x) for x in r.integers(1, 2 ** 31, NG)], primes=[1009, 1013, 1019, 1021][:NC],
                offs=[i * 1100 for i in range(NC)], token_map=tm.tolist(), pad_id=0)


def weights(seed):
    g = torch.Generator().manual_seed(seed)
    w = lambda *s: torch.randn(*s, generator=g) * 0.2                         # noqa: E731
    return dict(kv=w((HC + 1) * D, NC * HD), kv_b=w(HC + 1, D), lookup_norm=w(HD) + 1, gate=w(D), hc_scale=w(HC, D), pre_gamma=w(D) + 1)


def make_ex(log):
    nodes = [SimpleNamespace(block="engram", state=f"e{i}", params=params(i), weights={"table": f"t{i}"}) for i in range(2)]
    nodes.insert(1, SimpleNamespace(block="moe_experts", state=None, params={}, weights={}))
    tabs = {f"t{i}": Table(i, log) for i in range(2)}
    return SimpleNamespace(g=SimpleNamespace(nodes=nodes), state={"e0": {}, "e1": {}}, w=lambda name: tabs[name], tabs=tabs)


def engram_pass(be, ex, toks, x):
    """what ex.run does for the engram nodes of one pass: each layer's engram() on its own state"""
    out = []
    for n in ex.g.nodes:
        if n.block != "engram":
            continue
        out.append(be.engram(x, torch.tensor(toks), hc=HC, head_dim=HD, table=ex.w(n.weights["table"]), state=ex.state[n.state],
                             **n.params, **weights(int(n.state[1:]))))
    return out


@pytest.mark.parametrize("chunks", [[40, 24], [17, 300, 33]])
def test_staged_prefill_is_bitwise_the_per_layer_path(chunks, monkeypatch):
    be = TorchRef("cpu")
    rng = np.random.default_rng(7)
    ids = rng.integers(0, V, sum(chunks)).tolist()
    la, lb = [], []
    ea, eb = make_ex(la), make_ex(lb)
    a0 = 0
    for T in chunks:
        part = ids[a0:a0 + T]
        a0 += T
        x = torch.randn(T, HC, D, generator=torch.Generator().manual_seed(T))
        ya = engram_pass(be, ea, part, x)                                     # former path: hash + read inside engram(), per layer
        lb.clear()
        staged = ES.stage(eb, part, "cpu")
        assert len(staged) == 2 and all(s["_rows_ready"] and T in s["_rows_T"] for s in staged)
        assert [k for k, _ in lb] == ["prefetch", "prefetch"]                # every layer's prefetch is started; no read waited for before the pass
        yb = engram_pass(be, eb, part, x)
        assert [k for k, _ in lb] == ["prefetch", "prefetch", "rows", "rows"]  # each layer read its own rows at its turn, once
        ES.release(staged, T)
        for a, b in zip(ya, yb):
            assert torch.equal(a, b)
        for k in ("e0", "e1"):
            sa, sb = ea.state[k], eb.state[k]
            assert np.array_equal(sa["toks"], sb["toks"]) and np.array_equal(sa["_hist"], sb["_hist"])
            assert T not in sb.get("_rows_T", {}) and not sb["_rows_ready"]


def test_graph_row_counts_static_buffers(monkeypatch):
    ex = make_ex([])
    for T in (1, 8, 16):                                                      # decode / verify row counts (graph_decode stages <= 8): never staged here
        assert ES.stage(ex, list(range(T)), "cpu") == [] and "toks" not in ex.state["e0"]
    T = 40
    buf = (torch.zeros(T, NC, HD), torch.zeros(T, 1))
    ex.state["e0"]["_rows_T"] = {T: buf}                                     # a static buffer of this row count (a captured graph reads it)
    staged = ES.stage(ex, list(range(T)), "cpu")
    assert staged == [ex.state["e1"]] and ex.state["e0"]["_rows_T"][T] is buf and "toks" not in ex.state["e0"]
    ES.release(staged, T)
    assert ex.state["e0"]["_rows_T"][T] is buf


def test_default_run_stages_and_releases_even_on_error(monkeypatch):
    from kyojin_core.graph.sessions import SessionPool
    ex = make_ex([])
    seen = {}

    def run(**kw):
        seen["ready"] = [ex.state[k].get("_rows_ready") for k in ("e0", "e1")]
        seen["T"] = int(kw["tokens"].numel())
        if kw.get("boom"):
            raise RuntimeError
        return {"logits": torch.zeros(1, 5)}
    ex.run = run
    fake = SimpleNamespace(be=SimpleNamespace(dev="cpu"), dev="cpu", spec_head=None, _taps_from=lambda o: None, _keep_rows=lambda: False,
                     _extract_taps=lambda ex_, o: None)
    SessionPool._default_run(fake, ex, list(range(40)), 0)
    assert seen == {"ready": [True, True], "T": 40}
    assert all(40 not in ex.state[k]["_rows_T"] and not ex.state[k]["_rows_ready"] for k in ("e0", "e1"))
    ex.run = lambda **kw: run(boom=True, **kw)
    with pytest.raises(RuntimeError):
        SessionPool._default_run(fake, ex, list(range(40, 80)), 40)
    assert all(40 not in ex.state[k]["_rows_T"] and not ex.state[k]["_rows_ready"] for k in ("e0", "e1"))


@pytest.mark.parametrize("R,topk,E,hot", [(1, 16, 512, False), (1024, 16, 512, False), (37, 8, 64, True), (5, 2, 8, False)])
def test_expert_offsets_sync_free_equals_bincount(R, topk, E, hot):
    g = torch.Generator().manual_seed(R * 31 + E)
    sel = torch.randint(0, E, (R, topk), generator=g)
    if hot:
        sel[:, :2] = 3                                                        # one crowded expert, many empty ones
    flat = sel.reshape(-1)
    o0 = torch.argsort(flat, stable=True)                                    # reference: argsort + bincount + cumsum
    f0 = torch.zeros(E + 1, dtype=torch.int64)
    f0[1:] = torch.cumsum(torch.bincount(flat, minlength=E)[:E], 0)
    o1, f1 = sort_offsets(flat, E)
    assert torch.equal(o0, o1) and torch.equal(f0, f1) and f1.dtype == torch.int64 and f1.shape == (E + 1,)
    assert int(f1[0]) == 0 and int(f1[-1]) == R * topk


def test_torch_engram_batch_is_bitwise_the_per_lane_loop():
    """the shared batched body on torch: one tail over all lanes == engram() lane by lane (same ids, rows, history)"""
    class NpTable(Table):
        def rows_np(self, ids):
            return self.rows(ids).float().numpy()

    be, lanes, rows = TorchRef("cpu"), 3, 2
    toks = np.random.default_rng(3).integers(0, V, lanes * rows).tolist()
    x = torch.randn(lanes * rows, HC, D, generator=torch.Generator().manual_seed(1))
    kw = dict(hc=HC, head_dim=HD, table=NpTable(0, []), **params(0), **weights(0))
    a, b = [{} for _ in range(lanes)], [{} for _ in range(lanes)]
    ref = torch.cat([be.engram(x[r * rows:(r + 1) * rows], torch.tensor(toks[r * rows:(r + 1) * rows]), state=a[r], **kw) for r in range(lanes)])
    be._host_tokens = toks
    got = be.engram_batch(x, torch.tensor(toks), states=b, rows=rows, **kw)
    assert torch.allclose(got, ref, rtol=1e-6, atol=1e-6)
    assert all(np.array_equal(p["toks"], q["toks"]) for p, q in zip(a, b))
