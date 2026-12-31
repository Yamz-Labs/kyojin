"""CPU tests of tools/quality_gate_adapters.py: the chunked runner adapter on a numpy-backend graph (as tests/add/test_wire.py),
the Metal stepper adapter on a fake mlx Stepper, and the end-to-end gate through them."""
import json, os, sys, types
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import quality_gate as qg
import quality_gate_adapters as qa
from kyojin_core.add import wire
from kyojin_core.graph.spec import Graph, Node

V, D = 40, 8


class NpBackend:
    name = "np"
    def __init__(self, scale=1.0): self.scale = scale
    def embed(self, ids, *, norm_eps, table, norm=None): return table[np.asarray(ids)]
    def rmsnorm(self, x, *, eps, weight=None):
        y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps); return y if weight is None else y * weight
    def lm_head(self, x, *, vocab, softcap, weight): return self.scale * (x @ weight.T)


def graph():
    n = [Node("e", "embed", ("tokens",), ("x",), {"norm_eps": 1e-6}, {"table": "emb"}),
         Node("n", "rmsnorm", ("x",), ("h",), {"eps": 1e-6}, {"weight": "nw"}),
         Node("h", "lm_head", ("h",), ("logits",), {"vocab": V, "softcap": 0.0}, {"weight": "head"})]
    return Graph("tiny", {}, ("tokens", "pos"), ("logits",), n, {})


R = np.random.RandomState(0)
W = {"emb": R.randn(V, D), "nw": np.ones(D), "head": R.randn(V, D) * 3}
tok = lambda s: [ord(c) % V for c in s]


def adapter(scale=1.0, chunk=7):
    return qa.from_runner(wire.GraphRunner(graph(), NpBackend(scale), W.get, lambda s, sp: {}, lambda ids: np.asarray(ids)), tok, chunk)


def test_parse_arg():
    assert qa.parse_arg("pack=/a b=1,c=x") == {"pack": "/a", "b": "1", "c": "x"}


def test_runner_adapter_chunked_equals_whole():
    ids = list(range(30))
    a, whole = adapter(chunk=7), adapter(chunk=1000)
    assert a.logits(ids).shape == (30, V) and np.allclose(a.logits(ids), whole.logits(ids))


def test_gate_through_runner_adapter(tmp_path):
    ref = str(tmp_path / "ref.npz"); qg.make_ref(adapter(), ref, 0, 2)
    z = np.load(ref, allow_pickle=False)
    assert qg.evaluate(z, [qg.run_all(adapter(), qg.build_inputs(adapter())) for _ in range(2)])["verdict"] == "PASS"
    bad = qg.evaluate(z, [qg.run_all(adapter(scale=0.8), qg.build_inputs(adapter())) for _ in range(2)])   # temperature-like drift
    assert bad["verdict"] == "FAIL"


class FakeStepper:
    """mlx Stepper shape: prefill(ids) -> rows, step(ids, rows="all") -> rows; state lives in ex.state and sums the whole history."""
    def __init__(self):
        self.ex = types.SimpleNamespace(state={"h": {}}); self.n = 0
        self.E = np.random.RandomState(5).randn(V, V).astype(np.float32)
    def _rows(self, ids):
        h = self.ex.state["h"]; out = []
        for t in ids:
            h["sum"] = h.get("sum", np.zeros(V, np.float32)) + self.E[t]; self.n += 1; out.append(h["sum"] / self.n)
        return np.stack(out)
    def prefill(self, ids): return self._rows(ids)
    def step(self, ids, rows="last"): return self._rows(ids)


def test_mlx_stepper_adapter_resets_and_chunks(monkeypatch):
    mx = types.SimpleNamespace(eval=lambda *a: None, concatenate=lambda xs, axis: np.concatenate(xs, axis),
                               float32=np.float32)
    class A(np.ndarray): pass
    np_ = np
    monkeypatch.setitem(sys.modules, "mlx", types.ModuleType("mlx")); monkeypatch.setitem(sys.modules, "mlx.core", mx)
    class Arr(np_.ndarray):
        def astype(self, t): return np_.asarray(self, dtype=np_.float32)
    mx.concatenate = lambda xs, axis: np_.concatenate(xs, axis).view(Arr)
    ids = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
    a, b = qa.MlxStepperAdapter(FakeStepper(), tok, chunk=3), qa.MlxStepperAdapter(FakeStepper(), tok, chunk=64)
    la = a.logits(ids)
    assert la.shape == (10, V) and np.allclose(la, b.logits(ids))
    assert np.allclose(a.logits(ids), la)           # a second call starts from an empty state again


# ---- v2: head_rows, state sizing, cap guard, flags
class RowBackend(NpBackend):
    def row_select(self, x, rows): return x[-1:] if rows == "last" else x


def row_graph():
    g = graph(); n = list(g.nodes)
    n.insert(2, Node("hr", "row_select", ("h", "head_rows"), ("hs",), {}, {}))
    n[3] = Node("h2", "lm_head", ("hs",), ("logits",), {"vocab": V, "softcap": 0.0}, {"weight": "head"})
    return Graph("tiny_rows", {}, ("tokens", "pos", "head_rows"), ("logits",), n, {})


def row_runner(states=None):
    return wire.GraphRunner(row_graph(), RowBackend(), W.get, lambda s, sp: {}, lambda ids: np.asarray(ids))


def test_head_rows_all_every_position():
    r = row_runner(); ids = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    with pytest.raises(ValueError): r._run(r.make_cache(), ids)       # stock GraphRunner path: serving default = ONE row, the reshape to N rows fails
    a = qa.from_runner(r, tok, 4); la = a.logits(ids)
    assert la.shape == (9, V) and la.dtype == np.float32
    assert np.allclose(la, qa.from_runner(row_runner(), tok, 100).logits(ids), atol=1e-5)


def test_runner_adapter_max_ctx_and_empty():
    seen = []
    class Rec(RowBackend):
        pass
    r = wire.GraphRunner(row_graph(), Rec(), W.get, lambda s, sp: seen.append(1) or {}, lambda ids: np.asarray(ids))
    r.g.states["kv"] = {}
    a = qa.from_runner(r, tok, 4, set_max_ctx=True)
    c = r.make_cache(); assert "kv" in c.states
    orig = r.make_cache; got = {}
    def mc():
        c = orig(); got["c"] = c; return c
    r.make_cache = mc
    a.logits([1, 2, 3])
    assert got["c"].states["kv"]["max_ctx"] == 3 + 64
    with pytest.raises(ValueError): a.logits([])


def test_mlx_adapter_cap_guard_and_dtype(monkeypatch):
    mx = types.SimpleNamespace(eval=lambda *a: None)
    class Arr(np.ndarray):
        def astype(self, t): return np.asarray(self, dtype=np.float32)
    mx.concatenate = lambda xs, axis: np.concatenate(xs, axis).view(Arr); mx.float32 = np.float32
    monkeypatch.setitem(sys.modules, "mlx", types.ModuleType("mlx")); monkeypatch.setitem(sys.modules, "mlx.core", mx)
    a = qa.MlxStepperAdapter(FakeStepper(), tok, chunk=4, cap=8)
    assert a.logits(list(range(8))).dtype == np.float32
    with pytest.raises(ValueError): a.logits(list(range(9)))


def test_pack_ref_partial_sort_equals_full_sort():
    lg = np.random.RandomState(3).randn(300, 500).astype(np.float32)
    i1, t1, z1 = qg.pack_ref(lg, 16); i2, t2, z2 = qg.pack_ref(lg, 0)
    assert np.array_equal(i1, i2[:, :16]) and np.allclose(t1, t2[:, :16], atol=1e-6)
    kl, top = qg.kl_vs_pack(i1, t1, z1, lg)
    assert kl.max() < 1e-6 and top.all()


def test_ctx_long_and_max_short_flags(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(os.path.dirname(os.path.abspath(__file__)))
    ref = str(tmp_path / "r.npz")
    meta = qg.make_ref(adapter(), ref, 0, 2, long_tokens=50, short_max=3)
    assert meta["groups"].count("short") == 3 and meta["long_tokens"] == 50
    z = np.load(ref, allow_pickle=False)
    assert [len(z[f"ids{n}"]) for n, g in enumerate(meta["groups"]) if g == "long"] == [50]
    assert len(qg.build_inputs(adapter(), 0, 2)) == 2                 # --ctx-long 0: no long group
    assert qg.evaluate(z, [qg.run_all(adapter(), qg.build_inputs(adapter(), 50, 3)) for _ in range(2)])["verdict"] == "PASS"
    rep = str(tmp_path / "rep.json")
    assert qg.main(["check", "--adapter", "test_quality_gate_adapters:_cli_adapter", "--ref", ref, "--out", rep]) == 0
    assert qg.main(["check", "--adapter", "test_quality_gate_adapters:_cli_adapter", "--ref", ref, "--out", rep, "--ctx-long", "60"]) == 3


def _cli_adapter(arg): return adapter()
def test_ernie_pkg_tiny_end_to_end(tmp_path, monkeypatch):
    """Tiny ERNIE through ernie_pkg on mx.cpu: chunk-size invariance, gate self-check PASS, fake-quantised variant FAIL.
    Needs ERNIE_REF_DIR (tiny_config.json + ref_tiny.py), make_tiny_ernie on sys.path and kyojin_mlx (KYOJIN_MLX_PATH); skipped otherwise."""
    mx = pytest.importorskip("mlx.core")
    ref = os.environ.get("ERNIE_REF_DIR")
    if not ref or not os.path.exists(os.path.join(ref, "ref_tiny.py")): pytest.skip("ERNIE_REF_DIR not set")
    pytest.importorskip("make_tiny_ernie"); pytest.importorskip("tokenizers")
    kp = os.environ.get("KYOJIN_MLX_PATH")
    if kp: monkeypatch.syspath_prepend(kp)
    pytest.importorskip("kyojin_mlx.ernie5_5")
    import make_tiny_ernie
    mx.set_default_device(mx.cpu)
    src = tmp_path / "bf16"
    monkeypatch.setattr(sys, "argv", ["mk", str(src), "--ref-dir", ref, "--keep-size"]); make_tiny_ernie.main()
    tk = os.environ.get("ERNIE_TOK") or os.path.join(ref, "..", "_tiny_serve", "tokenizer.json")
    if not os.path.exists(tk): pytest.skip("no tiny tokenizer.json (ERNIE_TOK)")
    a64, a5 = qa.mlx_pkg(f"dir={src} tok={tk} chunk=64"), qa.mlx_pkg(f"dir={src} tok={tk} chunk=5")
    ids = a64.tokenize("The quality gate compares next-token distributions of two models.")[:40]
    la = a64.logits(ids)
    assert la.shape[0] == len(ids) and np.isfinite(la).all()
    assert np.abs(la - a5.logits(ids)).max() < 1e-3                      # chunks continue the same cache
    items = qg.build_inputs(a64)[:3]
    ids_runs = [qg.run_all(a64, items) for _ in range(2)]                # 3 prompts only; the full make_ref/check CLI is in docs/QUALITY_GATE_ERNIE.md
    class Z(dict):
        files = ()
    zz = Z(); zz["meta"] = json.dumps({"groups": [g for g, _, _ in items], "topk": 256})
    for n, (g, _, i) in enumerate(items):
        idx, top, tail = qg.pack_ref(ids_runs[0][n], 256); zz[f"idx{n}"], zz[f"top{n}"], zz[f"tail{n}"] = idx, top, tail
    assert qg.evaluate(zz, ids_runs)["verdict"] == "PASS"
    noisy = [[l + np.random.RandomState(1).randn(*l.shape).astype(np.float32) * 0.5 for l in r] for r in ids_runs]
    assert qg.evaluate(zz, noisy)["verdict"] == "FAIL"


def test_old_names_are_aliases_and_unknown_type_is_clear():
    assert qa.ernie_rocm is qa.rocm_graph and qa.ernie_mlx is qa.mlx_graph and qa.ernie_pkg is qa.mlx_pkg
    assert qa._by_type(qa.PACK_LOADERS, {"model_type": "ernie5_5_moe"}, "t")[1] == "HcHybridExl3Weights"
    with pytest.raises(ValueError, match="no loader registered for model_type 'qwen9'"):
        qa._by_type(qa.PACK_LOADERS, {"model_type": "qwen9"}, "rocm_graph")


def test_lazy_topk_matches_dense_kl():
    r = np.random.RandomState(1); lg = (r.randn(30, 500) * 3).astype(np.float32)
    lse = np.log(np.exp(lg.astype(np.float64)).sum(-1)).astype(np.float32); idx = np.argsort(-lg, -1)[:, :64].astype(np.int32)
    lazy = qa.LazyTopK(np.take_along_axis(lg, idx, -1), idx, lse, 500)
    assert len(lazy) == 30 and qg.to_np(lazy) is lazy
    ref = qg.pack_ref(lg, 16)
    kl, t1 = qg.kl_vs_pack(*ref, lazy)
    assert kl.max() < 1e-4 and t1.all()


def test_dither_embed_is_plus_one_fp16_ulp_on_cpu():
    torch = pytest.importorskip("torch")
    x = torch.tensor([[0.0, 1.0, -1.0, 0.5, 3.25]], dtype=torch.float16)
    be = types.SimpleNamespace(embed=lambda ids, **k: x.clone())
    qa._dither_embed(be)
    y = be.embed([0])
    assert y.dtype == torch.float16 and y.shape == x.shape
    assert torch.equal(y, torch.nextafter(x, torch.full_like(x, float("inf"))))
    assert bool((y > x).all())
    assert torch.equal(y.view(torch.int16) - x.view(torch.int16), torch.tensor([[1, 1, -1, 1, 1]], dtype=torch.int16))
    z = torch.ones(2, 3)                                    # non-fp16 output keeps its dtype
    be32 = qa._dither_embed(types.SimpleNamespace(embed=lambda ids, **k: z))
    assert be32.embed([0]).dtype == torch.float32 and bool((be32.embed([0]) > z).all())
    assert qa._dither_embed(types.SimpleNamespace(embed=lambda ids, **k: None)).embed([0]) is None


# ---- served_pack: ref=1 and dither=1ulp (load_pack replaced by a CPU fake) ----

def _fake_pack(monkeypatch, embed_out):
    import torch
    from kyojin_core.server import graph_engine
    calls = []
    class BE(NpBackend):
        def embed(self, ids, **kw): calls.append(1); return embed_out
    pk = types.SimpleNamespace(backend=BE(), graph=graph(), weights=types.SimpleNamespace(), new_state=lambda s, sp: {},
                               tokenizer=types.SimpleNamespace(encode=lambda s: [1, 2]))
    monkeypatch.setattr(graph_engine, "load_pack", lambda path, dev: pk)
    monkeypatch.setattr(qa, "GraphRunner", None, raising=False)
    return pk, calls


def test_served_pack_dither_1ulp_embed(monkeypatch):
    torch = pytest.importorskip("torch")
    y = torch.tensor([[0.0, 1.0, -1.0, 0.3, 1000.0]], dtype=torch.float16)
    pk, calls = _fake_pack(monkeypatch, y)
    qa.served_pack("path=x device=cpu dither=1ulp")
    out = pk.backend.embed([1], norm_eps=1e-6, table=None)
    assert calls == [1] and out.dtype == torch.float16
    assert torch.equal(out, torch.nextafter(y, torch.full_like(y, float("inf"))))
    assert bool((out > y).all())
    ulp = out.float() - y.float()
    assert bool((ulp > 0).all()) and float(ulp[0, 1]) == 2.0 ** -10 and float(ulp[0, 4]) == 2.0 ** -1


def test_served_pack_dither_keeps_wide_dtype(monkeypatch):
    torch = pytest.importorskip("torch")
    y = torch.tensor([[1.0, 0.5]], dtype=torch.float32)
    pk, _ = _fake_pack(monkeypatch, y)
    qa.served_pack("path=x device=cpu dither=1ulp")
    out = pk.backend.embed([1])
    assert out.dtype == torch.float32 and torch.allclose(out - y, torch.tensor([[2.0 ** -10, 2.0 ** -11]]))


def test_served_pack_no_dither_and_bad_value(monkeypatch):
    torch = pytest.importorskip("torch")
    y = torch.ones(1, 3, dtype=torch.float16)
    pk, _ = _fake_pack(monkeypatch, y)
    orig = pk.backend.embed
    qa.served_pack("path=x device=cpu")
    assert pk.backend.embed == orig and torch.equal(pk.backend.embed([1]), y)
    with pytest.raises(ValueError):
        qa.served_pack("path=x device=cpu dither=2ulp")


def test_served_pack_ref1_disables_four_glue_ops(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.ext import portable_glue as pg
    names = ("try_portable_rope_heads", "try_portable_rmsnorm", "try_portable_hc_residual", "try_portable_tok_topk")
    for n in names: monkeypatch.setattr(pg, n, lambda *a, **k: "on", raising=False)
    other = lambda *a, **k: "keep"
    monkeypatch.setattr(pg, "try_portable_other_op", other, raising=False)
    _fake_pack(monkeypatch, None)
    qa.served_pack("path=x device=cpu ref=0")
    assert all(getattr(pg, n)() == "on" for n in names)
    qa.served_pack("path=x device=cpu ref=1")
    assert all(getattr(pg, n)() is None for n in names) and pg.try_portable_other_op() == "keep"
    assert "pure TorchRef" in qa.served_pack.__doc__ and "NOT a pure TorchRef" in qa.served_pack.__doc__
