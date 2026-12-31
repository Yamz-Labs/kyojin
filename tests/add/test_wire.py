"""kyojin add wired to the real pieces, model-free: a 3-block graph on a numpy backend, no torch, no file."""
import json

import numpy as np
import pytest

from kyojin_core.add import gate, reference, wire
from kyojin_core.add.errors import AddError, MissingBlockError
from kyojin_core.graph.spec import Graph, Node

V, D = 12, 8


class NpBackend(object):
    name = "np"

    def __init__(self, scale=1.0):
        self.scale = scale

    def embed(self, ids, *, norm_eps, table, norm=None):
        return table[np.asarray(ids)]

    def rmsnorm(self, x, *, eps, weight=None):
        y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
        return y if weight is None else y * weight

    def lm_head(self, x, *, vocab, softcap, weight):
        return self.scale * (x @ weight.T)


def graph():
    n = [Node("e", "embed", ("tokens",), ("x",), {"norm_eps": 1e-6}, {"table": "emb"}),
         Node("n", "rmsnorm", ("x",), ("h",), {"eps": 1e-6}, {"weight": "nw"}),
         Node("h", "lm_head", ("h",), ("logits",), {"vocab": V, "softcap": 0.0}, {"weight": "head"})]
    return Graph("tiny", {}, ("tokens", "pos"), ("logits",), n, {})


R = np.random.RandomState(0)
W = {"emb": R.randn(V, D), "nw": np.ones(D), "head": R.randn(V, D)}


def runner(scale=1.0):
    return wire.GraphRunner(graph(), NpBackend(scale), W.get, lambda s, spec: {}, lambda ids: np.asarray(ids))


def tok(s):
    return [ord(c) % V for c in s][:12]


def test_runner_prefill_equals_steps_and_fork():
    r = runner()
    full = r.all_logits([1, 2, 3, 4])
    c = r.make_cache()
    r.prefill_chunk(c, [1, 2])
    f = r.fork(c)
    a = r.step(r.batch([c]), np.asarray([3], np.int32))
    assert np.allclose(a[0], full[2]) and c.pos == 3 and f.pos == 2


def test_check_view_and_compare_uses_gate_bars():
    t, ref = wire.RunnerCheck(runner()), wire.RunnerCheck(runner())
    res = reference.compare(t, ref, tok)
    assert res["ok"] and res["gate"]["bar_kld"] == gate.DET_KLD and res["gate"]["bar_agree_pct"] == gate.DET_AGREE
    bad = reference.compare(wire.RunnerCheck(runner(scale=-1.0)), ref, tok)
    assert not bad["ok"]


def test_gate_numbers_are_the_rocm_apu_ones():
    assert gate.bars(100.0, 0.0) == (95.0, 8e-3)
    a, k = gate.bars(99.0, 2e-3)
    assert abs(a - 98.5) < 1e-9 and abs(k - 3e-3) < 1e-12
    assert gate.judge(98.0, 1e-3, 99.0, 2e-3)["ok"] is False


def test_flatten_and_builder_config():
    raw = {"model_type": "x", "text_config": {"model_type": "x_text", "num_hidden_layers": 3, "hidden_size": 8, "n_routed_experts": 4}}
    c = wire.flatten_config(raw)
    assert c["num_hidden_layers"] == 3 and c["model_type"] == "x" and "text_config" not in c
    b = wire.builder_config({"model_type": "x", "format": "safetensors", "raw": raw})
    assert b["block_count"] == 3 and b["expert_count"] == 4


def test_unknown_model_is_a_missing_block_report():
    cat = wire.WiredCatalog(names=[])
    cfg = {"model_type": "nonesuch", "format": "safetensors", "raw": {"model_type": "nonesuch"}}
    with pytest.raises(MissingBlockError) as e:
        cat.required_blocks(cfg)
    assert "nonesuch" in str(e.value)


def test_format_and_backend_block_checks():
    class WS:
        def formats(self):
            return {"bf16": 3, "exl3": 10}
    with pytest.raises(AddError) as e:
        wire.check_formats(WS(), "cuda")
    assert "exl3" in str(e.value)

    class Half(object):
        embed = rmsnorm = staticmethod(lambda *a, **k: None)
    with pytest.raises(MissingBlockError) as e:
        wire.check_backend_blocks(graph(), Half())
    assert "lm_head" in str(e.value)


def test_family_port_refused():
    with pytest.raises(AddError):
        wire.start_lane("/x", port=8200)


def test_skip_hook_is_incomplete_not_fail(tmp_path):
    from kyojin_core.add import run_add
    from kyojin_core.add.catalog import Catalog
    from kyojin_core.add.errors import Skip
    import struct
    d = tmp_path / "m"
    d.mkdir()
    json.dump({"model_type": "t"}, open(d / "config.json", "w"))
    (d / "a.safetensors").write_bytes(struct.pack("<Q", 2) + b"{}")

    def at(g, c):
        raise Skip("no autotune")
    rep = run_add(str(d), str(tmp_path / "o"), Catalog(["a"], {"t": ["a"]}), autotune=at)
    assert rep.ok and [s for s in rep.steps if s["name"] == "autotune"][0]["status"] == "skipped"


def test_lane_is_the_product_server(tmp_path):
    """start_lane = `python -m kyojin_core.server` child: a toy pack answers /v1/completions greedy == the in-process oracle"""
    pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    pytest.importorskip("safetensors")
    import sys
    import urllib.request
    from tests.server import test_serve_generic as G
    G.register_toy()
    try:
        pk = G.write_pack(str(tmp_path / "toy"), G.FAMILY)
        code = ("import sys; sys.path.insert(0, %r); from tests.server.test_serve_generic import register_toy; register_toy();"
                "from kyojin_core.server.__main__ import main; main(sys.argv[1:])") % G.REPO
        base, mid, stop = wire.start_lane(pk, device="cpu", port=0, sessions=2, ctx=256, wait_s=120,
                                          server_cmd=[sys.executable, "-c", code])
        try:
            assert mid == "toy" and json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"] == "toy"
            req = urllib.request.Request(base + "/v1/completions", json.dumps({"model": mid, "prompt": "abc", "max_tokens": 6, "temperature": 0}).encode(),
                                         {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=60))
            from kyojin_core.server.graph_engine import load_pack
            want, _ = G.oracle(load_pack(pk, "cpu"), "abc", 6)
            assert r["choices"][0]["text"] == want
        finally:
            stop()
    finally:
        G.unregister_toy()


def test_torch_ref_backend_through_the_graph():
    torch = pytest.importorskip("torch")
    be, ns, to_dev = wire.load_backend("torch_ref", "cpu")
    tw = {k: torch.tensor(v, dtype=torch.float32) for k, v in W.items()}
    t = wire.GraphRunner(graph(), be, tw.get, ns, to_dev)
    got = t.all_logits([1, 2, 3, 4])
    assert got.shape == (4, V) and np.allclose(got, runner().all_logits([1, 2, 3, 4]), atol=1e-4)
    c = t.make_cache()
    t.prefill_chunk(c, [1, 2, 3])
    assert np.allclose(t.step(t.batch([c]), np.asarray([4], np.int32))[0], got[3], atol=1e-4)
