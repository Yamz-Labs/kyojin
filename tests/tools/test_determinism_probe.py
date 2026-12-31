"""CPU tests of tools/determinism_probe.py on the tiny random ERNIE-5.5 model (tests/ernie55/synth.py, TorchRef): the engine must come out
'no difference' end to end and node by node; an injected non-deterministic block must be found as the first differing node."""
import os
import sys

import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests", "ernie55"))
import determinism_probe as dp
import synth
from kyojin_core.add.wire import GraphRunner
from kyojin_core.backends.torch_ref import TorchRef, new_state
from kyojin_core.graph.builders import build
from kyojin_core.graph.builders import hc_hybrid as B55


def _runner(monkeypatch, backend=None):
    monkeypatch.setattr(B55, "map_config", lambda c: None)          # the strict checks pin the 43-layer model
    c = synth.config()
    return GraphRunner(build(c), backend or TorchRef(), synth.weights(c), new_state, lambda ids: torch.tensor(ids, dtype=torch.long))


IDS = torch.randint(0, 96, (300,), generator=torch.Generator().manual_seed(3)).tolist()     # 300 tokens: crosses pool blocks (ratio 128) and the window


def test_tiny_ernie_no_difference(monkeypatch):
    r = _runner(monkeypatch)
    rep = dp.probe(r, IDS, chunks=(96, 300), runs=2, toggles=("base", "deterministic", "moe_comb_only"), node_chunks=(96,), log=lambda s: None)
    assert len(rep["e2e"]) == 6 and all(e["deterministic"] for e in rep["e2e"])
    for e in rep["e2e"]:
        v = e["vs_run0"][0]
        assert v["max_abs"] == 0.0 and v["kl_mean"] == 0.0 and v["top1_flip"] == 0.0 and v["first_pos"] is None and v["n_pos_diff"] == 0
    n = rep["nodes"][0]
    assert n["deterministic"] and n["n_diffs"] == 0 and n["first"] is None and n["positions"] == 300
    assert rep["verdict"]["base_deterministic"] == {"96": True, "300": True} and rep["verdict"]["toggles_that_remove_it"] == []
    assert os.environ.get("KYOJIN_DETERMINISTIC") is None and not torch.are_deterministic_algorithms_enabled()      # toggles restored


def test_lockstep_equals_executor_run(monkeypatch):
    r = _runner(monkeypatch)
    with torch.no_grad():
        c1, c2 = dp.new_cache(r, len(IDS)), dp.new_cache(r, len(IDS))
        for a in range(0, len(IDS), 128):
            part = IDS[a:a + 128]
            ref = dp.run_chunk(r, c1, part)
            r.ex.state = c2.states
            rec = []
            out = dp.lockstep_chunk(r.ex, dp.inputs(r, c2, part), rec, 0, a)["logits"]
            c2.pos += len(part)
            assert rec == [] and ref.shape == (len(part), 96)
            assert torch.equal(ref, out.float().reshape(len(part), -1))


class NoisyRef(TorchRef):
    """non-deterministic hc_residual in layer 2 (unseeded noise): the probe must point at it"""
    def hc_residual(self, x, post, out, comb=None):
        y = super().hc_residual(x, post, out, comb)
        if getattr(self, "_cur", None) is not None and self._cur.id == "l2.res2":
            y = y + torch.randn(y.shape) * 1e-6
        return y

    def plan_graph(self, graph):          # node-aware: the executor sets self._cur
        return True


def test_injected_nondeterminism_is_located(monkeypatch):
    r = _runner(monkeypatch, NoisyRef())
    rep = dp.probe(r, IDS[:160], chunks=(80,), runs=2, toggles=("base",), node_chunks=(80,), log=lambda s: None)
    e = rep["e2e"][0]
    assert not e["deterministic"] and e["vs_run0"][0]["first_pos"] == 0 and e["vs_run0"][0]["max_abs"] > 0
    n = rep["nodes"][0]
    assert n["first"]["node"] == "l2.res2" and n["first"]["block"] == "hc_residual" and n["first"]["layer"] == 2 and n["first"]["chunk"] == 0
    assert set(n["by_block"]) == {"hc_residual"} and n["by_block"]["hc_residual"]["nodes"] == 1 and n["by_block"]["hc_residual"]["diffs"] == 2
    assert 1e-7 < n["by_block"]["hc_residual"]["max_abs"] < 1e-4 and list(n["hist_max_abs"]["hc_residual"]) in (["1e-6"], ["1e-5"], ["1e-7"])


def test_toggled_restores_env(monkeypatch):
    with dp.toggled("torch_det"):
        assert torch.are_deterministic_algorithms_enabled()
    assert not torch.are_deterministic_algorithms_enabled()


def test_custom_toggle_cli_parse(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(dp, "build_ernie_runner", lambda *a: _runner(monkeypatch))
    monkeypatch.setattr(dp, "probe", lambda r, ids, ch, runs, tg, nc, table, log: seen.update(tg=tg, ch=ch, nc=nc, t=table["mine"][0]) or {"verdict": {}})
    out, done = tmp_path / "d.json", tmp_path / "d.done"
    dp.main(["--pack", "x", "--random", "50", "--chunks", "16", "--nodes", "", "--toggles", "torch_det", "--toggle", "mine:KYOJIN_X=1,KYOJIN_Y=2",
             "--out", str(out), "--done", str(done)])
    assert seen == {"tg": ["base", "torch_det", "mine"], "ch": [16], "nc": [], "t": {"KYOJIN_X": "1", "KYOJIN_Y": "2"}}
    assert out.exists() and done.read_text() == "ok\n"
