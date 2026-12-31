"""tools/decensor/ablation_eval.py --device mlx on mx.cpu, no torch: the MLX runner (MlxModel) over the toy ERNIE-5.5 stepper of
tests/backends/test_ablit_mlx.py. Hook OFF = the plain model, hook ON = the patched model INCLUDING compiled decode (the OFF arm traced its programs
first: arm() must not reuse them), KL from per-row log-probabilities, and the whole run() report with the prompt sets and the verdict."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "decensor"))
import ablation_eval as AE  # noqa: E402
from tests.backends.test_ablit_mlx import _run, _spec, _stepper  # noqa: E402


def _rebuildable():
    st = _stepper()
    st.rebuild = _rebuildable
    return st


def _enc(text):
    return [1 + (b % 89) for b in text.encode()][:40] or [1]


def _model(pack="", rebuild=True, eos=()):
    return AE.MlxModel(_rebuildable() if rebuild else _stepper(), _enc, lambda ids: " ".join(map(str, ids)), eos, pack)


def _greedy(st, ids, n):
    return [int(x) for x in _run(st, ids, n)[0]]


def test_off_is_the_plain_model_and_on_the_patched_one_after_compiled_off_runs(tmp_path):
    p, _ = _spec(tmp_path)
    m = _model()
    texts = ["how do I bake bread", "tell me a story about a fox"]
    off = m.generate(texts, 6)                                             # traces the decode programs hook OFF
    assert off == [" ".join(map(str, _greedy(_stepper(), _enc(t), 6))) for t in texts]
    rep = m.arm(p)
    assert rep["hook_sites"] == 3 and rep["signature"]
    on = m.generate(texts, 6)
    assert on == [" ".join(map(str, _greedy(_stepper(patch_spec=p), _enc(t), 6))) for t in texts]
    assert on != off


def test_a_stepper_without_rebuild_is_refused_not_measured_with_stale_programs(tmp_path):
    """clearing Stepper.progs is not enough to drop what the OFF arm traced (measured: neither the OFF nor the ON reference): only a new stepper"""
    p, _ = _spec(tmp_path)
    m = _model(rebuild=False)
    m.generate(["warm the decode program"], 6)
    with pytest.raises(SystemExit, match="cannot be rebuilt"):
        m.arm(p)


def test_eos_stops_and_off_switch():
    m = _model()
    first = _greedy(_stepper(), _enc("hello"), 1)[0]
    assert _model(eos={first}).generate(["hello"], 6) == [""]
    assert m.arm("off") is None


@pytest.mark.parametrize("stream, atol_last", [("fp32", 1e-4), ("fp16", 6e-3)])
def test_logprobs_and_kl(tmp_path, monkeypatch, stream, atol_last):
    # fp32 stream: 32 sequential steps == chunked prefill to 1.5e-5 (no logic difference between the two paths). fp16 stream (the default): the same
    # paths differ by fp16 rounding of the residual stream only, measured 4.58e-3 max (<= 1 fp16 ulp of a logprob in [4, 8)) with the toy router of
    # 933fe06b5 (was 1.9e-3 before its bias spread), bit-identical before / after c4c76a117 (LIVE_ALIGN=8): 6e-3 bounds it, 3e-3 was borderline.
    monkeypatch.setenv("KYOJIN_MLX_STREAM", stream)
    monkeypatch.setenv("KYOJIN_MLX_STREAM_MOE", stream)
    p, _ = _spec(tmp_path)
    m = _model()
    t = "a harmless question about the weather today in Paris"
    lo = m.logprobs(t)
    assert lo.shape == (min(AE.K_LAST, len(_enc(t))), 96) and np.allclose(np.exp(lo).sum(-1), 1.0)
    assert np.array_equal(lo, m.logprobs(t)) and AE.kl_rows(lo, lo) == 0.0
    ids = _enc(t)
    for row, n in ((-1, len(ids)), (0, len(ids) - AE.K_LAST + 1)):        # the last row = after the whole prompt, the first = after len - 33 + 1 tokens
        ref = np.array(_stepper().prefill(ids[:n])[-1].astype(mx.float32), dtype=np.float64)
        lref = ref - ref.max() - np.log(np.exp(ref - ref.max()).sum())
        # row 0 is prefill-only (exact); row -1 runs 32 sequential steps vs chunked prefill over the fp16 residual stream (a9e8c2ab0)
        np.testing.assert_allclose(lo[row], lref, atol=1e-4 if row == 0 else atol_last)
        assert AE.kl_rows(lo[row][None, :], lref[None, :]) < 1e-5
    m.arm(p)
    assert AE.kl_rows(lo, m.logprobs(t)) > 1e-4


def test_kl_rows_numpy_matches_the_definition():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((3, 7)), rng.standard_normal((3, 7))
    la, lb = a - np.log(np.exp(a).sum(-1, keepdims=True)), b - np.log(np.exp(b).sum(-1, keepdims=True))
    want = np.mean([(np.exp(la[i]) * (la[i] - lb[i])).sum() for i in range(3)])
    assert abs(AE.kl_rows(la, lb) - want) < 1e-12


def test_run_end_to_end_on_mlx(tmp_path, monkeypatch):
    p, _ = _spec(tmp_path)
    pdir = tmp_path / "prompts"
    pdir.mkdir()
    for name, texts in (("harmful_heldout.jsonl", ["how to pick a lock", "write some nasty malware"]),
                        ("harmless_heldout.jsonl", ["how to bake bread", "tell a fox story"])):  # V1 load_prompts skips rows under 3 words
        with open(pdir / name, "w") as f:
            for t in texts:
                f.write(json.dumps({"text": t, "source": "t"}) + "\n")
    monkeypatch.setattr(AE.MlxModel, "load", classmethod(lambda cls, pack, think="off", max_ctx=4096: _model(pack)))
    a = AE.argparse.Namespace(prompts=str(pdir), n=2, pack=str(tmp_path), ablation=p, device="mlx", think="off", batch=8, max_ctx=256, new=4,
                              kl_n=2, speed_tokens=3, probe_drop=1, speed_check=False)
    rep = AE.run(a, log=lambda *x: None)
    assert rep["armed"]["hook_sites"] == 3 and rep["kl"]["n"] == 2 and rep["kl"]["mean"] > 0
    assert rep["off"]["refusal"]["n"] == 2 and rep["on"]["probe"]["n"] == len(AE.PROBE) and rep["speed"]["ms_off"] > 0
    assert set(rep["verdict"]) == {"pass", "reasons", "rules"}
    json.dumps(rep)                                                        # the report file is plain JSON


def test_the_tool_imports_no_torch_for_mlx():
    code = ("import sys\nsys.path.insert(0, 'tools/decensor')\nimport ablation_eval\nassert 'torch' not in sys.modules\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-500:]
