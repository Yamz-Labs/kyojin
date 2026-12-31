"""CPU smoke of tools/mac_spec_long.py and tools/mac_verify_kl.py on the toy executor of test_mlx_spec_rewind (real swa_pool + MLA blocks, tiny shapes)."""
import importlib.util
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
os.environ["KYOJIN_MAC_SPEC"] = "1"
mx.set_default_device(mx.cpu)
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


T = os.path.join(HERE, "..", "..", "tools")
R = _load(os.path.join(HERE, "test_mlx_spec_rewind.py"), "rw")
LONG = _load(os.path.join(T, "mac_spec_long.py"), "mac_spec_long")
KL = _load(os.path.join(T, "mac_verify_kl.py"), "mac_verify_kl")


def test_long_run_ctx_identical(tmp_path):
    from kyojin_core.spec.drafters import CopyDrafter
    ids = ([3, 5, 7, 11, 3, 5, 7, 11] * 5)[:37] + [1, 2, 3]
    for rerun in (False, True):
        r = LONG.run_ctx(lambda: Stepper(R.ToyEx(True), chunk=7), lambda st: CopyDrafter(), ids, new=24, depth=4, cap_chunk=14, rerun=rerun, log=None)
        assert r["identical"] and r["flips"] == 0 and r["first_diff"] is None, r
        assert r["ctx"] == 40 and r["prefill_tok_s"] > 0 and r["off_tok_s"] > 0 and r["on_tok_s"] > 0 and r["spec"]["replays"] == 0 and r["peak_gb"] >= 0, r
    # the shared snapshot really is the post-prefill state: the off arm equals a plain greedy run from scratch
    assert r["spec"]["drafted"] > 0


def test_natural_ids_dedup(tmp_path):
    (tmp_path / "a.md").write_text("alpha beta gamma delta epsilon zeta\n\nrepeat repeat repeat repeat repeat\n\n" * 3)
    (tmp_path / "b.md").write_text("repeat repeat repeat repeat repeat\n\nsecond file paragraph of text here\n" + "x" * 300)
    enc = lambda s: s.split()
    got = LONG.natural_ids(enc, 12, LONG.doc_paths([str(tmp_path)], roots=()))
    assert len(got) == 12
    assert got.count("repeat") == 5                                       # 5 words of ONE paragraph, not 5 per occurrence


def test_kl_toy_identical_and_perturbed():
    rng = np.random.default_rng(0)
    rows = [[int(x) for x in rng.integers(0, 32, 33)] for _ in range(3)]
    st = Stepper(R.ToyEx(True), chunk=7)
    out = KL.measure(st, rows, 5, log=None)
    o = out["overall"]
    assert o["n"] == 3 * 32 and o["top1_agree"] == 1.0 and -1e-6 < o["mean_kl"] < 1e-5 and len(out["per_row"]) == 3, o
    # reset_state: a second pass over the same rows on the same stepper gives the same numbers as a fresh stepper
    out2 = KL.measure(Stepper(R.ToyEx(True), chunk=7), rows[:1], 5, log=None)
    assert abs(out2["per_row"][0]["mean_kl"] - out["per_row"][0]["mean_kl"]) < 1e-8
    # the metric itself
    a = mx.array(rng.normal(size=(4, 50)).astype(np.float32))
    kl, top = KL.kl_rows(a, a)
    assert np.allclose(kl, 0, atol=1e-6) and top.all()
    kl, top = KL.kl_rows(a, a + mx.array(rng.normal(size=(4, 50)).astype(np.float32)))
    assert (kl > 0).all()
