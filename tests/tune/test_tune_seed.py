"""tools/tune_seed.py on CPU: classes from a census, keys per op, a seed file a fresh store then serves with zero timing."""
import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools"))
import tune_seed as TS  # noqa: E402

from kyojin_core import tune  # noqa: E402
from kyojin_core.tune import Store, Tuner  # noqa: E402
from kyojin_core.backends.torch_tune_hooks import TorchBackend  # noqa: E402


def test_census_classes_keep_2d_fp16_tn_only(tmp_path):
    rows = [{"op": "mm", "B": 1, "layout": "TN", "dtype": "Half", "N": 48, "K": 64},
            {"op": "addmm", "B": 1, "layout": "TN", "dtype": "Half", "N": 32, "K": 64},
            {"op": "bmm", "B": 4, "layout": "TN", "dtype": "Half", "N": 8, "K": 8},
            {"op": "mm", "B": 1, "layout": "NN", "dtype": "Half", "N": 9, "K": 9},
            {"op": "mm", "B": 1, "layout": "TN", "dtype": "float", "N": 7, "K": 7}]
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"shapes": rows}))
    assert TS.census_classes([str(p)]) == {(48, 64), (32, 64)}


def test_seed_written_then_served_from_a_fresh_store_without_timing(tmp_path, monkeypatch):
    TS.main(["dense_gemm", "--shapes", "48:64", "--max-m", "256", "--device", "cpu", "--reps", "1", "--out-dir", str(tmp_path / "seed")])
    from kyojin_core.tune import dense_gemm as DG
    be = TorchBackend("cpu")
    f = tmp_path / "seed" / f"dense_gemm_b128_{be.validators()['arch']}.json"
    d = json.load(open(f))
    assert set(d["entries"]) == {"float16|48|64|128", "float16|48|64|256"} and d["validators"]["op"] == "dense_gemm_b128"
    calls = []
    tu = Tuner(be, Store(be.validators(), dir=str(tmp_path / "fresh"), seed_dir=str(tmp_path / "seed")), mode="idle",
               timer=lambda fn, inputs: calls.append(1) or 1.0)
    assert tu.lookup(DG.op_for("cpu"), ("float16", 48, 64, 256)) == d["entries"]["float16|48|64|256"]["pick"]
    assert calls == [] and tu.pending() == 0


def test_unknown_op_and_no_class_are_refused(tmp_path):
    with pytest.raises(SystemExit):
        TS.main(["nope", "--shapes", "8:8", "--device", "cpu"])
    with pytest.raises(SystemExit):
        TS.main(["dense_gemm", "--device", "cpu"])
