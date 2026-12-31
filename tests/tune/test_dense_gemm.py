"""kyojin_core.tune.dense_gemm on torch CPU: keys, the three variants agree, the tuner picks a valid one and apply() runs it."""
import os

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.tune import Store, Tuner, dense_gemm as DG  # noqa: E402
from kyojin_core.backends.torch_tune_hooks import TorchBackend  # noqa: E402


def test_key_buckets_rows():
    assert DG.key_of(3667, 3072, 16384, torch.float16) == ("float16", 3072, 16384, 3712)
    assert DG.key_of(4096, 8, 8, torch.float32) == ("float32", 8, 8, 4096)
    assert DG.bucket(1) == 128 and DG.bucket(128) == 128 and DG.bucket(129) == 256


def test_variants_agree_and_apply_matches():
    x, w = torch.randn(37, 64), torch.randn(48, 64)
    ref = torch.nn.functional.linear(x, w)
    for name, wl in (("tn", w), ("pad", w), ("nn", w.t().contiguous())):
        y = DG.apply(name, x, wl)
        assert y.shape == (37, 48) and torch.allclose(y, ref, atol=1e-4), name


def test_tuner_picks_a_valid_variant_on_cpu(tmp_path):
    be = TorchBackend("cpu")
    tu = Tuner(be, Store(be.validators(), dir=str(tmp_path), seed_dir=""), mode="first", reps=1, warm=0)
    name = DG.choose(tu, 100, 48, 64, torch.float32, device="cpu")
    assert name in ("tn", "pad", "nn")
    ent = tu.entries(DG.op_for("cpu"))["float32|48|64|128"]
    assert set(ent["ms"]) == {"tn", "pad", "nn"} and not ent["invalid"]


def test_pad_variant_never_offered_when_the_bucket_has_no_room():
    op = DG.make_op("cpu", 128)
    assert "pad" in op.applicable(("float32", 8, 8, 256)) and "pad" not in op.applicable(("float32", 8, 8, 64))


def test_process_tuner_queues_unless_deterministic(monkeypatch, tmp_path):
    from kyojin_core import tune
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("KYOJIN_DETERMINISTIC", raising=False)
    monkeypatch.setattr(tune, "_PROC", {})
    monkeypatch.setattr(tune, "_TUNERS", [])
    assert DG.stored("cpu", 100, 48, 64, torch.float32) is None
    t = tune.process_tuner("cpu")
    assert t.pending() == 1 and tune._TUNERS == [t]
    monkeypatch.setenv("KYOJIN_DETERMINISTIC", "1")
    assert DG.stored("cpu", 300, 48, 64, torch.float32) is None and t.pending() == 1      # not queued: no pick change mid-process
    t.reps, t.warm = 1, 0
    assert tune.idle_all(0.0) == 1
    assert DG.stored("cpu", 100, 48, 64, torch.float32) in ("tn", "pad", "nn")            # measured picks apply under determinism too
    assert os.path.isfile(tmp_path / ".cache" / "kyojin" / "tune" / "dense_gemm_b128.json")
