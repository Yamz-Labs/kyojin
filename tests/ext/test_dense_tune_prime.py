"""dense_tune.prime is a no-op off ROCm / with the tuner disabled / without a cache file, and never raises."""
import pytest
torch = pytest.importorskip("torch")

from kyojin_core.ext import dense_tune


def test_noop_without_hip(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert dense_tune.prime(5.0) == (0, 0.0)


def test_noop_when_disabled_or_no_file(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", "6.0", raising=False)
    monkeypatch.setenv("EXL3_DENSE_GEMM_TUNE", "0")
    assert dense_tune.prime(5.0) == (0, 0.0)
    monkeypatch.setenv("EXL3_DENSE_GEMM_TUNE", "1")
    monkeypatch.setenv("EXL3_DENSE_GEMM_TUNE_FILE", str(tmp_path / "none.txt"))
    monkeypatch.setattr(dense_tune, "seed", lambda *a, **k: 0)     # the shipped seed would create the file: this case has none
    assert dense_tune.prime(5.0) == (0, 0.0)


def test_complete_cache_needs_no_work(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", "6.0", raising=False)
    f = tmp_path / "t.txt"
    f.write_text("".join(f"tag|gfx|x 64 32 {mc} 0 0 5\n" for mc in range(256, 513, 256)))
    monkeypatch.setenv("EXL3_DENSE_GEMM_TUNE_FILE", str(f))
    monkeypatch.setattr("kyojin_core.ext.load_ext", lambda: object())
    assert dense_tune.prime(5.0, max_class=512) == (0, 0.0)


def test_missing_keys_hot_class_only_with_full_layout_key():
    lines = ["tag|gfx|x 64 32 512 1 0 5", "tag|gfx|x 64 32 512 3 0 5", "tag|gfx|x 64 32 256 3 0 5", "tag|gfx|x 128 32 256 1 1 0"]
    todo, shapes = dense_tune.missing_keys(lines, 512)
    assert shapes == 3
    # the padded-pitch shape (ldn 3) is a key of its own: found at 512, so only the missing shape (128, 32, ldn 1, fp32) is queued, at the hot class only
    assert todo == [(128, 32, 1, 1, 512)]
    todo2, _ = dense_tune.missing_keys(lines, 768)
    assert {t[:4] for t in todo2} == {(64, 32, 1, 0), (64, 32, 3, 0), (128, 32, 1, 1)} and all(t[4] == 768 for t in todo2)


def test_missing_keys_ignores_foreign_tag():
    lines = ["old|gfx|x 64 32 512 1 0 5", "new|gfx|x 128 32 256 1 0 0"]
    todo, _ = dense_tune.missing_keys(lines, 512)
    assert (64, 32, 1, 0, 512) in todo and (128, 32, 1, 0, 512) in todo   # the running library's tag (last line) owns none of them
