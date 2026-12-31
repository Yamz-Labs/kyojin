"""The shipped dense-GEMM tune seed: parses, merges in front of the cache without touching existing keys."""

import pytest

torch = pytest.importorskip("torch")
DT = pytest.importorskip("kyojin_core.ext.dense_tune")


def test_shipped_seed_parses_and_has_keys():
    lines = [l for l in DT.seed_path().read_text().splitlines() if l.strip()]
    assert len(lines) > 400 and all(len(l.split()) == 7 for l in lines)


def test_seed_goes_first_keeps_existing_and_is_idempotent(tmp_path):
    s, t = tmp_path / "seed.txt", tmp_path / "c" / "tune.txt"
    s.write_text("t1|g|exact1 512 2560 4352 3 0 -5\nt1|g|exact1 640 2560 4352 1 0 -6\n")
    t.parent.mkdir()
    t.write_text("t1|g|exact1 512 2560 4352 3 0 11\nt2|g|exact1 8 8 256 1 0 7\n")
    assert DT.seed(s, t) == 1
    rows = t.read_text().splitlines()
    assert rows[0].startswith("t1|g|exact1 640") and rows[1].endswith(" 11") and rows[-1].startswith("t2|")     # existing winner kept; library tag line stays LAST
    assert DT.seed(s, t) == 0


def test_seed_creates_missing_file(tmp_path):
    s, t = tmp_path / "seed.txt", tmp_path / "x" / "tune.txt"
    s.write_text("t|g|exact1 1 2 256 1 0 3\n")
    assert DT.seed(s, t) == 1 and t.exists()
