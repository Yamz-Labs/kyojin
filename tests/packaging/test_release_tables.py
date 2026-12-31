import importlib.util
import pathlib

p = pathlib.Path(__file__).resolve().parents[2] / "packaging" / "release_tables.py"
spec = importlib.util.spec_from_file_location("release_tables", p)
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)


def row(**k):
    d = {"machine": "mac", "model": "m", "metric": "decode", "ctx": "8K", "v2": None, "ratio": None, "carried": False, "status": "NOT MEASURED"}
    d.update(k)
    return d


def test_cells_and_missing():
    md = rt.render([row(v2=123.4, ratio=1.05, carried=True), row(metric="prefill", ctx=None)])
    assert "123* (1.05x)" in md and "| ? |" in md and "### Mac Studio" in md


def test_machine_filter():
    md = rt.render([row(), row(machine="rtx")], "rtx")
    assert "RTX 3090" in md and "Mac Studio" not in md
