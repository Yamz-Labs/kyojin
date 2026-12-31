import importlib.util
import json
import pathlib

spec = importlib.util.spec_from_file_location("scoreboard", pathlib.Path(__file__).parents[2] / "tools" / "scoreboard.py")
sb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sb)


def test_every_v1_ref_is_listed(tmp_path):
    t = [
        {"machine": "mac", "model": "qwen35", "metric": "decode", "ctx": "1K", "v1": 196.8},
        {"machine": "strix", "model": "hy4", "metric": "spec_decode", "ctx": "16K", "v1": 24.2},
        {"machine": "mac", "model": "ds41", "metric": "decode", "ctx": "8K", "v1": None},
    ]
    p = tmp_path / "t.json"
    p.write_text(json.dumps(t))
    refs = sb.target_refs(str(p))
    _rocm_k, _rocm_b = "strix" + "k", "strix" + "b"
    assert refs == {("mac", "q35", "dec1K"): 196.8, (_rocm_k, "hy4", "spec_decode16K"): 24.2, (_rocm_b, "hy4", "spec_decode16K"): 24.2}
    assert sb.target_col({"metric": "decode", "ctx": "8K"}) == "dec1u"


def test_curves_flatness(tmp_path):
    rows = [{"rung": 8192, "pf_tps": 100, "dec1_tps": 50, "key": "HIT"}, {"rung": 32768, "pf_tps": 95, "dec1_tps": 40, "key": "HIT"}]
    (tmp_path / "mac__nano__abc.json").write_text(json.dumps({"rows": rows}))
    (c,) = sb.load_curves(str(tmp_path))
    assert (c["machine"], c["model"], c["sha"]) == ("mac", "nano", "abc")
    assert c["red"] == 1 and c["ok"] == 3 and c["maxrung"] == 32768
