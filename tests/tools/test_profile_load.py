import pytest
import json
import subprocess
import sys
from pathlib import Path


def test_profile_load_synthetic_cpu(tmp_path):
    pytest.importorskip("torch")                     # runs torch code: skipped in the torch-less (MLX) venv
    root = Path(__file__).resolve().parents[2]
    out = tmp_path / "o.json"
    subprocess.run([sys.executable, str(root / "tools" / "profile_load.py"), "synthetic", str(out)], check=True, cwd=root, capture_output=True)
    r = json.loads(out.read_text())
    assert r["synthetic"] and [s["name"] for s in r["stages"]][-1] == "weights.experts" and r["by_kind"]


def test_profile_load_synthetic_qwen_and_pack_dir(tmp_path):
    """any family: synthetic Qwen-style pack, then a real pack dir (config.json model_type decides the hooks) with --weights-only"""
    pytest.importorskip("torch")                     # runs torch code: skipped in the torch-less (MLX) venv
    root = Path(__file__).resolve().parents[2]
    out = tmp_path / "q.json"
    subprocess.run([sys.executable, str(root / "tools" / "profile_load.py"), "synthetic:qwen", str(out)], check=True, cwd=root, capture_output=True)
    r = json.loads(out.read_text())
    assert r["synthetic"] and r["stages"][-1]["name"].startswith("weights.read_all") and "read.many(threads)" in r["by_kind"]
    import importlib.util
    spec = importlib.util.spec_from_file_location("profile_load", root / "tools" / "profile_load.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    d = tmp_path / "pack"
    d.mkdir()
    m.qwen_pack(str(d))
    out2 = tmp_path / "p.json"
    subprocess.run([sys.executable, str(root / "tools" / "profile_load.py"), str(d), str(out2), "--weights-only", "--device", "cpu"], check=True, cwd=root, capture_output=True)
    r2 = json.loads(out2.read_text())
    assert r2["model_type"] == "qwen3" and not r2["synthetic"]


def test_triton_cache_before_and_after_measure_the_loader_dir(tmp_path):
    """the loader sets TRITON_CACHE_DIR (fastload.ensure_triton_cache) during the run: cache_before was read from ~/.triton/cache and
    cache_after from the loader's dir, so the field 'shrank' (1566 -> 521 MB on Strix). Both now read the loader's dir"""
    pytest.importorskip("torch")                     # runs torch code: skipped in the torch-less (MLX) venv
    import json
    import os
    root = Path(__file__).resolve().parents[2]
    xdg = tmp_path / "xdg"
    (xdg / "kyojin" / "triton").mkdir(parents=True)
    (xdg / "kyojin" / "triton" / "k.bin").write_bytes(b"x" * (2 << 20))
    env = {k: v for k, v in os.environ.items() if k != "TRITON_CACHE_DIR"}
    env.update(XDG_CACHE_HOME=str(xdg), HOME=str(tmp_path / "home"))
    out = tmp_path / "p.json"
    # a venv may set TRITON_CACHE_DIR at interpreter start (a site-packages .pth doing os.environ.setdefault): then "unset" cannot be
    # reached from outside and only the explicit-value half below is meaningful
    forced = subprocess.run([sys.executable, "-c", "import os; print(os.environ.get('TRITON_CACHE_DIR') or '')"], env=env,
                            capture_output=True, text=True, check=True).stdout.strip()
    if not forced:
        subprocess.run([sys.executable, str(root / "tools" / "profile_load.py"), "synthetic", str(out)], check=True, cwd=root, capture_output=True, env=env)
        rj = json.loads(out.read_text())
        t = rj["triton"]
        assert t["dir"] == str(xdg / "kyojin" / "triton") and "dir_after" not in t
        assert rj["env"]["TRITON_CACHE_DIR"] is None                         # the user's own value (unset), not the loader's default
    env["TRITON_CACHE_DIR"] = str(tmp_path / "mine")
    subprocess.run([sys.executable, str(root / "tools" / "profile_load.py"), "synthetic", str(out)], check=True, cwd=root, capture_output=True, env=env)
    rj = json.loads(out.read_text())
    assert rj["env"]["TRITON_CACHE_DIR"] == rj["triton"]["dir"] == str(tmp_path / "mine")
    t = rj["triton"] if forced else t
    if forced:                                                               # the explicit dir is the measured one, before and after
        (tmp_path / "mine" / "k.bin").write_bytes(b"x" * (2 << 20))
        subprocess.run([sys.executable, str(root / "tools" / "profile_load.py"), "synthetic", str(out)], check=True, cwd=root, capture_output=True, env=env)
        t = json.loads(out.read_text())["triton"]
    assert t["cache_before"]["dir"] == t["cache_after"]["dir"] == t["dir"]
    assert t["cache_before"]["files"] >= 1 and t["cache_before"]["MB"] >= 1.0 and t["cache_after"]["MB"] >= t["cache_before"]["MB"]
