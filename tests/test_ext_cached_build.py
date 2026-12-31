"""tools/ext_cached_build.sh: reuse an identical kyojin_ext build across worktrees, never a wrong one."""
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "ext_cached_build.sh"

FAKE_PY = """#!/bin/bash
if [ "$1" = "-c" ]; then echo "fakepy torch-${FAKE_TORCH:-2.9} cuda12 None"; exit 0; fi
# -m kyojin_core.ext.build ...: count builds, write a .so stamped with the csrc content
echo x >> "$BUILD_COUNT"
mkdir -p kyojin_core/ext/_build/cuda
cat kyojin_core/ext/csrc/k.cu > kyojin_core/ext/_build/cuda/kyojin_ext.so
"""


def _repo(path: Path, src: str) -> Path:
    path.mkdir()
    (path / "kyojin_core/ext/csrc").mkdir(parents=True)
    (path / "kyojin_core/ext/csrc/k.cu").write_text(src)
    (path / "kyojin_core/ext/build.py").write_text("# build\n")
    g = lambda *a: subprocess.run(["git", "-C", str(path), *a], check=True, capture_output=True)
    g("init", "-q")
    g("add", "-A")
    g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    return path


def _run(repo: Path, tmp: Path, **env):
    py = tmp / "fakepy"
    if not py.exists():
        py.write_text(FAKE_PY)
        py.chmod(0o755)
    e = dict(os.environ, KYOJIN_EXT_CACHE=str(tmp / "cache"), BUILD_COUNT=str(tmp / "count"))
    e.update(env)
    r = subprocess.run(["bash", str(SCRIPT), "cuda", str(py), "--jobs", "8"], cwd=repo, env=e,
                       check=True, capture_output=True, text=True)
    return r.stdout


def _builds(tmp: Path) -> int:
    c = tmp / "count"
    return len(c.read_text().split()) if c.exists() else 0


def test_ext_cache_hit_miss_and_safety(tmp_path):
    a = _repo(tmp_path / "a", "v1")
    assert "stored" in _run(a, tmp_path) and _builds(tmp_path) == 1
    so = "kyojin_core/ext/_build/cuda/kyojin_ext.so"
    sha = subprocess.run(["git", "-C", str(a), "rev-parse", "HEAD:kyojin_core/ext/csrc"],
                         capture_output=True, text=True).stdout.strip()
    assert (a / ".built_cuda_ext").read_text().strip() == sha       # marker gate_queue prepare() checks

    b = _repo(tmp_path / "b", "v1")                                  # another worktree, same sources
    assert "hit" in _run(b, tmp_path) and _builds(tmp_path) == 1
    assert (b / so).read_text() == "v1"

    c = _repo(tmp_path / "c", "v2")                                  # different sources -> build
    assert "stored" in _run(c, tmp_path) and _builds(tmp_path) == 2
    assert (c / so).read_text() == "v2"

    d = _repo(tmp_path / "d", "v1")                                  # other torch -> never reuse
    _run(d, tmp_path, FAKE_TORCH="2.10")
    assert _builds(tmp_path) == 3

    e = _repo(tmp_path / "e", "v1")                                  # uncommitted ext edit -> no cache
    (e / "kyojin_core/ext/csrc/k.cu").write_text("v1-dirty")
    out = _run(e, tmp_path)
    assert "hit" not in out and "stored" not in out and (e / so).read_text() == "v1-dirty"

    f = _repo(tmp_path / "f", "v1")                                  # disabled
    assert "hit" not in _run(f, tmp_path, KYOJIN_EXT_CACHE="off")
