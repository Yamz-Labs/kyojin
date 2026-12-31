"""tools/ab.sh takes the gpulock once per arm run (each A / B rep), not once around the whole A/B."""
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_one_lock_per_arm_run(tmp_path):
    gl, calls = tmp_path / "gl", tmp_path / "calls"
    gl.write_text(f'#!/bin/bash\necho "$1" >> {calls}\nshift\nexec "$@"\n')
    gl.chmod(0o755)
    env = {**os.environ, "GPULOCK_BIN": str(gl)}
    r = subprocess.run(["bash", os.path.join(ROOT, "tools", "ab.sh"), "--machine", "rocm-apu-b", "--reps", "3", "--env-a", "X=1", "--env-b", "X=2", "--", "bash", "-c", "echo $X"],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    assert calls.read_text().split() == ["rocm-apu-b"] * 6
    assert "A: med=1.0000" in r.stdout and "B: med=2.0000" in r.stdout


def test_no_lock_skips_gpulock(tmp_path):
    env = {**os.environ, "GPULOCK_BIN": str(tmp_path / "missing")}
    r = subprocess.run(["bash", os.path.join(ROOT, "tools", "ab.sh"), "--machine", "rocm-apu-b", "--reps", "2", "--no-lock", "--", "bash", "-c", "echo 5"],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
