import os
import subprocess
import sys

TOOL = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "smoke_job.py")
PY = sys.executable


def smoke(*args, cwd=None):
    r = subprocess.run([PY, TOOL, *args], capture_output=True, text=True, cwd=cwd, timeout=60)
    return r.returncode, r.stdout


def test_ok_when_exits_zero(tmp_path):
    rc, out = smoke("--log", str(tmp_path / "l"), "--", PY, "-c", "print(1)")
    assert rc == 0 and "SMOKE OK" in out


def test_alive_at_deadline_is_ok_and_killed(tmp_path):
    rc, out = smoke("--seconds", "2", "--log", str(tmp_path / "l"), "--", PY, "-c", "import time; print('up', flush=True); time.sleep(60)")
    assert rc == 0 and "alive after 2s" in out


def test_import_error_is_env_fail(tmp_path):
    rc, out = smoke("--log", str(tmp_path / "l"), "--", PY, "-c", "import no_such_module_xyz")
    assert rc == 1 and "FAIL-ENV" in out and "import" in out


def test_missing_script_and_interpreter_fail_statically(tmp_path):
    rc, out = smoke("--log", str(tmp_path / "l"), "--", PY, "no_such_script.py")
    assert rc == 1 and "static" in out and "script" in out
    rc, out = smoke("--log", str(tmp_path / "l"), "--", "/no/such/python", "x.py")
    assert rc == 1 and "interpreter" in out


def test_runtime_failure_is_not_env(tmp_path):
    rc, out = smoke("--log", str(tmp_path / "l"), "--", PY, "-c", "raise RuntimeError('boom')")
    assert rc == 3 and "FAIL-RUN" in out


def test_job_file_and_no_gpu_env(tmp_path):
    job = tmp_path / "job.sh"
    job.write_text(f'{PY} -c "import os,sys; sys.exit(0 if os.environ.get(\'CUDA_VISIBLE_DEVICES\') == \'\' and os.environ.get(\'KYOJIN_SMOKE\') == \'1\' else 4)"\n')
    rc, out = smoke("--file", str(job), "--no-gpu", "--log", str(tmp_path / "l"))
    assert rc == 0, out
