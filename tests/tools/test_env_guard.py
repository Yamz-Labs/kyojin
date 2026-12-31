# SPDX-License-Identifier: MIT
"""tests/env_guard.py restores the whole os.environ and torch's deterministic mode after each test: the first test leaks on purpose (a changed
or added KYOJIN_DETERMINISTIC, added variables of any name, torch deterministic flipped), the second sees everything back. Order matters inside this file
only (pytest runs a file's tests in definition order). The torch part is skipped without torch (MLX venv)."""
import os

from tests import env_guard

try:    # the backends import sets TRITON_CACHE_DIR; at collection it is part of every snapshot (a first-test import would land after the guard's snapshot)
    import kyojin_core.backends  # noqa: F401
    import kyojin_core.server.mlx_engine  # noqa: F401    (MLX_MAX_MB_PER_BUFFER)
except ImportError:
    pass

_BEFORE = {}


def test_a_leaks_on_purpose():
    _BEFORE.update(env=env_guard._snapshot())
    os.environ["KYOJIN_DETERMINISTIC"] = "1"
    os.environ["KYOJIN_ENV_GUARD_ADDED"] = "x"
    os.environ["ANY_NAME_ENV_GUARD_ADDED"] = "y"
    try:
        import torch
    except ImportError:
        return
    _BEFORE["torch"] = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(not _BEFORE["torch"], warn_only=True)


def test_b_sees_the_env_restored():
    assert _BEFORE, "runs after test_a_leaks_on_purpose"
    assert env_guard._snapshot() == _BEFORE["env"]
    assert "KYOJIN_ENV_GUARD_ADDED" not in os.environ and "ANY_NAME_ENV_GUARD_ADDED" not in os.environ
    if "torch" in _BEFORE:
        import torch
        assert torch.are_deterministic_algorithms_enabled() == _BEFORE["torch"]


def test_restore_resets_adds_and_removals(monkeypatch):
    monkeypatch.setenv("QWEN_ENV_GUARD_A", "1")
    monkeypatch.setenv("HOME_ENV_GUARD_GONE", "g")
    env0 = env_guard._snapshot()
    os.environ["QWEN_ENV_GUARD_A"] = "2"
    os.environ["OTHER_ENV_GUARD_B"] = "3"
    os.environ.pop("HOME_ENV_GUARD_GONE")
    os.environ["PYTEST_CURRENT_TEST"] = "not the guard's business"
    assert env_guard.restore(env0) == ["HOME_ENV_GUARD_GONE", "OTHER_ENV_GUARD_B", "QWEN_ENV_GUARD_A"]
    assert os.environ["QWEN_ENV_GUARD_A"] == "1" and os.environ["HOME_ENV_GUARD_GONE"] == "g" and "OTHER_ENV_GUARD_B" not in os.environ


def test_flags_of_a_module_import_reach_its_own_tests_only(tmp_path):
    """a file that sets a flag at import, collected before another one: the second must not see it (the disk KV tier of a whole suite went off this way),
    the first keeps it, in both orders"""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    (tmp_path / "pytest.ini").write_text("[pytest]\n")       # its own rootdir: a conftest.py above the temp folder puts another `tests` first
    (tmp_path / "conftest.py").write_text((root / "tests/conftest.py").read_text())
    (tmp_path / "test_sets.py").write_text("import os\nos.environ['KYOJIN_ENV_GUARD_MOD'] = '1'\n\n\n"
                                           "def test_own():\n    assert os.environ['KYOJIN_ENV_GUARD_MOD'] == '1'\n")
    (tmp_path / "test_other.py").write_text("import os\n\n\ndef test_clean():\n    assert 'KYOJIN_ENV_GUARD_MOD' not in os.environ\n")
    env = {**os.environ, "PYTHONPATH": str(root)}
    for order in (("test_sets.py", "test_other.py"), ("test_other.py", "test_sets.py")):
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *order], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and "2 passed" in r.stdout, r.stdout[-2000:] + r.stderr[-500:]


def test_the_format_server_leaves_the_flags_alone_at_import():
    import subprocess
    import sys
    code = "import os; b = dict(os.environ); import tests.formats.serve; assert dict(os.environ) == b"
    env = {k: v for k, v in os.environ.items() if k != "KYOJIN_KV_DISK_OFF"}
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60, env=env)
