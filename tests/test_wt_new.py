"""tools/wt_new.sh + tools/ext_check.sh: a worktree without the native kyojin_ext must fail in 1 s on the CPU, not after a gpulock wait (NativeOnlyError)."""
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_scripts_parse_and_are_executable():
    for n in ("wt_new.sh", "ext_check.sh"):
        p = os.path.join(ROOT, "tools", n)
        assert os.access(p, os.X_OK)
        assert subprocess.run(["bash", "-n", p], capture_output=True).returncode == 0


def test_ext_check_ok_on_macos_fails_on_a_tree_without_ext(tmp_path):
    r = subprocess.run([os.path.join(ROOT, "tools", "ext_check.sh"), str(tmp_path)], capture_output=True, text=True, timeout=60)
    if os.uname().sysname == "Darwin":
        assert r.returncode == 0
    else:
        assert r.returncode == 3 and "no native kyojin_ext" in r.stderr
