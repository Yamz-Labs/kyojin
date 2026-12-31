"""smoke_matrix cold-prompt salt per measurement pass (12-13: a retry re-sent the identical cold 8K prompt and the prompt-end
prefix snapshot answered it -> 'cold prefill reported cached tokens' -> REJECT)."""
import re
import subprocess
from pathlib import Path

SRC = (Path(__file__).resolve().parents[1] / "tools" / "smoke_matrix.sh").read_text()


def _salt_expr():
    m = re.search(r'--prompt-salt "(\$\(.*?\))"\)\s*$', SRC, re.M)
    assert m, "run_cmd must pass --prompt-salt"
    return m.group(1)


def _salt(attempt):
    env = {"PATH": "/usr/bin:/bin"}
    if attempt is not None:
        env["SMOKE_ATTEMPT"] = str(attempt)
    return subprocess.run(["bash", "-c", f'echo "{_salt_expr()}"'], env=env, capture_output=True, text=True,
                          check=True).stdout.strip()


def test_first_pass_keeps_byte_identical_salt():
    assert _salt(None) == "s0"
    assert _salt(1) == "s0"


def test_retry_pass_gets_a_new_salt():
    assert _salt(2) == "s0r2"
    assert _salt(3) == "s0r3"
    assert len({_salt(1), _salt(2), _salt(3)}) == 3


def test_attempt_reaches_the_locked_run():
    locked = [l for l in SRC.splitlines() if "bash -c" in l and "declare -f run_one_model" in l]
    assert len(locked) == 2
    for l in locked:
        assert "SMOKE_ATTEMPT='${SMOKE_ATTEMPT:-1}'; run_one_model" in l


def test_retry_loop_sets_the_attempt():
    assert re.search(r"for _retry_attempt in 1 2; do\n\s+SMOKE_ATTEMPT=\$\(\(_retry_attempt \+ 1\)\)", SRC)
