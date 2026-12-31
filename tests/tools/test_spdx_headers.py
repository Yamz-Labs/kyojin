"""tools/spdx_headers.py (the code-freeze SPDX pass): exactly one MIT SPDX line per file (V2 is MIT, same as 1.x).
Runs on a toy tree and in dry mode on the repo (never writes the repo)."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import spdx_headers as S  # noqa: E402

NOTICE = ""


def _tree(tmp, files):
    for f, text in files.items():
        p = os.path.join(tmp, f)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(text)
    return list(files)


def _spdx(text):
    return [ln for ln in text.split("\n") if S.SPDX.match(ln)]


def test_every_file_ends_with_exactly_one_right_line(tmp_path):
    files = {
        "kyojin_core/a.py": '"""ours, no header"""\nx = 1\n',
        "kyojin_core/b.py": "# SPDX-License-Identifier: Apache-2.0\n# SPDX-License-Identifier: Apache-2.0\nx = 1\n",   # ours, wrong and duplicated
        "kyojin_core/ext/mlx/fuse.py": "# SPDX-License-Identifier: Apache-2.0\nk = 1\n",                     # NOTICE: mlx-vlm text
        "kyojin_core/ext/csrc/x.py": "y = 2\n",                                                              # vendored dir
        "kyojin_core/ext/csrc/ours.py": "# SPDX-License-Identifier: MIT\nw = 1\n",                    # our helper in a vendored dir: kept
        "kyojin_core/ext/mlx/exl3_linear.py": "q = 1\n",                                                     # same basename as a vendored file: ours
        "tools/conv_generic.py": "#!/usr/bin/env python3\n# SPDX-License-Identifier: MIT\n# Derived from exllamav3\nz = 3\n",  # already right
        "tools/t.py": "#!/usr/bin/env python3\nprint(1)\n",
    }
    names = _tree(str(tmp_path), files)
    todo = S.plan(str(tmp_path), names, NOTICE)
    assert sorted(todo) == ["kyojin_core/a.py", "kyojin_core/b.py", "kyojin_core/ext/csrc/x.py", "kyojin_core/ext/mlx/exl3_linear.py",
                            "kyojin_core/ext/mlx/fuse.py", "tools/t.py"]
    for f, text in todo.items():
        assert _spdx(text) == ["# SPDX-License-Identifier: MIT"], f
    assert todo["tools/t.py"].startswith("#!/usr/bin/env python3\n# SPDX-License-Identifier: MIT\n")
    assert todo["kyojin_core/a.py"].endswith('"""ours, no header"""\nx = 1\n')                    # body untouched
    for f, text in todo.items():                                                                   # idempotent
        open(os.path.join(tmp_path, f), "w").write(text)
    assert S.plan(str(tmp_path), names, NOTICE) == {}


def test_repo_dry_run_keeps_the_third_party_files_mit():
    import subprocess
    if subprocess.run(["git", "rev-parse"], cwd=ROOT, capture_output=True).returncode != 0:
        import pytest
        pytest.skip("not a git checkout")
    todo = S.plan()
    for f, text in todo.items():
        lines = _spdx(text)
        assert lines == ["# SPDX-License-Identifier: MIT"], f
    for f in ("kyojin_core/weights/ids/gguf_pre.py", "kyojin_core/ext/mlx/fuse.py", "tools/conv_generic.py", "kyojin_core/ref/exl3.py"):
        assert f not in todo                                                                        # already MIT with their source line
    for f in ("kyojin_core/ext/jit.py", "kyojin_core/ext/mlx/exl3_linear.py"):
        assert f not in todo                                                                        # ours, MIT already
    assert not set(S.OTHER_LICENSE) & set(todo)                                                     # never restamped MIT


def test_third_party_list_is_named_in_notice():
    notice = open(os.path.join(ROOT, "NOTICE"), encoding="utf-8").read()
    for f in S.THIRD_PARTY + S.OTHER_LICENSE:
        assert f in notice or os.path.basename(f) in notice, f
        assert os.path.isfile(os.path.join(ROOT, f)), f
