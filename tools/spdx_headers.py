# SPDX-License-Identifier: MIT
"""One-shot SPDX header pass (run once at code freeze): every tracked kyojin_core / tools .py gets exactly one SPDX line.

  python tools/spdx_headers.py --check     list the files that would change (exit 1 if any)
  python tools/spdx_headers.py --apply     write them

Rule: V2 is MIT (same as 1.x); every tracked file gets MIT (third-party files named in NOTICE also carry MIT).
OTHER_LICENSE files are not MIT: they state their licence in words and are never stamped.
An existing SPDX line is kept when it already says MIT, replaced otherwise.
The line goes first, after a shebang and before a coding cookie or the docstring."""
from __future__ import annotations

import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VENDORED = ("kyojin_core/ext/csrc/", "kyojin_core/ext/fla/", "kyojin_core/ext/gdn_fn/", "kyojin_core/ext/attn_fn/",
            "kyojin_core/ext/exl3_linear.py")
SPDX = re.compile(r"^#\s*SPDX-License-Identifier:\s*(\S+)\s*$")


THIRD_PARTY = (  # files outside the vendored dirs with third-party text (each one is named in NOTICE; tests/tools/test_spdx_headers.py checks it)
    "kyojin_core/ref/exl3.py", "kyojin_core/graph/exl3_layout.py", "tools/conv/vendor/conv_viterbi.py", "tools/conv_generic.py",   # exllamav3
    "kyojin_core/weights/ggml_grids.py", "kyojin_core/weights/ggml_grids_gen.py", "kyojin_core/weights/ggml_seeds.py",
    "kyojin_core/weights/ids/gguf_pre.py",                                                                                                # llama.cpp
    "kyojin_core/ext/mlx/sparse_attn.py", "kyojin_core/ext/mlx/mla_flash_pf.py",                                                     # mlx-serve
)

OTHER_LICENSE = ("kyojin_core/chat/ernie_decoding.py", "kyojin_core/chat/ernie_encoding.py")   # vendored, Apache-2.0 (named in NOTICE)


def fix(text: str, lic: str) -> str:
    """text with exactly one SPDX line saying `lic`, placed after the shebang"""
    lines = text.split("\n")
    head = [lines.pop(0)] if lines and lines[0].startswith("#!") else []
    lines = [ln for ln in lines if not SPDX.match(ln)]
    return "\n".join(head + [f"# SPDX-License-Identifier: {lic}"] + lines)


def plan(root: str = ROOT, files=None, notice: str | None = None) -> dict:
    """path -> new text, for the files whose header is wrong (missing, duplicated or the other licence)"""
    if files is None:
        out = subprocess.run(["git", "ls-files", "kyojin_core/*.py", "tools/*.py"], cwd=root, capture_output=True, text=True, check=True)
        files = out.stdout.split()
    if notice is None:
        notice = open(os.path.join(root, "NOTICE"), encoding="utf-8").read()
    todo = {}
    for f in files:
        if f in OTHER_LICENSE:
            continue
        text = open(os.path.join(root, f), encoding="utf-8").read()
        have = [m.group(1) for m in (SPDX.match(ln) for ln in text.split("\n")[:3]) if m]
        if f.startswith(VENDORED) and f not in THIRD_PARTY and have:
            lic = have[0]                                         # a vendored dir also holds our own helpers: their existing line stands
        else:
            lic = "MIT"
        new = fix(text, lic)
        if new != text:
            todo[f] = new
    return todo


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    todo = plan()
    if "--apply" in argv:
        for f, text in todo.items():
            with open(os.path.join(ROOT, f), "w", encoding="utf-8") as fh:
                fh.write(text)
        print(f"spdx: {len(todo)} files written")
        return 0
    for f in sorted(todo):
        print(f)
    print(f"spdx: {len(todo)} files to change")
    return 1 if todo else 0


if __name__ == "__main__":
    sys.exit(main())
