# SPDX-License-Identifier: MIT
"""Object cache in front of the extension's device compiler (nvcc, hipcc): a file whose own text, included text and flags were compiled before, in any
checkout of this host, is copied instead of compiled. Run by ninja as `python objcache.py ROOT SALT CACHE compiler args...`.

The key holds the compiler, the arguments with ROOT (the csrc / _build parent) made relative, and the text of the source and of every file of ROOT it
can reach by #include, whatever the preprocessor conditions (host and device passes see different ones). Headers outside ROOT belong to the toolkit
and to torch: SALT names their versions. An #include through a macro makes every file of ROOT's csrc part of the key."""
from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys

LIMIT = 3 << 30           # bytes kept, least recently used objects go first
_INC = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*(?:["<]([^">\n]+)[">]|(\S))', re.M)
_TEXT = (".h", ".hpp", ".cuh", ".cu", ".hip", ".cpp", ".inc")


def launcher(compiler: str, root: str, salt: str) -> str:
    """the command that stands for `compiler` in a build of the checkout part `root`"""
    return shlex.join([sys.executable, os.path.abspath(__file__), root, salt, os.path.expanduser("~/.cache/kyojin/objects"), compiler])


def reach(src: str, dirs: list[str], root: str) -> list[str]:
    """the source and every file under `root` its #include lines can name, conditions ignored"""
    seen, todo = {os.path.realpath(src)}, [os.path.realpath(src)]
    while todo:
        f = todo.pop()
        with open(f, "rb") as h:
            text = h.read()
        for name, macro in _INC.findall(text):
            if macro:
                new = [os.path.join(d, x) for d, _, fs in os.walk(os.path.join(root, "csrc")) for x in fs if x.endswith(_TEXT)]
            else:
                new = [os.path.join(d, os.fsdecode(name)) for d in (os.path.dirname(f), *dirs)]
            for p in map(os.path.realpath, new):
                if p not in seen and p.startswith(root + os.sep) and os.path.isfile(p):
                    seen.add(p)
                    todo.append(p)
    return sorted(seen)


def key(cmd: list[str], src: str, files: list[str], root: str, salt: str) -> str:
    h = hashlib.sha256()
    cc = shutil.which(cmd[0]) or cmd[0]
    h.update(repr((salt, os.path.realpath(cc), os.path.getmtime(cc), [a.replace(root, "@") for a in cmd[1:]], os.path.realpath(src).replace(root, "@"))).encode())
    for f in files:
        with open(f, "rb") as g:
            h.update(repr((f.replace(root, "@"), hashlib.sha256(g.read()).hexdigest())).encode())
    return h.hexdigest()


def _put(src: str, dst: str) -> None:
    tmp = f"{dst}.{os.getpid()}.tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _prune(cache: str) -> None:
    rows = sorted((e.stat().st_mtime, e.stat().st_size, e.path) for e in os.scandir(cache) if e.name.endswith(".o"))
    total = sum(r[1] for r in rows)
    for _, size, path in rows:
        if total <= LIMIT:
            break
        os.unlink(path)
        total -= size


def main(argv: list[str]) -> int:
    root, salt, cache, cmd = os.path.realpath(argv[0]), argv[1], argv[2], argv[3:]
    if "-c" not in cmd or "-o" not in cmd:
        return subprocess.call(cmd)
    src, out = cmd[cmd.index("-c") + 1], cmd[cmd.index("-o") + 1]
    dirs = [a[2:] or b for a, b in zip(cmd, [*cmd[1:], ""]) if a.startswith("-I")]
    try:
        files = reach(src, dirs, root)
        obj = os.path.join(cache, key(cmd, src, files, root, salt) + ".o")
        os.makedirs(cache, exist_ok=True)
        if os.path.isfile(obj):
            os.utime(obj)
            _put(obj, out)
            if "-MF" in cmd:
                with open(cmd[cmd.index("-MF") + 1], "w") as f:
                    f.write(f"{out}: " + " ".join(p.replace(" ", "\\ ") for p in files) + "\n")
            return 0
    except OSError:
        return subprocess.call(cmd)
    rc = subprocess.call(cmd)
    if rc == 0:
        try:
            _put(out, obj)
            _prune(cache)
        except OSError as e:
            print(f"objcache: not stored: {e}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
