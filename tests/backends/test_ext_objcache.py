# SPDX-License-Identifier: MIT
"""the object cache of the extension build: a hit needs the same text, reachable headers and flags; the checkout does not matter"""
import os
import stat
import sys

from kyojin_core.ext import objcache


def _tree(tmp, name):
    r = tmp / name
    (r / "csrc" / "sub").mkdir(parents=True)
    (r / "csrc" / "a.cu").write_text('#ifdef DEVICE\n#include "sub/b.cuh"\n#endif\nint a;\n')
    (r / "csrc" / "sub" / "b.cuh").write_text('#include "c.h"\n')
    (r / "csrc" / "c.h").write_text("int c;\n")
    (r / "csrc" / "other.h").write_text("int o;\n")
    return r


def test_objcache(tmp_path):
    log, cc = tmp_path / "log", tmp_path / "cc"
    cc.write_text(f"#!{sys.executable}\nimport sys\na = sys.argv\nopen({str(log)!r}, 'a').write('x')\nopen(a[a.index('-o') + 1], 'w').write('obj')\n")
    cc.chmod(cc.stat().st_mode | stat.S_IXUSR)

    def run(r, *flags, salt="t1"):
        out = r / "a.o"
        out.unlink(missing_ok=True)
        assert objcache.main([str(r), salt, str(tmp_path / "cache"), str(cc), "-MD", "-MF", str(out) + ".d", f"-I{r / 'csrc'}", *flags, "-c", str(r / "csrc" / "a.cu"), "-o", str(out)]) == 0
        assert out.read_text() == "obj"
        return len(log.read_text())

    one, two = _tree(tmp_path, "one"), _tree(tmp_path, "two")
    assert run(one) == 1 and run(one) == 1
    assert run(two) == 1                                             # another checkout, same text
    assert "sub/b.cuh" in (two / "a.o.d").read_text().replace(os.sep, "/")
    (two / "csrc" / "other.h").write_text("int o2;\n")
    assert run(two) == 1                                             # not reachable
    (two / "csrc" / "c.h").write_text("int c2;\n")
    assert run(two) == 2 and run(one) == 2                           # reached through a header under a condition
    assert run(one, "-O1") == 3 and run(one, salt="t2") == 4
    (one / "csrc" / "a.cu").write_text("#include HEADER\n")
    assert run(one) == 5
    (one / "csrc" / "other.h").write_text("int o3;\n")
    assert run(one) == 6                                             # a macro include: any file may be the one
