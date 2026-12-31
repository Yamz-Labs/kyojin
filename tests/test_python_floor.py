"""The sources parse on the oldest Python of pyproject.toml (3.11): there an f-string holds neither its own quote nor a backslash inside braces."""
import io
import pathlib
import sys
import tokenize

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def new_fstrings(src: str) -> list:
    """lines whose f-string needs Python 3.12"""
    out, outer = [], []
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        kind = tokenize.tok_name[t.type]
        if kind == "FSTRING_END":
            outer.pop()
            continue
        quote = t.string.lstrip("rRbBfFuU")
        if outer and kind in ("STRING", "FSTRING_START") and (chr(92) in t.string or any(quote.startswith(q) for q in outer)):
            out.append(t.start[0])
        if kind == "FSTRING_START":
            outer.append(quote)
    return out


@pytest.mark.skipif(sys.version_info < (3, 12), reason="an older Python refuses such a file by itself")
def test_f_strings_parse_on_the_oldest_python():
    assert new_fstrings("""f"{g('a', "b")}"\n""") == [1]
    assert new_fstrings("""f"{g('a')}"\n""") == []
    bad = [f"{p.relative_to(ROOT)}:{n}" for d in ("kyojin_core", "tools") for p in sorted((ROOT / d).rglob("*.py"))
           for n in new_fstrings(p.read_text(encoding="utf-8"))]
    assert not bad, bad
