"""Pins the Metal source text generated per quant format (format dispatch tables must not change a byte)."""
import hashlib
import itertools
import json
import pathlib

import pytest

pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import foreign_metal as FM  # noqa: E402


def _cases():
    for f in FM.FORMATS:
        for g, glu in itertools.product((False, True), repeat=2):
            for p in (False, True):
                if not (g and p):
                    yield f"gemv_{f}_{g}{glu}{p}", lambda f=f, g=g, glu=glu, p=p: FM.gemv_source(f, 2, g, glu, p)
        yield f"gemvrg_{f}", lambda f=f: FM.gemv_source(f, 4, rowgs=True)
        yield f"mma_{f}", lambda f=f: FM.mma_source(f, 2)
        yield f"deq_{f}", lambda f=f: FM.dequant_source(f)
        yield f"hdr_{f}", lambda f=f: FM.header(f)
    for f in FM.META8:
        for g, glu, xin, yo in itertools.product((False, True), (False, True), FM.GEMV8_XIN, FM.GEMV8_YOUT):
            yield f"g8_{f}_{g}{glu}{xin}{yo}", lambda f=f, g=g, glu=glu, xin=xin, yo=yo: FM.gemv_source(f, 2, g, glu, xin=xin, yout=yo)
        yield f"d8_{f}", lambda f=f: FM.dequant_source(f)
        yield f"h8_{f}", lambda f=f: FM.header(f)
        for h in (False, True):
            yield f"m8_{f}_{h}", lambda f=f, h=h: FM.mma_source(f, 1, half_a=h)
    for f in FM.FORMATSK:
        for g, glu in itertools.product((False, True), repeat=2):
            yield f"gk_{f}_{g}{glu}", lambda f=f, g=g, glu=glu: FM.gemv_source(f, 2, g, glu)
        yield f"dk_{f}", lambda f=f: FM.dequant_source(f)


def digest():
    out = {}
    for k, fn in _cases():
        try:
            out[k] = hashlib.sha1(str(fn()).encode()).hexdigest()[:12]
        except Exception as e:  # a case that raised must keep raising the same way
            out[k] = "ERR:" + type(e).__name__
    return out


GOLDEN = json.loads((pathlib.Path(__file__).with_name("foreign_metal_sources.golden.json")).read_text())


def test_sources_pinned():
    d = digest()
    assert len(d) > 50
    assert d == GOLDEN
