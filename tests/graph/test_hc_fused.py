# SPDX-License-Identifier: MIT
"""graph.hc_fused: launch geometry and fused / composite dispatch, on a recording op table (no array framework)."""
import math
from types import SimpleNamespace as NS_

import pytest

from kyojin_core.graph import hc_fused as HF

G = dict(hc=4, eps=1e-6, hc_eps=1e-6, magnitude=1.0, iters=2, fn="fn", base="base", scale="scale", norm_eps=1e-6)


def arr(T, size):
    return NS_(shape=(T, size // T))


class Composite:
    def __init__(self):
        self.calls = []

    def _log(self, name, out):
        self.calls.append(name)
        return out

    def hc_residual(self, x, post, out, comb=None):
        return self._log("hc_residual", x)

    def hc_gates(self, x, **k):
        return self._log("hc_gates", ("pre", "post", "comb"))

    def hc_collapse(self, x, pre, *, hc):
        return self._log("hc_collapse", "c")

    def rmsnorm(self, x, *, eps, weight):
        return self._log("rmsnorm", "y")


class Table(HF.FusedHcBlocks, Composite):
    fused = True
    hc_gates = Composite.hc_gates

    def cut_rows(self, out, x, *rows):
        return (x, *rows)

    def fused_ok(self, hc, x, g, *operands):
        return self.fused

    def hc_pre_fused(self, x, **k):
        return self._log("pre_fused", ("y", "pre", "post", "comb"))

    def hc_residual_pre_fused(self, *a, **k):
        return self._log("res_fused", ("s", "y", "pre", "post", "comb"))

    def hc_residual_col_norm(self, *a, **k):
        return self._log("col_norm", ("s", "y"))


@pytest.mark.parametrize("T", [1, HF.DECODE_ROWS])
def test_decode_rows_use_fused_kernels(T):
    t, x, per_row = Table(), arr(T, T * 16), arr(T, T * 4)
    assert t.hc_pre_norm(x, **G) == ("y", "post", "comb")
    assert t.hc_residual_pre_norm(x, per_row, None, None, **G) == ("s", "y", "post", "comb")
    assert t.hc_pre_norm_ext(x, per_row, **G) == ("y", "pre", "post", "comb")
    assert t.hc_residual_pre_norm_ext(x, per_row, None, None, per_row, **G) == ("s", "y", "pre", "post", "comb")
    assert t.calls == ["pre_fused", "res_fused", "pre_fused", "res_fused"]


def test_prefill_ext_is_col_norm_then_gates():
    t, T = Table(), HF.DECODE_ROWS + 1
    per_row = arr(T, T * 4)
    assert t.hc_residual_pre_norm_ext(arr(T, T * 16), per_row, None, None, per_row, **G) == ("s", "y", "pre", "post", "comb")
    assert t.calls == ["col_norm", "hc_gates"]


def test_unsupported_site_is_the_composite():
    t = Table()
    t.fused = False
    assert t.hc_pre_norm(arr(1, 16), **G) == ("y", "post", "comb")
    assert t.calls == ["hc_gates", "hc_collapse", "rmsnorm"]


def test_launch_plan():
    assert HF.launch_plan(1, 4 * 5120, 4, collapse=True, ext_pre=False) == (5120, 24, 20, False, True, 32, 12, 1, 1024)
    assert HF.launch_plan(1, 4 * 5120, 4, collapse=True, ext_pre=True) == (5120, 24, 20, True, True, 32, 12, 5, 256)
    assert HF.launch_plan(1, 4 * 6, 4, collapse=False, ext_pre=False)[4:6] == (False, 256)


class Out(str):
    def reshape(self, *shape):
        return self


class LaunchOps(HF.SplitK):
    """fake op table of the launch composition: records (kernel, inputs, output shapes, grid) per launch"""
    float32 = "f32"
    widths = gate_widths = (4,)

    def __init__(self):
        self.launches = []

    def cast(self, a, dtype):
        return a

    def kern_a(self, res, cola, v4):
        return "a"

    def kern_b(self, *args, **kw):
        return "b"

    def kern_rc(self, norm, eps):
        return "rc"

    def launch(self, kernel, inputs, outputs, template, threads, group):
        self.launches.append((kernel, len(inputs), [o[0] for o in outputs], threads))
        return [Out(f"{kernel}{i}") for i in range(len(outputs))]


class Arr:
    dtype = "f16"

    def __init__(self, *shape):
        self.shape, self.size, self.ndim = shape, math.prod(shape), len(shape)

    def reshape(self, *shape):
        shape = shape[0] if isinstance(shape[0], tuple) else shape
        return Arr(*(self.size // -math.prod(shape) if n == -1 else n for n in shape))


SITE = dict(hc=4, eps=1e-6, hc_eps=0.05, magnitude=2.0, iters=20, eps_mode="inside")


def test_run_mhc_is_two_launches():
    ops = LaunchOps()
    s, out = HF.run_mhc(ops, Arr(1, 64), Arr(24, 64), Arr(24), Arr(3), collapse=True, **SITE)
    assert s is None and len(out) == 4
    assert [(k, n, o) for k, n, o, _ in ops.launches] == [("a", 2, [(1, 1, 26)]), ("b", 4, [(1, 4), (1, 4), (1, 4, 4), (1, 16)])]


def test_run_mhc_rejects_a_wrong_fn_shape():
    with pytest.raises(ValueError, match="fn shape"):
        HF.run_mhc(LaunchOps(), Arr(1, 64), Arr(8, 64), Arr(24), Arr(3), collapse=False, **SITE)


def test_col_norm_is_one_launch():
    ops = LaunchOps()
    ops.col_norm(Arr(9, 64), Arr(9, 4), Arr(9, 16), Arr(9, 4, 4), Arr(9, 4), hc=4)
    assert ops.launches == [("rc", 5, [(9, 64), (9, 16)], 9 * HF.TGB)]


def test_keep_tags():
    src = "a\n//X{\nb\n//X}\n//NOX{\nc\n//NOX}"
    assert HF.keep_tags(src, X=True, NOX=False) == "a\nb"
    assert HF.keep_tags(src, X=False, NOX=True) == "a\nc"


class BuildOps:
    """fake op table of the kernel variants: a kernel is the record of what it was built from"""
    src_a = src_rc = "a\n//RES{\nr\n//RES}\n//NRM{\nNEPS\n//NRM}"
    src_b = "MODE_INSIDE EPS HCEPS MAG NEPS"
    header = "h"
    float32 = "f32"

    def __init__(self):
        self.kernels, self.built = {}, []

    def header_b(self):
        return "hb"

    def kernel(self, name, inputs, outputs, source, header):
        self.built.append(name)
        return name, inputs, outputs, source, header


def test_kernel_variants_are_built_once():
    ops = BuildOps()
    a = HF.kernel_a(ops, True)
    assert a is HF.kernel_a(ops, True) and a[:3] == ("mhc_mix_cols_res", ["x", "fn", "post0", "out0", "comb0"], ["part", "s"])
    b = HF.kernel_b(ops, 1.0, 2.0, 3.0, "inside", False, True, 4.0, yn=True)
    assert b == ("mhc_finalize_yn", ["part", "bs", "sc", "y_raw", "nw"], ["pre", "post", "comb", "y_out"], "true 1.0f 2.0f 3.0f 4.0f", "hb")
    assert HF.kernel_rc(ops, False, 1e-6)[1] == ["x", "post0", "out0", "comb0", "pre_in"]
    assert ops.built == ["mhc_mix_cols_res", "mhc_finalize_yn", "mhc_res_col_norm"]
    with pytest.raises(ValueError, match="eps_mode"):
        HF.kernel_b(ops, 1.0, 2.0, 3.0, "other", False, False, 4.0)


def test_cut_rows_keeps_the_tail(monkeypatch):
    monkeypatch.setattr(HF.CED, "cut_rows", lambda n_x, n_out: n_out if n_out == 2 else 0)
    x, out = [1, 2, 3, 4], lambda n: NS_(shape=(n,))

    class Rows(list):
        shape = property(lambda self: (len(self),))

        def __getitem__(self, i):
            return Rows(list.__getitem__(self, i))

    xr = Rows(x)
    assert HF.cut_rows(out(2), xr, None) == ([3, 4], None)
    assert HF.cut_rows(out(3), xr, None) == (xr, None)
    assert HF.cut_rows(out(4), xr) == (xr,)
