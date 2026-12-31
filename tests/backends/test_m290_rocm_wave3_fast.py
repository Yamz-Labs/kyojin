# SPDX-License-Identifier: MIT
"""Unit tests for Mission m290 (ROCm Wave 3 generic fast path):
  1. fused_proj F_B8 (8.25-bit block_exp): CSeg/CParams ABI match against fused_proj.hip, f_b8_planes guards
     (excludes by_input col-major and 12.25-bit), torch_patterns + device_dense sibling-fusion wiring.
  2. linear_merge._DecOps.roles == ROLES_GDN, fused_elt_rocm.cu down_rows default, gemv_triton _gemv_1row
     hoisted tl.sum AST + VGPR cap + CPU parity.
  3. mla_dec_wmma window parameter + ABI + kpool_triton routing/fallback + mla_absorb bfloat16 Q8/bmm_small_m.
"""
from __future__ import annotations

import ast
import ctypes
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tests.module_stub import drop_stubbed_triton_imports, stub_module  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _no_import_keeps_the_stub():
    yield                                   # set up before the test's monkeypatch, so this runs once the stubs are undone
    drop_stubbed_triton_imports()


def _read(rel: str) -> str:
    return (ROOT / rel).read_text()


# ------------------------------------------------------------------ 1. fused_proj F_B8
def test_fused_proj_f_b8_struct_abi_matches_hip():
    from kyojin_core.backends.rocm.kernels import fused_proj as FP

    assert FP.F_B8 == 3
    assert FP.G_OF[FP.F_B8] == 16
    assert any(name == "base" and typ is ctypes.c_int for name, typ in FP.CSeg._fields_)

    hip = _read("kyojin_core/backends/rocm/kernels/fused_proj.hip")
    assert "F_B8 = 3" in hip
    assert "case F_B8: body<F_B8>(P, S, bi); break;" in hip
    assert "__uint_as_float((u32)((int)sv[i] + S.base) << 19)" in hip

    # Cross-check exact sizeof/offsetof against the C++ compiler on host.
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("no host C++ compiler")
    m_seg = re.search(r"struct Seg\s*\{.*?\};", hip, re.S)
    m_par = re.search(r"struct Params\s*\{.*?\};", hip, re.S)
    assert m_seg and m_par
    probe = textwrap.dedent(f"""
        #include <cstddef>
        #include <cstdint>
        #include <cstdio>
        static constexpr int MAXSEG = {FP.MAXSEG};
        {m_seg.group(0)}
        {m_par.group(0)}
        int main() {{
            std::printf("%zu %zu %zu %zu %zu %zu\\n",
                sizeof(Seg), sizeof(Params),
                offsetof(Seg, gs), offsetof(Seg, base),
                offsetof(Params, x), offsetof(Params, odt));
            return 0;
        }}
    """)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        src_p, bin_p = Path(td) / "abi.cpp", Path(td) / "abi"
        src_p.write_text(probe)
        subprocess.run([cxx, "-std=c++17", str(src_p), "-o", str(bin_p)], check=True)
        out = subprocess.run([str(bin_p)], check=True, capture_output=True, text=True).stdout.strip()
    sz_seg, sz_par, off_gs, off_base, off_x, off_odt = (int(v) for v in out.split())
    assert sz_seg == ctypes.sizeof(FP.CSeg)
    assert sz_par == ctypes.sizeof(FP.CParams)
    assert off_gs == FP.CSeg.gs.offset
    assert off_base == FP.CSeg.base.offset
    assert off_x == FP.CParams.x.offset
    assert off_odt == FP.CParams.odt.offset


def test_f_b8_planes_and_params_contract():
    from kyojin_core.backends.rocm.kernels import fused_proj as FP
    from kyojin_core.graph import block_exp as BX

    N, K = 64, 256
    q = torch.randint(-127, 128, (N, K), dtype=torch.int8)
    s_raw = torch.randint(0, 256, (N, K // 32 + 1), dtype=torch.uint8)
    s = s_raw[:, 1:].contiguous()  # aligned=1 test (not necessarily 2-byte aligned)
    assert FP.f_b8_planes((q, s, 1570)) is True

    # Rejects column-major by_input (len==4), 12.25-bit, bool base, wrong dtypes/shapes, non-contiguous, misaligned q.
    assert FP.f_b8_planes((q.t().contiguous(), s.t().contiguous(), 1570, True)) is False
    assert FP.f_b8_planes((q.to(torch.uint8), torch.zeros(N, K // 2, dtype=torch.uint8), s)) is False
    assert FP.f_b8_planes((q, s, True)) is False
    assert FP.f_b8_planes((q.float(), s, 1570)) is False
    assert FP.f_b8_planes((q, s.to(torch.int8), 1570)) is False
    assert FP.f_b8_planes((q[:, :K], s[:, ::2], 1570)) is False
    q_mis = torch.zeros(N * K + 1, dtype=torch.int8)[1:].view(N, K)
    assert q_mis.data_ptr() % 16 != 0
    assert FP.f_b8_planes((q_mis, s, 1570)) is False

    # Verify params() sets base, fmt=F_B8, allows 1-byte step alignment, and rejects fp16 odt with F_B8.
    fp = object.__new__(FP.FusedProj)
    fp.K = K
    fp.wpb = 8
    x = torch.zeros(2, K, dtype=torch.bfloat16)
    seg_b8 = FP.Seg(q, s, N, K, 0, FP.F_B8, 1.0, "b8", base=1570)
    seg_bf = FP.Seg(torch.zeros(N, K, dtype=torch.bfloat16), None, N, K, 0, FP.F_BF, 1.0, "bf")
    P = fp.params([seg_b8, seg_bf], [x, None, None], 2)
    assert P.nseg == 2 and P.total_blocks == 8 + 4  # B8: RW=2*8=16/blk -> 4 blks; BF: RW=1*8=8/blk -> 8 blks
    assert P.s[0].fmt == FP.F_B8 and P.s[0].base == 1570 and P.s[0].gs == 1.0 and P.odt == 0
    assert P.s[1].fmt == FP.F_BF and P.s[1].base == 0

    seg_q8_mis = FP.Seg(q, s_raw[:, 1:].contiguous().view(torch.uint8)[:, :K // 16], N, K, 0, FP.F_Q8, 1.0, "q8")
    if seg_q8_mis.sc.data_ptr() % 2 != 0:
        with pytest.raises(AssertionError):
            fp.params([seg_q8_mis], [x, None, None], 2)

    seg_b8_f16 = FP.Seg(q, s, N, K, 0, FP.F_B8, 1.0, "b8", base=1570)
    seg_b8_f16.out = torch.zeros(2, N, dtype=torch.float16)
    with pytest.raises(AssertionError):
        fp.params([seg_b8_f16], [x, None, None], 2)

    # Exact block_exp step math parity: ((step + base) << 19) bit-cast to float32.
    w = (torch.randn(N, K, generator=torch.Generator().manual_seed(0)) * 0.05).to(torch.bfloat16)
    tops = (w.float().abs().reshape(N, -1, BX.UNIT).amax(-1) / 127).view(torch.int32)
    code, base = BX.steps(torch, tops, int(tops.max()))
    step_f = ((code.to(torch.int32) + base) << 19).view(torch.float32)
    assert (step_f > 0).all() and torch.isfinite(step_f).all()
    assert (step_f * 127 >= w.float().abs().reshape(N, -1, BX.UNIT).amax(-1) * (1 - 1e-6)).all()


def _install_triton_stub(monkeypatch):
    import types
    libdev = types.ModuleType("triton.language.extra.libdevice")
    extra = types.ModuleType("triton.language.extra")
    extra.libdevice = libdev
    tl = types.ModuleType("triton.language")
    tl.constexpr = object
    tl.dtype = object
    tl.extra = extra
    tr = types.ModuleType("triton")
    tr.jit = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
    tr.cdiv = lambda a, b: (a + b - 1) // b
    tr.next_power_of_2 = lambda n: 1 << (max(1, n) - 1).bit_length()
    tr.language = tl
    monkeypatch.setitem(sys.modules, "triton", tr)
    monkeypatch.setitem(sys.modules, "triton.language", tl)
    monkeypatch.setitem(sys.modules, "triton.language.extra", extra)
    monkeypatch.setitem(sys.modules, "triton.language.extra.libdevice", libdev)


def _load_fresh(name: str, rel_path: str, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def _stub_fastops(monkeypatch):
    import types
    fo = types.ModuleType("kyojin_core.backends.fastops_triton")
    fo._amd_gpu = lambda _d: False
    fo._round16 = lambda v, r: v
    stub_module(monkeypatch, "kyojin_core.backends.fastops_triton", fo)


def test_torch_patterns_and_device_dense_fuse_b8_and_separate_by_input(monkeypatch):
    from kyojin_core.backends import torch_patterns as TP
    from kyojin_core.backends.rocm.kernels import fused_proj as FP
    from kyojin_core.graph import device_dense as DD

    _install_triton_stub(monkeypatch)
    _stub_fastops(monkeypatch)
    BET = _load_fresh("_bet_m290_pat", "kyojin_core/backends/block_exp_triton.py", monkeypatch)
    stub_module(monkeypatch, "kyojin_core.backends.block_exp_triton", BET)
    monkeypatch.setattr(BET, "_cols_lib", lambda: SimpleNamespace(live_cols_rows=lambda: 8))     # a by-input copy exists only where live_cols.cu builds

    K, N = 512, 64
    q_rm = torch.randint(-127, 128, (N, K), dtype=torch.int8)
    s_rm = torch.randint(0, 256, (N, K // 32), dtype=torch.uint8)
    planes_b8 = (q_rm, s_rm, 1550)
    planes_col = (q_rm.t().contiguous(), s_rm.t().contiguous(), 1550, True)
    planes_b12 = (torch.zeros(N, K, dtype=torch.uint8), torch.zeros(N, K // 2, dtype=torch.uint8), s_rm)

    w_b8 = torch.zeros(N, K, dtype=torch.bfloat16)
    w_col = torch.zeros(N, K, dtype=torch.bfloat16)
    w_b12 = torch.zeros(N, K, dtype=torch.bfloat16)
    w_bf = torch.zeros(N, K, dtype=torch.bfloat16)

    mapping = {w_b8.data_ptr(): planes_b8, w_col.data_ptr(): planes_col, w_b12.data_ptr(): planes_b12, w_bf.data_ptr(): None}
    fused_calls, gemv_calls, bf16_multi_calls = [], [], []

    class FakeRun:
        @staticmethod
        def run(segs, xs, T):
            fused_calls.append([(s.fmt, s.base, s.rows, s.K, s.out is not None) for s in segs])
            for s in segs:
                s.rows_out(T).fill_(float(s.fmt + 1))

    class FakeBE:
        xp = torch
        DEVICE = SimpleNamespace(linear_steps=("block_exp", "fused_proj"))
        _lin = {}
        K = SimpleNamespace(
            _kern=lambda name: FP,
            segmented=lambda k, T=1: FakeRun() if FP.takes(k, T) else None,
            linear_bf16_multi=lambda x, ws, cache: bf16_multi_calls.append(len(ws)) or [torch.zeros(x.shape[0], w.shape[0]) for w in ws],
        )

    monkeypatch.setattr(TP, "_w12", lambda be, x, w: mapping[w.data_ptr()])
    monkeypatch.setattr(DD, "_w12", lambda be, x, w: mapping[w.data_ptr()])
    monkeypatch.setattr(DD.caps, "on_accel", lambda _x: True)
    monkeypatch.setattr(BET, "gemv", lambda x, p, xround=None, out_dtype=None, through=True, out=None: (
        gemv_calls.append(len(p)) or (out.fill_(9.0) if out is not None else torch.full((x.shape[0], N), 9.0))))

    be = FakeBE()
    x = torch.zeros(2, K, dtype=torch.bfloat16)

    # torch_patterns.launch: F_B8 + F_BF share ONE fused call; by_input (len==4) and 12.25-bit go to BET.gemv.
    segs = [
        FP.Seg(w_b8, None, N, K, 0, FP.F_BF, 1.0, "b8"),
        FP.Seg(w_col, None, N, K, 0, FP.F_BF, 1.0, "col"),
        FP.Seg(w_b12, None, N, K, 0, FP.F_BF, 1.0, "b12"),
        FP.Seg(w_bf, None, N, K, 0, FP.F_BF, 1.0, "bf"),
    ]
    TP.launch(be, segs, [x, None, None], 2)
    assert len(fused_calls) == 1
    assert fused_calls[0] == [(FP.F_B8, 1550, N, K, True), (FP.F_BF, 0, N, K, False)]
    assert len(gemv_calls) == 2 and sorted(gemv_calls) == [3, 4]
    assert segs[0].out is not None and float(segs[0].out[0, 0]) == float(FP.F_B8 + 1)
    assert segs[1].out is not None and float(segs[1].out[0, 0]) == 9.0
    assert segs[2].out is not None and float(segs[2].out[0, 0]) == 9.0
    assert segs[3].out is not None and float(segs[3].out[0, 0]) == float(FP.F_BF + 1)

    # device_dense.linear_multi: same fusion rule on bf16/fp16 x, fresh non-view outputs, order preserved.
    fused_calls.clear(); gemv_calls.clear(); bf16_multi_calls.clear()
    ys = DD.linear_multi(be, x, [w_b8, w_col, w_b12, w_bf])
    assert len(fused_calls) == 1 and bf16_multi_calls == []
    assert [t[0] for t in fused_calls[0]] == [FP.F_B8, FP.F_BF]
    assert all(y._base is None for y in ys)
    assert float(ys[0][0, 0]) == float(FP.F_B8 + 1) and float(ys[1][0, 0]) == 9.0 and float(ys[2][0, 0]) == 9.0 and float(ys[3][0, 0]) == float(FP.F_BF + 1)

    # fp32 x stays off F_B8 in both torch_patterns.launch and device_dense.linear_multi (preserves fp32 _gemv8_k precision).
    fused_calls.clear(); gemv_calls.clear(); bf16_multi_calls.clear()
    seg_fp32 = [FP.Seg(w_b8, None, N, K, 0, FP.F_BF, 1.0, "b8"), FP.Seg(w_bf, None, N, K, 0, FP.F_BF, 1.0, "bf")]
    TP.launch(be, seg_fp32, [x.float(), None, None], 2)
    assert len(fused_calls) == 1 and [t[0] for t in fused_calls[0]] == [FP.F_BF] and gemv_calls == [3]

    # K > 4096 (segmented(K, 2) ok but segmented(K, 8) is None) stays off F_B8 for T=1..8 invariance.
    K_wide = 8192
    q_w = torch.randint(-127, 128, (N, K_wide), dtype=torch.int8)
    s_w = torch.randint(0, 256, (N, K_wide // 32), dtype=torch.uint8)
    w_w = torch.zeros(N, K_wide, dtype=torch.bfloat16)
    mapping[w_w.data_ptr()] = (q_w, s_w, 1550)
    assert FP.takes(K_wide, 2) and not FP.takes(K_wide, 8)
    fused_calls.clear(); gemv_calls.clear()
    seg_w = [FP.Seg(w_w, None, N, K_wide, 0, FP.F_BF, 1.0, "b8w")]
    TP.launch(be, seg_w, [torch.zeros(2, K_wide, dtype=torch.bfloat16), None, None], 2)
    assert fused_calls == [] and gemv_calls == [3] and float(seg_w[0].out[0, 0]) == 9.0

    # fp32 x stays off F_B8 (preserves fp32 _gemv8_k precision), pure F_BF still delegates to linear_bf16_multi.
    fused_calls.clear(); gemv_calls.clear(); bf16_multi_calls.clear()
    ys32 = DD.linear_multi(be, x.float(), [w_b8, w_bf])
    assert fused_calls == [] and bf16_multi_calls == [1] and gemv_calls == [3] and len(ys32) == 2


# ------------------------------------------------------------------ 2. linear_merge, fused_elt_rocm, gemv_triton
def test_linear_merge_dec_ops_uses_roles_gdn():
    from kyojin_core.backends import linear_merge as LM
    from kyojin_core.graph import linear_merge_plan as LP
    from kyojin_core.graph.spec import Node

    assert LM._DecOps.roles == LP.ROLES_GDN
    g = SimpleNamespace(nodes=[
        Node(id="g", block="gdn", ins=["h"], outs=["o"], weights={"qkv": "qkv_w", "z": "z_w"}),
    ])
    assert LP.sibling_sets(g, roles=LM._DecOps.roles) == [["qkv_w", "z_w"]]


def test_fused_elt_rocm_hc_down_rows_default_and_instantiations():
    src = _read("kyojin_core/ext/csrc/fused_elt_rocm.cu")
    assert "down_rows == 1 || down_rows == 2 || down_rows == 4 ? down_rows : (total_down <= 320 ? 2 : 4);" in src
    for mt in (1, 4, 8):
        assert f"HCQ_DOWN({mt}, G, 2)" in src


def test_gemv_triton_hoisted_tl_sum_and_vgpr_bound(monkeypatch):
    src = _read("kyojin_core/backends/gemv_triton.py")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_gemv_1row")

    def _tl_sum_calls(node):
        return [c for c in ast.walk(node) if isinstance(c, ast.Call)
                and isinstance(c.func, ast.Attribute) and c.func.attr == "sum"
                and isinstance(c.func.value, ast.Name) and c.func.value.id == "tl"]

    loops = [n for n in fn.body if isinstance(n, ast.For)]
    assert len(loops) == 1
    assert _tl_sum_calls(loops[0]) == [], "tl.sum must be hoisted out of the k0 loop"
    assert len(_tl_sum_calls(fn)) == 8, "all 8 row accumulators must reduce once after the loop"

    _install_triton_stub(monkeypatch)
    GT = _load_fresh("_gemv_triton_m290", "kyojin_core/backends/gemv_triton.py", monkeypatch)
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        for N in (64, 512, 3072):
            for K in (256, 1024, 2048, 3072, 4096, 8192):
                bk, nw = GT.row_tile(N, K, dt)
                # Max T=8 accumulator floats per thread must stay <= 128 VGPRs (zero spill).
                assert (8 * bk) // (nw * 32) <= 128, (dt, N, K, bk, nw)


def test_gemv_triton_1row_cpu_interpret_parity():
    pytest.importorskip("triton")
    code = textwrap.dedent("""
        import numpy as np
        import torch
        import triton.runtime.interpreter as interpreter
        # Triton's interpreter holds a runtime scalar as a 1-element array, and NumPy >= 2.4 no longer turns one into an int: `range(K)` in a kernel raised
        patch = interpreter._patch_lang_tensor
        def scalar_index(tensor, scope):
            patch(tensor, scope)
            scope.set_attr(tensor, "__index__", lambda self: int(np.asarray(self.handle.data).item()))
        interpreter._patch_lang_tensor = scalar_index
        from kyojin_core.backends import gemv_triton as GT
        torch.manual_seed(7)
        N, K = 8, 256
        w = (torch.randn(N, K) * 0.05).to(torch.bfloat16)
        b = torch.randn(N).half()
        x = torch.randn(8, K)
        one = torch.cat([GT.dense_rows(x[t:t+1], w, out_dtype=torch.float32) for t in range(8)])
        ref = x.double() @ w.double().T
        assert (one.double() - ref).norm() / ref.norm() < 4e-7
        # a cast down to bf16 (XR, XC): a GPU rounds to nearest, Triton's interpreter truncates; take the one this run does
        nearest = lambda v: v.bfloat16().float()
        truncate = lambda v: (v.contiguous().view(torch.int32) & -65536).view(torch.float32)
        cut = GT.dense_rows(truncate(x[:1]), w, out_dtype=torch.float32)
        r16 = truncate if torch.equal(GT.dense_rows(x[:1], w, out_dtype=torch.float32, xr=1), cut) else nearest
        for T in (1, 2, 4, 8):
            y = GT.dense_rows(x[:T], w, out_dtype=torch.float32)
            assert torch.equal(y, one[:T]), T
            xr = r16(x[:T])
            yf = GT.dense_rows(x[:T], w, bias=b, out_dtype=torch.float32, xr=1)
            assert torch.equal(yf, GT.dense_rows(xr, w, bias=b, out_dtype=torch.float32)), T      # XR: x rounded on load
            full = xr.double() @ w.double().T + b.double()
            assert (yf.double() - full).norm() / full.norm() < 4e-7, T
            yb = GT.dense_rows(x[:T], w, bias=b, out_dtype=torch.float16, xr=1, xc=1)
            assert torch.equal(yb, r16(yf).half()), T                                             # XC: the sum rounded before the store
        print("OK")
    """)
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="-1")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=180, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-800:]
    assert "OK" in r.stdout, r.stdout[-400:]


# ------------------------------------------------------------------ 5. mla_dec_wmma window + mla_absorb bf16
def test_mla_dec_wmma_window_abi_and_interval_math():
    hip = _read("kyojin_core/backends/rocm/kernels/mla_dec_wmma.hip")
    assert "int mla_dec_api() { return 3; }" in hip
    assert "int window;" in hip
    assert "const int start_floor = (!G && window > 0) ? max(0, (int)posr - window + 1) : 0;" in hip
    assert "int mla_window_dec_launch(" in hip
    # Verify ctypes signature matches C parameter list of mla_window_dec_launch.
    m = re.search(r"int mla_window_dec_launch\(([^)]+)\)", hip)
    assert m
    args = [a.strip() for a in m.group(1).split(",")]
    expected_sig = "".join("P" if "*" in a else "L" if "long long" in a else "F" if "float" in a else "I" for a in args)
    assert expected_sig == "PPPPPPIIIIIILILFIIPLP"
    py = _read("kyojin_core/backends/rocm/kernels/mla_dec_wmma.py")
    assert f'mla_window_dec_launch="{expected_sig}"' in py

    # Verify split coverage matches [max(0, pos - window + 1), pos + 1) across edge cases.
    for window in (1, 16, 96, 128, 1024):
        sp = max(1, min(80, (window + 63) // 64))
        minch = 16
        for posr in (0, 1, 15, window - 1, window, window + 17, 5000):
            hi = posr + 1
            start_floor = max(0, posr - window + 1)
            active = hi - start_floor
            chunk = max((active + sp - 1) // sp, minch)
            chunk = (chunk + 15) // 16 * 16
            seen = []
            for c in range(sp):
                s = start_floor + c * chunk
                e = min(hi, s + chunk)
                if s < e:
                    seen.extend(range(s, e))
            assert seen == list(range(start_floor, hi)), (window, posr)


def test_mla_window_decode_wmma_routing_and_fallback(monkeypatch):
    _install_triton_stub(monkeypatch)
    tro = _load_fresh("_tro_m290", "kyojin_core/backends/triton_row_ops.py", monkeypatch)
    stub_module(monkeypatch, "kyojin_core.backends.triton_row_ops", tro)
    KP = _load_fresh("_kpool_triton_m290", "kyojin_core/backends/kpool_triton.py", monkeypatch)
    from kyojin_core.backends.rocm.kernels import mla_dec_wmma as MW

    H, DA, DR, W = 16, 256, 64, 64
    q = torch.randn(2, H, DA + DR, dtype=torch.bfloat16)
    k = torch.randn(128, DA + DR, dtype=torch.bfloat16)
    pos = torch.tensor([10, 90], dtype=torch.int64)
    sentinel = torch.full((2, H, DA), 3.0, dtype=torch.bfloat16)
    called = []

    monkeypatch.setattr(KP, "_wmma", lambda _q: MW)
    monkeypatch.setattr(MW, "window_decode", lambda *a, **kw: called.append(a[3]) or sentinel)
    assert torch.equal(KP.mla_window_decode(q, k, pos, W, 0.1, None, DA), sentinel)
    assert called == [W]

    # When window_decode returns None (unsupported shape/missing symbol), Triton fallback runs.
    monkeypatch.setattr(MW, "window_decode", lambda *a, **kw: None)
    monkeypatch.setattr(KP, "alloc_splits", lambda *a, **kw: (None, None, None))
    class _FakeKernel:
        def __getitem__(self, grid):
            return lambda *a, **kw: called.append(("triton", grid))

    monkeypatch.setattr(KP, "_mla_window_dec_kernel", _FakeKernel())
    monkeypatch.setattr(KP, "merge_splits", lambda *a, **kw: torch.full((2, H, DA), 7.0, dtype=torch.bfloat16))
    got = KP.mla_window_decode(q, k, pos, W, 0.1, None, DA)
    assert float(got[0, 0, 0]) == 7.0 and called[-1] == ("triton", (1, 1, 2))

    # window_decode refuses window <= 0 and missing mla_window_dec_launch symbol.
    assert MW.window_decode(q, k, pos, 0, 0.1, None, DA) is None
    monkeypatch.setattr(MW, "_lib", lambda: SimpleNamespace(mla_dec_launch=None))
    monkeypatch.setattr(MW, "supported", lambda *a, **kw: True)
    assert MW.window_decode(q, k, pos, 64, 0.1, None, DA) is None


def test_mla_absorb_bfloat16_q8_and_bmm_small_m(monkeypatch):
    from kyojin_core.backends import mla_absorb as MA

    calls = []
    caps = SimpleNamespace(
        on_accel=lambda _d: True,
        capturing=lambda: False,
        of=lambda _d: SimpleNamespace(hip_mm=True),
    )

    class FakeSM:
        MAX_M = 16

        @staticmethod
        def q8_blocks(src, kn=True, lossy=False):
            calls.append(("q8_blocks", src.dtype, lossy))
            return ("q_bf", "s_bf") if lossy else None

        @staticmethod
        def bmm_small_m_q8(x, q, s):
            calls.append(("bmm_q8", x.dtype, q, s))
            return torch.full((x.shape[0], x.shape[1], 16), 2.0, dtype=x.dtype)

        @staticmethod
        def bmm_small_m(x, w):
            calls.append(("bmm_sm", x.dtype, w.dtype))
            return torch.full((x.shape[0], x.shape[1], w.shape[2]), 3.0, dtype=x.dtype)

    monkeypatch.setattr(MA, "_caps", caps)
    monkeypatch.setattr(MA, "_sm", FakeSM)
    monkeypatch.setattr(MA, "_q8_fits", lambda _d: True)
    monkeypatch.delenv("KYOJIN_MLA_ABSORB_Q8", raising=False)
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)
    monkeypatch.delenv("KYOJIN_TRAINED_FP8", raising=False)

    # bf16 with allow_lossy=True (ROCm default on + headroom) registers Q8 and routes bmm_abs to bmm_small_m_q8.
    der = torch.randn(4, 32, 16, dtype=torch.bfloat16)
    src = torch.randn(4, 16, 32, dtype=torch.bfloat16)
    MA._Q8.pop(id(der), None)
    MA._q8_register(der, src, allow_lossy=True)
    assert MA._q8_of(der) == ("q_bf", "s_bf") and calls[-1] == ("q8_blocks", torch.bfloat16, True)
    x = torch.randn(4, 2, 32, dtype=torch.bfloat16)
    out = MA.bmm_abs(x, der)
    assert out.dtype == torch.bfloat16 and float(out[0, 0, 0]) == 2.0 and calls[-1] == ("bmm_q8", torch.bfloat16, "q_bf", "s_bf")

    # bf16 with allow_lossy=False (f16=False exactness) MUST NOT register Q8; bmm_abs uses exact bf16 bmm_small_m.
    der2 = torch.randn(4, 32, 16, dtype=torch.bfloat16)
    MA._Q8.pop(id(der2), None)
    calls.clear()
    MA._q8_register(der2, src, allow_lossy=False)
    assert MA._q8_of(der2) is None and calls == []
    out2 = MA.bmm_abs(x, der2)
    assert out2.dtype == torch.bfloat16 and float(out2[0, 0, 0]) == 3.0 and calls[-1] == ("bmm_sm", torch.bfloat16, torch.bfloat16)

    # Opt-out, capture, and headroom guards all keep bf16 exact.
    monkeypatch.setenv("KYOJIN_MLA_ABSORB_Q8", "0")
    MA._q8_register(der2, src, allow_lossy=True)
    assert MA._q8_of(der2) is None
    monkeypatch.delenv("KYOJIN_MLA_ABSORB_Q8", raising=False)
    monkeypatch.setattr(caps, "capturing", lambda: True)
    MA._q8_register(der2, src, allow_lossy=True)
    assert MA._q8_of(der2) is None
    monkeypatch.setattr(caps, "capturing", lambda: False)
    monkeypatch.setattr(MA, "_q8_fits", lambda _d: False)
    MA._q8_register(der2, src, allow_lossy=True)
    assert MA._q8_of(der2) is None

    # Mixed dtype pairs stay on exact torch.bmm even when Q8 is registered on the weight.
    monkeypatch.setattr(MA, "_q8_fits", lambda _d: True)
    der_f16 = torch.randn(4, 32, 16, dtype=torch.float16)
    MA._Q8.pop(id(der_f16), None)
    MA._q8_register(der_f16, src.half(), allow_lossy=True)
    assert MA._q8_of(der_f16) is not None
    calls.clear()
    x_f32 = torch.randn(4, 2, 32, dtype=torch.float32)
    out_32_bf = MA.bmm_abs(x_f32, der)
    assert calls == [] and out_32_bf.dtype == torch.float32 and torch.equal(out_32_bf, torch.bmm(x_f32, der.float()))
    out_bf_16 = MA.bmm_abs(x, der_f16)
    assert calls == [] and out_bf_16.dtype == torch.bfloat16 and torch.equal(out_bf_16, torch.bmm(x, der_f16.to(torch.bfloat16)))


def test_small_m_triton_bmm_q8_bf16_contract(monkeypatch):
    src = _read("kyojin_core/backends/small_m_triton.py")
    assert "BF16: tl.constexpr = False" in src
    assert ".to(tl.bfloat16 if BF16 else tl.float16)" in src
    assert "if BF16:\n        tl.store(o_ptr + b * sob + rm[:, None] * som + rn[None, :] * son, acc.to(o_ptr.dtype.element_ty)," in src
    assert "BF16=(x.dtype == torch.bfloat16 or dt == torch.bfloat16)" in src

    _install_triton_stub(monkeypatch)
    sm = _load_fresh("_sm_m290", "kyojin_core/backends/small_m_triton.py", monkeypatch)
    seen = []

    class _FakeQ8Kernel:
        def __getitem__(self, grid):
            return lambda *a, **kw: seen.append((grid, kw["BF16"], kw["KN"]))

    monkeypatch.setattr(sm, "_bmm_q8_k", _FakeQ8Kernel())
    q = torch.zeros(2, 32, 16, dtype=torch.int8)
    s = torch.zeros(2, 1, 16, dtype=torch.float16)
    sm.bmm_small_m_q8(torch.zeros(2, 3, 32, dtype=torch.bfloat16), q, s)
    sm.bmm_small_m_q8(torch.zeros(2, 3, 32, dtype=torch.float16), q, s, out_dtype=torch.bfloat16)
    sm.bmm_small_m_q8(torch.zeros(2, 3, 32, dtype=torch.float16), q, s)
    sm.bmm_small_m_q8(torch.zeros(2, 3, 32, dtype=torch.float32), q, s)
    assert [t[1] for t in seen] == [True, True, False, False]
