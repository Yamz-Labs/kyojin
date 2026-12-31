"""Fused mHC sites, one body for every backend: the eligibility rule, the operands, the two launches of a site (mix, finalize) and the dispatch between
them and the unfused composite (graph.hc_block). A backend gives a kit:
  float32, floats, widths, gate_widths     dtypes of the kernels, stream counts of a whole site / of the gates alone
  cast(a, dtype)                           contiguous operand; broadcast_to(a, shape)
  on(ts, collapse)                         the operands are where the launches run
  mix(s, x2, fn, res, pre)                 -> (partials, stream after the residual prologue or None, collapsed rows or None)
  finalize(s, part, x2, y_raw, base, scale, pre, norm_w)  -> (pre, post, comb[, layer input])
  identity_plan(s, fn) -> "row" | "split" | None, identity_row, identity_mix, identity_finalize      the site without Sinkhorn
`SplitK` is the kit half of a backend whose kernels take the column-slice geometry below."""
from __future__ import annotations

import math
from functools import partial
from types import SimpleNamespace

from kyojin_core.engine import ced as CED

from . import glue_ops as GO
from . import hc_block as HB

EPS_MODES = ("inside", "outside_sqrt")
DECODE_ROWS = 8                                  # up to this many rows a site runs the decode kernels
TGA, TGA_V4, TGB = 256, 32, 256                  # lanes of the split-K / vec4 split-K / finalize threadgroups


def splits(K: int, hc: int = 1) -> int:
    """number of column slices of launch A (H = K / hc columns, ~256 per threadgroup, one per lane), at most 64"""
    return max(1, min(64, (K // hc + 255) // 256))


def nblocks(H: int) -> int:
    """threadgroups per row of launch B when launch A already collapsed the streams (normalise ~1024 columns each)"""
    return max(1, min(64, (H + 1023) // 1024))


def mblocks(M: int, NS: int, T: int) -> int:
    """gate-row blocks of launch A: the M mix rows of a column slice are split over MB threadgroups (MB divides M) so a decode site fills the GPU;
    same column -> lane mapping and reduction order per row, so the bits do not depend on MB. Largest MB with >= 2 rows per threadgroup and <= 512 threadgroups."""
    best = 1
    for mb in range(1, M + 1):
        if M % mb == 0 and M // mb >= 2 and T * NS * mb <= 512:
            best = mb
    return best


def launch_plan(T: int, K: int, hc: int, *, collapse: bool, ext_pre: bool):
    """geometry of a site: H, M mix rows, NS column slices, cola (collapse folded into launch A: its weights are known before the gates),
    v4 (vec4 form of launch A), tga, MB, NB, tgb"""
    H, M, NS = K // hc, (2 + hc) * hc, splits(K, hc)
    cola = collapse and ext_pre
    v4 = H % 4 == 0 and H // 4 >= NS
    return (H, M, NS, cola, v4, TGA_V4 if v4 else TGA, mblocks(M, NS, T), nblocks(H) if cola else 1,
            1024 if collapse and not cola and H >= 2048 else TGB)


def keep_tags(src: str, **tags: bool) -> str:
    """kernel source variant: per tag, drop (False) or keep (True) the lines between //TAG{ and //TAG}; those marker lines always go"""
    for tag, on in tags.items():
        out, skip = [], False
        for ln in src.split("\n"):
            mark = ln.strip()
            if mark in (f"//{tag}{{", f"//{tag}}}"):
                skip = mark.endswith("{") and not on
            elif not skip:
                out.append(ln)
        src = "\n".join(out)
    return src


def float_lit(v) -> str:
    return repr(float(v)) + "f"


def kernel_a(ops, res: bool, cola: bool = False, v4: bool = False):
    """launch A variant, built once per op table (`ops.kernels`)"""
    key = ("a", res, cola, v4)
    if key not in ops.kernels:
        ins = ["x", "fn"] + (["post0", "out0", "comb0"] if res else []) + (["pre_in"] if cola else [])
        outs = ["part"] + (["s"] if res else []) + (["y_raw"] if cola else [])
        src = keep_tags(ops.src_a_v4 if v4 else ops.src_a, RES=res, NORES=not res, COLA=cola)
        name = f"mhc_mix_cols{'_v4' if v4 else ''}{'_res' if res else ''}{'_col' if cola else ''}"
        ops.kernels[key] = ops.kernel(name, ins, outs, src, ops.header)
    return ops.kernels[key]


def kernel_b(ops, eps, hc_eps, magnitude, eps_mode, collapse: bool, norm: bool, norm_eps, ext_pre: bool = False, yn: bool = False):
    """launch B variant. yn: launch A already collapsed the streams (y_raw); B only normalises them, over NB threadgroups per row (collapse
    is then False)"""
    key = ("b", float(eps), float(hc_eps), float(magnitude), eps_mode, collapse, norm, float(norm_eps), bool(ext_pre), bool(yn))
    if key not in ops.kernels:
        if eps_mode not in ("inside", "outside_sqrt"):
            raise ValueError(f"eps_mode {eps_mode!r}")
        src = (keep_tags(ops.src_b, COL=collapse, YN=yn, NRM=norm, EXT=ext_pre, NOEXT=not ext_pre)
               .replace("MODE_INSIDE", "true" if eps_mode == "inside" else "false")
               .replace("NEPS", float_lit(norm_eps)).replace("HCEPS", float_lit(hc_eps)).replace("MAG", float_lit(magnitude))
               .replace("EPS", float_lit(eps)))
        ins = (["part", "bs", "sc"] + (["pre_in"] if ext_pre else []) + (["x"] if collapse else []) + (["y_raw"] if yn else [])
               + (["nw"] if norm else []))
        outs = ["pre", "post", "comb"] + (["y_out"] if collapse or yn else [])
        name = f"mhc_finalize{'_ext' if ext_pre else ''}{'_yn' if yn else ''}"
        ops.kernels[key] = ops.kernel(name, ins, outs, src, ops.header_b())
    return ops.kernels[key]


def kernel_rc(ops, norm: bool, norm_eps):
    """single-launch residual + collapse [+ rmsnorm] variant"""
    key = ("rc", bool(norm), float(norm_eps))
    if key not in ops.kernels:
        src = keep_tags(ops.src_rc, NRM=norm).replace("NEPS", float_lit(norm_eps))
        ins = ["x", "post0", "out0", "comb0", "pre_in"] + (["nw"] if norm else [])
        ops.kernels[key] = ops.kernel("mhc_res_col_norm", ins, ["s", "y_out"], src, ops.header)
    return ops.kernels[key]


def scale3(ops, scale):
    """the gate scales as a fp32 vector of at least 3 entries (a single scale is repeated)"""
    s = ops.cast(scale, ops.float32)
    if s.ndim == 1 and s.shape[0] >= 3:
        return s
    s = s.reshape(-1)
    return s if s.shape[0] >= 3 else ops.broadcast_to(s[:1], (3,))


def cut_rows(out, x, *rows):
    """CED prefill: after the midpoint returned its tail rows, the residual stream and its per-row mixes keep the last rows only. No cut
    (inputs returned as they are) outside a live CED chunk or when the row counts agree."""
    n_out, n_x = out.shape[0], x.shape[0]
    t = 0 if n_out == n_x else CED.cut_rows(n_x, n_out)
    if not t:
        return (x, *rows)
    return (x[-t:], *(r if r is None else r[-t:] for r in rows))


def out_dtype(ops, x_dt, w_dt):
    """dtype of rms_norm(x, w): the promoted type (fp32 wins; fp16 + bf16 -> fp32)"""
    return x_dt if w_dt is None or w_dt == x_dt else ops.float32


def supported(k, hc: int, K: int, collapse: bool = True) -> bool:
    return hc in (k.widths if collapse else k.gate_widths) and K % hc == 0


def run_mhc(k, x, fn, base, scale, *, hc, eps, hc_eps, magnitude, iters, eps_mode="inside", collapse=True, norm_w=None, norm_eps=1e-6, res=None, pre_in=None):
    """one site: the mix launch (optional residual prologue res = (post0, out0, comb0); M dots + sum of squares), then the finalize launch (gates + Sinkhorn, and with
    `collapse` the layer input sum_i pre_i x_i [+ RMSNorm(norm_w)], pre = the caller's `pre_in` when given).
    Returns (the stream after the residual or None, (pre, post, comb[, layer input]))."""
    T = x.shape[0]
    K, M, f32 = _n(x) // T, (2 + hc) * hc, k.float32
    if tuple(fn.shape) != (M, K):
        raise ValueError(f"fn shape {tuple(fn.shape)}, expected [{M}, {K}]")
    if eps_mode not in EPS_MODES:
        raise ValueError(f"eps_mode {eps_mode!r}")
    if not supported(k, hc, K, collapse):
        raise ValueError(f"hc {hc} K {K} not supported")
    s = SimpleNamespace(T=T, hc=hc, K=K, H=K // hc, M=M, eps=eps, hc_eps=hc_eps, magnitude=magnitude, iters=iters, eps_mode=eps_mode, collapse=collapse, norm_eps=norm_eps)
    x2 = k.cast(x, x.dtype).reshape(T, K)
    if res is not None:
        res = (k.cast(res[0], f32).reshape(T, hc), res[1], k.cast(res[2], f32).reshape(T, hc, hc))
    pre = None if pre_in is None else k.cast(pre_in, f32).reshape(T, hc)
    part, stream, y_raw = k.mix(s, x2, k.cast(fn, fn.dtype), res, pre)
    return stream, k.finalize(s, part, x2 if stream is None else stream, y_raw, k.cast(base, f32), scale3(k, scale), pre,
                              None if norm_w is None else k.cast(norm_w, norm_w.dtype))


class SplitK:
    """the launches over a table of column-slice kernels (src_*, header, kernel, launch): launch A (column slices: optional residual prologue, the M mix dots +
    sum of squares, and with an external pre_in the collapse + its sum of squares) -> partials [T, NS, M + 2]; launch B (partials -> gates + Sinkhorn; then the
    collapse + norm on one threadgroup per row, or, when A collapsed, only the norm scaling over NB threadgroups per row)"""
    kern_a, kern_b, kern_rc = kernel_a, kernel_b, kernel_rc

    def mix(self, s, x2, fn, res, pre):
        T, K, hc, f32 = s.T, s.K, s.hc, self.float32
        s.plan = H, M, NS, cola, v4, tga, MB, _, _ = launch_plan(T, K, hc, collapse=s.collapse, ext_pre=pre is not None)
        ins, outs = [x2, fn], [((T, NS, M + 2), f32)]
        if res is not None:
            ins += [res[0], self.cast(res[1], x2.dtype).reshape(T, H), res[2]]
            outs.append(((T, K), x2.dtype))
        if cola:
            ins.append(pre)
            outs.append(((T, H), x2.dtype))
        a = self.launch(self.kern_a(res is not None, cola, v4=v4), ins, outs,
                        [("T", x2.dtype), ("FNT", fn.dtype), ("K", K), ("M", M), ("HC", hc), ("NS", NS), ("TGA", tga), ("MB", MB)], tga * T * NS * MB, tga)
        return a[0], a[1] if res is not None else None, a[-1] if cola else None

    def finalize(self, s, part, x2, y_raw, base, scale, pre, norm_w):
        T, K, hc, f32, consts = s.T, s.K, s.hc, self.float32, (s.eps, s.hc_eps, s.magnitude, s.eps_mode)
        H, M, NS, cola, _, _, _, NB, tgb = s.plan
        collapse, ext_pre, norm = s.collapse, pre is not None, norm_w is not None
        head = [part, base, scale]
        ins = head + ([pre] if ext_pre else []) + ([x2] if collapse and not cola else []) + ([y_raw] if cola else []) + ([norm_w] if norm else [])
        odt = out_dtype(self, x2.dtype, norm_w.dtype if norm else None)
        gates = [((T, hc), f32), ((T, hc), f32), ((T, hc, hc), f32)]
        outs = gates + ([((T, H), odt)] if collapse else [])
        tm = [("T", x2.dtype), ("OT", odt), ("K", K), ("M", M), ("HC", hc), ("NS", NS), ("NB", NB), ("TGB", tgb), ("ITERS", s.iters)]
        kb = self.kern_b(*consts, collapse and not cola, norm, s.norm_eps, ext_pre=ext_pre, yn=cola)
        return self.launch(kb, ins, outs, tm, tgb * T * NB, tgb)

    def col_norm(self, xp, post0, out0, comb0, pre_in, *, hc, norm_w=None, norm_eps=1e-6):
        """single-launch prefill: s = hc_residual(xp, post0, out0, comb0), y = rmsnorm(hc_collapse(s, pre_in), norm_w)"""
        T, f32 = xp.shape[0], self.float32
        x2 = xp.reshape(T, -1)
        K = x2.shape[1]
        norm = norm_w is not None
        odt = out_dtype(self, x2.dtype, norm_w.dtype if norm else None)
        ins = [x2, self.cast(post0, f32).reshape(T, hc), self.cast(out0, x2.dtype).reshape(T, -1), self.cast(comb0, f32).reshape(T, hc, hc),
               self.cast(pre_in, f32).reshape(T, hc)] + ([norm_w] if norm else [])
        tm = [("T", x2.dtype), ("OT", odt), ("K", K), ("HC", hc), ("TGB", TGB)]
        s, y = self.launch(self.kern_rc(norm, norm_eps), ins, [((T, K), x2.dtype), ((T, K // hc), odt)], tm, TGB * T, TGB)
        return s.reshape(xp.shape), y


def gates(k, x, fn, base, scale, **g):
    """-> pre [T, hc], post [T, hc], comb [T, hc, hc] (fp32)"""
    return tuple(run_mhc(k, x, fn, base, scale, collapse=False, **g)[1])


def pre_fused(k, x, fn, base, scale, **g):
    """gates + collapse (sum_i pre_i x_i, x dtype) [+ RMSNorm(norm_w, norm_eps)] -> layer_in [T, H], pre, post, comb"""
    pre, post, comb, y = run_mhc(k, x, fn, base, scale, **g)[1]
    return y, pre, post, comb


def residual_pre_fused(k, x, post0, out0, comb0, fn, base, scale, *, hc, **g):
    """s = hc_residual(x, post0, out0, comb0) (post0 * out0 + comb0^T x, x dtype), then pre_fused(s)
    -> s [T, hc, H], layer_in [T, H], pre, post, comb"""
    s, (pre, post, comb, y) = run_mhc(k, x, fn, base, scale, hc=hc, res=(post0, out0, comb0), **g)
    return s.reshape(x.shape[0], hc, -1), y, pre, post, comb


def identity_site(k, x, *, hc, eps, hc_eps, magnitude, fn, base, scale, norm):
    """the site without Sinkhorn (block_math.hc_gates + collapse + norm) -> (post [T, hc] fp32, layer input [T, H]), None outside the kernels' contract.
    One launch per row when the plan says "row", else the mix launch then the finalize"""
    if not (x.ndim == 3 and x.shape[0] > 0 and x.shape[1] == hc and tuple(fn.shape) == (2 * hc, hc * x.shape[2]) and x.dtype in k.floats
            and k.on((x, fn, base, scale, norm), False)):
        return None
    T, _, H = x.shape
    s = SimpleNamespace(T=T, hc=hc, H=H, K=hc * H, M=2 * hc, eps=eps, hc_eps=hc_eps, magnitude=magnitude)
    plan = k.identity_plan(s, fn)
    if plan is None:
        return None
    x, fn, base, scale = k.cast(x, x.dtype), k.cast(fn, fn.dtype), k.cast(base, k.float32), k.cast(scale, k.float32)
    norm = None if norm is None else k.cast(norm, norm.dtype)
    if plan == "row":
        return k.identity_row(s, x, fn, scale, base, norm)
    part = k.identity_mix(s, x, fn)
    return None if part is None else k.identity_finalize(s, part, x, scale, base, norm)


def bind(k):
    """(gates, pre_fused, residual_pre_fused) of a kit"""
    return partial(gates, k), partial(pre_fused, k), partial(residual_pre_fused, k)


def _n(t) -> int:
    return math.prod(t.shape)


class FusedHcBlocks:
    """Blocks hc_gates / hc_pre_norm / hc_residual_pre_norm (+ _ext staggered variants produced by graph.fuse_mhc), every backend, over `mhc_kit()` (None: no
    kernels here). A kit whose site kernels stop at `decode_rows` also has col_norm."""
    decode_rows = DECODE_ROWS
    glue = None                             # the launcher of graph/glue_ops

    def mhc_kit(self):
        return None

    def cut_rows(self, out, x, *rows):
        return cut_rows(out, x, *rows)

    def fused_ok(self, hc, x, g, *operands, collapse=True):
        k, T = self.mhc_kit(), x.shape[0]
        return (k is not None and T > 0 and g["iters"] >= 1 and g["eps_mode"] in EPS_MODES and x.dtype in k.floats and supported(k, hc, _n(x) // T, collapse)
                and k.on((x, g["fn"], g["base"], g["scale"], *operands), collapse))

    def hc_gates(self, x, *, hc, eps, hc_eps, magnitude, iters, fn, base, scale, eps_mode="inside"):
        g = dict(hc=hc, eps=eps, hc_eps=hc_eps, magnitude=magnitude, iters=iters, fn=fn, base=base, scale=scale, eps_mode=eps_mode)
        return gates(self.mhc_kit(), x, **g) if self.fused_ok(hc, x, g, collapse=False) else super().hc_gates(x, **g)

    def hyper_connection(self, x, **g):
        k = self.mhc_kit()
        r = None if k is None else identity_site(k, x, **g)
        return super().hyper_connection(x, **g) if r is None else r

    def hc_pre_fused(self, x, **k):
        return pre_fused(self.mhc_kit(), x, **k)

    def hc_residual_col_norm(self, *a, **k):
        return self.mhc_kit().col_norm(*a, **k)

    def hc_residual_pre_fused(self, xp, post0, out0, comb0, **k):
        s, *out = residual_pre_fused(self.mhc_kit(), xp, post0, out0, comb0, **k)
        return (s.reshape(xp.shape), *out)

    def hc_residual(self, x, post, out, comb=None):
        x, post, comb = self.cut_rows(out, x, post, comb)
        g, y = self.glue, None
        if g is not None and g.picks("hc_residual", x, comb):
            y = GO.hc_residual(g, x, post, out, comb, g.promote(x, post, out) if self.residual_widens(x, comb) else x.dtype)
        return super().hc_residual(x, post, out, comb) if y is None else y

    def hc_pre_norm(self, x, *, hc, eps, hc_eps, magnitude, iters, fn, base, scale, norm_eps, norm=None, eps_mode="inside"):
        g = dict(hc=hc, eps=eps, hc_eps=hc_eps, magnitude=magnitude, iters=iters, fn=fn, base=base, scale=scale, eps_mode=eps_mode)
        if 0 < x.shape[0] <= self.decode_rows and self.fused_ok(hc, x, g, norm):
            y, pre, post, comb = self.hc_pre_fused(x, norm_w=norm, norm_eps=norm_eps, **g)
            return y, post, comb
        return HB.pre_norm(self, x, norm_eps=norm_eps, norm=norm, **g)

    def hc_residual_pre_norm(self, xp, post0, out0, comb0, *, hc, eps, hc_eps, magnitude, iters, fn, base, scale, norm_eps, norm=None, eps_mode="inside"):
        xp, post0, comb0 = self.cut_rows(out0, xp, post0, comb0)
        g = dict(hc=hc, eps=eps, hc_eps=hc_eps, magnitude=magnitude, iters=iters, fn=fn, base=base, scale=scale, eps_mode=eps_mode)
        if 0 < xp.shape[0] <= self.decode_rows and self.fused_ok(hc, xp, g, post0, out0, comb0, norm) and _n(post0) == xp.shape[0] * hc:
            s, y, pre, post, comb = self.hc_residual_pre_fused(xp, post0, out0, comb0, norm_w=norm, norm_eps=norm_eps, **g)
            return s, y, post, comb
        return HB.residual_pre_norm(self, xp, post0, out0, comb0, norm_eps=norm_eps, norm=norm, **g)

    def hc_pre_norm_ext(self, x, pre_in, *, hc, eps, hc_eps, magnitude, iters, fn, base, scale, norm_eps, norm=None, eps_mode="inside"):
        g = dict(hc=hc, eps=eps, hc_eps=hc_eps, magnitude=magnitude, iters=iters, fn=fn, base=base, scale=scale, eps_mode=eps_mode)
        if 0 < x.shape[0] <= self.decode_rows and self.fused_ok(hc, x, g, pre_in, norm) and _n(pre_in) == x.shape[0] * hc:
            return self.hc_pre_fused(x, norm_w=norm, norm_eps=norm_eps, pre_in=pre_in, **g)
        return HB.pre_norm(self, x, pre_in, norm_eps=norm_eps, norm=norm, **g)

    def hc_residual_pre_norm_ext(self, xp, post0, out0, comb0, pre_in, *, hc, eps, hc_eps, magnitude, iters, fn, base, scale, norm_eps, norm=None,
                                 eps_mode="inside"):
        xp, post0, comb0, pre_in = self.cut_rows(out0, xp, post0, comb0, pre_in)
        g = dict(hc=hc, eps=eps, hc_eps=hc_eps, magnitude=magnitude, iters=iters, fn=fn, base=base, scale=scale, eps_mode=eps_mode)
        T = xp.shape[0]
        if T > 0 and self.fused_ok(hc, xp, g, post0, out0, comb0, pre_in, norm) and _n(post0) == T * hc and _n(pre_in) == T * hc:
            if T <= self.decode_rows:
                return self.hc_residual_pre_fused(xp, post0, out0, comb0, norm_w=norm, norm_eps=norm_eps, pre_in=pre_in, **g)
            # prefill: one residual + collapse + rmsnorm launch, then the GEMM hc_gates
            s, y = self.hc_residual_col_norm(xp, post0, out0, comb0, pre_in, hc=hc, norm_w=norm, norm_eps=norm_eps)
            return (s, y, *self.hc_gates(s, **g))
        return HB.residual_pre_norm(self, xp, post0, out0, comb0, pre_in, norm_eps=norm_eps, norm=norm, **g)
