"""Launches of several EXL3 linears over one input on CUDA and ROCm (the groups, their hand-off and the plan loop: graph/linear_merge_run).

`DecLaunch`     exl3_dec_gemv_x / _multi: up to 8 (weight, out) jobs over one row; same in_features, K bits and codebook, N % 128 == 0. On gfx1151 every
                dense EXL3 GEMV is its own launch (~3.8 us gap each) and a small matrix (N = 512..2048) underfills the 40 CUs.
                The kernel picks its k split (`ktw`, hence the reduction order) from the TOTAL strips of the launch: plan_groups only joins members whose
                single call picks the same ktw and passes `strips_hint` = the strips of one member, so every job keeps the arithmetic of its single call.
`SlicedLaunch`  one sliced exl3_mgemm: each member's columns are cut into equal slices (gcd of the widths) that run as concurrent groups of one launch, the
                input Hadamard once per source. A dense 3INST EXL3 GEMV on a 3090 is ~14 us, launch / latency bound, whatever the matrix.
                shape_pays, a pure function of the group shape: every group merges on verify rows, and on one row only the launch-bound groups (the merged
                1-row launch of large bandwidth-bound groups cost 4 % of plain decode on a dense GDN pack; mgemm reduces in another order than
                exl3_gemm, fp16-rounding level)."""
from __future__ import annotations

import sys

import torch
from kyojin_core.backends import exl3_rows
from kyojin_core.backends.fmt_kind import is_exl3
from kyojin_core.graph import linear_merge_run as _run
from kyojin_core.graph.linear_merge_plan import ROLES, ROLES_GDN, desc_of_op, has_hint, plan_groups, shape_pays, sliced_layout, strips
from kyojin_core.graph.ops import get_ops
from kyojin_core.ref.exl3_k import exl3_bpb

STATS = _run.launch_stats()
MAX_ROWS = 32              # rows of a sliced launch
ROWS_CAP = 8               # rows of its first multi-row output set (spec verify rows); more rows build a larger set once
DEC_R_MAX_ROWS = 32        # rows of exl3_dec_gemv_r_many (GEMV_R_MAX_ROWS)
DEC_R_MAX_JOBS = 4         # matrices per exl3_dec_gemv_r_many launch


def _ext():
    from kyojin_core.ext import load_ext
    return load_ext()


def _workspace(dev):
    """the scratch / counter pair (the one the single dec_gemv calls use: stream-ordered launches share it)"""
    from kyojin_core.ext import has_native_ext
    if has_native_ext():
        from kyojin_core.graph.exl3_linear import dec_workspace
        return dec_workspace(dev)
    from exllamav3.modules.quant.exl3 import dec_workspace
    return dec_workspace(dev)


def _capturing(x) -> bool:
    return bool(x.is_cuda and get_ops("torch").stream_capturing())


class DecLaunch:
    """one dec-GEMV launch of the members on 1 row (exl3_dec_gemv_x / _multi), or 2..32 rows in chunks of <= 4 via exl3_dec_gemv_r_many"""

    def __init__(self, inners, hint):
        self.inners, self.hint = inners, int(hint)

    def takes(self, rows):
        if rows == 1:
            return True
        if not (2 <= rows <= DEC_R_MAX_ROWS) or not hasattr(_ext(), "exl3_dec_gemv_r_many"):
            return False
        from kyojin_core.graph.exl3_linear import DEC_COUNTERS
        need = max(sum(strips(i.out_features) for i in self.inners[c0:c0 + DEC_R_MAX_JOBS]) for c0 in range(0, len(self.inners), DEC_R_MAX_JOBS))
        return rows * need <= DEC_COUNTERS

    def ready(self, rows):
        return True

    def launch(self, x, rows):
        ext = _ext()
        inn, (scratch, counters) = self.inners, _workspace(x.device)
        outs = [torch.empty((rows, i.out_features), dtype=torch.float16, device=x.device) for i in inn]
        if rows == 1:
            args = (x, [i.trellis for i in inn], [i.suh for i in inn], [i.svh for i in inn], outs, scratch, counters, [float(i.K) for i in inn],
                    int(getattr(inn[0], "cbk", getattr(inn[0], "mcg", False))))
            if self.hint:
                ext.exl3_dec_gemv_x(*args, x_job_stride=0, strips_hint=self.hint)
            else:
                ext.exl3_dec_gemv_multi(*args)
            return outs
        from kyojin_core.backends import exl3_kernels
        from kyojin_core.engine.exl3_route import rows_with_fallback, scratch_fits
        from kyojin_core.graph.exl3_linear import _wide_scratches, wide_scratch
        capturing = _capturing(x)
        for c0 in range(0, len(inn), DEC_R_MAX_JOBS):
            ch, och = inn[c0:c0 + DEC_R_MAX_JOBS], outs[c0:c0 + DEC_R_MAX_JOBS]
            tr, su, sv = [i.trellis for i in ch], [i.suh for i in ch], [i.svh for i in ch]
            ks, cbk = [float(i.K) for i in ch], int(getattr(ch[0], "cbk", getattr(ch[0], "mcg", False)))

            def _fit(buf, a, b, tr=tr, su=su, sv=sv, och=och, ks=ks, cbk=cbk):
                return scratch_fits(lambda: exl3_kernels.dec_gemv_r_many(
                    x[a:b], tr, su, sv, [o[a:b] for o in och], buf, counters, ks, cbk, strips_hint=self.hint, ext=ext))

            def _fit_wide(a, b, _fit=_fit):
                if capturing:
                    w = _wide_scratches.get(str(x.device))
                    if w is None:
                        return False if (a, b) == (0, rows) else _fit(scratch, a, b)
                    return _fit(w, a, b)
                return _fit(wide_scratch(x.device), a, b)

            def _one(a, b, tr=tr, su=su, sv=sv, och=och, ks=ks, cbk=cbk):
                xs, os_ = x[a:b], [o[a:b] for o in och]
                if self.hint and hasattr(ext, "exl3_dec_gemv_x"):
                    ext.exl3_dec_gemv_x(xs, tr, su, sv, os_, scratch, counters, ks, cbk, x_job_stride=0, strips_hint=self.hint)
                elif hasattr(ext, "exl3_dec_gemv_multi"):
                    ext.exl3_dec_gemv_multi(xs, tr, su, sv, os_, scratch, counters, ks, cbk)
                else:
                    exl3_kernels.dec_gemv_r_many(xs, tr, su, sv, os_, scratch, counters, ks, cbk, strips_hint=self.hint, ext=ext)

            rows_with_fallback(rows, lambda a, b, _fit=_fit: _fit(scratch, a, b), _fit_wide, _one)
        return outs


def sliced_plan(inners, dev, ext):
    """the pointer tables of one sliced exl3_mgemm over `inners` (graph/linear_merge_plan.sliced_layout); None when they cannot run as one"""
    layout = sliced_layout(inners) if hasattr(ext, "exl3_mgemm") else None
    if layout is None:
        return None
    i0, w, widths = inners[0], layout["width"], layout["widths"]
    targets, offsets = layout["targets"], layout["offsets"]
    tp, sp = [], []
    for t, n0 in zip(targets, offsets):
        i = inners[t]
        tr = i.trellis
        if tr.dim() != 3 or tr.shape[-1] != exl3_bpb(i0.K) or tr.dtype != torch.int16 or not tr.is_contiguous() or not i.svh.is_contiguous():
            return None
        tp.append(tr.data_ptr() + (n0 // 16) * exl3_bpb(i0.K) * tr.element_size())
        sp.append(i.svh.data_ptr() + n0 * i.svh.element_size())
    L = lambda v, dt: torch.tensor(v, dtype=dt, device=dev)
    return {"K": i0.K, "mcg": bool(i0.mcg), "mul1": bool(i0.mul1), "kin": int(i0.in_features), "width": w, "widths": widths,
            "num_src": len(inners), "num_slices": len(targets), "targets": targets, "offsets": offsets, "pays": shape_pays(inners),
            "trellis": L(tp, torch.long), "svh": L(sp, torch.long), "suh": L([i.suh.data_ptr() for i in inners], torch.long),
            "size_n": L([w] * len(targets), torch.int32), "n_stride": L([widths[t] for t in targets], torch.int32), "had_src": L(targets, torch.int32),
            "carrier": torch.empty((len(targets), 1, w), dtype=torch.float16, device=dev),
            "inners": list(inners), "_keep": [(i.trellis, i.suh, i.svh) for i in inners]}           # the raw pointers above stay valid while the plan lives


class SlicedLaunch:
    """one sliced exl3_mgemm over fixed output / scratch buffers. Tables, outputs and scratch are built once, outside any capture (the pointer upload is a
    host-to-device copy), and reused: a group belongs to one layer, its outputs are consumed inside that layer before the next token launches it again."""

    rows = frozenset()                   # row counts of backends/exl3_rows, whatever the shape of the group

    def __init__(self, plan, ext, dev):
        self.plan, self.ext, self.dev = plan, ext, dev
        self.rows = exl3_rows.bind(plan.get("inners", ()))
        self._bufs = {}                  # capacity (rows) -> (outs [cap, n] fp16, output-pointer table); older sets stay alive for the graphs captured on them
        self._buffers(1)

    def takes(self, m):
        pays = self.plan["pays"]
        return m in self.rows or (pays[1] if m == 1 else 1 < m <= MAX_ROWS and pays["rows"])

    def ready(self, m):
        return m == 1 and 1 in self._bufs or (m > 1 and any(c >= m for c in self._bufs if c > 1))

    def _set(self, cap):
        b = self._bufs.get(cap)
        if b is None:
            p = self.plan
            outs = [torch.empty((cap, n), dtype=torch.float16, device=self.dev) for n in p["widths"]]
            ptrs = [outs[t].data_ptr() + n0 * 2 for t, n0 in zip(p["targets"], p["offsets"])]    # row stride = width: the same table for any m <= cap
            b = self._bufs[cap] = (outs, torch.tensor(ptrs, dtype=torch.long, device=self.dev))
        return b

    def _buffers(self, m):
        """(outs viewed [m, n], pointer table, input scratch [num_src, m, kin]) for m rows: 1 row its own set, 2..MAX_ROWS the largest set built so
        far (at least ROWS_CAP rows: spec verify / batched decode counts fit one set), a larger m builds a larger set"""
        outs, ptrs = self._set(1 if m == 1 else max([c for c in self._bufs if c >= m] or [max(m, ROWS_CAP)]))
        p = self.plan
        return [o[:m] for o in outs], ptrs, _scratch(self.dev, p["num_src"] * MAX_ROWS * p["kin"])[: p["num_src"] * m * p["kin"]].view(p["num_src"], m, p["kin"])

    def launch(self, x, m):
        p = self.plan
        outs, c_ptrs, had = self._buffers(m)
        if m in self.rows:
            inn = p["inners"]
            exl3_rows.launch(x.reshape(m, p["kin"]), [(i.trellis, i.suh, i.svh) for i in inn], outs, p["K"], "mcg" if p["mcg"] else "mul1" if p["mul1"] else "3inst")
            return outs
        self.ext.exl3_mgemm(x.reshape(1, m, p["kin"]), p["trellis"], p["carrier"].expand(p["num_slices"], m, p["width"]), p["suh"], had, p["svh"],
                            None, None, p["K"], -1, p["mcg"], p["mul1"], -1, -1, 0, 1,
                            p["size_n"], c_ptrs, p["n_stride"], p["had_src"], p["num_src"])
        return outs


_SCRATCH = {}


def _scratch(dev, numel):
    """one fp16 input scratch per device for every group (read inside the launch only, launches run one after another on the stream): sized by
    the first group at plan time (numel for MAX_ROWS rows), a larger group adds a larger one (the older stays referenced: captured graphs)"""
    lst = _SCRATCH.setdefault(str(dev), [])
    if not lst or lst[-1].numel() < numel:
        lst.append(torch.empty(numel, dtype=torch.float16, device=dev))
    return lst[-1]


class _DecOps(_run.LaunchOps):
    roles, hint = ROLES_GDN, False

    def runs(self, kind, ops, apps):
        return plan_groups([(p, desc_of_op(p)) for p in ops], hint=self.hint)

    def launch(self, inners, strips):
        return DecLaunch(inners, strips)


class _SlicedOps(_run.LaunchOps):
    def launch(self, inners, _):
        plan = sliced_plan(inners, self.dev, self.ext)
        return None if plan is None else SlicedLaunch(plan, self.ext, self.dev)


def plan_graph(graph, weights, owner=None, sliced=False) -> list:
    """bind launch groups onto the EXL3 ops of `weights` (the executor's name -> weight callable) for the sibling sets of `graph`; returns them.
    sliced: the served-blocks backend, whose own linear per weight is `owner.L(w)`: the sliced GEMM where the build has it, else the decode launch"""
    from kyojin_core.backends import caps, exl3_kernels as EK
    try:
        ext = _ext()
    except Exception:
        return []

    def op_of(w):
        if sliced and hasattr(owner, "L"):
            return owner.L(w) if is_exl3(w) else None
        op = getattr(w, "op", None)
        return EK._op(owner, w) if op is None and owner is not None and EK._is_exl3(w) else op
    slices = sliced and caps.build().exl3_mgemm_slices
    if not slices and (hasattr(ext, "exl3_dec_gemv_x") or hasattr(ext, "exl3_dec_gemv_multi")):
        port = _DecOps(op_of, get_ops("torch"), STATS)
        port.hint = has_hint(ext)
        if not port.hint and not hasattr(ext, "exl3_dec_gemv_multi"):
            return []
    elif hasattr(ext, "exl3_mgemm") and (slices or (owner is not None and not hasattr(owner, "L") and caps.current(torch).exl3_mgemm_slices)):
        port = _SlicedOps(op_of, get_ops("torch"), STATS)
        port.ext, port.dev = ext, getattr(owner, "dev", None) or EK._dev(owner)
    else:
        return []
    groups = _run.bind(graph, weights, port)
    if groups:
        print(f"[linear-merge] {STATS['merged']} sibling groups share a launch ({STATS['merged_1']} at 1 row, {STATS['merged_rows']} at 2+ rows)",
              file=sys.stderr, flush=True)
    return groups
