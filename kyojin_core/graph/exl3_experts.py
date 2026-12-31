"""Routed experts of an EXL3 pack written ONCE: stack layout, route choice, chunk / slot plans, eligibility, fallback reasons, counters.

Two kinds of bodies, neither imports an array library (arrays go through graph/ops.get_ops and hooks):
  - functions taking `ek`, the kernel module of a backend that launches on device pointer tables (hooks: `_op`, `_expert_op`, `_ws`, `_ptr_table`, ...);
  - `RowExperts`, the expert object of a backend that serves experts as per-expert linears and grouped gathers
    (a subclass names its FRAMEWORK; kernels come from engine/kernel_load, device calls from graph/ops).
`RoutedKernels` runs a call for both: the route, the order of the ways and the expert-by-expert body; a `Holder` gives its launches.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import cached_property, partial
from typing import Any, NamedTuple

import numpy as np

from kyojin_core.engine.exl3_state import cached, grown, lru, state, stats, switched_on
from kyojin_core.engine.kernel_load import load_mlx_kernel
from kyojin_core import ext as kext
from kyojin_core.backends import caps
from kyojin_core.backends.fmt_kind import all_exl3, is_exl3
from kyojin_core.ext import dec_moe_supported, served_linear, served_tree
from kyojin_core.engine.moe_policy import (CUDA_DEFAULT, MLX_SHARE_MIN, ROCM_DEFAULT, ExpertPolicy, SkewState, choose_moe_path, coop_fits, coop_rows, coop_scratch,
                                           prefill_stack_ok, shared_chain_fits, shared_fold_fits, union_rows, union_wins)
from kyojin_core.graph import exl3_block as XB
from kyojin_core.graph.exl3_linear import DEC_COUNTERS, is_hip, workspace
from kyojin_core.graph.expert_pass import ExpertKernels, OneExpertPass, routed_rows, run_switch
from kyojin_core.graph.moe_block import exl3_act, expert_glu, in_slices, relu2_limit, sat_half, split_act, split_gate_up
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.exl3_stack import CB_3INST, CB_CODE, CB_MCG, CB_MUL1, CB_NAME, cb_marker, is_exl3_stack, parts_ok, precheck_stack, read_ragged
from kyojin_core.weights.pack_bind import ExpertSets
from kyojin_core.weights.pack_descriptor import cb_of


def _ops():
    return get_ops("torch")


def dev_of(owner):
    return getattr(owner, "dev", "cuda")


def all_stack(*ts) -> bool:
    """every weight is a per-expert EXL3 stack (gate / up / down triples)"""
    return all(is_exl3_stack(t) for t in ts)


def sorter():
    """the one expert sort (backends/moe_sort), None on a host without triton: no grouped prefill there"""
    try:
        from kyojin_core.backends.moe_sort import sort_offsets
    except ImportError:
        return None
    return sort_offsets


# ---- layout: the three projections of one layer as pointer tables -----------------------------------------------------------------------------------
class ExpertStack:
    """pointer tables (int64 device, one entry per expert) of the three projections of one layer + the per-expert K / codebook, from
    `Exl3ExpertMat` (`.get(e) -> Exl3Bound`) or `PerExpertStack` / `_RawExpertStack` (`[e] -> weights.Tensor`) projections: geometry and K groups
    (precheck), device check or one slab upload per projection, the K group of every expert. Holds the GPU parts alive (1 copy)."""
    _census_role = "experts"                                     # tools/census_model.py: the tensors this object holds are expert weights

    def __init__(self, ek, gate, up, down, dev, purpose: str = "any"):
        shape = ek._precheck_raw_stack(gate, up, down, purpose=purpose)
        n, H, I, cbk, kg_x2, kd_x2, groups, dec_ok = shape
        self.H, self.I, self.n, self.dev = H, I, n, dev              # I: the widest expert
        self.cbk, self.mcg, self.groups, self.dec_ok = cbk, cbk == CB_MCG, groups, dec_ok
        self.kg = [k / 2.0 for k in kg_x2]
        self.ku = list(self.kg)
        self.kd = [k / 2.0 for k in kd_x2]
        self.keep, self.slabs, self.tabs = [], {}, {}
        o = _ops()
        target = o.resolved_device(dev)
        # 2-matrix (gate None) or per-expert widths: only the launches that read i_of / gated take the stack (`simple`)
        self.gated, self.uniform_i = shape.gated, shape.uniform_i
        self.simple = self.gated and self.uniform_i
        self.i_of = None if self.uniform_i else o.contiguous(o.cast(o.as_long(shape.i_of.tolist(), dev), "int32"))
        for name, mat in (("g", gate), ("u", up), ("d", down)):
            if mat is None:
                continue
            if hasattr(mat, "get"):
                keep = [mat.get(e).op.parts for e in range(n)]
                for e, p in enumerate(keep):
                    if any(p[k].device != target for k in ("trellis", "suh", "svh")):
                        raise ValueError(f"ExpertStack: {name}[{e}] parts live on {p['trellis'].device}, expected {target}")
                views = [[p[k] for p in keep] for k in ("trellis", "suh", "svh")]
            else:
                keep, views = load_proj_slab(mat, n, dev)
                self.slabs[name] = views
            self.keep.extend(keep)
            self.tabs[name] = tuple(o.as_long([v[e].data_ptr() for e in range(n)], dev) for v in views)
        if not self.gated:
            self.tabs["g"] = self.tabs["u"]                          # the kernels read the up tables where they would read the gate ones
        key = list(zip(self.kg, self.kd))
        self.gid = o.as_long([self.groups.index(k) for k in key], dev)
        self.gid32 = o.contiguous(o.cast(self.gid, "int32"))        # per layer: never in a cache the layers share
        self.gsz = [key.count(g) for g in self.groups]               # from the host list: no device read
        self.first = [key.index(g) for g in self.groups]              # one expert of each group (stand-in for masked slots)


def load_proj_slab(mat, n: int, dev):
    """`n` raw indexable EXL3 experts read into one host block (weights/exl3_stack.read_ragged, the layout the grouped binder reads), uploaded in
    three transfers. A projection of a pack on disk comes from the bulk reader, which reads the next layers ahead (weights/pack_bind.ExpertSets).
    -> keep, (per-expert trellis views, suh, svh)"""
    if (pre := getattr(mat, "pre", None)) is not None:            # add/wire._RawExpertStack: `<pre>.moe.experts.{E}.<suf>` of a weight source
        h = ExpertSets.of(mat.ws).take(f"{pre}.moe.experts", mat.suf.split(".")[0])
    else:
        h = read_ragged([mat[e] for e in range(n)])
    o = _ops()
    words = o.put(h["buf"].view(np.int16), dev)
    su, sv = o.put(h["suh"], dev), o.put(h["svh"], dev)
    off = 2 * h["off"].astype(np.int64)
    kts, nts = (h.get(k, np.full(n, h[d], np.int32)) for k, d in (("kt_of", "kt"), ("nt_of", "nt")))
    ragged = "kt_of" in h or "nt_of" in h
    if not ragged and len(set(h["ks"].tolist())) == 1:             # uniform K and width: one [n, kt, nt, w] slab
        tr = words.view(n, h["kt"], h["nt"], -1)
    else:
        tr = [words[off[e]:off[e + 1]].view(int(kts[e]), int(nts[e]), -1) for e in range(n)]
    if ragged:                                                     # the padded rows: each expert sees its own length (same memory)
        su = [su[e][:int(kts[e]) * 16] for e in range(n)]
        sv = [sv[e][:int(nts[e]) * 16] for e in range(n)]
    return (words, su, sv), (tr, su, sv)


def get_stack(ek, owner, gate, up, down, purpose: str = "any"):
    """the cached ExpertStack of (gate, up, down); None on unsupported packs (cached per layer / purpose)"""
    st = ek._state(owner)
    ids = (id(gate), id(up), id(down))
    stk = st.get(("stk", *ids))
    if stk is None and not st.get(("stk_fail", purpose, *ids)):
        st[("keep", *ids)] = (gate, up, down)                    # the ids stay unique
        try:
            stk = st[("stk", *ids)] = ExpertStack(ek, gate, up, down, dev_of(owner), purpose=purpose)
        except ValueError:
            st[("stk_fail", purpose, *ids)] = True
    return stk


def expert_op(ek, owner, mat, e: int, stk=None, proj: str = ""):
    """the bound operator of expert `e` of one projection; a slab the stack uploaded is reused (strictly 1 GPU copy)"""
    if hasattr(mat, "get"):
        return ek._op(owner, mat.get(e))
    w = mat[e]
    if proj not in getattr(stk, "slabs", {}):
        return ek._op(owner, w)

    def bind():
        tr, su, sv = (t[e] for t in stk.slabs[proj])
        mark = cb_marker(CB_NAME[stk.cbk], tr.new_zeros(1, dtype=_ops().dtype("int32")))
        return ek.Exl3Op({"trellis": tr, "suh": su, "svh": sv, **mark}, w.shape[-2], w.shape[-1], w.name, tr.device)
    return cached(ek._state(owner)["lin"], (w.name, ""), bind)


# ---- routes -----------------------------------------------------------------------------------------------------------------------------------------
class Act(NamedTuple):
    """the gated activation of a call: kind swiglu | situ | geglu (relu2_clamp@C: no gate), its clamp, the SiTU coefficients"""
    kind: str
    limit: float = 0.0
    beta: float = 0.0
    linear_beta: float = 0.0


class Holder:
    """The experts of one layer as RoutedKernels sees them: what launches them, over the op table `o`. `half`: the projections and silu(g) are rounded to
    fp16 (the served contract of the trellis kernels); False: fp32 up to the down input."""
    o: Any = None
    n_expert = 0
    half = True
    wide = False                                                 # the fp32 sum is returned as it is, not in the dtype of x

    def table(self):
        """the MoeCostTable of the route; None: the decode launch serves every row count it takes"""
        return None

    def skew(self, c, act):
        """(static) -> prompt route?, the estimate of the previous steps (engine/moe_policy.SkewState); None: static rule"""
        return None

    def decodes(self, c, act) -> bool:
        """a decode launch exists for this activation and call"""
        return False

    def groups(self, c, act) -> bool:
        """the decode launch takes the rows of an expert together: no route of many rows is faster on this call"""
        return False

    def decode(self, c, act):
        raise NotImplementedError

    def prompt(self, c, act):
        """the grouped launch of many rows, None when there is none"""
        return None

    def linear(self, role: str, e: int, x):
        """rows x (fp16) of expert e through one projection ("gate" | "up" | "down")"""
        raise NotImplementedError

    def inner(self, e: int, x):
        """(gate rows | None, up rows)"""
        return self.linear("gate", e, x), self.linear("up", e, x)

    def hidden(self, g, u, act):
        o = self.o
        if self.half:
            g, u = (None if v is None else o.cast(sat_half(o, v), "float32") for v in (g, u))
        return sat_half(o, expert_glu(o, g, u, act.kind, act.beta, act.linear_beta, max(act.limit, 0.0) if act.kind == "swiglu" else 0.0, half_silu=self.half))


class RoutedKernels(ExpertKernels):
    """one call of the routed experts of an EXL3 pack: decode launches unless the route is the prompt one, the grouped prompt launch, else gate / up / down of
    each active expert on its rows (fixed slot-order sum: index_add_ = float atomics, run-to-run differences)"""

    def __init__(self, h: Holder, *act):
        self.h, self.o, self.act = h, h.o, Act(*act)

    def route(self, c) -> str:
        t = self.h.table() if c.T > 1 else None
        return "solo" if t is None else choose_moe_path(c.T, c.k, int(self.h.n_expert), t, exact=self.o.stream_capturing(), skew=self.h.skew(c, self.act))

    def few_rows(self, c):
        return self.h.decode(c, self.act) if self.h.decodes(c, self.act) and (self.h.groups(c, self.act) or self.route(c) != "prefill") else None

    def fused(self, c):
        return self.h.prompt(c, self.act)

    def per_expert(self, c):
        h, o = self.h, self.o

        def one(e, xe):
            g, u = h.inner(e, xe)
            y = h.hidden(None if g is None else o.cast(g, "float32"), o.cast(u, "float32"), self.act)
            return o.cast(h.linear("down", e, y), "float32")
        return OneExpertPass(o, h.n_expert, one, "float16")

    def finish(self, c, y):
        return y if self.h.wide or y.dtype == c.x.dtype else self.o.cast(y, c.x.dtype)          # the array itself: what lazy_fold noted on it stays


def backend_experts(ek, be, x, sel, w, *, act, n_expert, limit=0.0, beta=0.0, linear_beta=0.0, **k):
    """moe_experts of an EXL3 backend: these kernels, else the next class of the chain"""
    if k.get("gate_up_scale") is None and k.get("down_scale") is None:
        y = routed(ek, be, x, sel, w, act=act, n_expert=n_expert, limit=limit, beta=beta, linear_beta=linear_beta,
                   **{n: k.get(n) for n in ("expert", "gate_up", "down", "gate", "up")})
        if y is not None:
            return y
    if k.get("expert") is not None:
        return be._next().moe_experts(x, sel, w, act=act, n_expert=n_expert, limit=limit, **k)
    nxt_act = f"swiglu_clamp@{limit}" if (limit and act in ("swiglu", "silu")) else act
    return be._next().moe_experts(x, sel, w, act=nxt_act, n_expert=n_expert, beta=beta, linear_beta=linear_beta, **k)


class BoundExperts(Holder):
    """experts whose projections are bound one by one: `expert(e) -> (gate, up, down)` core Tensors, or stacked exl3 `gate_up` [E, 2F, D] + `down` [E, D, F]
    (parts with a leading expert axis)"""
    wide = True

    def __init__(self, ek, owner, n_expert, expert=None, gate_up=None, down=None):
        self.o, self.ek, self.owner, self.n_expert = _ops(), ek, owner, n_expert
        self.expert, self.gate_up, self.down = expert, gate_up, down

    def _run(self, w, x, **at):
        return self.ek._op(self.owner, w, **at)(x, self.ek._state(self.owner))

    def inner(self, e, x):
        if self.expert is not None:
            g, u, self._d = self.expert(e)
            return self._run(g, x), self._run(u, x)
        return split_gate_up(self._run(self.gate_up, x, e=e, tag="#%d" % e))

    def linear(self, role, e, x):
        return self._run(self._d, x) if self.expert is not None else self._run(self.down, x, e=e, tag="#%d" % e)

    def hidden(self, g, u, act):
        return self.ek._gated_hidden(act.kind, g, u, act.limit)


class StackExperts(Holder):
    """experts held as per-expert EXL3 stacks, on a backend that launches over device pointer tables"""

    def __init__(self, ek, be, stacks):
        self.o, self.ek, self.be, self.stacks = _ops(), ek, be, dict(zip(("gate", "up", "down"), stacks))

    @property
    def n_expert(self):
        return int(self.stacks["down"].n_experts)

    def table(self):
        return ROCM_DEFAULT if is_hip() else CUDA_DEFAULT       # the measured route table of the build the kernels run on

    def _stack(self, **k):
        return self.ek.get_expert_stack(self.be, *self.stacks.values(), **k)

    def decodes(self, c, act):
        if act.kind == "geglu" or not self.ek.dec_moe_supported(need_beta=act.kind == "situ", device=c.x.device):
            return False
        stk = self._stack(purpose="dec")
        if stk is not None and not decode_built(stk):
            return False
        if self.stacks["gate"] is not None and (stk is None or getattr(stk, "simple", True)):
            return True
        return takes_ragged(kext.load_ext())

    def inner(self, e, x):
        return (None if self.stacks["gate"] is None else self.linear("gate", e, x)), self.linear("up", e, x)

    def _args(self, act):
        return dict(act_limit=act.limit, beta=act.beta, linear_beta=act.linear_beta)      # act_limit of a 2-matrix stack = the tanh clamp

    def decode(self, c, act):
        stk = self._stack(purpose="dec")
        return self.ek.moe_experts_dec(self.be, c.x, c.sel, c.w, **self.stacks, stk=stk, **self._args(act)) if stk is not None and stk.dec_ok else None

    def groups(self, c, act):
        from kyojin_core.backends.exl3_rows import GROUPS_FROM
        if is_hip():
            stk = self._stack(purpose="dec") if c.T > 1 else None
            return (stk is not None and stk.dec_ok and self.decodes(c, act) and len(stk.groups) == 1 and c.T <= union_rows(c.k, stk.H, stk.I, DEC_FLOATS, DEC_COUNTERS)
                    and union_wins(c.T, c.k, self.n_expert, max(stk.groups[0])))
        if c.T * c.k < GROUPS_FROM:
            return False
        stk = self._stack(purpose="dec")
        return stk is not None and stk.dec_ok and stk.simple and groups_fit(stk, c.x, c.T, c.k, act.beta, act.linear_beta)

    def prompt(self, c, act):
        """1 GEMM launch per projection, trellis decoded inside the GEMM"""
        if act.kind == "geglu":
            return None
        return self.ek.grouped_dispatch(self.be, c.x, c.sel, c.w, *self.stacks.values(), **self._args(act))

    def linear(self, role, e, x):
        return self.ek._expert_op(self.be, self.stacks[role], e, self._stack(), role[0])(x, self.ek._state(self.be))


def routed(ek, be, x, sel, w, *, act, n_expert, expert=None, gate_up=None, down=None, gate=None, up=None, limit=0.0, beta=0.0, linear_beta=0.0):
    """routed experts on the trellis kernels: bound one by one (`expert` or a stacked `gate_up`), or per-expert EXL3 stacks in device memory; None = an
    activation or a storage these kernels do not take"""
    if expert is not None or (is_exl3(gate_up) and is_exl3(down)):
        if beta or linear_beta:
            return None
        h, how = BoundExperts(ek, be, n_expert, expert, gate_up, down), (act, limit)
    else:
        gated = relu2_limit(split_act(act, limit)[0] + "@0") is None
        if not gated:                                              # 2-matrix experts: the up projection alone (`up`, or `gate_up` as the stack of it)
            if gate is not None:
                return None
            up = gate_up if up is None else up
            kind, lim = split_act(act, limit)
            act, limit = f"{kind}@{lim!r}", 0.0
        how = exl3_act(act, beta, linear_beta, limit, gated=gated)
        need = (gate, up, down) if gated else (up, down)
        if how is None or not (caps.on_accel(x) and sel.ndim >= 2 and all(ek._is_exl3_stack(t) for t in need)):
            return None
        h, how = StackExperts(ek, be, (gate, up, down)), how
    return run_switch(RoutedKernels(h, *how), x, sel, w)


def groups_fit(stk, x, rows: int, topk: int, beta: float, linear_beta: float) -> bool:
    """the grouped launches of backends/exl3_rows take `rows` rows of `topk` experts of this stack"""
    from kyojin_core.backends import exl3_rows
    return (coop_fits(stk.groups, stk.H, stk.I, 1, topk, beta, linear_beta)
            and exl3_rows.groups_take(x, rows, topk, stk.H, stk.I, *(int(k) for k in stk.groups[0])))


def expert_rows(stk, x2, sel2, w2, bufs, act_limit, beta=0.0, linear_beta=0.0, *, groups_only=False):
    """the few-row launches of backends/exl3_rows, [R, H] fp32; None where they do not take the block"""
    from kyojin_core.backends import exl3_rows
    (R, _), topk = x2.shape, sel2.shape[1]
    if not getattr(stk, "simple", True) or not coop_fits(stk.groups, stk.H, stk.I, 1, topk, beta, linear_beta):
        return None
    bits, book = tuple(int(k) for k in stk.groups[0]), {CB_3INST: 0, CB_MCG: 1, CB_MUL1: 2}[stk.cbk]
    if groups_fit(stk, x2, R, topk, beta, linear_beta):
        run = exl3_rows.groups
    elif not groups_only and exl3_rows.experts_take(x2, topk, stk.H, stk.I, *bits, book):
        run = exl3_rows.experts
    else:
        return None
    return run(x2, sel2, w2, [stk.tabs[p] for p in ("g", "u", "d")], I=stk.I, bits=bits[0], bits_down=bits[1], book=book, limit=float(act_limit), bufs=bufs)


def coop(ek, ext, stk, x2, sel2, w2, bufs, act_limit, sh_out=None, sh_gate_w=None, out_dtype=None, sh_event=None):
    """routed experts of R <= coop_rows rows through exl3_moe_coop; x2 [R, H] fp16, sel2 [R, topk] int64, w2 [R, topk] fp16 -> [R, H] fp32.
    sh_out [R, H] fp32 (optional): a shared expert's output added in the down epilogue, scaled by sigmoid(x2 . sh_gate_w) when sh_gate_w [H] fp16 is
    given. sh_event (optional, with sh_out): a recorded event after which sh_out is ready; only the down kernel waits on it.
    The per-expert pointer tables are the ExpertStack's; the scratch is allocated once per shape (eagerly, before any capture), shared by the layers"""
    o = _ops()
    R, H, I, topk = x2.shape[0], stk.H, stk.I, sel2.shape[1]
    rows = coop_rows(topk)
    b = cached(bufs, ("coop", rows, topk, H, I),
               lambda: {n: o.zeros(shape, dt, x2) for n, (shape, dt) in coop_scratch(rows, topk, H, I).items()})
    kg, kd = (int(round(float(k))) for k in stk.groups[0])
    out = o.empty((rows, H), "float32", x2)         # the layer's own: the down kernel writes the result in place, no copy out of a shared buffer
    ext.exl3_moe_coop(x2, o.contiguous(sel2), o.contiguous(w2), -1, -1, H, *stk.tabs["g"], *stk.tabs["u"], *stk.tabs["d"], None, None, None,
                      kg, kg, kd, stk.cbk == CB_MCG, stk.cbk == CB_MUL1, 0, float(act_limit), True, *b.values(), out, sh_out, sh_gate_w,
                      int(sh_event.cuda_event) if sh_event is not None else 0)
    y = out[:R]                                     # allocated for `rows`: the counters' layout follows its height, one layout per scratch
    return y if out_dtype is None else o.cast(y, out_dtype)


def decode_built(stk) -> bool:
    """a build that compiles the decode launches for some K only (caps.exl3_dec_2k): K = 1.5 / 3.5, and every K of a ragged / 2-matrix stack
    outside that set, run elsewhere instead of trapping in the launch"""
    built = caps.build().exl3_dec_2k
    k2 = {int(round(2 * float(k))) for g in stk.groups for k in g}
    return not built or (not (k2 - set(built)) & ({3, 7} if stk.simple else k2))


def takes_ragged(ext, kernel: str = "exl3_dec_moe") -> bool:
    """the built `kernel` reads per-expert widths and 2-matrix experts (pybind11 lists the argument names in __doc__)"""
    return "i_of" in (getattr(getattr(ext, kernel, None), "__doc__", "") or "")


def coop_eligible(ext, stk, R: int, topk: int, beta: float, linear_beta: float) -> bool:
    """the extension has the coop kernel and the block fits it (engine/moe_policy.coop_fits)"""
    return getattr(stk, "simple", True) and hasattr(ext, "exl3_moe_coop") and coop_fits(stk.groups, stk.H, stk.I, R, topk, beta, linear_beta)


def decode_route(ek, owner, x, sel, w, *, gate, up, down, act_limit=0.0, beta=0.0, linear_beta=0.0, stk=None):
    """routed experts (SwiGLU / clamped-SwiGLU / SiTU) on the fused multi-expert EXL3 kernels: one exl3_dec_moe (1 row) /
    exl3_dec_moe_union (more: the rows of an expert share its decode, zero host sync, graph-capturable) launch pair per K group."""
    ext = kext.load_ext()
    st = ek._state(owner)
    o = _ops()
    H, I = stk.H, stk.I
    x2, sel2, _ = routed_rows(x, sel, w, "moe_experts_dec", H)
    x2, sel2, w2 = o.contiguous(o.cast(XB.half_memo(owner, x2), "float16")), o.contiguous(o.cast(sel2, "int64")), ek.half_w(w)
    R, topk = x2.shape[0], sel2.shape[1]
    scratch, counters, bufs = ek._ws(stk.dev)
    gt, up_, dn = stk.tabs["g"], stk.tabs["u"], stk.tabs["d"]
    if (y := expert_rows(stk, x2, sel2, w2, bufs, act_limit, beta, linear_beta)) is not None:
        st["kernel"] += 1
        return o.cast(y, x.dtype).view(*x.shape)
    if ek.coop_eligible(ext, stk, R, topk, beta, linear_beta):
        st["kernel"] += 1
        return ek.moe_experts_coop(ext, stk, x2, sel2, w2, bufs, act_limit, out_dtype=x.dtype).view(*x.shape)

    def buf(key, shape, dtype):                     # scratch of one shape, allocated at its first (eager) use and shared by the layers
        return cached(bufs, key, lambda: o.empty(shape, dtype, x2))
    out = o.empty((R, H), "float32", x2)
    slice_rows = union_rows(topk, H, I, DEC_FLOATS, DEC_COUNTERS)
    for lo in range(0, R, slice_rows):
        hi = min(R, lo + slice_rows)
        n = hi - lo
        if n == 1:
            act_buf = buf(("a1", topk, I), (topk, I), "float16")
        else:
            slots = 1 << (n * topk - 1).bit_length()               # one buffer for close row counts
            act_buf, part = buf(("au", slots, I), (slots, I), "float16"), buf(("pu", slots, H), (slots, H), "float32")
        for gi, (kgu, kd) in enumerate(stk.groups):
            if len(stk.groups) == 1:
                s_g, w_g = sel2[lo:hi], w2[lo:hi]
            else:                                                   # masked: other-K slots point at a stand-in expert of this group with weight 0
                m = stk.gid[sel2[lo:hi]] == gi
                s_g, w_g = o.where(m, sel2[lo:hi], stk.first[gi]), o.where(m, w2[lo:hi], o.zeros_like(w2[lo:hi]))
            io = (x2[lo:hi], out[lo:hi], o.contiguous(s_g), o.contiguous(w_g), *gt, *up_, *dn, act_buf)
            args = (scratch, counters, I, float(kgu), float(kd), gi > 0, float(act_limit), stk.cbk)
            ragged = {} if getattr(stk, "simple", True) else dict(i_of=stk.i_of, gated=stk.gated)
            if n == 1:
                ext.exl3_dec_moe(*io, *args, float(beta), float(linear_beta), **ragged)
            else:
                ext.exl3_dec_moe_union(*io, part, *args, float(beta), float(linear_beta), **ragged)
    st["kernel"] += 1
    return o.cast(out.view(*x.shape), x.dtype)


# ---- shared expert fused with the routed ones -------------------------------------------------------------------------------------------------------
def shared_parts(ek, owner, w):
    """(trellis, suh, svh, K, codebook) of a plain one-slice EXL3 dense weight, or None"""
    try:
        p = getattr(ek._op(owner, w), "parts", None)
        if not parts_ok(p, contiguous=True):
            return None
        return p["trellis"], p["suh"], p["svh"], p["trellis"].shape[2] / 16.0, CB_CODE[cb_of(p)]
    except Exception:
        return None


def dec_shared(ek, owner, x, sel, w, *, gate, up, down, sh_gate, sh_up, sh_down, act_limit=0.0, act_beta=0.0, act_lb=0.0, stk=None):
    """routed experts + the shared expert in ONE launch pair (exl3_dec_moe_shared, one token row; EXL3_DEC_SHARED_FOLD, default on);
    None = not eligible (the caller runs routed + shared as before). Returns routed + shared in x's dtype (fp32 accumulation, one rounding)."""
    ext = kext.load_ext()
    if not (ek.shared_fold_enabled() and hasattr(ext, "exl3_dec_moe_shared")) or x.ndim < 1 \
            or x.shape[-1] != _size(x) or _size(sel) != _size(w):
        return None
    has_situ = bool(act_beta or act_lb)
    if has_situ and "act_beta" not in (getattr(ext.exl3_dec_moe_shared, "__doc__", "") or ""):
        return None
    if stk is None:
        stk = ek.get_expert_stack(owner, gate, up, down, purpose="dec")
    if stk is None or not stk.dec_ok or not getattr(stk, "simple", True) or stk.cbk == CB_3INST:
        return None
    H, I = stk.H, stk.I
    sp = [shared_parts(ek, owner, t) for t in (sh_gate, sh_up, sh_down)]
    if any(p is None for p in sp) or not shared_fold_fits(H, I, stk.groups, [(p[0].shape[:2], p[3], p[4] == stk.cbk) for p in sp],
                                                          act_beta=float(act_beta), act_lb=float(act_lb)):
        return None
    o = _ops()
    kgu, kd = stk.groups[0]
    scratch, counters, bufs = ek._ws(stk.dev)
    topk = _size(sel)
    act_buf = cached(bufs, ("as", topk + 1, I), lambda: o.empty((topk + 1, I), "float16", stk.dev))
    x2 = o.contiguous(o.cast(x.reshape(1, H), "float16"))
    out = o.empty((1, H), "float32", x2)
    gt, up_, dn = stk.tabs["g"], stk.tabs["u"], stk.tabs["d"]
    extra = (float(act_beta), float(act_lb)) if has_situ else ()
    ext.exl3_dec_moe_shared(x2, out, o.contiguous(o.cast(sel.reshape(1, -1), "int64")), ek.half_w(w).reshape(1, -1), *gt, *up_, *dn,
                            *(t for p in sp for t in p[:3]),
                            act_buf, scratch, counters, I, float(kgu), float(kd), 4.0, 4.0, False, float(act_limit), stk.cbk == CB_MCG, *extra)
    st = ek._state(owner)
    st["kernel"] += 1
    if not st.get("shf_logged"):
        st["shf_logged"] = True
        print(f"[kyojin] moe shared fold active (H={H} I={I} topk={topk} K={kgu}/{kd})", flush=True)
    return o.cast(out.view(*x.shape), x.dtype)


def _size(t) -> int:
    n = 1
    for s in t.shape:
        n *= int(s)
    return n


def _half_vec(ek, owner, t, n: int):
    """a [1, n] / [n] dense gate weight (any float dtype) as a contiguous fp16 [n] device vector, cached per weight (built at the first, eager, call)"""
    if not hasattr(t, "data_ptr") or _size(t) != n or not t.is_floating_point():
        return None
    o = _ops()
    return cached(ek._state(owner).setdefault("h16", {}), (t.data_ptr(), n),                                     # the source is kept: its address is the key
                  lambda: (o.contiguous(t.detach().reshape(n).to(device=dev_of(owner), dtype=o.dtype("float16"))), t))[0]


def coop_shared(ek, owner, x, sel, w, *, gate, up, down, sh_gate, sh_up, sh_down, sh_scalar=None, act_limit=0.0):
    """routed SwiGLU experts + a shared SwiGLU expert (+ its optional scalar gate sigmoid(x . sh_scalar)) and their sum on the coop decode pair:
    the shared expert runs on its own EXL3 linears (gate / up = one merged launch when the sibling group is planned, fused silu*up, down written
    in fp32) and its gated output is added in the coop down epilogue, so the gate linear, the sigmoid, the add and the casts of the per-block path
    disappear. Any block shape / format the coop kernels take, rows <= coop_rows(topk). None = not eligible (the caller runs the blocks one by one).
    The shared chain is a few latency-bound launches: it runs on a side stream (`ek._forked`) next to the routed rotation + gate/up kernel, and only
    the down kernel, which adds its output, waits for it. Same kernels and inputs: the output is unchanged."""
    if not caps.on_accel(x) or is_hip() or sel.ndim < 1 or sel.shape != w.shape:
        return None
    H = x.shape[-1]
    if not 1 <= _size(x) // H <= coop_rows(sel.shape[-1]):                                 # prefill rows: nothing looked up or built here
        return None
    ext = kext.load_ext()
    if not hasattr(ext, "exl3_moe_coop") or not ek.dec_moe_supported(device=x.device):
        return None
    if not all(is_exl3_stack(t) for t in (gate, up, down)) or not ek._all_exl3(sh_gate, sh_up, sh_down):
        return None
    stk = ek.get_expert_stack(owner, gate, up, down, purpose="dec")
    if stk is None or not stk.dec_ok:
        return None
    x2 = x.reshape(-1, H)
    sel2 = sel.reshape(-1, sel.shape[-1])
    R, topk = x2.shape[0], sel2.shape[1]
    if H != stk.H or sel2.shape[0] != R or not ek.coop_eligible(ext, stk, R, topk, 0.0, 0.0):
        return None
    st = ek._state(owner)
    og, ou, od = ek._op(owner, sh_gate), ek._op(owner, sh_up), ek._op(owner, sh_down)
    if not shared_chain_fits(og, ou, od, H):
        return None
    gw = None
    if sh_scalar is not None:
        gw = _half_vec(ek, owner, sh_scalar, H)
        if gw is None or H % 2:
            return None
    o = _ops()
    xh = o.contiguous(o.cast(XB.half_memo(owner, x2), "float16"))

    def chain():                                    # [R, H] fp32 straight from the GEMM accumulators
        a = ek._gated_hidden("swiglu", og(xh, st), ou(xh, st), act_limit)
        return o.contiguous(od.inner.forward(o.contiguous(a), {}, o.dtype("float32")))
    sh, done = ek._forked(st, od, xh.device, chain)
    st["kernel"] += 1
    scratch, counters, bufs = ek._ws(stk.dev)
    sel_i64, w_h = o.contiguous(o.cast(sel2, "int64")), o.contiguous(ek.half_w(w)).reshape(R, topk)
    if (y := expert_rows(stk, xh, sel_i64, w_h, bufs, act_limit, groups_only=True)) is not None:
        if done is not None:
            ek._wait(done, xh.device) if hasattr(ek, "_wait") else done.wait()
        if gw is None:
            y = y + sh
        else:
            g = o.sigmoid(o.cast(xh, "float32") @ o.cast(gw, "float32"))
            y = y + sh * g[:, None]
        st["kernel"] += 1
        return o.cast(y, x.dtype).view(*x.shape)
    y = ek.moe_experts_coop(ext, stk, xh, sel_i64, w_h, bufs, act_limit,
                            sh_out=sh, sh_gate_w=gw, out_dtype=x.dtype, sh_event=done)
    st["kernel"] += 1
    return y.view(*x.shape)


# ---- grouped prefill (one launch for the layer) ----------------------------------------------------------------------------------------------------
# The per-expert path sorts the token-expert pairs once, then runs gate / up / down of every picked expert on its slice: 3 served-kernel calls
# (+ Hadamards) per expert, ~1500 launches per layer at 512 experts. Here the layer is one call of the ext's pipeline (`exl3_moe_prefill_wmma`,
# mma.sync on CUDA, WMMA on gfx11.5): gather + input Hadamard of gate and up (x row read once per token), gate+up in ONE grouped GEMM launch over all
# experts with the trellis decoded inside the GEMM, act + down input transform, down GEMM with fp32 rows, then the output transform and
# routing-weighted combine fused per token in fp32 (slots k ascending: fixed order, no atomics). Mixed-K layers run one GEMM launch per K group.
# No host sync (the GEMM builds its tile list from the device expert counts). Anything else (no ext entry, GeGLU, widths not multiple of 128) keeps
# the per-expert path. ERNIE 5.5 on gfx1151, one layer of 2048 tokens x top-10 (latent 2048, ff 2048, 512 experts): 84 ms -> 31 ms.
def grouped_supported(stk, ext) -> bool:
    """engine/moe_policy.prefill_stack_ok with what this extension and build provide"""
    from kyojin_core.backends import caps
    return (getattr(stk, "simple", True) or takes_ragged(ext, "exl3_moe_prefill_wmma")) and hasattr(ext, "exl3_moe_prefill_wmma") and prefill_stack_ok(
        stk.H, stk.I, stk.groups, stk.cbk, has_fused=bool(caps.build().exl3_moe_pf_wmma), has_mixed=hasattr(ext, "exl3_moe_prefill_wmma_mixed"))


def grouped_situ(ek, x, sel, w, stk, beta=0.0, linear_beta=0.0, *, act_limit=0.0, cache=None):
    """routed SiTU or SwiGLU experts of one layer, every projection one grouped launch. x [..., H] any float, sel [..., k] int, w [..., k];
    stk: `ExpertStack` (pointer tables of the three projections). Returns fp32 [T, H]."""
    ext = kext.load_ext()
    o = _ops()
    cache = {} if cache is None else cache
    H, I, E = stk.H, stk.I, stk.n
    x2, sel2, w2 = routed_rows(x, sel, w, "grouped_situ", H)
    x2 = o.contiguous(o.cast(x2, "float16"))
    T, k = sel2.shape
    dev = x2.device
    if T == 0:
        return o.empty((0, H), "float32", dev)
    A = T * k
    sel2 = o.contiguous(o.cast(sel2, "int64"))
    order, offs_s = sorter()(sel2.reshape(-1), E + 1, cache)        # slot E = masked
    gu_had, gu_out, inv, tiles, offs, tc = grouped_scratch(o, cache, dev, H, I, E, A)
    gu_had = gu_had[:2 * A]
    down_out = gu_had.view(o.dtype("float32"))                 # [2A, H/2] fp32 = A * H floats: the ext's own reuse of the dead gather buffer
    out = o.empty((T, H), "float32", dev)
    head = (x2, out, sel2, o.contiguous(o.cast(w2, "float32")), order, offs_s.diff(), *stk.tabs["g"], *stk.tabs["u"], *stk.tabs["d"])
    scratch = (gu_had, gu_out[:2 * A], down_out, offs, inv)
    kgs, kds = [float(a) for a, _ in stk.groups], [float(c) for _, c in stk.groups]
    G, cb, acts = len(stk.groups), stk.cbk, (float(beta), float(linear_beta))
    ragged = {} if getattr(stk, "simple", True) else dict(i_of=stk.i_of, gated=stk.gated)      # 2-matrix: act_limit is the tanh clamp
    if G > 1:                                                   # mixed K: one gather / act / reduce pass, the two GEMMs once per K group
        tiles_g, tc_g = grown(cache, ("fused_mixed", str(dev), E, G), tiles.numel(), lambda cap: (     # scratch only: shared by the layers
            o.empty((G, cap), "int32", dev), o.empty((G,), "int32", dev)), size=lambda m: m[0].shape[1], factor=1)
        ext.exl3_moe_prefill_wmma_mixed(*head, stk.gid32, kgs, kds, [cb] * G, stk.gsz, *scratch, tiles_g, tc_g, float(act_limit), None, *acts, **ragged)
    else:
        ext.exl3_moe_prefill_wmma(*head, kgs[0], kds[0], *scratch, tiles, tc, float(act_limit), cb, None, None, *acts, **ragged)
    return out


def grouped_dispatch(ek, owner, x, sel, w, gate, up, down, beta=0.0, linear_beta=0.0, act_limit=0.0):
    """the grouped result [*x.shape] in x.dtype, or None (no accelerator / unsupported pack / deterministic mode / kernel error, kept as the
    fallback reason: the per-expert path from then on) so the caller runs the per-expert path. The expert stack is the one the decode route caches."""
    if not ek.caps.on_accel(x) or sel.ndim < 2:
        return None
    from kyojin_core import identity
    st = ek._state(owner)
    if st.get("moe_pf_err"):
        return None
    try:
        from kyojin_core.ext import has_native_ext
        if not has_native_ext() or sorter() is None:
            return None
        ext = kext.load_ext()
        if not hasattr(ext, "exl3_moe_prefill_wmma"):
            return None
        stk = ek.get_expert_stack(owner, gate, up, down, purpose="prefill")
        if stk is None or not ek.grouped_supported(stk, ext):
            return None
        y = ek.grouped_situ(x, sel, w, stk, beta, linear_beta, act_limit=act_limit, cache=st.setdefault("moe_pf_bufs", {}))
    except identity.NativeOnlyError:
        raise
    except Exception as e:                       # launch failure: per-expert path from now on
        st["moe_pf_err"] = repr(e)
        return None
    st["kernel"] += 1
    return get_ops("torch").cast(y.view(*x.shape), x.dtype)


def grouped_scratch(o, cache, dev, H: int, I: int, E: int, A: int):
    """(gu_had, gu_out, inv, tiles, offs, tc) of A = rows * topk pairs, reused across all MoE layers of a prefill (zero per-layer alloc churn);
    sessions._release_pf_scratch drops it once prefill ends, so 0 bytes stay pinned at rest"""
    return grown(cache, ("fused", str(dev), H, I, E), 2 * A, lambda cap: (
        o.empty((cap, H), "float16", dev), o.empty((cap, I), "float16", dev), o.empty((cap // 2,), "int64", dev),
        o.empty((-(-(cap // 2) // 16) + E + 1,), "int32", dev), o.empty((E + 1,), "int64", dev), o.empty((1,), "int32", dev)),
        size=lambda b: b[0].shape[0])


# ---- the surface of a device kernel module --------------------------------------------------------------------------------------------------------------
_WS = {}
DEC_FLOATS = 12 << 20                                        # fp32 scratch of the routed-expert launches


def moe_workspace(dev):
    """scratch, counters and the buffers shared by the layers of the routed-expert kernels"""
    return cached(_WS, str(dev), lambda: (*workspace({}, str(dev), DEC_FLOATS, dev), {}))


_BOUND = {"linear": XB.linear, "lm_head": XB.lm_head, "dense_mlp": XB.dense_mlp, "_parts": XB.load_parts, "_op": XB.bind_op,
          "dense_mlp_gate_pre": XB.mlp_gate_pre, "dense_mlp_gate_post": XB.mlp_gate_post, "dense_mlp_gate_add": XB.mlp_gate_add,
          "get_expert_stack": get_stack, "grouped_situ": grouped_situ, "grouped_dispatch": grouped_dispatch,
          "_expert_op": expert_op, "moe_experts": routed, "moe_experts_coop": coop,
          "moe_experts_dec": decode_route, "moe_experts_dec_shared": dec_shared, "moe_experts_coop_shared": coop_shared}
_PLAIN = {"_dev": dev_of, "_all_stack": all_stack,
          **{n: getattr(XB, n) for n in ("Exl3Bound", "Exl3Op", "bind", "DraftView", "DraftViewLin", "draft_view_for", "half_memo", "half_w", "cached")},
          "_keep16": XB.keep16, "_state": state, "stats": stats, "coop_rows": coop_rows, "caps": caps,
          "served_linear": served_linear, "served_tree": served_tree, "dec_moe_supported": dec_moe_supported,
          "_is_exl3": is_exl3, "_all_exl3": all_exl3, "_is_exl3_stack": is_exl3_stack, "_precheck_raw_stack": precheck_stack, "grouped_supported": grouped_supported, "coop_eligible": coop_eligible, "_ws": moe_workspace,
          "shared_fold_enabled": partial(switched_on, "EXL3_DEC_SHARED_FOLD"),   # default on: the shared expert rides as slot topk of the R=1 routed decode pair
          "shared_fork_enabled": partial(switched_on, "EXL3_DEC_SHARED_FORK")}   # default on: in a graph capture the gated shared expert runs on a forked stream


def entry_points(ek) -> dict:
    """every name a device kernel module serves from graph/ and engine/, those taking `ek` bound to it"""
    return {**{name: partial(body, ek) for name, body in _BOUND.items()}, **_PLAIN}


# ---- experts served as per-expert linears / grouped gathers ------------------------------------------------------------------------------------------
_ROLE_W = {"gate": "w1", "up": "w3", "down": "w2"}               # the pack's names of the projections (`per_e`, `mm`)


class RowExperts(ExpertPolicy, Holder):
    """THE routed-expert object of an EXL3 pack, every family, bound by format: one EXL3 linear per expert and projection,
    served by kyojin MoeGather (per-pair gather) / MoePrefill (sorted groups). Two constructors:
      RowExperts(per_e, beta, linear_beta, mm=None)   per_e = {"w1"|"w3"|"w2": {e: parts}} (SiTU experts, stacked on first use)
      RowExperts(stacks={"gate","up","down"}, n_expert=E, fq_in=False)   stacks already built (weights/pack_bind pread loader)
    Stacks without "gate" are NON-gated experts (up -> relu2_clamp -> down): a gather launch for any row count on the GPU, else the bound linears (LRU of
    `LRU` per projection, `factory(trellis, suh, svh, cb)` makes one: a test passes a CPU stub).
    Called experts(x, sel, w) (SiTU with the constructor's beta) or experts(x, sel, w, act=, clamp=, beta=, linear_beta=) (the backend's
    moe_experts: swiglu / swiglu_clamp / silu / situ / relu2_clamp@C). fq_in: DS4.1 fp8 e4m3 / ue8m0 fake quant of the expert input (prefill) and of the
    down input (gather), routing weight before down.
    Exactness (mlx_exact_rows): PIN_ROWS pins MoeGather's k-split as for that many rows. Speed (one formula of the geometry, the same for every family):
      prefill from T >= pf_rows(E, k) = max(PF_MIN, int(PF_SCALE * E / k))           default PF_MIN 96, PF_SCALE 0
      and, on a GPU with a matrix unit, from 9 rows once the pairs reach MLX_SHARE_MIN per expected distinct expert (engine/moe_policy.rows_per_expert)
      below it, gather calls of gather_step(k) = min(MAX_PAIRS_BIG // k, GATHER_STEP) rows   default GATHER_STEP None (MAX_PAIRS_BIG // k)
    The former generic binding (MlxExl3Moe) = PF_MIN 16, PF_SCALE 0.5, GATHER_STEP 16 (class attributes)."""
    _census_role = "experts"                                     # tools/census_model.py: the tensors this object holds are expert weights
    FRAMEWORK = None
    LINEAR = None                                                # the bound linear of a non-gated expert
    fmt = "exl3"
    packed = True
    exl3_moe = True                                              # MLXBackend._moe_experts passes act / clamp / beta
    LRU = 32                                                     # bound linears kept per projection (non-gated)

    PIN_ROWS = None                                              # MoeGather k-split chosen as if the call had this many rows (1 = a row's bits do not depend on the row count)

    def __init__(self, per_e=None, beta=0.0, linear_beta=0.0, mm=None, *, stacks=None, n_expert=None, fq_in=False, factory=None):
        self.per_e, self.beta, self.lb = per_e, float(beta), float(linear_beta)
        self._mm, self.stacks, self.factory = mm, dict(stacks or {}), factory
        self.gated = stacks is None or "gate" in stacks
        self.half = not self.gated                               # gated without a fused kernel (SiTU): fp32 up to the down input
        self.roles = tuple(_ROLE_W) if self.gated else ("up", "down")
        self.n_expert = int(n_expert) if n_expert is not None else len(per_e["w1"]) if stacks is None else int(stacks["up"].experts)
        self.fq_in = bool(fq_in)
        self._lin = {r: OrderedDict() for r in self.roles}
        self._moes, self._pin0 = {}, {}
        self._skew = SkewState()

    @cached_property
    def o(self):
        return get_ops(self.FRAMEWORK)

    def _km(self, name):
        return load_mlx_kernel(name)

    @classmethod
    def _max_pairs(cls):
        moe = load_mlx_kernel("moe")
        return moe.MAX_PAIRS, moe.MAX_PAIRS_BIG

    @classmethod
    def _share_min(cls):
        """the matrix unit's threshold; none without one, nor when a row must keep the bits it gets alone (PIN_ROWS)"""
        return MLX_SHARE_MIN if cls.PIN_ROWS != 1 and load_mlx_kernel("metal_nax").site_on("auto") else 0.0

    @classmethod
    def _skew_default(cls):
        return getattr(load_mlx_kernel("moe"), "AUTO_SKEW", False)

    def _count_async(self, ids):
        u = self._km("moe_sort").count_unique(ids, self.n_expert)
        self.o.async_eval(u)
        return u

    # ---- the stacks and the linear of one expert
    def _stack_of(self, role):
        """the Stack of one projection, built from per_e on first use"""
        def make():
            per = self.per_e[_ROLE_W[role]]
            return self._km("exl3_moe_experts").stack_experts(per, cb_of(per[0]))
        return cached(self.stacks, role, make)

    def _stacked(self):
        """the projections as Stacks (per_e stacked once, each projection freed as soon as it is stacked: no 2x peak on 100+ GB packs)"""
        todo = [r for r in self.roles if r not in self.stacks]
        for r in todo:
            s = self._stack_of(r)                                 # stored before clearing per_e so a retry / `lin` stays valid on error
            self.o.eval(s.words, s.offset, s.k, s.suh, s.svh)
            self.per_e[_ROLE_W[r]] = None
        if todo:
            self.per_e = None
            self.o.clear_cache()
        return self.stacks

    def lin(self, role, e):
        """the linear of expert e: a 1-row fp32 GEMV (gated: its suh / svh stay device slices, no host round trip), else a bound LINEAR"""
        def make():
            st, o = self._stack_of(role), self.o
            if self.gated:
                tr = st.expert_trellis(e)                          # variable I_e: the stacked suh / svh are padded to the widest
                return self._km("kernels").Mul1Gemv(tr, st.suh[e][:tr.shape[0] * 16], st.svh[e][:tr.shape[1] * 16], rows=1, out_dtype=o.dtype("float32"), cb=st.cb)
            tr = st.expert_trellis(e)
            kin, nout = int(tr.shape[0]) * 16, int(tr.shape[1]) * 16
            parts = {"trellis": tr, "suh": o.put(np.array(st.suh[e][:kin])), "svh": o.put(np.array(st.svh[e][:nout])), **cb_marker(st.cb)}
            return self.LINEAR(parts, nout, kin, factory=self.factory)
        return lru(self._lin[role], e, make, self.n_expert if self.gated else self.LRU)

    # ---- Holder (RoutedKernels)
    def _gather(self, k, act):
        key = (int(k), *act)

        def make():
            st = self._stacked()
            situ = act.kind == "situ"                             # the kernel's own spelling: limit 1e30 = none, (alpha, beta) = the SiTU pair
            m = self._km("moe").MoeGather(st["gate" if self.gated else "up"], st["up"] if self.gated else None, st["down"], int(k), limit=act.limit if act.limit > 0.0 else 1e30,
                                          wpre=self.fq_in, fq=self.fq_in, alpha=act.beta if situ else 1.0, beta=act.linear_beta, act=act.kind.split("@")[0])
            self._pin0[key] = getattr(m, "pin_rows", None)          # MoeGather's own pin, restored when PIN_ROWS is off
            return m
        m = cached(self._moes, key, make)
        pin = int(self.PIN_ROWS) if self.PIN_ROWS and self.gated else self._pin0[key]  # read per call: mlx_exact_rows.scope() pins the k-split for a verify call only
        if pin is not None and getattr(m, "pin_rows", None) != pin:
            m.pin_rows = pin
        return m

    def table(self):
        return self._policy_table(self._auto_skew_on()) if self.gated else None

    def skew(self, c, act):
        if not self._auto_skew_on():
            return None
        return partial(self._skew.use_prefill, k=c.k, T=c.T, up_max=self.AUTO_SKEW_UP_MAX, count=lambda: self._count_async(self.o.cast(c.sel, "int32").reshape(-1)),
                       last_pf=getattr(getattr(self._gather(c.k, act), "_pf", None), "last", None))

    def decodes(self, c, act):
        """gated: SwiGLU, and SiTU with its fused kernel (GeGLU has none); non-gated: the real kernels on the GPU"""
        if self.gated:
            return act.kind == "swiglu" or act.kind == "situ" and (self._mm is None and act.linear_beta > 0)
        return self.factory is None and self.o.on_gpu() and c.k <= self._max_pairs()[1]

    def _rows(self, c):
        o = self.o
        return o.cast(c.x, "float16"), o.cast(c.sel, "int32"), o.cast(c.w, "float32")

    def decode(self, c, act):
        o, m, cap = self.o, self._gather(c.k, act), self._max_pairs()[1]
        kw = dict(fq8=self.fq_in, max_pairs=cap, **({} if self.wide else {"out_dtype": c.x.dtype}))          # RoutedKernels.finish casts to it
        step = self.gather_step(c.k) if self.gated else cap // c.k
        return in_slices(o, step, lambda x, sel, w: m(x, sel, w, **kw), o.cast(c.x, "float16"), c.sel, o.cast(c.w, "float32"))

    def prompt(self, c, act):
        if not (self.gated and self.decodes(c, act)):
            return None
        xs, ids, ws = self._rows(c)
        return self._gather(c.k, act).prefill(self.o.fq8(xs) if self.fq_in else xs, ids, ws)

    def inner(self, e, x):
        return (self.linear("gate", e, x) if self.gated else None), self.linear("up", e, x)

    def linear(self, role, e, x):
        if not self.gated:
            return self.lin(role, e)(x)
        one = partial(self._mm, _ROLE_W[role], e) if self._mm else self.lin(role, e)
        return self.o.concat([one(x[r:r + 1]) for r in range(x.shape[0])], 0)

    def __call__(self, x, sel, w, *, act=None, clamp=0.0, beta=None, linear_beta=None):
        if act is None:                                            # the family resolver's call: SiTU with the constructor's coefficients
            act, beta, linear_beta = "situ", self.beta, self.lb
        how = exl3_act(act, self.beta if beta is None else beta, self.lb if linear_beta is None else linear_beta, clamp, gated=self.gated)
        if how is None:
            raise NotImplementedError(f"EXL3 {'gated' if self.gated else 'non-gated'} experts: unsupported activation {act!r}")
        return run_switch(RoutedKernels(self, *how), x, sel, w)
