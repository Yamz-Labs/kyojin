# SPDX-License-Identifier: MIT
"""MoE decode on the stacked (ragged-u32-v1) layout: five launches per layer instead of ~9 per routed expert.
`MoeGather` is the fused path (kernels in metal_src.py; its per-expert reference is tests/mlx/moe_ref.py). It takes the router output
(ids int32 [rows, topk], weights f32 [rows, topk]) and returns the routed sum in f32 [rows, hidden]."""
from __future__ import annotations

import itertools

from . import flags as _flags

import numpy as np
import mlx.core as mx

from . import kernels as KN
from . import metal_nax as NX
from ...engine.moe_policy import MLX_DEFAULT as _MOE_POLICY
from ...graph.lazy_fold import _lazy_put
from ...ref.exl3_k import k_of_code
from . import metal_src as S

MAX_PAIRS = _MOE_POLICY.max_pairs
MAX_PAIRS_BIG = _MOE_POLICY.max_pairs_big  # opt-in pair cap (max_pairs=): the wide plan kernel ceiling (group_plan_source np_max); MAX_PAIRS stays the small-plan threshold
GROUPED = True        # rows >= 2: one trellis decode per distinct expert (grouped_gemv), bitwise equal to the per-row path
UGROUPED = 4           # rows 2..UGROUPED: the per-pair split-K gather GEMV (the 1-row kernel) instead of the grouped GEMV; an expert with few rows has nothing to share and the grouped body's threadgroup reduction costs more than the k-split. Bit-identical (same pairs, same tgk, same order)
FASTDEC = True         # routed decode GEMVs (gather, grouped) of mul1 packs: affine folded AND the trellis decode cut to the bare byte sum (metal_src dec_mul1fd), per-pair gather GEMV only; NOT bit-identical, KL-gated, default on
TGT = 960                       # threadgroup target of the routed decode GEMV grid (pick_tgk): default 960 (0 = 480); k-splits until blocks * tgk * pairs reach it. Another split adds the f32 partials in another order (1e-7 relative)
CHAIN = True               # routed decode chain in 3 launches: mid rides the tail of the gate/up gather GEMV, the combine the tail of the down gather GEMV (last-arriving threadgroup of a 128-column block, metal_src.chain_*); per-pair gather path only (no union); bit-identical
ROUTED_FX = True           # routed decode chain: the rot folded into the prologue of the gate/up gather GEMV (2 launches per layer); per-pair gather chain only, falls back to the 3-launch chain when the k slice does not fit; bit-identical
HOTK = int(_flags.value("moe_hotk"))      # KYOJIN_MOE_HOTK: groups of >= HOTK rows through metal_nax (0 = GEMV only; rows.enable(grouped="nax") sets 4 per model)
MOEFUSE = 5  # calls of N+ rows take the union election GEMV (pairs routed to the same expert share one trellis decode; an expert one row picked keeps the one-row bits); 0 = off
             # below, the one-row gather for every pair: real calls of 13 MB experts, 40 layers, ms: 2 rows 11.7 -> 10.2, 4 rows of 4 texts 19.8 -> 17.9, 4 rows of one text 17.3 -> 18.0
UNION_MIN_BYTES = 8 << 20  # stored bytes of one expert (all projections) from which a call takes the union: its kernel holds the bodies of 1 to 8 rows,
                           # which smaller experts do not win back. M5 Ultra, experts of 1.6 to 7 MB: the gather path is
                           # 0 to 30 % faster up to 60 % shared pairs (the union wins when every row picks the same experts); 13 MB: the union wins from 60 %
SPLIT8_ROWS = 8        # rows of one slice of a split call
UNION_SLICES = True    # a call that takes the union and has more than S.UNION_ROWS rows runs as slices of that many; False = one per-pair gather (the
                       # measurement arm). A union launch holds UNION_ROWS rows at most, so past it the experts stopped being shared and the chain was
                       # left (13 MB experts, 10 lanes, 37 rows a verify pass: 212 ms, 155 sliced). Rounding-class vs the unsliced call
CTR_SET_ROWS = 8       # rows up to which a layer keeps chain counters, one lot whatever the rows. With a lot for each row count up to 32 a DS4.1 server (4 users,
                       # 198 GB) fell from 30 to 3 tok/s a request, every pass included, in 6 runs of 6; the time is in the Metal submit, why is not known
PLANS_KEPT = 16        # parameter lots kept (_plan), whatever the layers: one for each row count in use
_PLANS: dict = {}
SPLIT8 = None          # None = KYOJIN_MOE_SPLIT8 (read per call, default off); True / False = in-process override, set through set_split8()
SPLIT8_CALLS = 0       # calls split so far (counted when python runs the call: eager, or the trace of a compiled program)
AUTO_SKEW = _flags.value("moe_auto_skew") == "1"  # KYOJIN_MOE_AUTO_SKEW: zero-sync skew-adaptive gather vs prefill dispatch (Exl3MlxExperts)
EXACT_MODE = False                         # set by mlx_exact_rows.apply()/scope(): forces GEMV-only even on already-built MoeGather objects


def split8_on() -> bool:
    return _flags.value("moe_split8") == "1" if SPLIT8 is None else SPLIT8


def set_split8(on: bool | None, *owners) -> None:
    """Toggle the split of calls over 8 rows (None = back to the environment) and drop the compiled programs of `owners` (anything with drop_programs():
    steppers, compiled rounds): a traced program keeps the path it was traced with."""
    global SPLIT8
    SPLIT8 = None if on is None else bool(on)
    for o in owners:
        o.drop_programs()


def _roof(cb: str) -> str:
    """the exact-mul1 and mul1fd decodes swap for their cheaper integer forms (same values bit for bit); other codebooks are untouched."""
    return {"mul1": "mul1r1", "mul1fd": "mul1fdr", "mul1fg": "mul1fgr"}.get(cb, cb)


VIEWS = True           # bind a 256 KiB prefix view of each expert bank instead of the bank: MLX bills the command buffer for the data_size of every bound array, so a bank of 100s of MB forces a commit per kernel; the view is the same MTLBuffer (the kernel indexes the whole bank), so the results are bit-identical
VIEW_WORDS = 1 << 16                                                  # >= 16 KiB: a smaller array takes a slow inline path (measured 2x slower per kernel)
VIEW_MIN_BYTES = 64 << 20                                             # banks below this stay as they are (the bill stays under MLX's default buffer limit)


def bank_view(words: mx.array) -> mx.array:
    """Prefix view of `words` (a flat, row-contiguous bank): same buffer, data_size of VIEW_WORDS elements. Evaluated once; the bank must not be freed while it is used."""
    flat = words.reshape(-1)
    if flat.nbytes < VIEW_MIN_BYTES:
        return words
    v = flat[:VIEW_WORDS]
    mx.eval(v)
    return v


class Stack:
    """One projection of one MoE layer (or the 8 wo_a slices) in the ragged stacked layout, on device."""

    def __init__(self, words: mx.array, offset: mx.array, k: mx.array, suh: mx.array, svh: mx.array, kt: int, nt: int, cb: str = "mul1", kt_of=None, nt_of=None):
        self.words, self.offset, self.k, self.suh, self.svh = words, offset, k, suh, svh
        self.kt, self.nt, self.cb = kt, nt, cb
        self.kin, self.nout, self.blocks = kt * 16, nt * 16, nt // 8
        self.experts = int(k.shape[0])
        self._view = None
        self.oh = np.array(offset).astype(np.int64)                        # host copy of the per-expert word offsets (expert_trellis: no per-call device sync)
        self.kh = np.array(k).astype(np.int64)                             # host copy of the per-expert bitrate (prefill plan)
        # variable I_e: the expert's own tile counts (None: every expert is kt x nt); i_of = its intermediate width, the ragged axis of this stack
        self.kt_of, self.nt_of = (None if v is None else np.asarray(v, np.int32) for v in (kt_of, nt_of))
        ragged = self.kt_of if self.kt_of is not None else self.nt_of
        self.i_of = None if ragged is None else mx.array(ragged * 16)
        self.ks = tuple(sorted({k_of_code(v) for v in self.kh.tolist()}))     # int K, or HalfK for a half-integer rate (codes: ref/exl3_k.py)
        assert suh.shape == (self.experts, self.kin) and svh.shape == (self.experts, self.nout), (suh.shape, svh.shape)

    @property
    def bound(self) -> mx.array:
        """What a kernel binds for the bank: the bank, or (KYOJIN_MOE_VIEWS) its prefix view, which MLX bills at a few KiB instead of the whole bank."""
        if not VIEWS:
            return self.words
        if self._view is None:
            self._view = bank_view(self.words)
        return self._view

    def expert_trellis(self, e: int) -> mx.array:
        a, b = int(self.oh[e]), int(self.oh[e + 1])
        kt, nt = (self.kt if self.kt_of is None else int(self.kt_of[e])), (self.nt if self.nt_of is None else int(self.nt_of[e]))
        return self.words[a:b].view(mx.int16).reshape(kt, nt, -1)


_kc: dict = {}


def _kernel(key, **kw):
    """Shared kernel object per key. `source` may be a callable (called on a miss only). header: override the Metal header (dense decode cuts)."""
    k = _kc.get(key)
    if k is None:
        if callable(kw.get("source")):
            kw["source"] = kw["source"]()
        src = kw.get("source", "")
        hdr = kw.pop("header", None)
        if hdr is None:
            roof = any(f"dec_{d}" in src for d in ("mul1r", "mul1fdr", "mul1fgr"))
            hdr = S.HEADER_MOE + (S.HEADER_MOE_ROOF if roof else "")
        k = _kc[key] = mx.fast.metal_kernel(header=hdr, **kw)
    return k


SHARED_SLICE = 160           # most input blocks (of 16) one threadgroup reads in a call of 2 to 8 rows: every pair brings its own column blocks, and a k-split more is one
                             # more partial per row to add up, so the split only shortens long slices. 64 cores, real routing, us a layer, experts of 2048 x 1792 at 4 bits:
                             # 4 rows 151 -> 122, 8 rows 290 -> 201; 320 blocks in one slice lost 2 % at 2 rows (5120 x 2304); 1 row wants the splits (108 -> 120 without)


def shared_tgk(kt: int, tgk: int) -> int:
    """k-splits of a call of 2 to 8 rows: the fewest whose slices hold SHARED_SLICE blocks, never more than the one-row rule's `tgk`."""
    n = 1
    while n < tgk and kt > n * SHARED_SLICE:
        n *= 2
    return min(n, tgk)


def pick_tgk(kt: int, blocks: int, pairs_z: int, target: int | None = None) -> int:
    """k-splits across threadgroups until blocks * tgk * pairs_z threadgroups reach ~target (KYOJIN_MOE_TGT, else 480)."""
    return KN.pick_tgk(kt, blocks * pairs_z, target_tgs=target or TGT or 480, min_slices=8, slack=None)


def bank_names(nproj: int) -> list[str]:
    """Kernel inputs of `nproj` expert banks, in the order every weight-format template declares them: trellis, offsets, K per expert."""
    return [f"{p}{i}" for p in ("tr", "off", "kk") for i in range(nproj)]


def bank_args(*stacks, words: bool = False) -> list:
    """The arrays behind `bank_names`: the bound trellis views (`words`: the raw stored words), offsets, K."""
    return [s.words if words else s.bound for s in stacks] + [s.offset for s in stacks] + [s.k for s in stacks]


def _plan_kern(hk: int, big: bool):
    """The GPU group-plan kernel (metal_src.group_plan_source); `hk` adds the hot-group outputs."""
    names = ["lead", "cnt_", "mem"] + (["hrow", "heids", "roff_gu", "roff_d", "hinfo"] if hk else [])
    return _kernel(("gplan", hk, big), name=f"kyojin_gplan_{hk}" + ("_big" if big else ""),
                   input_names=["ids", "params"], output_names=names, source=lambda: S.group_plan_source(hk, big))


def _plan(rows, tgt, topk, pin_rows, nproj, tgk_gu, tgk_dn, gu, dn) -> dict:
    """the k-splits, grids and parameter arrays of a call of `rows` rows: one lot for every layer of one shape, the PLANS_KEPT last used ones kept. A lot
    a layer for each row count was 360 small arrays per new count on a 40-layer model, in the heap MLX gives small buffers."""
    key = (rows, tgt, topk, pin_rows, nproj, tgk_gu, tgk_dn, gu, dn)
    P = _PLANS.pop(key, None)
    if P is None:
        (kin, kt, nt, nout, blocks), (dkin, dkt, dnt, dnout, dblocks) = gu, dn
        npairs = rows * topk
        pp = (pin_rows or rows) * topk
        tgu, tdn = pick_tgk(kt, blocks, nproj * pp), pick_tgk(dkt, dblocks, pp)
        if 1 < rows <= 8 and not pin_rows:
            tgu, tdn = shared_tgk(kt, tgu), shared_tgk(dkt, tdn)
        tgu, tdn = tgk_gu or tgu, tgk_dn or tdn
        u32 = lambda *v: mx.array(list(v), dtype=mx.uint32)
        P = dict(npairs=npairs, tgu=tgu, tdn=tdn,
                 rot_gu=u32(kin, topk), rot_dn=u32(dkin, 1),
                 gemv_gu=u32(kt, nt, tgu, npairs), gemv_dn=u32(dkt, dnt, tdn, npairs),
                 plan=u32(npairs, rows),
                 ggemv_gu=u32(kt, nt, tgu, npairs, rows), ggemv_dn=u32(dkt, dnt, tdn, npairs, rows),
                 mid=u32(tgu, nout), fin=u32(tdn, dnout, topk))
        mx.eval(*[v for v in P.values() if isinstance(v, mx.array)])
    _PLANS[key] = P                                             # oldest first
    while len(_PLANS) > PLANS_KEPT:
        _PLANS.pop(next(iter(_PLANS)), None)
    return P


class MoeGather:
    """Fused MoE decode for one layer. gate / up / down: Stack. wpre: routing weight applied before the down projection (DS4.1,
    needed with fq) instead of in the final sum (GLM). fq: DS4.1 fp8 e4m3 / ue8m0 block-32 fake quant of the down input."""

    nproj = 2                                                       # projections of the gate/up GEMV (1: non-gated, up=None)
    ragged = False                                                  # per-expert intermediate widths (set from the stacks)

    def __init__(self, gate: Stack, up: Stack | None, down: Stack, topk: int, limit: float = 10.0, wpre: bool = False, fq: bool = False,
                 tgk_gu: int | None = None, tgk_dn: int | None = None, alpha: float = 1.0, beta: float = 0.0,
                 union: bool = False, pin_rows: int | None = None, grouped: bool | None = None, hotk: int | None = None, act: str = "swiglu"):
        """union: pairs routed to the same expert share one decode of its trellis (multi-user decode, rows >= 2); per-pair
        results are bit-identical to the plain gather path. Measured on the Air (N = 4): a win only when more than about half of the
        routed pairs are shared (x1.1 at 50 %, x1.7 at 100 %), 10-20 % slower with independent users, so it is opt-in. pin_rows: choose the k-split (tgk) as if the call had that many rows,
        so a row's result does not depend on how many users share the step (multi-user: pin_rows=1 equals the solo call)."""
        self.alpha, self.beta = float(alpha), float(beta)
        assert act in S.ACT_KINDS, act
        self.act = act                                                # activation kind of mid (metal_src.ACT_KINDS)
        self.nproj = 1 if up is None else 2                              # up None: non-gated, act relu2_clamp reads the single `gate` projection
        assert (self.nproj == 1) == (act == "relu2_clamp"), "relu2_clamp is non-gated (up=None) and a single projection needs it"
        if self.nproj == 1:                                           # union / grouped / hot GEMM / chain / union election are 2-projection machinery
            union, grouped, hotk = False, False, 0
        self.union, self.pin_rows = union, pin_rows
        self.grouped = GROUPED if grouped is None else grouped
        self.hotk = HOTK if hotk is None else hotk                       # groups of >= hotk rows take the NAX GEMM (rounding-class), 0 = GEMV only (bitwise)
        if self.hotk and not NX.nax_available():
            self.hotk = 0
        assert up is None or (gate.kin == up.kin and gate.nout == up.nout and (gate.kt, gate.nt) == (up.kt, up.nt) and gate.cb == up.cb)
        assert down.kin == gate.nout and down.nout == gate.kin and gate.cb == down.cb
        assert not fq or wpre, "fake quant sits after the routing weight: use wpre"
        self.g, self.u, self.d, self.topk, self.limit, self.wpre, self.fq = gate, up, down, topk, float(limit), wpre, fq
        self.cb = gate.cb
        # variable I_e: the per-pair gather GEMV reads each expert's width; the grouped / union / chain / GEMM bodies assume one width
        self.ragged = any(s.i_of is not None for s in (gate, up, down) if s is not None)
        if self.ragged:
            self.grouped, self.hotk, self.union = False, 0, False
        self.expert_bytes = sum(s.words.nbytes // s.experts for s in (gate, up, down) if s is not None)
        self.fastdec = None                                           # per-instance pin of KYOJIN_MOE_FASTDEC (None = follow moe.FASTDEC at call time, see cbf)
        self.tgk_gu, self.tgk_dn = tgk_gu, tgk_dn
        self.ks_gu = tuple(sorted(set(gate.ks) | set(up.ks))) if up is not None else tuple(sorted(set(gate.ks)))
        self.ks_dn = down.ks
        self._st: dict = {}                                     # grouped stages (kernels, banks, grid): no array of their own
        self._pf = None
        self._kn: dict = {}                                     # stage + variant -> kernel
        self._ctrs: dict = {}                                   # launch -> the counter sets of the chain, in turn

    @property
    def cbf(self) -> str:
        """Codebook of the per-pair gather GEMV (rows = 1 and ungrouped), read at call time so KYOJIN_MOE_FASTDEC switches on a loaded model
        (kyojin_mlx.flags): the fast decode costs the grouped (shared decode, several rows per weight) path +1..+20 pct, so it stays out of it."""
        fd = FASTDEC if self.fastdec is None else self.fastdec
        return _roof("mul1fd" if fd and self.cb == "mul1" else self.cb)

    @property
    def cbs(self) -> str:
        """Codebook of the experts several rows share in a union GEMV: the integers of cbf, with one multiply-accumulate per row instead of two."""
        return _roof("mul1fg") if self.cbf == "mul1fdr" else self.cbu

    @property
    def cbu(self) -> str:
        """Codebook of the grouped GEMV (read at call time)."""
        return _roof(self.cb)

    def _kern(self, key, name, input_names, output_names, source):
        """Kernel of one stage for this layer, built once: the python side of a decode step must not regenerate Metal source text."""
        k = self._kn.get(key)
        if k is None:
            k = self._kn[key] = _kernel((key, self.limit, self.wpre, self.fq, self.alpha, self.beta, self.act, self.cb, self.topk, self.g.blocks, self.d.blocks),
                                        name=name, input_names=input_names.split(), output_names=output_names.split(), source=source)
        return k

    @staticmethod
    def _had(P, tag, blocks, rows):
        g = P.get(tag)
        if g is None:
            g = P[tag] = S.had_grid(blocks, rows)
        return g

    # ---- parameter arrays per (rows)
    def _params(self, rows: int) -> dict:
        g, d = self.g, self.d
        return _plan(rows, TGT, self.topk, self.pin_rows, self.nproj, self.tgk_gu, self.tgk_dn,     # TGT switches at run time (kyojin_mlx.flags): in the key
                     (g.kin, g.kt, g.nt, g.nout, g.blocks), (d.kin, d.kt, d.nt, d.nout, d.blocks))

    # ---- stages (public: the tests check each against the per-expert path)
    def rot_gu(self, x: mx.array, ids: mx.array, fq8: bool = False, half: bool = False, perm: bool = False) -> mx.array:
        """fq8: x (fp16) is the input of the fp8 fake quant of the routed experts' input, applied inside the rot. perm: xh in the run's k order (the union
        GEMV reads it so); half: the same, stored as fp16."""
        rows, kd = x.shape
        P = self._params(rows)
        ih = x.dtype == mx.float16
        kern = self._kern(("rotg", ih, fq8, half, perm), f"kyojin_rotg2_{'h' if ih else 'f'}{'_fq' if fq8 else ''}{'_hx' if half else '_pm' if perm else ''}", "x ids suh0 suh1 params", "xh",
                          lambda: S.rot_gather_perm_source(self.nproj, ih, fq8, half) if half or perm else S.rot_gather_source(self.nproj, ih, fq8))
        grid, tg = self._had(P, "hg_rot", kd // 128, self.nproj * P["npairs"])
        return kern(inputs=[x, ids, self.g.suh, (self.u or self.g).suh, P["rot_gu"]], grid=grid, threadgroup=tg,
                    output_shapes=[(self.nproj * P["npairs"], kd)], output_dtypes=[mx.float16 if half else mx.float32])[0]

    def shares(self, rows: int, union: bool | None = None) -> bool:
        """the call takes the union GEMV: one decode per distinct expert, inputs in the run's k order"""
        return (self.union if union is None else union) and 1 < rows <= S.UNION_ROWS and not self.ragged

    @staticmethod
    def _most(rows: int) -> int:
        """most rows one expert can have in the call: one kernel for every call over the widest body"""
        return rows if rows <= 4 else S.UNION_ROWS

    def gemv(self, st_list: tuple[Stack, ...], xh: mx.array, ids: mx.array, params: mx.array, tgk: int, ks: tuple[int, ...], union: bool | None = None) -> mx.array:
        nproj = len(st_list)
        s0, s1 = st_list[0], st_list[-1]
        npairs = int(ids.size)
        rows = npairs // self.topk
        mm, union = self._most(rows), self.shares(rows, union)                # top-k ids are distinct per row: an expert has at most `rows` members
        cbu, cbf = self.cbs, self.cbf
        rag = s0.i_of is not None                                             # down: the k extent is the expert's; gate / up: the output's
        down = st_list[0] is self.d
        key = ("ug", ks, nproj, cbu, cbf, mm) if union else ("gg", ks, nproj, cbf, rag, down)
        kern = self._kn.get(key)
        if kern is None:
            kern = self._kern(key, f"kyojin_{'ug' if union else 'gg'}_{cbu + cbf if union else cbf}_{'_'.join(map(str, ks))}_p{nproj}" + (f"_m{mm}" if union else "") + ("" if union else "_pf") + (f"_rag{int(down)}" if rag else ""),
                              " ".join(["xh", "ids"] + bank_names(nproj) + ["params"] + (["iof"] if rag else [])), "part",
                              (lambda: S.union_gemv_source(ks, nproj, cbu, mm, cbf)) if union else (lambda: S.gather_gemv_source(ks, nproj, cbf, ("down" if down else "up") if rag else None)))
        ins = [xh, ids] + bank_args(*[s0, s1][:nproj]) + [params] + ([s0.i_of] if rag else [])
        return kern(inputs=ins, grid=(s0.blocks * 256, tgk, nproj * npairs), threadgroup=(256, 1, 1),
                    output_shapes=[(nproj * npairs, tgk, s0.nout)], output_dtypes=[mx.float32])[0]

    def plan(self, ids: mx.array, rows: int, hotk: int | None = None):
        """Group the pairs by expert on the GPU: (lead, cnt, mem[, hot-group outputs]), see metal_src.group_plan_source."""
        P = self._params(rows)
        hk = self.hotk if hotk is None else hotk
        ent = P.get(("plan", hk))
        if ent is None:
            npairs = P["npairs"]
            shapes = [(sum(S.plan_caps(npairs, hk)),), (npairs,), (npairs * rows,)]
            dts = [mx.uint32] * 3
            if hk:
                gh = S.hot_cap(npairs, hk)
                shapes += [(npairs,), (gh,), (2 * gh + 1,), (gh + 1,), (1,)]
                dts += [mx.uint32, mx.int32, mx.uint32, mx.uint32, mx.uint32]
            ent = P[("plan", hk)] = (_plan_kern(hk, npairs > MAX_PAIRS), shapes, dts)      # over MAX_PAIRS (pf_tail_grp: 128 rows x top-6): the wide plan kernel
        kern, shapes, dts = ent
        return kern(inputs=[ids, P["plan"]], grid=(256, 1, 1), threadgroup=(256, 1, 1), output_shapes=shapes, output_dtypes=dts)

    def _grouped(self, st_list, ks, tgk: int, npairs: int, slots: int, hotk: int = 0, half: bool = False):
        """One grouped GEMV stage (kernels, bound tail, grid, out shape) for `_run_passes`: one kernel for a single bitrate, else one per bitrate
        class, the later ones carrying the earlier partials through (same bits; a launch whose threadgroups mix K decode bodies runs slower on the M5)."""
        s0, nproj = st_list[0], len(st_list)
        cbx = self.cbu

        def one(kc, prev):
            names = ["xh", "lead", "cnt_", "mem", "ids"] + bank_names(nproj) + ["params"] + (["pprev"] if prev else [])
            return self._kern(("grp", kc, nproj, cbx, hotk, prev, half),
                              f"kyojin_grp_{cbx}_{'_'.join(map(str, kc))}_p{nproj}_h{hotk}" + ("_pv" if prev else "") + ("_hx" if half else ""),
                              " ".join(names), "part", lambda: S.grouped_gemv_source(kc, nproj, cbx, hotk, prev, half))

        kerns = [one(ks, False)] if len(ks) < 2 else [one((k,), i > 0) for i, k in enumerate(ks)]
        return kerns, bank_args(*st_list), (s0.blocks * 256, tgk, nproj * slots), [(nproj * npairs, tgk, s0.nout)]

    @staticmethod
    def _run_passes(ent, head, params):
        kerns, tail, grid, shp = ent
        part = None
        for kern in kerns:
            part = kern(inputs=head + tail + [params] + ([part] if part is not None else []), grid=grid, threadgroup=(256, 1, 1), output_shapes=shp, output_dtypes=[mx.float32])[0]
        return part

    def _call_grouped(self, x: mx.array, ids: mx.array, wts: mx.array, rows: int, fq8: bool) -> mx.array:
        """Grouped path without the NAX GEMM: plan, then one grouped GEMV stage per projection set."""
        half = S.half_on(rows) and not S.af_fold(self.cb)                 # packed-fp16 row FMAs: x staged as half in the run's k order
        P = self._params(rows)
        key = (rows, TGT, half, self.cbu, VIEWS)
        st = self._st.get(key)
        if st is None:
            n = P["npairs"]
            caps = sum(S.plan_caps(n, 0))
            st = self._st[key] = (self._grouped((self.g, self.u), self.ks_gu, P["tgu"], n, caps, half=half),
                                  self._grouped((self.d,), self.ks_dn, P["tdn"], n, caps, half=half))
        xh = self.rot_gu(x, ids, fq8, half)
        lead, cnt, mem = self.plan(ids, rows, 0)
        part = self._run_passes(st[0], [xh, lead, cnt, mem, ids], P["ggemv_gu"])
        xh2 = self.mid(part, ids, wts, rows, half)
        part2 = self._run_passes(st[1], [xh2, lead, cnt, mem, ids], P["ggemv_dn"])
        return self.final(part2, ids, wts, rows)

    def nax_cfg(self, rows: int):
        # Pick the 16-row MMA block unless a hot expert is expected to hold >16 rows.
        # Under top-k routing over E experts, total batch rows vastly overstates hot-group size
        # (e.g. DS4.1 K=24, top-8, E=256 -> avg 0.75 rows/expert, hot ~4-8 rows: bmu=32 wastes ~75% of the tile).
        n_exp = max(1, int(self.g.offset.size) - 1)
        est_hot = max(self.hotk or 0, (rows * self.topk * 4 + n_exp - 1) // n_exp)
        return tuple(NX._BLOCK_CFG[16 if est_hot <= 16 else 32])

    def rot_hot(self, x: mx.array, ids: mx.array, hrow: mx.array, hinfo: mx.array, rows: int):
        P = self._params(rows)
        ih = x.dtype == mx.float16
        kern = self._kern(("roth", ih), f"kyojin_roth_{'h' if ih else 'f'}", "x ids suh0 suh1 hrow hinfo params", "xh A", lambda: S.rot_hot_source(ih))
        grid, tg = self._had(P, "hg_roth", self.g.kin // 128, 2 * P["npairs"])
        return kern(inputs=[x, ids, self.g.suh, self.u.suh, hrow, hinfo, P["rot_gu"]], grid=grid, threadgroup=tg,
                    output_shapes=[(2 * P["npairs"], self.g.kin)] * 2, output_dtypes=[mx.float32, mx.float16])

    def mid_hot(self, part: mx.array, yn: mx.array, ids: mx.array, wts: mx.array, hrow: mx.array, hinfo: mx.array, rows: int):
        P = self._params(rows)
        kern = self._kern(("midh",), f"kyojin_midh_{int(self.wpre)}{int(self.fq)}", "part yn ids wts svh0 svh1 suhd hrow hinfo params", "xh2 A2",
                          lambda: S.mid_hot_source(self.limit, self.wpre, self.fq, self.alpha, self.beta, self.act))
        grid, tg = self._had(P, "hg_mid", self.g.nout // 128, P["npairs"])
        return kern(inputs=[part, yn, ids, wts, self.g.svh, self.u.svh, self.d.suh, hrow, hinfo, P["mid"]], grid=grid, threadgroup=tg,
                    output_shapes=[(P["npairs"], self.g.nout)] * 2, output_dtypes=[mx.float32, mx.float16])

    def final_hot(self, part: mx.array, yd: mx.array, ids: mx.array, wts: mx.array, hrow: mx.array, rows: int) -> mx.array:
        P = self._params(rows)
        kern = self._kern(("finh",), f"kyojin_finh_{int(not self.wpre)}", "part yd ids wts svh hrow params", "y", lambda: S.final_hot_source(not self.wpre))
        grid, tg = self._had(P, "hg_fin", self.d.blocks, rows)
        return kern(inputs=[part, yd, ids, wts, self.d.svh, hrow, P["fin"]], grid=grid, threadgroup=tg,
                    output_shapes=[(rows, self.d.nout)], output_dtypes=[mx.float32])[0]

    def _hot_gemm(self, stacks, heids, roff, A, rows_out, rows, cfg, ks):
        """NAX GEMM of the hot slots. Mixed-K stacks: one launch per bitrate class (a launch whose threadgroups mix K decode bodies runs ~15-20 % slower on the
        M5 even with the same compiled kernel); a tile of another class is zero in the first pass and copied through by the next ones: same bits as one launch."""
        if len(ks) < 2 or rows < self.hotk:                    # fewer rows than hotk: no hot group can exist, one (empty) launch
            return NX.expert_gemm(stacks, heids, roff, A, rows_out, rows, cfg, out_half=False)
        y = None
        for k in ks:
            y = NX.expert_gemm(stacks, heids, roff, A, rows_out, rows, cfg, out_half=False, ks=(k,), prev=y)
        return y

    def _call_hot(self, x: mx.array, ids: mx.array, wts: mx.array, rows: int) -> mx.array:
        """Grouped path with the NAX GEMM for the groups of hotk or more rows (rounding-class: half activations, tensor-unit accumulation)."""
        P, npairs, cfg = self._params(rows), rows * self.topk, self.nax_cfg(rows)
        lead, cnt, mem, hrow, heids, roff_gu, roff_d, hinfo = self.plan(ids, rows)

        def ggemv(st_list, ks, tgk, params, xh):
            return self._run_passes(self._grouped(st_list, ks, tgk, npairs, int(lead.size), self.hotk), [xh, lead, cnt, mem, ids], params)

        xh, A = self.rot_hot(x, ids, hrow, hinfo, rows)
        part = ggemv((self.g, self.u), self.ks_gu, P["tgu"], P["ggemv_gu"], xh)
        yn = self._hot_gemm((self.g, self.u), heids, roff_gu, A, 2 * npairs, rows, cfg, self.ks_gu)
        xh2, A2 = self.mid_hot(part, yn, ids, wts, hrow, hinfo, rows)
        part2 = ggemv((self.d,), self.ks_dn, P["tdn"], P["ggemv_dn"], xh2)
        yd = self._hot_gemm((self.d,), heids, roff_d, A2, npairs, rows, cfg, self.ks_dn)
        return self.final_hot(part2, yd, ids, wts, hrow, rows)

    def gemv_gu(self, xh: mx.array, ids: mx.array, rows: int, union: bool | None = None) -> mx.array:
        P = self._params(rows)
        return self.gemv((self.g, self.u) if self.nproj == 2 else (self.g,), xh, ids, P["gemv_gu"], P["tgu"], self.ks_gu, union)

    def mid(self, part: mx.array, ids: mx.array, wts: mx.array, rows: int, half: bool = False, perm: bool = False) -> mx.array:
        P = self._params(rows)
        kern = self._kern(("mid", half, perm), f"kyojin_mid_{int(self.wpre)}{int(self.fq)}{'_hx' if half else '_pm' if perm else ''}", "part ids wts svh0 svh1 suhd params", "xh2",
                          lambda: S.mid_perm_source(self.limit, self.wpre, self.fq, self.alpha, self.beta, self.act, half) if half or perm else
                          S.mid_source(self.limit, self.wpre, self.fq, self.alpha, self.beta, self.act))
        grid, tg = self._had(P, "hg_mid", self.g.nout // 128, P["npairs"])
        return kern(inputs=[part, ids, wts, self.g.svh, (self.u or self.g).svh, self.d.suh, P["mid"]], grid=grid, threadgroup=tg,
                    output_shapes=[(P["npairs"], self.g.nout)], output_dtypes=[mx.float16 if half else mx.float32])[0]

    def gemv_dn(self, xh2: mx.array, ids: mx.array, rows: int, union: bool | None = None) -> mx.array:
        P = self._params(rows)
        return self.gemv((self.d,), xh2, ids, P["gemv_dn"], P["tdn"], self.ks_dn, union)

    def final(self, part: mx.array, ids: mx.array, wts: mx.array, rows: int) -> mx.array:
        P = self._params(rows)
        kern = self._kern(("fing",), f"kyojin_fing_{int(not self.wpre)}", "part ids wts svh params", "y", lambda: S.final_gather_source(not self.wpre))
        grid, tg = self._had(P, "hg_fin", self.d.blocks, rows)
        return kern(inputs=[part, ids, wts, self.d.svh, P["fin"]], grid=grid, threadgroup=tg,
                    output_shapes=[(rows, self.d.nout)], output_dtypes=[mx.float32])[0]

    # ---- moe_chain: mid in the tail of the gate/up GEMV, the combine in the tail of the down GEMV (bit-identical, 3 launches per layer)
    def chain_ok(self, rows: int = 1, union: bool | None = None) -> bool:
        """3-launch chain for this call (the plain fallback of a union call over S.UNION_ROWS rows stays unchained)"""
        union = self.union if union is None else union
        return CHAIN and not self.ragged and self.nproj == 2 and not (union and rows > S.UNION_ROWS) and self.topk <= S.CHAIN_TOPK_MAX

    def _ctr_shape(self, rows: int, which: int):
        """the shape of a chain arrival-counter array (gate/up: one per (pair, 128-column block); down: one per (row, block) + the pairs of a wide row, metal_src.pair_slots), >= 16 elements"""
        P = self._params(rows)
        return (max(16, P["npairs"] * self.g.blocks),) if which == 0 else (max(16, rows * self.d.blocks + S.pair_slots(self.d.blocks)),)

    def _counters(self, after: mx.array, rows: int, which: int) -> mx.array:
        """the zeroed arrival counters of ONE chain launch, new ones a call (kernels.fresh_counters)"""
        return KN.fresh_counters(after, self._ctr_shape(rows, which)[0])

    def _ctr(self, after: mx.array, rows: int, which: int) -> mx.array:
        """the counters a chain launch counts in: the module's round robin, its own ones in a traced program (kernels.traced) and over CTR_SET_ROWS rows"""
        return self._counters(after, rows, which) if KN.tracing() or rows > CTR_SET_ROWS else self._ctr_set(rows, which)

    def _ctr_set(self, rows: int, which: int) -> mx.array:
        """arrival counters of a chain launch of up to CTR_SET_ROWS rows, one lot for all of them: the last arrival of each block writes its 0 back, so the sets are
        kept and handed out round robin as those of a dense product (kernels.Mul1Gemv.FUSED_SETS) and no launch zeroes them."""
        sets = self._ctrs.get(which)
        if sets is None:
            n, = self._ctr_shape(CTR_SET_ROWS, which)
            z = mx.zeros((KN.Mul1Gemv.FUSED_SETS, n), dtype=mx.uint32)
            mx.eval(z)
            views = [z[i] for i in range(z.shape[0])]
            mx.eval(views)
            sets = self._ctrs[which] = itertools.cycle(views)
        return next(sets)

    def _chain_kern(self, tag, ks, nproj, outs, extra, make_source, key_extra=(), cbf=None):
        cbf = cbf or self.cbf
        key = ("chain", tag, ks, cbf) + key_extra
        return self._kern(key, f"kyojin_ch{tag}_{cbf}_{'_'.join(map(str, ks))}_{abs(hash(key)) % 10**8}",
                          " ".join(["xh", "ids"] + bank_names(nproj) + ["params", extra]), outs, lambda: make_source(cbf))

    def chain_gu(self, xh: mx.array, ids: mx.array, wts: mx.array, rows: int, fx_fq8: bool | None = None, union: bool = False):
        """gemv_gu + mid in one launch: (part, xh2). union: the pairs of one expert share its decode (2 .. S.UNION_ROWS rows). fx_fq8 not None (routed_fx): rot_gu rides the same launch, xh is then the fp16 activation
        [rows, hidden] and fx_fq8 its fp8 fake quant."""
        P = self._params(rows)
        s0, s1 = self.g, self.u
        npairs, tgu = P["npairs"], P["tgu"]
        fx = fx_fq8 is not None
        common = (self.g.blocks, self.limit, self.wpre, self.fq, self.alpha, self.beta)
        if fx:
            kern = self._chain_kern("guf", self.ks_gu, 2, "part xh2", "wts svh0 svh1 suhd suh0 suh1 ctr",
                                    lambda cbf: S.chain_gu_fx_source(self.ks_gu, cbf, *common, self.g.kt, tgu, self.topk, fx_fq8, self.act),
                                    (fx_fq8, self.g.kt, tgu, self.topk))
        elif union and rows > 1:
            mm = self._most(rows)
            kern = self._chain_kern("guu", self.ks_gu, 2, "part xh2", "wts svh0 svh1 suhd ctr",
                                    lambda cb: S.union_chain_gu_source(self.ks_gu, cb, *common[1:], mm, self.act, self.cbf), (mm, self.cbf), self.cbs)
        else:
            kern = self._chain_kern("gu", self.ks_gu, 2, "part xh2", "wts svh0 svh1 suhd ctr",
                                    lambda cbf: S.chain_gu_source(self.ks_gu, cbf, *common, self.act))
        ins = [xh, ids, *bank_args(s0, s1), P["gemv_gu"], wts, self.g.svh, self.u.svh, self.d.suh] + ([self.g.suh, self.u.suh] if fx else []) + [self._ctr(xh, rows, 0)]
        return kern(inputs=ins, grid=(s0.blocks * 256, tgu, 2 * npairs), threadgroup=(256, 1, 1),
                    output_shapes=[(2 * npairs, tgu, s0.nout), (npairs, self.g.nout)], output_dtypes=[mx.float32, mx.float32])[:2]

    def fx_ok(self, x: mx.array, rows: int, fq8: bool) -> bool:
        """routed_fx applies: fp16 input (the fp8 fold needs it), plain mid, and a k slice that starts on a 128-block."""
        return ROUTED_FX and x.dtype == mx.float16 and S.fx_ok(self.g.kt, self._params(rows)["tgu"])

    def chain_dn(self, xh2: mx.array, ids: mx.array, wts: mx.array, rows: int, out_dtype=mx.float32, union: bool = False, add: mx.array | None = None) -> mx.array:
        """gemv_dn + combine in one launch: y [rows, hidden], the fp32 sum stored as out_dtype. One fp16 row: `add` [1, hidden] is added to it in the
        same launch (-> y, its squares per 128 columns), and the output carries the launch that does (graph/lazy_fold "plus")."""
        P = self._params(rows)
        s0, mm = self.d, self._most(rows)
        shared = union and rows > 1
        if shared:
            kern = self._chain_kern("dnu", self.ks_dn, 1, "part y", "wts svh ctr",
                                    lambda cb: S.union_chain_dn_source(self.ks_dn, cb, self.topk, not self.wpre, mm, self.cbf), (mm, self.cbf), self.cbs)
        else:
            def source(cbf):
                src = S.chain_dn_source(self.ks_dn, cbf, self.d.blocks, self.topk, not self.wpre)
                return src if add is None else S.chain_with_add(src)
            kern = self._chain_kern("dn" if add is None else "dna", self.ks_dn, 1, "part y" + ("" if add is None else " sqo"), "wts svh ctr" + ("" if add is None else " rs"), source)
        npairs = P["npairs"]
        ins = [xh2, ids, *bank_args(s0), P["gemv_dn"], wts, self.d.svh, self._ctr(xh2, rows, 1)] + ([] if add is None else [add])
        shapes, dts = [(npairs, P["tdn"], s0.nout), (rows, s0.nout)], [mx.float32, out_dtype]
        if add is not None:
            shapes, dts = shapes + [(s0.blocks,)], dts + [mx.float32]
        y, *sq = kern(inputs=ins, template=[("YT", out_dtype)], grid=(s0.blocks * 256, P["tdn"], npairs), threadgroup=(256, 1, 1),
                      output_shapes=shapes, output_dtypes=dts)[1:]
        if add is not None:
            return y, *sq
        if rows != 1 or out_dtype != mx.float16:
            return y
        return _lazy_put(y, "plus", (lambda r: self.chain_dn(xh2, ids, wts, 1, out_dtype, add=r),))

    def prefill(self, x: mx.array, ids: mx.array, wts: mx.array) -> mx.array:
        """Many rows (prompt chunk): S3 path of kyojin_mlx.moe_prefill, same contract as __call__."""
        if self.ragged:                                                    # no grouped GEMM with per-expert widths: the gather path in slices
            step = max(1, MAX_PAIRS // self.topk)
            y = [self(x[i:i + step], ids[i:i + step], wts[i:i + step]) for i in range(0, x.shape[0], step)]
            return y[0] if len(y) == 1 else mx.concatenate(y, 0)
        if self._pf is None:
            from .moe_prefill import MoePrefill
            self._pf = MoePrefill(self)
        return self._pf(x, ids, wts)

    def _sliced(self, step: int, x, ids, wts, fq8, max_pairs, out_dtype) -> mx.array:
        """the call as calls of `step` rows at most"""
        return mx.concatenate([self(x[i:i + step], ids[i:i + step], wts[i:i + step], fq8, max_pairs, out_dtype) for i in range(0, x.shape[0], step)], 0)

    def __call__(self, x: mx.array, ids: mx.array, wts: mx.array, fq8: bool = False, max_pairs: int | None = None, out_dtype=mx.float32) -> mx.array:
        """max_pairs: pair cap of this call (default MAX_PAIRS). out_dtype: what the caller casts the fp32 rows to; the chain stores it itself, the other
        paths may hand back fp32."""
        rows = x.shape[0]
        assert rows * self.topk <= (MAX_PAIRS if max_pairs is None else max_pairs) and ids.shape == (rows, self.topk) and wts.shape == (rows, self.topk)
        fused = bool(MOEFUSE and self.nproj == 2 and rows >= MOEFUSE and not self.hotk and not self.ragged)
        big = fused and self.expert_bytes >= UNION_MIN_BYTES
        if big and rows > SPLIT8_ROWS and split8_on():
            global SPLIT8_CALLS
            SPLIT8_CALLS += 1
            return self._sliced(SPLIT8_ROWS, x, ids, wts, fq8, max_pairs, out_dtype)
        if UNION_SLICES and rows > S.UNION_ROWS and not self.ragged and (self.union or big):
            return self._sliced(S.UNION_ROWS, x, ids, wts, fq8, max_pairs, out_dtype)
        ids = ids.reshape(-1)
        ids = ids.view(mx.int32) if ids.dtype == mx.uint32 else ids.astype(mx.int32)       # a view: the cast was a launch the whole layer waited for
        wts = wts.reshape(-1).astype(mx.float32)
        union = self.union or big
        if self.grouped and not fused and rows > 1:
            if self.hotk and not EXACT_MODE and rows * self.topk <= (MAX_PAIRS if max_pairs is None else max_pairs):
                return self._call_hot(x, ids, wts, rows)
            if not (UGROUPED and rows <= UGROUPED):
                return self._call_grouped(x, ids, wts, rows, fq8)
        shared = self.shares(rows, union)
        if self.chain_ok(rows, union) and not shared and self.fx_ok(x, rows, fq8):
            return self.chain_dn(self.chain_gu(x, ids, wts, rows, fx_fq8=fq8)[1], ids, wts, rows, out_dtype)
        xh = self.rot_gu(x, ids, fq8, perm=shared)
        if self.chain_ok(rows, union):
            return self.chain_dn(self.chain_gu(xh, ids, wts, rows, union=shared)[1], ids, wts, rows, out_dtype, shared)
        part = self.gemv_gu(xh, ids, rows, union)
        xh2 = self.mid(part, ids, wts, rows, perm=shared)
        part2 = self.gemv_dn(xh2, ids, rows, union)
        return self.final(part2, ids, wts, rows)
