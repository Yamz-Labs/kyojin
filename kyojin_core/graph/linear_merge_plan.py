# SPDX-License-Identifier: MIT
"""Backend-neutral planning for sibling-linear GEMV merges (EXL3, CUDA mgemm, foreign-quant).

Zero torch/mlx/triton imports: pure Python graph traversal, launch-shape selection
matching `exl3_dec.hip`, grouping, and prefix-round ordering.
"""
from __future__ import annotations

import math

import os
from collections import defaultdict

# exl3_dec.hip constants (namespace exl3dec): waves per block, k-tiles per wave cap, output columns per block, jobs per launch
WPB, KTW_MAX, STRIP, MAXJ = 8, 32, 512, 8
DENSE_KB2 = (3, 4, 5, 6, 7, 8, 10, 12, 14, 16)          # 16 = K8 (mul1 only, Desc.mcg False): the multi / x launch shares launch_gemv_cb with the single call
ROLES = {"linear": ("weight",), "dense_mlp": ("gate", "up"), "moe_latent": ("latent_in",)}
# + the gated delta-net's qkv / z projections of its own input row (the cuda and mlx merges read them through backend.linear on that row)
ROLES_GDN = dict(ROLES, gdn=("qkv", "z"))

# exl3_dec.cu DENSE_K8_BLOCKS / DENSE_K8_KEEP: the K8 launch split (every other kb2 keeps pick_ktw's)
K8_BLOCKS, K8_KEEP = 16, 64

# foreign-quant merge constants
FQ_MAX_MEMBERS = 8
FQ_MIN_N = 256                                    # non-Q8_0 members under this width stay alone (their kernel variant is not checked row-exact)
FQ_ROW_EXACT = ("q8_0",)                          # one-row GEMV with one block per output row: a stack row == the single call's row at any N

# CUDA mgemm shape rule
LAUNCH_BOUND_WEIGHTS = 1 << 25                    # in_features x summed out_features at or below which a 1-row group is launch-bound


# ---- the kernel's launch-shape choice, replicated (exl3_dec.hip pick_ktw / ring_of_kb2 / dec_gemv_impl) -------------------------------------
def _env_int(name, dflt):
    v = os.environ.get(name)
    return int(v) if v else dflt


def ring_of_kb2(kb2: int) -> int:
    return 1 if 4 * kb2 <= 32 else 2                    # EXL3_DEC_RING_SMALL / _BIG build defaults


def strips(n: int) -> int:
    return (n + STRIP - 1) // STRIP


def _ktw_valid(kt, ring, ktw):
    return ktw >= ring and ktw % ring == 0 and ktw <= KTW_MAX and kt % (WPB * ktw) == 0


def pick_kbs(kin: int, strips_total: int, kb2: int) -> int:
    """k-blocks per strip the kernel launches (the quantity that fixes the summation order): pick_ktw's, and for K8 the dense_launch_kbs split"""
    kt, ktw = kin // 16, pick_ktw(kin, strips_total, kb2)
    forced = _env_int("EXL3_DEC_KBS", 0)
    G = kt // 8
    lo = -(-G // KTW_MAX)
    if forced > 0:
        return min(max(forced, lo), G)
    kbs = kt // (WPB * ktw)
    if kb2 == 16 and strips_total * kbs < K8_KEEP:
        kbs = min(G, max(lo, K8_BLOCKS // strips_total))
    return kbs


def pick_ktw(kin: int, strips_total: int, kb2: int) -> int:
    """k-tiles per wave the kernel picks for a launch over in_features `kin` with `strips_total` output strips"""
    kt, ring = kin // 16, ring_of_kb2(kb2)
    forced = _env_int("EXL3_DEC_KTW", 0)
    if forced > 0:
        return forced
    min_blocks = _env_int("EXL3_DEC_MIN_BLOCKS", 32)
    ktw = KTW_MAX
    while ktw >= 4:
        if _ktw_valid(kt, ring, ktw) and strips_total * (kt // (WPB * ktw)) >= min_blocks:
            return ktw
        ktw >>= 1
    for ktw in (8, 4, 16, 2, 32):
        if _ktw_valid(kt, ring, ktw):
            return ktw
    raise ValueError("exl3_dec: k extent %d not supported" % kin)


# ---- planning (shared by the runtime and the launch counter) -----------------------------------------------------------------------------------
class Desc:
    """what the planner needs of one weight: in / out features, K*2, codebook code (0 mul1, 1 mcg, 2 3inst), and whether its single call is a dec GEMV"""
    __slots__ = ("kin", "nout", "kb2", "mcg", "dec", "exact")

    def __init__(self, kin, nout, kb2, mcg=False, dec=True, exact=True):
        self.kin, self.nout, self.kb2, self.mcg, self.dec = int(kin), int(nout), int(kb2), int(mcg), bool(dec)
        self.exact = bool(exact)             # False: alone it runs another kernel, so its group has no split of k to keep

    def ok(self) -> bool:
        return self.dec and self.kb2 in DENSE_KB2 and self.kin % 512 == 0 and self.nout % 128 == 0


def sibling_sets(graph, roles=None, min_size=2, exact=False) -> list:
    """[[weight name, ...], ...] : per graph value, the distinct weights applied directly to it (`roles`, default ROLES), in node order; sets of size >= min_size.
    exact=True: two weights share a set ONLY if every use of both in `graph` reads the same input values (a looped / weight-sharing graph never merges weights
    that share an input on one pass and split on another)."""
    table = ROLES if roles is None else roles
    if exact:
        uses = defaultdict(list)
        for n in graph.nodes:
            for r in table.get(n.block, ()) if n.ins else ():
                if n.weights.get(r):
                    uses[n.weights[r]].append(n.ins[0])
        by_sig = defaultdict(list)
        for name, ins in uses.items():
            by_sig[tuple(ins)].append(name)
        return [v for v in by_sig.values() if len(v) >= min_size]
    by = defaultdict(list)
    for n in graph.nodes:
        rs = table.get(n.block)
        if not rs or not n.ins:
            continue
        for r in rs:
            name = n.weights.get(r)
            if name and name not in by[n.ins[0]]:
                by[n.ins[0]].append(name)
    return [v for v in by.values() if len(v) >= min_size]


def resolve(weights, names) -> list:
    """[(name, weight)] for the names `weights` can resolve (unresolvable ones are skipped)"""
    out = []
    for nm in names:
        try:
            out.append((nm, weights(nm)))
        except Exception:
            pass
    return out


def bucket(items, key) -> dict:
    """{key(item): [item, ...]} in first-seen order; items whose key is None are dropped (the one grouping loop of every backend planner)"""
    out = defaultdict(list)
    for it in items:
        k = key(it)
        if k is not None:
            out[k].append(it)
    return out


def chunks(items, cap, balance=False) -> list:
    """items cut into runs of at most `cap`; runs of < 2 are dropped. balance=True: a run that would leave a single trailing item is one shorter, so the
    last item joins the next run instead of being left alone (cap > 2)"""
    out, i = [], 0
    while i < len(items):
        take = min(cap, len(items) - i)
        if balance and len(items) - i - take == 1 and take > 2:
            take -= 1
        if take >= 2:
            out.append(items[i:i + take])
        i += take
    return out


def plan_groups(members, exact_mode=True, hint=True) -> list:
    """members: [(obj, Desc)] reading one input -> [(objs, strips_hint)] launch groups (2..MAXJ members each). strips_hint 0 = let the kernel pick.
    hint=False: the served ext has no strips_hint (exl3_dec_gemv_multi only): exact groups must then pick the same ktw on their summed strips, <= 4 jobs."""
    cap = MAXJ if hint else 4
    keyed = bucket([(o, d) for o, d in members if d is not None and d.ok()],
                   lambda od: (od[1].kin, od[1].kb2, od[1].mcg) + ((pick_kbs(od[1].kin, strips(od[1].nout), od[1].kb2),) if exact_mode and od[1].exact else ()))
    out = []
    for k, ms in keyed.items():
        for ch in chunks(ms, cap):
            if exact_mode and ch[0][1].exact:
                if hint:
                    out.append(([o for o, _ in ch], strips(ch[0][1].nout)))
                    continue
                kin, kb2, ktw = k[0], k[1], k[3]
                while len(ch) >= 2 and pick_kbs(kin, sum(strips(d.nout) for _, d in ch), kb2) != ktw:
                    ch = ch[:-1]
                if len(ch) >= 2:
                    out.append(([o for o, _ in ch], 0))
            else:
                out.append(([o for o, _ in ch], strips(ch[0][1].nout) if len(ch) > 4 else 0))
    return out


def count_launches(graph, desc_of, exact_mode=True, hint=True) -> dict:
    """dense EXL3 GEMV launches per decode token from the graph alone. desc_of(weight name) -> Desc (an EXL3 weight) or None (any other format).
    Counts linear / lm_head / group_linear weights and dense_mlp gate+up+down, moe_latent latent_in+latent_out (the routed experts are one launch pair already)."""
    uses = {"linear": ("weight",), "lm_head": ("weight",), "dense_mlp": ("gate", "up", "down"), "moe_latent": ("latent_in", "latent_out")}
    before = 0
    for n in graph.nodes:
        for r in uses.get(n.block, ()):
            nm = n.weights.get(r)
            if nm and desc_of(nm) is not None:
                before += 1
    saved, groups = 0, []
    for names in sibling_sets(graph):
        gs = plan_groups([(nm, desc_of(nm)) for nm in names], exact_mode, hint)
        for objs, h in gs:
            saved += len(objs) - 1
            groups.append((objs, h))
    return {"before": before, "after": before - saved, "saved": saved, "groups": groups}


def has_hint(ext) -> bool:
    f = getattr(ext, "exl3_dec_gemv_x", None)
    return f is not None and "strips_hint" in (getattr(f, "__doc__", "") or "")


def desc_of_op(op):
    """Desc of an exl3_kernels.Exl3Op (None = no served kernel / not a dec GEMV)"""
    inner = getattr(op, "inner", None)
    if inner is None or not getattr(inner, "dec_group", getattr(inner, "dec_ok", False)) or getattr(inner, "bias", None) is not None:
        return None
    kb2 = int(round(float(inner.K) * 2))
    if float(inner.K) * 2 != kb2:
        return None
    return Desc(inner.in_features, inner.out_features, kb2, int(getattr(inner, "cbk", getattr(inner, "mcg", False))), True, bool(getattr(inner, "dec_ok", False)))


def fq_member_order(names, apps):
    """members ordered so that each application (the members applied to one graph value, node order) is a prefix, and the rounds the first member
    opens: (order, [prefix length per application led by order[0], in node order]); an application that is not a prefix launches the whole stack"""
    multi = [a for a in apps if len(a) >= 2]
    order = sorted(names, key=lambda nm: -sum(nm in a for a in multi))   # stable: ties keep node order
    rounds = []
    for a in apps:
        if a[0] != order[0]:
            continue                                                  # led by another member: its calls run alone
        rounds.append(len(a) if set(a) == set(order[:len(a)]) else len(order))
    return order, rounds


def shape_pays(inners) -> dict:
    """whether a sibling group runs merged, from its shape alone. A pure function on purpose: the merged launch reduces in another order than the
    members' own launches, so a choice timed at load changed the logits (and the greedy text) from one server start to the next.
    Verify rows (2..MAX_ROWS): always merged. One row: merged only when the group is launch-bound, in_features x summed out_features
    <= LAUNCH_BOUND_WEIGHTS."""
    weights = int(inners[0].in_features) * sum(int(getattr(i, "out_features", 0)) for i in inners)
    return {1: weights <= LAUNCH_BOUND_WEIGHTS, "rows": True}


def member_key(i):
    """what EXL3 linears that share one launch have in common (in_features, K, codebook, out dtype), None for one that always runs alone"""
    if i is None or getattr(i, "bias", None) is not None or getattr(i, "_bias", None) is not None or i.in_features % 128 or i.out_features % 128:
        return None
    cb = getattr(i, "cb", None) or (bool(getattr(i, "mcg", False)), bool(getattr(i, "mul1", False)))
    return int(i.in_features), i.K, cb, getattr(i, "out_dtype", None)


class Members:
    """the EXL3 linears of one launch: common input width / K, and the column range of each one in the launch's output. ValueError when they
    cannot share a launch; equal=True: one output width too (members with inputs of their own)"""

    def __init__(self, inners, cap=8, equal=False):
        keys = {member_key(i) for i in inners}
        self.widths = [int(i.out_features) for i in inners]
        if not 2 <= len(inners) <= cap or len(keys) != 1 or None in keys or (equal and len(set(self.widths)) != 1):
            raise ValueError(f"not one launch: {len(inners)} members, {keys}, outputs {self.widths}")
        self.members, self.M = list(inners), len(inners)
        self.kin, self.K = int(inners[0].in_features), inners[0].K
        self.cols = [sum(self.widths[:j]) for j in range(self.M)]
        self.total = sum(self.widths)


def sliced_layout(inners, min_width=256):
    """column slicing of the members of one launch into equal slices for ONE sliced GEMM: {"width", "widths", "targets" (member of each slice),
    "offsets" (its first column)}; None when they cannot share it (Members, missing tables, non-integral K, slice width < min_width)"""
    try:
        m = Members(inners)
    except ValueError:
        return None
    w = math.gcd(*m.widths)
    if not isinstance(m.K, int) or w < min_width or any(t is None for i in inners for t in (i.trellis, i.suh, i.svh)):
        return None
    slices = [(t, n0) for t, n in enumerate(m.widths) for n0 in range(0, n, w)]
    return {"width": w, "widths": m.widths, "targets": [t for t, _ in slices], "offsets": [n0 for _, n0 in slices]}
