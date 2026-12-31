#!/usr/bin/env python3
"""Bit planner (docs/CONV_PLAN.md): sens.json + budget -> bits per unit, strategy JSON for conv_generic.py --strategy, table, incremental conv command.

  plan_bits.py sens.json --budget-gb 109 --baseline baseline_bits.json -o plan_109
     -> plan_109.json (full plan), plan_109.strategy.json, plan_109.md

Method: units = (layer x class); each has options (bits, GB, KL). Fixed overhead (MTP, embeddings, head, kept-fp tensors) = fixed_gb.
Start every unit at its cheapest option, upgrade by best KL gain per GB along the lower convex hull until nothing fits, then swap pairs
(upgrade one unit, downgrade another, accept when the budget holds and KL falls) = local knapsack search. An exact DP (0.01 GB grid, sizes rounded up)
reports the optimality gap. Additive-KL assumption: plan KL = measured baseline KL + sum over changed units of (KL_new - KL_base).
"""
import argparse, collections, glob, heapq, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unit_sizes as US

GB = 1e9


def options(sens, allowed_bits=None, pess=0.0):
    """{uid: [(bits, bytes, kl_eff, unc, src)]} sorted by bytes, dominated options (more bytes and not less KL) removed."""
    out = {}
    for uid, row in sens.items():
        o = []
        for b, e in row.items():
            if allowed_bits and int(b) not in allowed_bits and len(row) > 1: continue
            kl = e["kl"] * (e["unc"] ** pess if e["src"] == "interp" else 1.0)
            o.append((int(b), e["bytes"], kl, e["unc"], e["src"]))
        o.sort(key=lambda t: (t[1], t[2]))
        keep, best = [], math.inf
        for t in o:
            if t[2] < best - 1e-12: keep.append(t); best = t[2]
        out[uid] = keep
    return out


def hull(opts):
    """lower convex hull of (bytes, kl) for the greedy; keeps the order of increasing bytes."""
    h = []
    for t in opts:
        while len(h) >= 2 and (h[-1][2] - h[-2][2]) * (t[1] - h[-1][1]) >= (t[2] - h[-1][2]) * (h[-1][1] - h[-2][1]): h.pop()
        h.append(t)
    return h


def greedy(opts, budget_b):
    cur = {u: 0 for u in opts}; H = {u: hull(o) for u, o in opts.items()}
    used = sum(H[u][0][1] for u in opts)
    if used > budget_b: raise SystemExit(f"infeasible: cheapest plan {used / GB:.2f} GB > budget {budget_b / GB:.2f} GB")
    heap = []
    def push(u):
        i = cur[u]
        if i + 1 < len(H[u]):
            a, b = H[u][i], H[u][i + 1]; heapq.heappush(heap, ((b[2] - a[2]) / max(1.0, b[1] - a[1]), u, i))
    for u in opts: push(u)
    while heap:
        _, u, i = heapq.heappop(heap)
        if cur[u] != i: continue
        a, b = H[u][i], H[u][i + 1]
        if H[u][i + 1][2] >= H[u][i][2] or used + (b[1] - a[1]) > budget_b: continue
        cur[u] = i + 1; used += b[1] - a[1]; push(u)
    return {u: H[u][cur[u]][0] for u in opts}


def evaluate(opts, bits):
    by = {u: {t[0]: t for t in o} for u, o in opts.items()}
    return sum(by[u][b][1] for u, b in bits.items()), sum(by[u][b][2] for u, b in bits.items())


def local_search(opts, bits, budget_b, max_iter=2000):
    by = {u: {t[0]: t for t in o} for u, o in opts.items()}
    bits = dict(bits); used, _ = evaluate(opts, bits)
    for _ in range(max_iter):
        best, move = 1e-12, None
        moves = []                                                              # (dbytes, dkl, unit, new bits)
        for u, o in opts.items():
            c = by[u][bits[u]]
            for t in o:
                if t[0] != bits[u]: moves.append((t[1] - c[1], t[2] - c[2], u, t[0]))
        ups = [m for m in moves if m[1] < 0]
        for m in ups:                                                           # single move that fits
            if used + m[0] <= budget_b and -m[1] > best: best, move = -m[1], (m,)
        downs = [m for m in moves if m[0] < 0]
        for m in ups:
            if used + m[0] <= budget_b: continue
            for d in downs:
                if d[2] != m[2] and used + m[0] + d[0] <= budget_b and -(m[1] + d[1]) > best: best, move = -(m[1] + d[1]), (m, d)
        if not move: break
        for m in move: bits[m[2]] = m[3]; used += m[0]
    return bits


def exact(opts, fixed_b, budget_b, q=0.01 * GB):
    cap = int((budget_b - fixed_b) // q)
    ids = [u for u in opts if len(opts[u]) > 1]; const = sum(opts[u][0][1] for u in opts if len(opts[u]) == 1)
    cap = int((budget_b - fixed_b - const) // q)
    if cap < 0: return None
    INF = float("inf"); dp = [0.0] * (cap + 1); back = []
    for u in ids:
        nd = [INF] * (cap + 1); ch = [-1] * (cap + 1)
        for j, t in enumerate(opts[u]):
            w = int(math.ceil(t[1] / q))
            for c in range(w, cap + 1):
                v = dp[c - w] + t[2]
                if v < nd[c]: nd[c] = v; ch[c] = j
        dp = nd; back.append(ch)
    c = min(range(cap + 1), key=lambda i: dp[i]); best = dp[c]; bits = {}
    for u, ch in zip(reversed(ids), reversed(back)):
        t = opts[u][ch[c]]; bits[u] = t[0]; c -= int(math.ceil(t[1] / q))
    return bits, best


def ranges(layers, gap=0):
    ls = sorted(set(layers)); out = []
    for l in ls:
        if out and l - out[-1][1] <= 1 + gap: out[-1][1] = l
        else: out.append([l, l])
    return out


def conv_cmds(changed_layers, a):
    """one conv_generic.py command per contiguous run of changed blocks (fp-prefix: blocks independent), then clone the unchanged shards."""
    cmds = []
    for lo, hi in ranges(changed_layers, a.merge_gap):
        cmds.append(f"python {a.conv} {a.src} {a.work}_{lo}_{hi} --cal {a.cal} --fp-prefix --strategy {a.strategy_path} --start {lo} --end {hi + 1} "
                    f"--reuse-pack {a.old_pack} {a.conv_extra}".strip())
    cmds.append(f"# unchanged blocks: clone shards of {a.old_pack} (cp -c, APFS) into the new pack dir, copy the new block shards of the runs above, rebuild model.safetensors.index.json")
    return cmds


def prep(sens_j, a):
    """(sens, opts, base bits per unit, fixed bytes) shared by the per-layer and the per-expert plan."""
    sens = sens_j["sens"]
    allowed = {int(x) for x in a.bits.split(",")} if a.bits else None
    opts = options(sens, allowed, a.pessimism)
    base = {}
    if a.baseline:
        bj = json.load(open(a.baseline))
        for u in opts:
            k = u if u in bj else US.strategy_key(u) if u != "head" else None
            if k in bj: base[u] = int(bj[k])
    for u, o in opts.items():
        if u not in base:
            if len(o) == 1: base[u] = o[0][0]
            else: raise SystemExit(f"no baseline bits for {u} (give --baseline with {u} or {US.strategy_key(u)})")
        if base[u] not in {t[0] for t in o}:                                    # baseline width removed by dominance or --bits: keep it as an option
            e = sens[u].get(str(base[u]))
            if e: o.append((base[u], e["bytes"], e["kl"], e["unc"], e["src"])); o.sort(key=lambda t: (t[1], t[2]))
    fixed_b = (a.fixed_gb if a.fixed_gb is not None else sens_j.get("fixed_gb", 0.0)) * GB
    return sens, opts, base, fixed_b


def plan(sens_j, a):
    sens, opts, base, fixed_b = prep(sens_j, a)
    budget_b = a.budget_gb * GB - fixed_b + 0.5                                    # half a byte of float slack: a budget equal to the baseline size admits the baseline
    start = greedy(opts, budget_b); g_bytes, g_kl = evaluate(opts, start)
    final = local_search(opts, start, budget_b); f_bytes, f_kl = evaluate(opts, final)
    b0, _ = evaluate(opts, base)
    if b0 <= budget_b:                                                             # second start from the shipped bits (feasible): the plan is never worse than the baseline
        alt = local_search(opts, base, budget_b); a_bytes, a_kl = evaluate(opts, alt)
        if a_kl < f_kl - 1e-15: final, f_bytes, f_kl = alt, a_bytes, a_kl
    ex = exact(opts, 0.0, budget_b); gap = None
    const_kl = sum(o[0][2] for o in opts.values() if len(o) == 1)                  # KL of the units that have no choice (not in the DP)
    if ex: ex = (ex[0], ex[1] + const_kl); gap = f_kl - ex[1]
    by = {u: {t[0]: t for t in o} for u, o in opts.items()}
    b_bytes, b_kl = evaluate(opts, base)
    bkl = a.baseline_kl if a.baseline_kl is not None else sens_j.get("baseline", {}).get("kl")
    rows, d_lo, d_hi = [], 0.0, 0.0
    for u in sorted(opts, key=lambda s: (int(s[1:].split(".")[0]) if s != "head" else 999, s)):
        t, t0 = by[u][final[u]], by[u][base[u]]
        d = t[2] - t0[2]; s = max(t[3], t0[3]) if (t[4] == "interp" or t0[4] == "interp") else 1.0
        d_lo += min(d / s, d * s); d_hi += max(d / s, d * s)
        rows.append({"unit": u, "bits": final[u], "base_bits": base[u], "gb": t[1] / GB, "kl": t[2], "base_kl": t0[2], "src": t[4], "unc": t[3], "changed": final[u] != base[u], "choice": len(opts[u]) > 1})
    out = {"budget_gb": a.budget_gb, "fixed_gb": fixed_b / GB, "total_gb": (f_bytes + fixed_b) / GB, "baseline_gb": (b_bytes + fixed_b) / GB,
           "baseline_kl": bkl, "additive_baseline_sum": b_kl, "additive_plan_sum": f_kl,
           "expected_kl": (bkl + f_kl - b_kl) if bkl is not None else None,
           "expected_kl_band": [max(0.0, bkl + d_lo), bkl + d_hi] if bkl is not None else None,
           "bits": final, "baseline_bits": base, "rows": rows, "greedy_kl_sum": g_kl, "exact_kl_sum": ex[1] if ex else None, "gap_vs_exact": gap,
           "assumption": "additive: expected_kl = baseline_kl + sum(KL_new - KL_base) over changed units; additive_baseline_sum / baseline_kl shows the coverage",
           "changed_layers": sorted({int(r["unit"][1:].split(".")[0]) for r in rows if r["changed"] and r["unit"] != "head"})}
    strat = {}
    if a.base_strategy: strat.update(json.load(open(a.base_strategy)))
    for u, b in final.items():
        k = US.strategy_key(u)
        if k and len(opts[u]) > 1: strat[k] = b                                  # units without a choice keep the converter default (--k-attn ...)
    out["strategy"] = strat
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------
# Per-EXPERT allocation (docs/CONV_PLAN.md section 4). Same knapsack, but a MoE layer's expert unit L<k>.exp is split into E expert units
# L<k>.exp#<e>: bytes = unit bytes / E (experts of a layer have equal shape), KL(b) = share_e * KL_layer(b), share_e = route-mass fraction of expert e.
# Assumptions: (1) additivity over experts (as over layers); (2) the KL a layer's experts cause is spread over them in proportion to their route mass
# (expert output error is weighted by its gate; a hot expert is in the output of more tokens) -> an expert's KL at b bits is share_e x the measured/
# interpolated whole-layer KL at b bits, so uniform bits give back exactly the layer table; (3) every expert of a layer is equally hard to quantise
# at the same bits (same noise per bit; the 4x-per-bit law of the layer table is reused); (4) `floor` of the share is spread evenly (robustness to 2).
# ---------------------------------------------------------------------------------------------------------------------------------------

def load_mass(mass_dir, kind="gate", floor=0.1):
    """{layer: [share_e]} from <mass_dir>/L<k>.json {count[E], gate_sum[E]} (the --route-mass-dir output of conv_generic.py). kind: count (routed tokens),
    gate (sum of gate weights), gate2 (gate_sum^2 / count = Jensen lower bound of the sum of squared gates ~ output error power). share = (1-floor) * mass/sum + floor/E."""
    out = {}
    for f in sorted(glob.glob(os.path.join(mass_dir, "L*.json"))):
        j = json.load(open(f)); c, g = j["count"], j.get("gate_sum")
        if kind == "count": m = [float(x) for x in c]
        elif kind == "gate": m = [float(x) for x in g]
        elif kind == "gate2": m = [float(x) ** 2 / max(float(n), 1.0) for x, n in zip(g, c)]
        else: raise SystemExit(f"mass kind {kind!r}: count, gate or gate2")
        E, tot = len(m), sum(m)
        out[int(j["layer"])] = [((1 - floor) * x / tot if tot > 0 else 0.0) + floor / E for x in m]
    return out


def expand(opts, shares, only=None):
    """opts with every routed-expert unit L<k>.exp (layer in shares, and in `only` when given) replaced by its E expert units L<k>.exp#<e>."""
    out = {}
    for u, o in opts.items():
        l = int(u[1:].split(".")[0]) if u != "head" else None
        if u.endswith(".exp") and l in shares and (only is None or l in only):
            sh = shares[l]; E = len(sh)
            for e in range(E): out[f"{u}#{e}"] = [(b, by / E, kl * sh[e], unc, src) for b, by, kl, unc, src in o]
        else: out[u] = o
    return out


def fill(opts, bits, budget_b):
    """spend the bytes left after the hull greedy: best single upgrade (any option, not only hull steps) that fits, until none does. Equal-size experts: lands on the budget."""
    by = {u: {t[0]: t for t in o} for u, o in opts.items()}; bits = dict(bits); used, _ = evaluate(opts, bits)
    while True:
        best, mv = 1e-15, None
        for u, o in opts.items():
            c = by[u][bits[u]]
            for t in o:
                if t[2] < c[2] and used + t[1] - c[1] <= budget_b:
                    g = (c[2] - t[2]) / max(1.0, t[1] - c[1])
                    if g > best: best, mv = g, (u, t)
        if not mv: return bits
        c = by[mv[0]][bits[mv[0]]]; used += mv[1][1] - c[1]; bits[mv[0]] = mv[1][0]


def solve_experts(opts, base, shares, budget_b, only=None):
    """per-expert knapsack on `opts` units: -> (eopts, ebits {unit or unit#e: bits})."""
    eopts = expand(opts, shares, only)
    ebits = fill(eopts, greedy(eopts, budget_b), budget_b)
    return eopts, ebits


def layer_view(ebits, eopts, opts, base, shares):
    """aggregate expert bits per layer unit: {unit: {"ks": [K per expert] | None, "bytes", "kl", "unc"}} for every original unit (non-expert units pass through)."""
    by = {u: {t[0]: t for t in o} for u, o in eopts.items()}; out = {}
    for u in opts:
        if u in ebits:
            t = by[u][ebits[u]]; out[u] = {"ks": None, "bytes": t[1], "kl": t[2], "unc": t[3], "src": t[4]}; continue
        es = sorted((int(k.split("#")[1]), k) for k in ebits if k.startswith(u + "#"))
        ts = [by[k][ebits[k]] for _, k in es]
        out[u] = {"ks": [ebits[k] for _, k in es], "bytes": sum(t[1] for t in ts), "kl": sum(t[2] for t in ts), "unc": max(t[3] for t in ts),
                  "src": "interp" if any(t[4] == "interp" for t in ts) else "measured"}
    return out


def expert_bits_json(view, a_strategy=None):
    """({"<layer>": {"<e>": K}} for experts off their layer's mode K, strategy {L<k>.exp: mode K}): conv_generic.py precedence is --expert-bits > --strategy L<k>.exp > --k-expert."""
    eb, strat = {}, {}
    for u, v in view.items():
        if v["ks"] is None: continue
        mode = collections.Counter(v["ks"]).most_common(1)[0][0]; strat[u] = mode
        odd = {str(e): k for e, k in enumerate(v["ks"]) if k != mode}
        if odd: eb[u[1:].split(".")[0]] = odd
    return eb, strat


def compare_plans(sens_j, a, shares):
    """per-layer plan (plan()) vs per-expert plan at the SAME bytes (the per-layer plan's total, or --budget-gb with --no-equal-size)."""
    pl = plan(sens_j, a)
    sens, opts, base, fixed_b = prep(sens_j, a)
    budget_b = (pl["total_gb"] * GB if a.equal_size else a.budget_gb * GB) - fixed_b
    eopts, ebits = solve_experts(opts, base, shares, budget_b)
    view = layer_view(ebits, eopts, opts, base, shares)
    by = {u: {t[0]: t for t in o} for u, o in opts.items()}
    bkl = pl["baseline_kl"]; _, base_sum = evaluate(opts, base)
    pe_bytes = sum(v["bytes"] for v in view.values()); pe_sum = sum(v["kl"] for v in view.values())
    d_lo = d_hi = 0.0
    for u, v in view.items():
        t0 = by[u][base[u]]; d = v["kl"] - t0[2]; s = max(v["unc"], t0[3]) if (v["src"] == "interp" or t0[4] == "interp") else 1.0
        d_lo += min(d / s, d * s); d_hi += max(d / s, d * s)
    eb, strat_exp = expert_bits_json(view)
    strat = {}
    if a.base_strategy: strat.update(json.load(open(a.base_strategy)))
    for u, v in view.items():
        k = US.strategy_key(u)
        if k and len(opts[u]) > 1: strat[k] = strat_exp[u] if v["ks"] is not None else ebits[u]
    mixed = sorted(int(u[1:].split(".")[0]) for u, v in view.items() if v["ks"] and len(set(v["ks"])) > 1)
    layers = {}
    for u, v in view.items():
        if v["ks"] is None: continue
        l = int(u[1:].split(".")[0]); n = collections.Counter(v["ks"])
        layers[l] = {"hist": {str(k): n[k] for k in sorted(n)}, "mean_k": sum(v["ks"]) / len(v["ks"]), "per_layer_bits": pl["bits"][u], "base_bits": base[u],
                     "kl": v["kl"], "per_layer_kl": by[u][pl["bits"][u]][2], "kl_uniform_base": by[u][base[u]][2], "gb": v["bytes"] / GB}
    return {"mass": {"kind": a.mass_kind, "floor": a.mass_floor}, "budget_gb": a.budget_gb, "equal_size": bool(a.equal_size),
            "per_layer": {"total_gb": pl["total_gb"], "expected_kl": pl["expected_kl"], "band": pl["expected_kl_band"], "kl_sum": pl["additive_plan_sum"]},
            "per_expert": {"total_gb": (pe_bytes + fixed_b) / GB, "expected_kl": (bkl + pe_sum - base_sum) if bkl is not None else None,
                           "band": [max(0.0, bkl + d_lo), bkl + d_hi] if bkl is not None else None, "kl_sum": pe_sum, "mixed_layers": mixed},
            "baseline_kl": bkl, "layers": layers, "expert_bits": eb, "strategy": strat,
            "assumption": "additive over experts and layers; expert KL(b) = route-mass share x whole-layer KL(b) (uniform bits reproduce the layer table); equal noise per bit for all experts of a layer"}


def compare_md(c):
    pl, pe = c["per_layer"], c["per_expert"]
    L = ["# Per-layer vs per-expert bit plan (same bytes)", "",
         f"mass: {c['mass']['kind']}, floor {c['mass']['floor']}; additive model, see CONV_PLAN.md section 4  ", "",
         "| plan | total GB | expected pinned KL | band |", "|---|---|---|---|",
         f"| per-layer | {pl['total_gb']:.3f} | {pl['expected_kl']:.4f} | {pl['band'][0]:.4f} .. {pl['band'][1]:.4f} |" if pl["expected_kl"] is not None else f"| per-layer | {pl['total_gb']:.3f} | (KL sum {pl['kl_sum']:.4f}) | |",
         f"| per-expert | {pe['total_gb']:.3f} | {pe['expected_kl']:.4f} | {pe['band'][0]:.4f} .. {pe['band'][1]:.4f} |" if pe["expected_kl"] is not None else f"| per-expert | {pe['total_gb']:.3f} | (KL sum {pe['kl_sum']:.4f}) | |",
         "", f"layers with mixed K: {len(pe['mixed_layers'])}; experts off their layer mode: {sum(len(v) for v in c['expert_bits'].values())}", "",
         "| layer | per-layer bits | experts K histogram | mean K | KL per-layer | KL per-expert |", "|---|---|---|---|---|---|"]
    for l, r in sorted(c["layers"].items()):
        L.append(f"| L{l} | {r['per_layer_bits']} | {r['hist']} | {r['mean_k']:.2f} | {r['per_layer_kl']:.5f} | {r['kl']:.5f} |")
    return "\n".join(L) + "\n"


# ---- validation slice: two layers, per-layer vs per-expert at identical bytes ----

def slice_variants(opts, base, shares, lo, hi):
    ids = [f"L{l}.exp" for l in range(lo, hi + 1)]
    sub = {u: opts[u] for u in ids}; by = {u: {t[0]: t for t in o} for u, o in sub.items()}
    base_b = sum(by[u][base[u]][1] for u in ids)
    bitsA = local_search(sub, greedy(sub, base_b), base_b); a_b, a_kl = evaluate(sub, bitsA)
    eopts, ebits = solve_experts(sub, base, shares, a_b)                                    # same bytes as the per-layer variant
    view = layer_view(ebits, eopts, sub, base, shares)
    b_b = sum(v["bytes"] for v in view.values()); b_kl = sum(v["kl"] for v in view.values())
    eb, strat = expert_bits_json(view)
    return {"layers": [lo, hi], "baseline_bits": {u: base[u] for u in ids}, "baseline_kl": sum(by[u][base[u]][2] for u in ids), "baseline_gb": base_b / GB,
            "A": {"bits": bitsA, "gb": a_b / GB, "kl": a_kl, "is_baseline": all(bitsA[u] == base[u] for u in ids)},
            "B": {"strategy": strat, "expert_bits": eb, "gb": b_b / GB, "kl": b_kl, "bytes_equal_A": abs(b_b - a_b) < 1.0,
                  "hist": {u: dict(collections.Counter(v["ks"])) for u, v in view.items()}},
            "predicted_gain": a_kl - b_kl}


def rank_slices(opts, base, shares, width=2):
    ls = sorted(l for l in shares if f"L{l}.exp" in opts); out = []
    for l in ls:
        if all(l + i in shares and f"L{l + i}.exp" in opts for i in range(width)):
            out.append(slice_variants(opts, base, shares, l, l + width - 1))
    return sorted(out, key=lambda r: -r["predicted_gain"])


def slice_commands(r, a):
    lo, hi = r["layers"]; d = a.slice_out; tag = f"{lo}_{hi}"
    ev = (f"{a.env} SWAP_KEEP='{a.keep_regex}' {a.eval_launch} {a.py} {a.eval_stream} student {a.eval_data}.safetensors --cache {a.eval_cache} --rows 16 "
          "--swap '{lo}-{hi}:{ck}' --pin-route --id '{id}' --domains {dom}")
    conv = (f"{a.conv_launch} {a.py} {a.conv} {a.src} {{out}} --cal {a.cal} --rows 128 --cols 2048 --k-attn 5 --k-mlp 5 --k-expert 3 --head-bits 6 --fp-prefix "
            f"--expert-mode routed --capture core --dtype bfloat16 --hessian-weight gate --start {lo} --end {hi + 1} --strategy {{strat}} {{eb}}".strip())
    jobs = []
    if not r["A"]["is_baseline"]:
        jobs.append({"id": f"SLICE{tag}_A_perlayer_build", "heavy": True, "cmd": conv.format(out=f"{d}/A_{tag}", strat=f"{d}/A_{tag}.strategy.json", eb="")})
    jobs.append({"id": f"SLICE{tag}_B_perexpert_build", "heavy": True, "cmd": conv.format(out=f"{d}/B_{tag}", strat=f"{d}/B_{tag}.strategy.json", eb=f"--expert-bits {d}/B_{tag}.expert_bits.json")})
    ckA = a.old_pack if r["A"]["is_baseline"] else f"{d}/A_{tag}"
    jobs.append({"id": f"SLICE{tag}_A", "heavy": True, "cmd": ev.format(lo=lo, hi=hi, ck=ckA, id=f"SLICE{tag}_A_perlayer", dom=a.eval_domains)})
    jobs.append({"id": f"SLICE{tag}_B", "heavy": True, "cmd": ev.format(lo=lo, hi=hi, ck=f"{d}/B_{tag}", id=f"SLICE{tag}_B_perexpert", dom=a.eval_domains)})
    if r["A"]["is_baseline"]:                                  # optional control: the same recipe rebuilt at uniform bits measures the rebuild noise (A from the shipped pack vs a fresh slice)
        jobs.insert(1, {"id": f"SLICE{tag}_A0_rebuild_build", "heavy": True, "optional": True,
                        "cmd": conv.format(out=f"{d}/A0_{tag}", strat=f"{d}/A0_{tag}.strategy.json", eb="")})
        jobs.append({"id": f"SLICE{tag}_A0", "heavy": True, "optional": True, "cmd": ev.format(lo=lo, hi=hi, ck=f"{d}/A0_{tag}", id=f"SLICE{tag}_A0_rebuild", dom=a.eval_domains)})
    return jobs


def slice_md(r, jobs, top):
    lo, hi = r["layers"]; A, B = r["A"], r["B"]
    L = [f"# Validation slice L{lo}-{hi}: per-layer vs per-expert, same bytes", "",
         f"| variant | bits | GB (experts of the slice) | predicted slice KL (swap, pinned) |", "|---|---|---|---|",
         f"| baseline pack | {r['baseline_bits']} | {r['baseline_gb']:.4f} | {r['baseline_kl']:.5f} |",
         f"| A per-layer | {A['bits']}{' (= baseline: reuse the shipped pack)' if A['is_baseline'] else ''} | {A['gb']:.4f} | {A['kl']:.5f} |",
         f"| B per-expert | K histogram {B['hist']} | {B['gb']:.4f} | {B['kl']:.5f} |", "",
         f"bytes equal A/B: {B['bytes_equal_A']}; predicted gain A-B = {r['predicted_gain']:.5f} ({100 * r['predicted_gain'] / max(A['kl'], 1e-12):.0f} % of A)", "",
         "Decision rule: B wins if mean KL(B) < KL(A) with the PAIRED per-row difference CI95 below 0 (same 16 rows, same pinned routes); the model is falsified if KL(B) >= KL(A).", "",
         "Top slices by predicted gain: " + ", ".join(f"L{t['layers'][0]}-{t['layers'][1]} ({t['predicted_gain']:.5f})" for t in top), "", "## Jobs (GPU, in order)"]
    for j in jobs: L += [f"- `{j['id']}`{' (optional)' if j.get('optional') else ''}: `{j['cmd']}`"]
    return "\n".join(L) + "\n"


def table(p, a):
    L = [f"# Bit plan, budget {p['budget_gb']} GB", "",
         f"total {p['total_gb']:.2f} GB (baseline {p['baseline_gb']:.2f} GB, fixed overhead {p['fixed_gb']:.2f} GB incl. MTP / embeddings / head)  ",
         ]
    if p["expected_kl"] is not None:
        lo, hi = p["expected_kl_band"]
        L.append(f"expected KL {p['expected_kl']:.4f} (band {lo:.4f} .. {hi:.4f}) vs baseline {p['baseline_kl']:.4f}; additive sum of unit KLs at baseline = {p['additive_baseline_sum']:.4f} "
                 f"({100 * p['additive_baseline_sum'] / p['baseline_kl']:.0f} % of the measured baseline)  ")
    L.append(f"greedy KL sum {p['greedy_kl_sum']:.4f}, after pair swaps {p['additive_plan_sum']:.4f}, exact DP {p['exact_kl_sum']:.4f}" if p["exact_kl_sum"] is not None else "")
    L += ["", "| unit | bits (base -> plan) | GB | KL contribution | KL base | source |", "|---|---|---|---|---|---|"]
    const = [r for r in p["rows"] if not r.get("choice")]
    for r in p["rows"]:
        if not r.get("choice"): continue
        L.append(f"| {r['unit']} | {r['base_bits']} -> {r['bits']}{' *' if r['changed'] else ''} | {r['gb']:.2f} | {r['kl']:.5f} | {r['base_kl']:.5f} | {r['src']}" + (f" (x{r['unc']:.2f})" if r["src"] == "interp" else "") + " |")
    L.append(f"| {len(const)} fixed units (no alternative width: attention / shared / head...) | as base | {sum(r['gb'] for r in const):.2f} | {sum(r['kl'] for r in const):.5f} | {sum(r['base_kl'] for r in const):.5f} | |")
    L += ["", f"changed units: {sum(r['changed'] for r in p['rows'])}; changed blocks: {p['changed_layers']}", "", "Incremental rebuild:", "```"] + p["cmds"] + ["```"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sens"); ap.add_argument("--budget-gb", type=float, required=True); ap.add_argument("--baseline", help="json {unit or strategy key: bits} (current pack)")
    ap.add_argument("--baseline-kl", type=float); ap.add_argument("--fixed-gb", type=float); ap.add_argument("--bits", help="allowed widths, e.g. 2,3")
    ap.add_argument("--pessimism", type=float, default=0.0, help="interpolated KL is multiplied by unc**pessimism (0 = plain)"); ap.add_argument("--base-strategy", help="strategy json merged under the plan keys (keeps 'native' etc.)")
    ap.add_argument("-o", default="plan"); ap.add_argument("--merge-gap", type=int, default=0)
    ap.add_argument("--conv", default="tools/conv_generic.py"); ap.add_argument("--cal", default="$CAL"); ap.add_argument("--work", default="$WORK")
    ap.add_argument("--old-pack", default="$OLD_PACK"); ap.add_argument("--conv-extra", default="", help="rest of the conv line (--k-attn, --expert-mode, ...)")
    ap.set_defaults(equal_size=True)
    ap.add_argument("--mass-dir", help="route-mass dir (L<k>.json {count, gate_sum} per expert, conv_generic --route-mass-dir): also write the per-expert plan and the comparison")
    ap.add_argument("--mass-kind", default="gate", choices=("count", "gate", "gate2")); ap.add_argument("--mass-floor", type=float, default=0.1, help="share of the layer KL spread evenly over experts")
    ap.add_argument("--no-equal-size", dest="equal_size", action="store_false", help="per-expert plan gets --budget-gb instead of the bytes of the per-layer plan")
    ap.add_argument("--slice", help="'auto' (best predicted gain among slices where the per-layer plan keeps the shipped bits), 'auto-any' or 'LO-HI': two-layer validation experiment (per-layer vs per-expert at the same bytes) instead of the whole-model plan; needs --mass-dir")
    ap.add_argument("--slice-out", default="plan_slice", help="directory for the slice strategy / expert-bits files and the build outputs named in the job commands"); ap.add_argument("--py", default="python"); ap.add_argument("--src", default="$MODEL")
    ap.add_argument("--env", default="PYTHONPATH=$PYSITE MAC_HEAVY_PRIO=1"); ap.add_argument("--conv-launch", default="$MAC_HEAVY $MODEL"); ap.add_argument("--eval-launch", default="$MAC_HEAVY $MODEL")
    ap.add_argument("--eval-stream", default="$WT_EVAL/tools/eval_stream.py"); ap.add_argument("--eval-data", default="$TEST38"); ap.add_argument("--eval-cache", default="$TEST38_CACHE")
    ap.add_argument("--eval-domains", default="$TEST38.rows.json"); ap.add_argument("--keep-regex", default=r"\.experts\.[0-9]+\.")
    a = ap.parse_args()
    a.strategy_path = a.o + ".strategy.json"
    sj = json.load(open(a.sens))
    if a.slice:
        if not a.mass_dir: raise SystemExit("--slice needs --mass-dir")
        shares = load_mass(a.mass_dir, a.mass_kind, a.mass_floor)
        _, opts, base, _ = prep(sj, a)
        top = rank_slices(opts, base, shares)
        if a.slice == "auto": r = next((t for t in top if t["A"]["is_baseline"]), top[0])         # prefer a slice whose per-layer plan IS the shipped bits: variant A = the shipped pack, one rebuild less
        elif a.slice == "auto-any": r = top[0]
        else:
            lo, hi = (int(x) for x in a.slice.split("-")); r = slice_variants(opts, base, shares, lo, hi)
        lo, hi = r["layers"]; tag = f"{lo}_{hi}"; a.slice_out = os.path.abspath(a.slice_out); jobs = slice_commands(r, a)
        d = a.slice_out; os.makedirs(d, exist_ok=True)
        json.dump({**r, "jobs": jobs, "top": [{"layers": t["layers"], "gain": t["predicted_gain"]} for t in top[:8]]}, open(f"{a.o}.slice_{tag}.json", "w"), indent=1)
        json.dump(r["B"]["expert_bits"], open(f"{d}/B_{tag}.expert_bits.json", "w")); json.dump(r["B"]["strategy"], open(f"{d}/B_{tag}.strategy.json", "w"), indent=1)
        json.dump({US.strategy_key(u): b for u, b in r["A"]["bits"].items()}, open(f"{d}/A_{tag}.strategy.json", "w"), indent=1)     # per-layer variant (only built when it differs from the shipped bits)
        json.dump({US.strategy_key(u): b for u, b in r["baseline_bits"].items()}, open(f"{d}/A0_{tag}.strategy.json", "w"), indent=1)  # the shipped bits rebuilt (control)
        open(f"{a.o}.slice_{tag}.md", "w").write(slice_md(r, jobs, top[:5]))
        print(f"slice L{lo}-{hi}: A (per-layer) KL {r['A']['kl']:.5f} {r['A']['gb']:.4f} GB, B (per-expert) KL {r['B']['kl']:.5f} {r['B']['gb']:.4f} GB, bytes equal {r['B']['bytes_equal_A']} -> {a.o}.slice_{tag}.md")
        return
    p = plan(sj, a)
    p["cmds"] = conv_cmds(p["changed_layers"], a)
    json.dump(p["strategy"], open(a.strategy_path, "w"), indent=1)
    json.dump(p, open(a.o + ".json", "w"), indent=1)
    open(a.o + ".md", "w").write(table(p, a))
    print(f"{p['total_gb']:.2f} GB, expected KL {p['expected_kl']}, changed blocks {p['changed_layers']} -> {a.o}.json/.md/.strategy.json")
    if a.mass_dir:
        c = compare_plans(sj, a, load_mass(a.mass_dir, a.mass_kind, a.mass_floor))
        json.dump(c["expert_bits"], open(a.o + ".expert_bits.json", "w")); json.dump(c["strategy"], open(a.o + ".pe.strategy.json", "w"), indent=1)
        json.dump(c, open(a.o + ".compare.json", "w"), indent=1); open(a.o + ".compare.md", "w").write(compare_md(c))
        print(f"per-layer {c['per_layer']['total_gb']:.3f} GB KL {c['per_layer']['expected_kl']}; per-expert {c['per_expert']['total_gb']:.3f} GB KL {c['per_expert']['expected_kl']} "
              f"-> {a.o}.compare.md/.expert_bits.json/.pe.strategy.json")


if __name__ == "__main__": main()
