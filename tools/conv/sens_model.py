"""Sensitivity table of the bit planner: measured swap groups -> per-unit KL at every candidate bit width (measured or interpolated).

Measurement = one GROUP: a set of units swapped to the candidate pack (pinned routing, KL against the reference) -> one KL for the whole group.
  group = {"id", "units": [uid...], "bits": {uid: b}, "kl": float, "top1": float}
Model (only used where nothing was measured; documented in docs/CONV_PLAN.md):
    kl(unit of class c at layer l with b bits) = A_c * (l + 1)^g * exp(-lam * (b - 3))   (x_l = ln(l + 1))
  g (depth exponent) and lam (bits factor, KL falls by e^lam per added bit; prior ln 3 ~ MSE falls ~4x, KL a bit less) are shared by all classes, A_c is
  per class. Fitted on log(group KL) = log(sum of the model over the group's units) with a ridge on lam (strong by default: no layer is measured at two widths yet, so lam is prior-dominated) (the data of the early 2-bit and mid 3-bit
  layers alone cannot separate depth from bits). Then every measured group is calibrated: its units are scaled so that their sum equals the measurement
  (their split follows the model), and the same local factor is applied to the other bit widths of those units.
Each entry has src = measured | interp and unc = multiplicative 1-sigma factor (1.0 for measured; interp: fit residual, distance to the nearest measured
bit width of the class and to the nearest measured layer).
"""
import math


def depth(layer, lo, hi):
    if layer is None: return 0.0                       # layerless unit (head)
    return math.log1p(layer)                           # power law in (layer + 1): kl ~ (l + 1)^g


def _model(g, lam, x, b):
    return math.exp(g * x - lam * (b - 3.0))


def fit(groups, units, lam0=math.log(3.0), ridge=20.0):
    """-> {g, lam, A: {cls: A}, sigma, n}. units = catalog {uid: {layer, cls}}."""
    layers = [u["layer"] for u in units.values() if u.get("layer") is not None]
    lo, hi = min(layers), max(layers)
    X = {k: depth(u.get("layer"), lo, hi) for k, u in units.items()}
    use = [g_ for g_ in groups if g_["kl"] > 0 and all(k in X for k in g_["units"])]
    if not use: raise ValueError("no usable measurement group")
    classes = sorted({units[k]["cls"] for g_ in use for k in g_["units"]})

    def groupcls(g_):
        cs = {units[k]["cls"] for k in g_["units"]}
        return cs.pop() if len(cs) == 1 else None

    def score(g, lam):
        res, byc = [], {}
        for g_ in use:
            s = sum(_model(g, lam, X[k], g_["bits"][k]) for k in g_["units"])
            byc.setdefault(groupcls(g_) or "mixed", []).append(math.log(g_["kl"]) - math.log(s))
        A, sse = {}, 0.0
        for c, rs in byc.items():
            m = sum(rs) / len(rs); A[c] = math.exp(m); sse += sum((r - m) ** 2 for r in rs)
        return sse + ridge * (lam - lam0) ** 2, A, sse
    best = None
    gs = [i * 0.05 for i in range(-20, 81)]; ls = [i * 0.05 for i in range(2, 61)]
    for g in gs:
        for lam in ls:
            s, A, sse = score(g, lam)
            if best is None or s < best[0]: best = (s, g, lam, A, sse)
    _, g, lam, A, sse = best
    nparam = 2 + len(A)
    dof = max(1, len(use) - nparam)
    sigma = math.sqrt(sse / dof) if len(use) > nparam else math.sqrt(sse / max(1, len(use))) + 0.3        # under-determined: add a floor
    return {"g": g, "lam": lam, "A": A, "sigma": max(sigma, 0.1), "n": len(use), "lam_prior": lam0, "depth_range": [lo, hi]}


def fill(groups, units, bits_by_class, fitres=None, **fitkw):
    full = [g_ for g_ in groups if g_.get("full")]                       # measured whole-pack KL: calibrates the interpolated part (kappa), not used as a unit group
    groups = [g_ for g_ in groups if not g_.get("full")]
    out, F = _fill(groups, units, bits_by_class, fitres, **fitkw)
    if full:
        g_ = full[-1]; M = I = 0.0
        for u, b in g_["bits"].items():
            e = out.get(u, {}).get(str(b))
            if e: (M, I) = (M + e["kl"], I) if (e["src"] == "measured" or e.get("local")) else (M, I + e["kl"])
        if I > 0 and g_["kl"] > M:
            kappa = (g_["kl"] - M) / I
            for row in out.values():
                for e in row.values():
                    if e["src"] == "interp" and not e.get("local"): e["kl"] *= kappa; e["top1"] = 1.0 - (1.0 - e["top1"]) * kappa
            F["kappa"] = kappa; F["kappa_note"] = f"interp entries scaled so that the additive sum at the baseline bits equals the measured full pack ({g_['id']}: {g_['kl']:.4f})"
    return out, F


def _fill(groups, units, bits_by_class, fitres=None, **fitkw):
    """-> {uid: {str(b): {kl, top1, src, unc}}} for every unit and every candidate b of its class (bits_by_class {cls: [b...]}). Bytes are added by the caller."""
    F = fitres or fit(groups, units, **fitkw)
    lo, hi = F["depth_range"]; g, lam, sig = F["g"], F["lam"], F["sigma"]
    # top-1 drop per unit of KL (global ratio from the measured groups)
    dk = sum(max(0.0, 1.0 - gr["top1"]) for gr in groups if "top1" in gr); sk = sum(gr["kl"] for gr in groups if "top1" in gr)
    c_top1 = dk / sk if sk > 0 else 0.0
    meas_bits, meas_layers, factor, shares = {}, {}, {}, {}
    for gr in groups:
        s = {k: _model(g, lam, depth(units[k].get("layer"), lo, hi), gr["bits"][k]) * F["A"].get(units[k]["cls"], F["A"].get("mixed", 1.0)) for k in gr["units"]}
        tot = sum(s.values()); r = gr["kl"] / tot if tot > 0 else 1.0
        for k in gr["units"]:
            factor.setdefault(k, []).append(r)
            shares.setdefault((k, gr["bits"][k]), []).append((s[k] / tot, gr))
            meas_bits.setdefault(units[k]["cls"], set()).add(gr["bits"][k]); meas_layers.setdefault(units[k]["cls"], set()).add(units[k]["layer"])
    out = {}
    for uid, u in units.items():
        if u.get("layer") is None and uid not in factor: continue          # the head is only filled when measured
        cls = u["cls"]
        if cls not in F["A"] and "mixed" not in F["A"]: continue
        A = F["A"].get(cls, F["A"].get("mixed", 1.0))
        r = math.exp(sum(math.log(x) for x in factor[uid]) / len(factor[uid])) if uid in factor else 1.0
        out[uid] = {}
        mk = {}                                                                     # measured entries of this unit: {bits: (kl, top1 drop)}
        for (u_, b_), sh in shares.items():
            if u_ == uid:
                mk[b_] = (sum(s_ * gr["kl"] for s_, gr in sh) / len(sh), sum(s_ * max(0.0, 1 - gr.get("top1", 1.0)) for s_, gr in sh) / len(sh))
        for b in bits_by_class.get(cls, []):
            x = depth(u.get("layer"), lo, hi)
            dbits = min(abs(b - mb) for mb in meas_bits.get(cls, {b})) if meas_bits.get(cls) else 3
            dl = min((abs(u["layer"] - ml) for ml in meas_layers.get(cls, []) if ml is not None), default=0) / max(1.0, hi - lo) if u.get("layer") is not None else 0
            unc = math.exp(math.sqrt(sig ** 2 + (0.3 * dbits) ** 2 + (0.5 * dl) ** 2))
            if b in mk:
                out[uid][str(b)] = {"kl": mk[b][0], "top1": 1.0 - mk[b][1], "src": "measured", "unc": 1.0}
            elif mk:                                                                # same unit measured at another width: scale by the model's bits factor
                bm = min(mk, key=lambda t: abs(t - b)); f = math.exp(-lam * (b - bm))
                out[uid][str(b)] = {"kl": mk[bm][0] * f, "top1": 1.0 - mk[bm][1] * f, "src": "interp", "unc": round(math.exp(math.sqrt(0.3 ** 2 * (b - bm) ** 2 + 0.2 ** 2)), 3), "local": True}
            else:
                kl = A * _model(g, lam, x, b) * r
                out[uid][str(b)] = {"kl": kl, "top1": 1.0 - c_top1 * kl, "src": "interp", "unc": round(unc, 3)}
    return out, F
