#!/usr/bin/env python3
"""Model-agnostic input of the bit planner (docs/CONV_PLAN.md section 5): units catalog built from ANY HF-style config.json (MoE or dense).

  model_catalog.py catalog CONFIG.json -o units.json [--attn-bits 4 --shared-bits 4 --dense-bits 3 ...]
  model_catalog.py check   CONFIG.json MODEL_DIR            (adapter vs the real safetensors headers: params per unit must be equal)
  model_catalog.py synth   units.json -o sens.json --mass-dir DIR [--seed 0]    (synthetic sens + route-mass census for CPU proofs)

Nothing here looks at the model name or architecture string: layer count, expert count, shapes and the MoE layout come from config keys
(aliases listed in KEYS). Units match the sens_sweep.py `units` output (so jobs/collect/plan_bits work unchanged) plus the fields below.

Catalog schema (json, "schema": "kyojin.plan_bits.catalog/1"):
  model:   {num_layers, hidden, n_experts, moe_layers[], dense_layers[], shared, tie_embeddings, source_keys{...}}
  units:   {"L<k>.<cls>": {layer, cls, params, ntensors, per_bit, const,                      # bytes(b) = const + per_bit * b
                           n_experts, expert_params}}                                           # only cls=exp: params = n_experts * expert_params
           cls: exp (routed experts of a MoE layer), shared (shared experts), attn, dense (MLP of a non-MoE layer)
  fixed_bytes / fixed_gb: embeddings, head, norms, routers (fp16) + the classes held at a fixed width (attn_bits, shared_bits)
  choice_classes: classes the planner may re-width ({"exp": [2,3,4], "dense": [2,3,4]})
  baseline_bits: {"L<k>.<cls>": bits} of the current pack (uniform per class unless given)
Per-expert mass is NOT in the catalog: it is a census (one L<k>.json {layer, count[E], gate_sum[E]} per MoE layer, conv_generic --route-mass-dir), read by plan_bits.load_mass.
Group measurements (sens_sweep collect / sens_model.fill): {"id", "units": [uid..], "bits": {uid: b}, "kl": float, "top1": float}.
"""
import argparse, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unit_sizes as US
import sens_model as SM

SCHEMA = "kyojin.plan_bits.catalog/1"
GB = 1e9
# config key aliases, first present wins (HF configs of Qwen2/3-MoE, Mixtral, DeepSeek, ERNIE-MoE, Llama/Qwen dense...)
KEYS = {
    "layers": ("num_hidden_layers", "n_layer", "num_layers"),
    "hidden": ("hidden_size", "n_embd", "d_model"),
    "heads": ("num_attention_heads", "n_head"),
    "kv_heads": ("num_key_value_heads", "num_kv_heads"),
    "head_dim": ("head_dim",),
    "inter": ("intermediate_size", "ffn_hidden_size"),
    "moe_inter": ("moe_intermediate_size", "expert_intermediate_size"),
    "experts": ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"),
    "shared_n": ("n_shared_experts", "moe_num_shared_experts", "num_shared_experts"),
    "shared_inter": ("shared_expert_intermediate_size",),
    "vocab": ("vocab_size",),
    "tie": ("tie_word_embeddings",),
    "first_dense": ("first_k_dense_replace", "moe_layer_start_index"),
    "last_moe": ("moe_layer_end_index",),
    "interval": ("decoder_sparse_step", "moe_layer_interval", "moe_every_n_layers"),
    "mlp_only": ("mlp_only_layers",),
}


def _get(cfg, key, default=None):
    for k in KEYS[key]:
        if k in cfg and cfg[k] is not None: return cfg[k], k
    return default, None


def _scalar(v):
    """some configs give a per-modality list (ERNIE-VL: [text, vision]); the text/first entry is the one planned."""
    if isinstance(v, (list, tuple)): return max((int(x) for x in v if x), default=0)
    return int(v)


def moe_layout(cfg):
    """(moe_layers, dense_layers) from the config; rule = the union of the HF conventions, driven by the keys present."""
    L = int(_get(cfg, "layers")[0]); E = _scalar(_get(cfg, "experts", 0)[0] or 0)
    if E <= 0: return [], list(range(L))
    start = int(_get(cfg, "first_dense", 0)[0] or 0)
    end, _ = _get(cfg, "last_moe"); end = L - 1 if end is None or int(end) < 0 else int(end)
    step, kstep = _get(cfg, "interval"); step = int(step or 1)
    only = set(_get(cfg, "mlp_only", [])[0] or [])
    moe = []
    for l in range(L):
        if l < start or l > end or l in only: continue
        if step > 1 and (l + 1) % step != 0: continue                   # decoder_sparse_step / moe_layer_interval: every step-th layer
        moe.append(l)
    return moe, [l for l in range(L) if l not in set(moe)]


def catalog_from_config(cfg, attn_bits=4, shared_bits=4, choice_bits=(2, 3, 4), dense_bits=None, exp_bits=3, fp_bytes=2):
    """units catalog dict from a config.json dict (see the module doc)."""
    cfg = dict(cfg)
    if isinstance(cfg.get("text_config"), dict): cfg = {**cfg, **cfg["text_config"]}
    if cfg.get("kv_lora_rank") or cfg.get("q_lora_rank"):
        raise SystemExit("MLA attention (kv_lora_rank): attention is outside the planned classes here; use shapes from the safetensors headers (sens_sweep.py units)")
    L, _ = _get(cfg, "layers"); h, _ = _get(cfg, "hidden")
    if L is None or h is None: raise SystemExit("config needs num_hidden_layers and hidden_size")
    L, h = int(L), int(h)
    nh = int(_get(cfg, "heads", 0)[0] or 0); nkv = int(_get(cfg, "kv_heads", nh)[0] or nh); hd = int(_get(cfg, "head_dim", (h // nh) if nh else 0)[0] or 0)
    inter = int(_get(cfg, "inter", 0)[0] or 0); E = _scalar(_get(cfg, "experts", 0)[0] or 0)
    mi = int(_get(cfg, "moe_inter", inter)[0] or 0)
    sn = _scalar(_get(cfg, "shared_n", 0)[0] or 0); si_total = _get(cfg, "shared_inter")[0]
    moe, dense = moe_layout(cfg)
    units, T = {}, lambda r, c: (r + c) * 2.0                                  # su/sv fp16 vectors per tensor

    def add(uid, layer, cls, shapes, **extra):
        p = sum(r * c for r, c in shapes)
        units[uid] = {"layer": layer, "cls": cls, "params": p, "ntensors": len(shapes), "per_bit": p / 8.0, "const": sum(T(r, c) for r, c in shapes), **extra}

    for l in range(L):
        if nh:
            q, kv = nh * hd, nkv * hd
            add(f"L{l}.attn", l, "attn", [(q, h), (kv, h), (kv, h), (h, q)])
        if l in moe:
            add(f"L{l}.exp", l, "exp", [(mi, h), (mi, h), (h, mi)] * E, n_experts=E, expert_params=3 * mi * h)
            si = int(si_total) if si_total else mi * sn
            if si and (sn or si_total): add(f"L{l}.shared", l, "shared", [(si, h), (si, h), (h, si)])
        elif inter:
            add(f"L{l}.dense", l, "dense", [(inter, h), (inter, h), (h, inter)])
    V = int(_get(cfg, "vocab", 0)[0] or 0); tie = bool(_get(cfg, "tie", False)[0])
    fixed = (V * h * (1 if tie else 2) + 2 * h * L + len(moe) * E * h + h) * fp_bytes        # embeddings, head, norms, routers stay fp16
    cb = list(choice_bits)
    choice = {c: cb for c in ("exp", "dense") if any(u["cls"] == c for u in units.values())}
    base = {}
    for uid, u in units.items():
        base[uid] = {"exp": exp_bits, "dense": dense_bits or exp_bits, "attn": attn_bits, "shared": shared_bits}[u["cls"]]
    fixed_units = sum(US.unit_bytes(u, base[k]) for k, u in units.items() if u["cls"] in ("attn", "shared"))
    return {"schema": SCHEMA,
            "model": {"num_layers": L, "hidden": h, "n_experts": E, "moe_layers": moe, "dense_layers": dense, "shared": sn or (1 if si_total else 0),
                      "tie_embeddings": tie, "heads": nh, "kv_heads": nkv, "head_dim": hd, "inter": inter, "moe_inter": mi if E else 0},
            "units": units, "patterns": [list(p) for p in US.CLASS_PATTERNS], "choice_classes": choice, "baseline_bits": base,
            "fixed_bytes": fixed + fixed_units, "fixed_gb": (fixed + fixed_units) / GB}


def load_config(path):
    p = os.path.join(path, "config.json") if os.path.isdir(path) else path
    return json.load(open(p))


def total_gb(cat, bits):
    return (cat["fixed_bytes"] + sum(US.unit_bytes(u, bits[k]) for k, u in cat["units"].items() if k in bits and u["cls"] in cat["choice_classes"])) / GB


# ---------------------------------------------------------------- synthetic inputs (CPU proofs without a real KL sweep)
def truth_kl(l, nl, cls, b, scale, g=1.0, lam=math.log(3), a=2e-3):
    """hidden ground truth of the synthetic study: KL grows with depth, falls ~3x per bit, scales with the unit's size share."""
    return a * scale * (l + 1) ** g * math.exp(-lam * (b - 3)) * (1.4 if cls == "dense" else 1.0)


def synth_sens(cat, seed=0, group=2, noise=0.1, measured_bits=(2, 3), baseline_kl=0.08):
    """sens.json-shaped dict: synthetic group measurements (every other layer pair, widths 2/3) -> sens_model.fill (measured + interpolated entries)."""
    rng = random.Random(seed); units = {k: u for k, u in cat["units"].items() if u["cls"] in cat["choice_classes"]}
    mean_p = {c: sum(u["params"] for u in units.values() if u["cls"] == c) / max(1, sum(1 for u in units.values() if u["cls"] == c)) for c in cat["choice_classes"]}
    wobble = {k: math.exp(rng.gauss(0, noise)) for k in units}
    NL = cat["model"]["num_layers"]
    def t(k, b): u = units[k]; return truth_kl(u["layer"], NL, u["cls"], b, u["params"] / mean_p[u["cls"]] * wobble[k])
    groups = []
    for c in cat["choice_classes"]:
        ids = sorted((u["layer"], k) for k, u in units.items() if u["cls"] == c)
        chunks = [ids[i:i + group] for i in range(0, len(ids), group)]
        for ci, ch in enumerate(chunks):
            if ci % 2 == 0 or len(chunks) <= 2:                               # half of the groups measured, one width each (alternating): the rest is interpolated
                b = measured_bits[(ci // 2) % len(measured_bits)]; us = [k for _, k in ch]
                groups.append({"id": f"S_{c}_{ch[0][0]}_b{b}", "units": us, "bits": {k: b for k in us}, "kl": sum(t(k, b) for k in us), "top1": 0.99})
    table, F = SM.fill(groups, units, cat["choice_classes"], ridge=0.01)
    for uid, row in table.items():
        for b, e in row.items(): e["bytes"] = US.unit_bytes(units[uid], int(b))
    full = sum(t(k, cat["baseline_bits"][k]) for k in units)
    sj = {"sens": table, "groups": groups, "fit": F, "baseline": {"kl": baseline_kl}, "fixed_gb": cat["fixed_gb"], "bits_by_class": cat["choice_classes"]}
    sj["truth"] = {k: {str(b): t(k, b) for b in cat["choice_classes"][units[k]["cls"]]} for k in units}      # kept for the proof tests only
    return sj


def synth_mass(cat, out_dir, seed=0, skew=1.1, tokens=100000):
    """route-mass census (one L<k>.json per MoE layer) with a Zipf-like hot/cold split of the experts, a different permutation per layer."""
    rng = random.Random(seed); E = cat["model"]["n_experts"]; os.makedirs(out_dir, exist_ok=True)
    for l in cat["model"]["moe_layers"]:
        w = [(i + 1) ** -skew * math.exp(rng.gauss(0, 0.2)) for i in range(E)]; rng.shuffle(w); s = sum(w)
        c = [int(tokens * x / s) + 1 for x in w]
        json.dump({"layer": l, "tokens": tokens, "count": c, "gate_sum": [x * 0.1 for x in c]}, open(os.path.join(out_dir, f"L{l}.json"), "w"))


# ---------------------------------------------------------------- check against real headers
def check_against_shapes(cat, model_dir):
    """params per unit of the adapter vs the safetensors headers of a real (or tiny random) checkpoint -> list of mismatches."""
    real = US.build_units(US.read_shapes(model_dir)); bad = []
    for k, u in cat["units"].items():
        r = real.get(k)
        if r is None or r["params"] != u["params"]: bad.append((k, u["params"], None if r is None else r["params"]))
    bad += [(k, None, r["params"]) for k, r in real.items() if k not in cat["units"] and k != "head"]
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("catalog"); p.add_argument("config"); p.add_argument("-o", default="units.json")
    for k, d in (("attn-bits", 4), ("shared-bits", 4), ("exp-bits", 3)): p.add_argument(f"--{k}", type=int, default=d)
    p.add_argument("--dense-bits", type=int); p.add_argument("--bits", default="2,3,4", help="candidate widths of the choice classes")
    p = sp.add_parser("check"); p.add_argument("config"); p.add_argument("model_dir"); p.add_argument("--attn-bits", type=int, default=4)
    p = sp.add_parser("synth"); p.add_argument("units"); p.add_argument("-o", default="sens.json"); p.add_argument("--mass-dir"); p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "catalog":
        cat = catalog_from_config(load_config(a.config), a.attn_bits, a.shared_bits, [int(x) for x in a.bits.split(",")], a.dense_bits, a.exp_bits)
        json.dump(cat, open(a.o, "w"), indent=1); m = cat["model"]
        print(f"{len(cat['units'])} units, {len(m['moe_layers'])} MoE layers x {m['n_experts']} experts, {len(m['dense_layers'])} dense layers, fixed {cat['fixed_gb']:.3f} GB -> {a.o}")
    elif a.cmd == "check":
        cat = catalog_from_config(load_config(a.config), a.attn_bits); bad = check_against_shapes(cat, a.model_dir)
        print("OK: every unit matches the headers" if not bad else f"MISMATCH {bad[:5]}"); sys.exit(1 if bad else 0)
    else:
        cat = json.load(open(a.units)); sj = synth_sens(cat, a.seed); json.dump(sj, open(a.o, "w"), indent=1)
        if a.mass_dir: synth_mass(cat, a.mass_dir, a.seed)
        print(f"synthetic sens for {len(sj['sens'])} units -> {a.o}")


if __name__ == "__main__": main()
