#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Dry run of conv_generic --reuse-experts-from: per layer, how many routed experts keep the K stored in OLD_PACK (copied) and how many change (quantised).

usage: reuse_report.py PLAN_EXPERT_BITS OLD_PACK [--expert-pattern RE] [--strategy FILE] [--k-expert 3] [--block-min 16] [--viterbi-share 0.92]

The target K of expert e of layer L is the one conv_generic uses: --expert-bits table (layer entry over '*'), else strategy L<L>.exp, else
split_bits(--k-expert, e + L). An expert is reused only when every one of its matrices has that K in the old pack (K = trellis last dim / 16).
Reads safetensors headers only. Saved time per layer = block minutes x Viterbi share x reused fraction."""
import argparse, json, math, os, re, struct, sys
from collections import defaultdict

# Any layout: `<prefix>layers.<L>.<...>.experts.<E>.<leaf>.trellis` (ERNIE `mlp.experts.E.up_proj`, Qwen-MoE `mlp.experts.E.gate_proj`, Mixtral `block_sparse_moe.experts.E.w1`,
# any `model.language_model.` / `model.` prefix). Other naming: --expert-pattern with groups (full key sans suffix, layer, expert).
PAT = re.compile(r"^(.*?\blayers\.(\d+)\..*?\.experts\.(\d+)\..+?)\.trellis$")


def split_bits(bits, i):
    lo = int(math.floor(bits + 1e-9))
    f = max(bits - lo, 0.0)
    return lo + (1 if math.floor((i + 1) * f + 1e-9) > math.floor(i * f + 1e-9) else 0)


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def old_pack_ks(pack, pat=PAT):
    """{(layer, expert): {tensor key: K}} from the trellis shapes of the pack."""
    ip = f"{pack}/model.safetensors.index.json"
    files = sorted(set(json.load(open(ip))["weight_map"].values())) if os.path.exists(ip) else ["model.safetensors"]
    out = defaultdict(dict)
    for f in files:
        for k, v in header(f"{pack}/{f}").items():
            m = pat.match(k)
            if m:
                out[(int(m.group(2)), int(m.group(3)))][m.group(1)] = v["shape"][-1] // 16
    return out


def targets(table, strategy, k_expert, li, e, keys):
    t = {**table.get("*", {}), **table.get(str(li), {})}
    dflt = t[e] if e in t else strategy.get(f"L{li}.exp", split_bits(k_expert, e + li))
    return {k: int(strategy.get(k, dflt)) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan"); ap.add_argument("pack")
    ap.add_argument("--strategy", default=None); ap.add_argument("--k-expert", type=float, default=3)
    ap.add_argument("--block-min", type=float, default=16.0); ap.add_argument("--viterbi-share", type=float, default=0.92)
    ap.add_argument("--expert-pattern", default=None, help="regex over '<tensor>.trellis' with 3 groups: tensor key without suffix, layer, expert (default: any <...>layers.L.<...>.experts.E.<leaf>)")
    a = ap.parse_args()
    table = {lay: {int(e): int(k) for e, k in m.items()} for lay, m in json.load(open(a.plan)).items()}
    strat = json.load(open(a.strategy)) if a.strategy else {}
    ks = old_pack_ks(a.pack, re.compile(a.expert_pattern) if a.expert_pattern else PAT)
    per = defaultdict(lambda: [0, 0])
    for (li, e), have in sorted(ks.items()):
        tgt = targets(table, strat, a.k_expert, li, e, list(have))
        per[li][0 if all(have[k] == tgt[k] for k in have) else 1] += 1
    tot_r = tot_q = 0; saved = 0.0
    print(f"{'layer':>5} {'experts':>7} {'reused':>7} {'requant':>7} {'saved_min':>9}")
    for li in sorted(per):
        r, q = per[li]; s = a.block_min * a.viterbi_share * r / (r + q)
        tot_r += r; tot_q += q; saved += s
        print(f"{li:>5} {r + q:>7} {r:>7} {q:>7} {s:>9.1f}")
    n = tot_r + tot_q
    print(f"total {n} experts: reused {tot_r} ({100 * tot_r / max(n, 1):.1f} %), requantised {tot_q}; estimated saved {saved / 60:.1f} h "
          f"of {len(per) * a.block_min / 60:.1f} h block time ({a.block_min:g} min/block, {a.viterbi_share:.0%} Viterbi)")


if __name__ == "__main__":
    main()
