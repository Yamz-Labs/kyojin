"""Replay every GEMM shape of a census (tools/gemm_census.py) under several kernel selections, price each served prompt, and measure the
per-shape ROUTE data of the dense 2-D TN GEMMs.

    python tools/gemm_replay.py CENSUS.json --table shipped=FILE --table cand=FILE [--route ROUTE.json] [--top 40] [--out OUT.json]
    python tools/gemm_replay.py CENSUS.json --make-route ROUTE.json --table cand=FILE [--bucket 128] [--max-m 4096]
    python tools/gemm_replay.py CENSUS.json --prune-out PRUNED.csv --table shipped=FILE --table cand=FILE
    python tools/gemm_replay.py CENSUS.json --merge-routes OUT.json ROUTE_A.json ROUTE_B.json

Arms (each in its own process: TunableOp results cannot be unloaded):
  default   TunableOp off: the library default for the served layout
  <name>    TunableOp lookup (no tuning) with that results file; shapes the file lacks run the default
  nn        2-D TN shapes (F.linear on a [N, K] weight) as NN on a contiguous [K, N] weight, TunableOp off (the layout V1 ran)
  route     (--route) each 2-D TN shape runs the pick of its (dtype, N, K, M bucket) route entry under the route's table; others as <table>
Per shape: ms per call (median of --reps timed loops, weights rotated through ~256 MB so they are not cache-hot), and per prompt length:
sum(calls x ms) per arm + 'best' (per-shape minimum over the arms). Seconds for a few hundred shapes.

--make-route: for every 2-D TN class (dtype, N, K) of the census and every M bucket b = bucket .. max-m, with the table loaded, at the
mid-bucket row count m = b - bucket/2: tn = TN at m (the exact key: tuned only if the table has it), pad = rows copied into a [b, K]
buffer + TN at b (the bucket key) + output sliced, nn = NN on a [K, N] weight at m. pick = the fastest. Written as JSON, keyed
'dtype|N|K' -> {b: {tn, pad, nn, pick, m}}: route data for a dense GEMM path (data, not a knob)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gemm_census import parse_line, read_table, row_key, shape_id  # noqa: E402

# --prune-out: every key the candidate adds (or re-tunes) is timed at its own shape under the candidate and under the base table (which runs its
# own pick or the default there); a key slower than the base by more than --prune-tol is dropped. Tuning picks a kernel's RANK where it ran;
# the prune keeps only what wins on the machine that measures. --merge-routes: two route files of the same table under two conditions (DPM
# auto / high): per entry the pick of the FIRST file is kept, 'flip' marks entries where the second picks otherwise (with both times).

TORCH_DT = {"Half": "float16", "BFloat16": "bfloat16", "float": "float32", "double": "float64"}
ROUTE_ARMS = ("tn", "pad", "nn")


def bucket_of(m: int, bucket: int) -> int:
    return -(-m // bucket) * bucket


def route_key(r: dict) -> str | None:
    """'dtype|N|K' of a dense 2-D TN GEMM (F.linear on a contiguous [N, K] weight), None for any other GEMM"""
    if r["op"] not in ("mm", "addmm") or r["B"] != 1 or r["layout"] != "TN" or r["lda"] != r["K"] or r["ldb"] != r["K"]:
        return None
    return f"{r['dtype']}|{r['N']}|{r['K']}"


def pick(ms: dict) -> str:
    return min((v, k) for k, v in ms.items() if v is not None)[1]


def operands(r: dict, nn: bool = False, copies: int = 1, device="cuda"):
    """[(a, b, bias)] x copies reproducing the census row's layout and leading dims (a [B?, M, K], b [B?, K, N])"""
    import torch
    dt = getattr(torch, TORCH_DT[r["dtype"]])
    B, M, N, K = r["B"], r["M"], r["N"], r["K"]
    lay = "NN" if nn else r["layout"]
    lead = (B,) if r["op"] in ("bmm", "baddbmm") else ()

    def mat(rows, cols, flag, ld):                                  # row-major [rows, cols] view with BLAS flag 'N' (ld = row stride) / 'T'
        if flag == "N":
            return torch.randn(*lead, rows, max(ld, cols), device=device, dtype=dt).mul_(0.05)[..., :cols]
        return torch.randn(*lead, cols, max(ld, rows), device=device, dtype=dt).mul_(0.05)[..., :rows].transpose(-1, -2)

    lda, ldb = (N, K) if nn else (r["lda"], r["ldb"])
    out = []
    for _ in range(copies):
        b = mat(K, N, lay[0], lda)
        a = mat(M, K, lay[1], ldb)
        bias = torch.randn(N, device=device, dtype=dt).mul_(0.05) if r["bias"] else None
        out.append((a, b, bias))
    return out


def call(r, a, b, bias, buf=None):
    """the GEMM of a census row; buf = a [M_bucket, K] buffer: rows copied in, GEMM at the bucket M, output sliced back to M rows"""
    import torch
    if buf is not None:
        m = a.shape[0]
        buf[:m].copy_(a)
        y = torch.addmm(bias, buf, b) if bias is not None else torch.mm(buf, b)
        return y[:m]
    if r["op"] in ("bmm", "baddbmm"):
        return torch.baddbmm(bias, a, b) if bias is not None else torch.bmm(a, b)
    return torch.addmm(bias, a, b) if bias is not None else torch.mm(a, b)


def time_row(r: dict, nn: bool, reps: int, iters: int, rotate_mb: int = 256, pad_to: int = 0) -> float:
    import torch
    one = (r["N"] * r["K"] + r["M"] * r["K"]) * r["B"] * {"Half": 2, "BFloat16": 2, "float": 4, "double": 8}[r["dtype"]]
    copies = max(1, min(8, -(-rotate_mb * 2 ** 20 // max(one, 1))))
    ops = operands(r, nn, copies)
    buf = torch.empty(pad_to, r["K"], device=ops[0][0].device, dtype=ops[0][0].dtype) if pad_to > r["M"] else None
    for i in range(2):
        call(r, *ops[i % copies], buf)
    torch.cuda.synchronize()
    ms = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for i in range(iters):
            call(r, *ops[i % copies], buf)
        e1.record()
        e1.synchronize()
        ms.append(e0.elapsed_time(e1) / iters)
    del ops, buf
    return sorted(ms)[len(ms) // 2]


def key_row(line: str) -> dict:
    """the census-style row of a results / untuned line"""
    p = parse_line(line)
    op = "bmm" if p["op_sig"].startswith("GemmStridedBatched") else "mm"
    return {"op": op, "dtype": p["dtype"], "layout": p["layout"], "N": p["N"], "M": p["M"], "K": p["K"], "B": p["B"], "lda": p["lda"],
            "ldb": p["ldb"], "ldc": p["ldc"], "bias": False}


def new_keys(base: dict, cand: dict) -> list:
    """candidate lines whose key is absent from the base or carries another solution"""
    return [ln for k, ln in cand.items() if k not in base or base[k].split(",")[2] != ln.split(",")[2]]


def prune(base: dict, cand: dict, t_base: dict, t_cand: dict, tol: float) -> tuple:
    """-> (kept lines, dropped [(line, ms base, ms cand)]): a new key stays when its time <= base time x (1 + tol)"""
    keep, drop = [], []
    for ln in new_keys(base, cand):
        k = ln.split(",")[0] + "," + ln.split(",")[1]
        tb, tc = t_base.get(k), t_cand.get(k)
        if tb is None or tc is None or tc <= tb * (1 + tol):
            keep.append(ln)
        else:
            drop.append((ln, tb, tc))
    return keep, drop


def merge_routes(a: dict, b: dict) -> dict:
    out = {k: v for k, v in a.items() if k != "routes"}
    out["routes"], out["flips"] = {}, 0
    for cls, ent in a["routes"].items():
        for bk, e in ent.items():
            o = b["routes"].get(cls, {}).get(bk)
            m = {**e, "alt": {x: o[x] for x in ROUTE_ARMS + ("pick",)} if o else None, "flip": bool(o and o["pick"] != e["pick"])}
            out["routes"].setdefault(cls, {})[bk] = m
            out["flips"] += m["flip"]
    return out


def route_classes(rows: list) -> list:
    out = {}
    for r in rows:
        k = route_key(r)
        if k and k not in out:
            out[k] = {**r, "bias": False}
    return list(out.items())


def _table_on(path):
    import torch.cuda.tunable as tu
    tu.set_filename(path, insert_device_ordinal=False)
    assert tu.read_file(path) and len(tu.get_results()) > 0, f"no results in {path}"
    tu.tuning_enable(False)
    tu.record_untuned_enable(False)
    tu.enable(True)


def worker(a):
    import torch
    import torch.cuda.tunable as tu
    rows = json.load(open(a.census))["shapes"]
    if a.max_shapes:
        rows = rows[:a.max_shapes]
    res = {}
    if a.arm == "mkroute":
        _table_on(a.table)
        for k, r in route_classes(rows):
            ent = res.setdefault(k, {})
            for b in range(a.bucket, a.max_m + 1, a.bucket):
                rm = {**r, "M": b - a.bucket // 2}
                t = {"tn": time_row(rm, False, a.reps, a.iters), "pad": time_row(rm, False, a.reps, a.iters, pad_to=b),
                     "nn": time_row(rm, True, a.reps, a.iters)}
                ent[str(b)] = {**{x: round(v, 5) for x, v in t.items()}, "pick": pick(t), "m": rm["M"]}
            print(f"route {k}: " + " ".join(f"{b}:{e['pick']}" for b, e in ent.items()), flush=True)
    elif a.arm.startswith("keys:"):
        _table_on(a.table)
        for ln in open(a.keys):
            r = key_row(ln)
            res[ln.split(",")[0] + "," + ln.split(",")[1]] = round(time_row(r, False, a.reps, a.iters), 5)
    elif a.arm == "route":
        rt = json.load(open(a.route))
        _table_on(rt["table"])
        for r in rows:
            k, b = route_key(r), bucket_of(r["M"], rt["bucket"])
            e = rt["routes"].get(k, {}).get(str(b)) if k else None
            p = e["pick"] if e else "tn"
            res[row_key(r)] = round(time_row(r, p == "nn", a.reps, a.iters, pad_to=b if p == "pad" else 0), 5)
    else:
        if a.arm != "default" and a.arm != "nn":
            _table_on(a.table)
        else:
            tu.enable(False)
        for r in rows:
            if a.arm == "nn" and not (r["layout"] == "TN" and r["op"] in ("mm", "addmm")):
                continue
            res[row_key(r)] = round(time_row(r, a.arm == "nn", a.reps, a.iters), 5)
    torch.cuda.synchronize()
    json.dump(res, open(a.res, "w"))


def price(rows: list, ms: dict, arms: list) -> dict:
    """{length: {arm: total ms}} with 'best' = per-shape minimum over the arms; a shape an arm does not apply to (nn: not a 2-D TN GEMM)
    is priced at its default time, so every arm's total covers the same calls"""
    tot = {}
    for r in rows:
        k = row_key(r)
        t = {arm: ms[arm][k] if k in ms.get(arm, {}) else ms.get("default", {}).get(k) for arm in arms}
        t = {arm: v for arm, v in t.items() if v is not None}
        if not t:
            continue
        t["best"] = min(t.values())
        for L, n in r["calls"].items():
            d = tot.setdefault(L, {})
            for arm, v in t.items():
                d[arm] = d.get(arm, 0.0) + n * v
    return tot


def _sub(a, arm, res, extra=()):
    cmd = [sys.executable, os.path.abspath(__file__), a.census, "--arm", arm, "--res", res, "--reps", str(a.reps), "--iters", str(a.iters),
           "--max-shapes", str(a.max_shapes), "--bucket", str(a.bucket), "--max-m", str(a.max_m)] + sum((["--table", t] for t in a.table), []) + list(extra)
    subprocess.run(cmd, check=True)
    out = json.load(open(res))
    os.remove(res)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("census")
    ap.add_argument("--table", action="append", default=[], help="NAME=FILE (TunableOp results)")
    ap.add_argument("--no-default", action="store_true")
    ap.add_argument("--no-nn", action="store_true")
    ap.add_argument("--route", help="route JSON (--make-route): adds the 'route' arm")
    ap.add_argument("--make-route", help="measure the route data of the census' 2-D TN classes with the (single) --table -> this JSON")
    ap.add_argument("--prune-out", help="candidate keys not slower than the base (> --prune-tol) -> this csv (base = first --table, cand = second)")
    ap.add_argument("--prune-tol", type=float, default=0.01)
    ap.add_argument("--merge-routes", nargs=3, metavar=("OUT", "FIRST", "SECOND"))
    ap.add_argument("--keys", help=argparse.SUPPRESS)
    ap.add_argument("--bucket", type=int, default=128)
    ap.add_argument("--max-m", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--max-shapes", type=int, default=0, help="heaviest N shapes only (0 = all)")
    ap.add_argument("--top", type=int, default=40, help="shapes printed")
    ap.add_argument("--out")
    ap.add_argument("--arm", help=argparse.SUPPRESS)
    ap.add_argument("--res", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    tables = dict(t.split("=", 1) for t in a.table)
    if a.arm:
        a.table = next(iter(tables.values()), None) if a.arm == "mkroute" else tables.get(a.arm.split(":")[-1])
        return worker(a)
    if a.merge_routes:
        o, f1, f2 = a.merge_routes
        m = merge_routes(json.load(open(f1)), json.load(open(f2)))
        json.dump(m, open(o, "w"), indent=1)
        print(f"merged routes: {m['flips']} flips -> {o}")
        for cls, ent in m["routes"].items():
            for bk, e in ent.items():
                if e["flip"]:
                    t1 = " ".join(f"{x}={e[x]}" for x in ROUTE_ARMS)
                    t2 = " ".join(f"{x}={e['alt'][x]}" for x in ROUTE_ARMS)
                    print(f"  FLIP {cls} @{bk}: {e['pick']} ({t1}) vs {e['alt']['pick']} ({t2})")
        return
    if a.prune_out:
        (bn, bp), (cn, cp) = list(tables.items())[:2]
        base, cand = read_table(bp), read_table(cp)
        keys = new_keys(base, cand)
        kf = a.prune_out + ".keys.csv"
        open(kf, "w").write("".join(ln + "\n" for ln in keys))
        t = {n: _sub(a, f"keys:{n}", a.prune_out + f".{n}.tmp", ["--keys", kf]) for n in (bn, cn)}
        keep, drop = prune(base, cand, t[bn], t[cn], a.prune_tol)
        head = [ln.rstrip("\n") for ln in open(cp) if ln.startswith("Validator")]
        open(a.prune_out, "w").write("".join(ln + "\n" for ln in head + list(base.values()) + keep))
        json.dump({"kept": len(keep), "dropped": [{"line": d[0], bn: d[1], cn: d[2]} for d in drop], "ms": t}, open(a.prune_out + ".json", "w"), indent=1)
        os.remove(kf)
        print(f"prune: {len(keys)} new keys, kept {len(keep)}, dropped {len(drop)} (> {a.prune_tol:.0%} slower than {bn}) -> {a.prune_out}")
        return
    if a.make_route:
        if len(tables) != 1:
            sys.exit("--make-route needs exactly one --table")
        path = os.path.abspath(next(iter(tables.values())))
        routes = _sub(a, "mkroute", a.make_route + ".tmp")
        sha = hashlib.sha1(open(path, "rb").read()).hexdigest()[:12]
        json.dump({"bucket": a.bucket, "max_m": a.max_m, "table": path, "table_sha1": sha, "census": os.path.abspath(a.census), "routes": routes},
                  open(a.make_route, "w"), indent=1)
        picks = [e["pick"] for ent in routes.values() for e in ent.values()]
        print(f"route: {len(routes)} classes x buckets -> " + ", ".join(f"{p} {picks.count(p)}" for p in ROUTE_ARMS) + f" -> {a.make_route}")
        return
    arms = ([] if a.no_default else ["default"]) + list(tables) + ([] if a.no_nn else ["nn"]) + (["route"] if a.route else [])
    out = a.out or os.path.splitext(a.census)[0] + ".replay.json"
    ms = {arm: _sub(a, arm, out + f".{arm}.tmp", ["--route", a.route] if arm == "route" else []) for arm in arms}
    rows = json.load(open(a.census))["shapes"]
    if a.max_shapes:
        rows = rows[:a.max_shapes]
    cover = {n: {parse_line(ln)["id"] for ln in read_table(p).values()} for n, p in tables.items()}
    tot = price(rows, ms, arms)
    json.dump({"arms": arms, "tables": tables, "route": a.route, "ms": ms, "totals": tot}, open(out, "w"), indent=1)
    print(f"{'op':6} {'dtype':8} {'lay':3} {'N':>6} {'M':>6} {'K':>6} {'B':>3} {'calls':>6} " + " ".join(f"{x:>9}" for x in arms) + "  in-table")
    for r in rows[:a.top]:
        k = row_key(r)
        cells = " ".join(f"{ms[x][k]:9.3f}" if k in ms[x] else f"{'-':>9}" for x in arms)
        sid = shape_id(r["dtype"], r["layout"], r["N"], r["M"], r["K"], r["B"])
        print(f"{r['op'][:6]:6} {r['dtype'][:8]:8} {r['layout']:3} {r['N']:>6} {r['M']:>6} {r['K']:>6} {r['B']:>3} {r['calls_total']:>6} {cells}  "
              + ",".join(n for n in tables if sid in cover[n]))
    print("\nms per prompt (sum calls x ms):")
    print(f"{'len':>6} " + " ".join(f"{x:>9}" for x in arms + ["best"]))
    for L in sorted(tot, key=int):
        print(f"{L:>6} " + " ".join(f"{tot[L].get(x, 0):9.1f}" for x in arms + ["best"]))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
