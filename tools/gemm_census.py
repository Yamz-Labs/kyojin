"""Served GEMM shape census + offline TunableOp sweep (ROCm/HIP torch).

TunableOp keys a GEMM on its EXACT shape (op, dtype, layout, N, M, K, lds): a served prompt whose tail chunk has an M the results file
never saw runs the library default. This tool measures which shapes a served prefill really runs and tunes the missing ones offline.

  serve  -- SERVER ARGS        python -m kyojin_core.server SERVER ARGS, with every served prefill chunk (backends/gemm_tune.prefill_scope)
                               counted per GEMM shape (torch dispatch: mm / addmm / bmm / baddbmm) into DIR/counts.json, and the shapes the
                               active results file lacks recorded by torch (record_untuned) into DIR/untuned*.csv. DIR = $GEMM_CENSUS_DIR.
  sweep  --pack P --out DIR -- SERVER ARGS
                               start `serve` on the pack, prefill one prompt per length (default: every 128-row tail bucket of a 4096-row
                               chunk + 16K / 32K), stop it -> DIR/census.json (per shape: calls per prompt length, shipped/untuned) and
                               DIR/untuned_sorted.csv (the untuned lines, heaviest first: calls x FLOPs).
  merge  OUT CENSUS.json...    one census over several packs (calls summed per shape and length) + OUT.untuned.csv (unique lines, in order)
  buckets OUT CENSUS.json...   the bucket keys a tail padded to --bucket rows would hit: every plain (non-batched) GEMM class (dtype,
                               layout, N, K, lds) seen at a non-bucket M >= --min-m, at every M = bucket .. --max-m, minus --have FILE
                               keys; the 2*bucket multiples first (a coarser table usable early), each half heaviest first (class calls x
                               FLOPs at that M). Batched (attention) shapes follow the context: left out.
  tune   --untuned F --base SHIPPED --out CANDIDATE [--max-lines 24]
                               tune up to --max-lines lines of F missing from CANDIDATE (CANDIDATE starts as a copy of SHIPPED, which is
                               never written) and exit: torch writes CANDIDATE at process exit, so every call is one checkpoint. A crashed
                               batch is retried one line per call; a line that crashes alone or yields no result goes to CANDIDATE.skip.
                               exit 0 = lines tuned, 3 = nothing left.

Replay / compare tables: tools/gemm_replay.py."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

GEMM_OPS = ("mm", "addmm", "bmm", "baddbmm")
DTYPES = {"float16": "Half", "bfloat16": "BFloat16", "float32": "float", "float64": "double"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "tools", "matrix_bench_corpus")
_PARAMS_RE = re.compile(r"^(?P<lay>[nt]{2})_(?P<n>\d+)_(?P<m>\d+)_(?P<k>\d+)(?:_B_(?P<b>\d+))?_ld_(?P<lda>\d+)_(?P<ldb>\d+)_(?P<ldc>\d+)")


# ------------------------------------------------------------------------------------------------ shape keys
def _trans(shape, stride):
    """BLAS transpose flag + leading dim of a row-major [rows, cols] operand view: 'n' = rows contiguous (ld = row stride), 't' = transposed view"""
    r, c = shape[-2], shape[-1]
    s0, s1 = stride[-2], stride[-1]
    if s1 == 1 and (r == 1 or s0 >= c):
        return "n", max(s0, c)
    if s0 == 1 and (c == 1 or s1 >= r):
        return "t", max(s1, r)
    return "n", c                                                   # non-BLAS-able view: torch copies it to a contiguous one


def gemm_row(op: str, args) -> dict | None:
    """census row of one aten GEMM call (mm(a, b), addmm(bias, a, b), bmm / baddbmm): out[M, N] = a[M, K] @ b[K, N], keyed the way TunableOp
    keys it: BLAS computes out^T = b^T a^T column-major, so BLAS-a = b, BLAS-b = a, m = N, n = M, layout = flag(b) + flag(a)."""
    if op in ("addmm", "baddbmm"):
        bias, a, b = args[0], args[1], args[2]
    else:
        bias, a, b = None, args[0], args[1]
    batched = op in ("bmm", "baddbmm")
    M, K = int(a.shape[-2]), int(a.shape[-1])
    N = int(b.shape[-1])
    tb, lda = _trans(tuple(b.shape), tuple(b.stride()))
    ta, ldb = _trans(tuple(a.shape), tuple(a.stride()))
    return {"op": op, "dtype": DTYPES.get(str(a.dtype).replace("torch.", ""), str(a.dtype)), "layout": (tb + ta).upper(), "N": N, "M": M, "K": K,
            "B": int(a.shape[0]) if batched else 1, "lda": lda, "ldb": ldb, "ldc": N,
            "bias": bool(bias is not None and bias.dim() <= 1 + batched and bias.shape[-1] == N and (bias.dim() == 1 or bias.shape[-2] == 1))}


def row_key(r: dict) -> str:
    return "|".join(str(r[f]) for f in ("op", "dtype", "layout", "N", "M", "K", "B", "lda", "ldb", "ldc", "bias"))


def key_row(k: str) -> dict:
    f = k.split("|")
    return {"op": f[0], "dtype": f[1], "layout": f[2], **{n: int(v) for n, v in zip(("N", "M", "K", "B", "lda", "ldb", "ldc"), f[3:10])}, "bias": f[10] == "True"}


def shape_id(dtype: str, layout: str, N: int, M: int, K: int, B: int = 1) -> str:
    """op-independent join key between census rows, untuned lines and results-file entries"""
    return f"{dtype}_{layout.upper()}_{N}_{M}_{K}_{B}"


def parse_line(line: str) -> dict | None:
    """a TunableOp untuned / results line 'GemmTunableOp_Half_TN,tn_N_M_K_ld_a_b_c[,solution,ms]' -> fields (None for validators / other ops)"""
    parts = line.strip().split(",")
    if len(parts) < 2 or not parts[0].startswith(("Gemm", "ScaledGemm")):
        return None
    m = _PARAMS_RE.match(parts[1])
    if not m:
        return None
    sig = parts[0].split("_")
    d = {"sig": parts[0], "params": parts[1], "op_sig": sig[0], "dtype": sig[1] if len(sig) == 3 else "_".join(sig[1:-1]), "layout": m["lay"].upper(),
         "N": int(m["n"]), "M": int(m["m"]), "K": int(m["k"]), "B": int(m["b"] or 1), "lda": int(m["lda"]), "ldb": int(m["ldb"]), "ldc": int(m["ldc"])}
    d["id"] = shape_id(d["dtype"], d["layout"], d["N"], d["M"], d["K"], d["B"])
    return d


def read_table(path: str) -> dict:
    """results / untuned file -> {sig,params: line}"""
    out = {}
    if path and os.path.isfile(path):
        for ln in open(path):
            p = parse_line(ln)
            if p:
                out[p["sig"] + "," + p["params"]] = ln.rstrip("\n")
    return out


def flops(r: dict) -> float:
    return 2.0 * r["N"] * r["M"] * r["K"] * r.get("B", 1)


def default_lengths(chunk: int = 4096, bucket: int = 128, extra=(16000, 32000)) -> list:
    """one prompt per tail bucket of a `chunk`-row chunk (a full chunk + a tail of j*bucket rows, 37 short of the bucket edge so the
    pad-to-bucket path runs as served) + longer prompts for the context-dependent (attention) shapes"""
    return [chunk + j * bucket - 37 for j in range(1, chunk // bucket + 1)] + list(extra)


# ------------------------------------------------------------------------------------------------ serve (census hook)
def _install_hook(out_dir: str):
    import threading

    import torch.cuda.tunable as tu
    from torch.utils._python_dispatch import TorchDispatchMode

    from kyojin_core.backends import gemm_tune

    counts: dict = {}
    lock = threading.Lock()
    state = {"scopes": 0, "rows": 0}

    class Count(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = func.overloadpacket.__name__
            if name in GEMM_OPS:
                try:
                    k = row_key(gemm_row(name, args))
                    with lock:
                        counts[k] = counts.get(k, 0) + 1
                except Exception:                                   # noqa: BLE001 (a census must never break the served forward)
                    pass
            return func(*args, **(kwargs or {}))

    def dump():
        tmp = os.path.join(out_dir, "counts.json.tmp")
        with lock:
            snap = {"scopes": state["scopes"], "rows": state["rows"], "counts": dict(counts)}
        json.dump(snap, open(tmp, "w"))
        os.replace(tmp, os.path.join(out_dir, "counts.json"))

    orig = gemm_tune.prefill_scope
    import contextlib

    @contextlib.contextmanager
    def scope(n_tokens: int):
        if n_tokens < 2:
            with orig(n_tokens):
                yield
            return
        with orig(n_tokens), Count():
            yield
        with lock:
            state["scopes"] += 1
            state["rows"] += int(n_tokens)
        dump()

    tu.record_untuned_enable(True)                                  # records only while TunableOp is on (prefill_scope) and a key is missing
    gemm_tune.prefill_scope = scope
    dump()


def cmd_serve(argv):
    out = os.environ.get("GEMM_CENSUS_DIR")
    if not out:
        sys.exit("serve: set GEMM_CENSUS_DIR")
    os.makedirs(out, exist_ok=True)
    os.environ.setdefault("PYTORCH_TUNABLEOP_UNTUNED_FILENAME", os.path.join(out, "untuned.csv"))
    sys.path.insert(0, ROOT)
    _install_hook(out)
    import runpy
    sys.argv = ["kyojin_core.server"] + argv
    runpy.run_module("kyojin_core.server", run_name="__main__", alter_sys=True)


# ------------------------------------------------------------------------------------------------ sweep
def _post(url, body, timeout=3600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def _ready(base, proc, limit=1800) -> bool:
    t0 = time.time()
    while time.time() - t0 < limit:
        if proc.poll() is not None:
            return False
        try:
            if urllib.request.urlopen(base + "/health", timeout=5).status == 200:
                return True
        except Exception:                                           # noqa: BLE001
            pass
        time.sleep(5)
    return False


def _counts(out):
    try:
        return json.load(open(os.path.join(out, "counts.json")))
    except (OSError, ValueError):
        return {"scopes": 0, "rows": 0, "counts": {}}


def _stop(proc, wait=120):
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGINT)                              # graceful: torch flushes the untuned file at exit
    try:
        proc.wait(wait)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def census_from(per_len: dict, untuned: dict, shipped: dict) -> dict:
    """per_len {L: {row_key: calls}} + untuned / shipped tables -> census rows (one per row_key), heaviest first"""
    unt_ids = {}
    for ln in untuned.values():
        p = parse_line(ln)
        unt_ids.setdefault(p["id"], []).append(ln)
    ship_ids = {parse_line(ln)["id"] for ln in shipped.values()}
    rows = {}
    for L, cnt in per_len.items():
        for k, c in cnt.items():
            r = rows.setdefault(k, {**key_row(k), "calls": {}})
            r["calls"][str(L)] = r["calls"].get(str(L), 0) + c
    out = []
    for r in rows.values():
        sid = shape_id(r["dtype"], r["layout"], r["N"], r["M"], r["K"], r["B"])
        r["id"], r["shipped"], r["untuned"] = sid, sid in ship_ids, unt_ids.get(sid, [])
        r["calls_total"] = sum(r["calls"].values())
        r["gflop_total"] = round(flops(r) * r["calls_total"] / 1e9, 3)
        out.append(r)
    out.sort(key=lambda r: -r["gflop_total"])
    return {"shapes": out}


def sorted_untuned(census: dict, untuned: dict) -> list:
    """untuned lines heaviest first (lines no census row claims go last, in file order)"""
    order, seen = [], set()
    for r in census["shapes"]:
        for ln in r["untuned"]:
            if ln not in seen:
                seen.add(ln)
                order.append(ln)
    return order + [ln for ln in untuned.values() if ln not in seen]


def cmd_sweep(a, server_args):
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        if f.startswith(("untuned", "counts")):
            os.remove(os.path.join(out, f))
    shipped_path = os.path.abspath(a.shipped or _shipped_default())
    env = dict(os.environ, GEMM_CENSUS_DIR=out, KYOJIN_TUNABLE_FILE=shipped_path, KYOJIN_TUNABLEOP="1", PYTORCH_TUNABLEOP_UNTUNED_FILENAME=os.path.join(out, "untuned.csv"), KYOJIN_ADMIN_FLAGS="1",
               PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    base = f"http://127.0.0.1:{a.port}"
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "serve", "--", "--model", a.pack, "--port", str(a.port), "-c", str(a.ctx)] + server_args
    log = open(os.path.join(out, "server.log"), "w")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    meta = {"pack": a.pack, "cmd": cmd, "t0": time.strftime("%Y-%m-%dT%H:%M:%S"), "prompts": []}
    try:
        if not _ready(base, proc):
            sys.exit(f"server not ready (rc={proc.poll()}), see {out}/server.log")
        text = " ".join(open(os.path.join(CORPUS, f)).read() for f in ("prose.txt", "prose_more.txt", "code.txt"))
        ids = _post(base + "/v1/tokenize", {"prompt": text})["tokens"]
        mid = json.load(urllib.request.urlopen(base + "/v1/models", timeout=30))["data"][0]["id"]
        rng = random.Random(a.seed)
        per_len = {}
        lengths = a.lengths or default_lengths(a.chunk, a.bucket)
        for L in lengths:
            pool = ids * (L // len(ids) + 2)
            s = rng.randrange(0, len(pool) - L)
            try:
                _post(base + "/admin/reset-prefix-cache", {}, 60)
            except Exception:                                       # noqa: BLE001 (no prefix cache / no admin route: the random offset still differs)
                pass
            c0 = _counts(out)
            t = time.time()
            d = _post(base + "/v1/completions", {"model": mid, "prompt": pool[s:s + L], "max_tokens": 1, "temperature": 0})
            wall = time.time() - t
            time.sleep(0.5)
            c1 = _counts(out)
            diff = {k: v - c0["counts"].get(k, 0) for k, v in c1["counts"].items() if v - c0["counts"].get(k, 0) > 0}
            per_len[L] = diff
            pt = d.get("usage", {}).get("prompt_tokens")
            meta["prompts"].append({"len": L, "prompt_tokens": pt, "wall_s": round(wall, 3), "scopes": c1["scopes"] - c0["scopes"],
                                    "rows": c1["rows"] - c0["rows"], "gemm_calls": sum(diff.values())})
            print(f"L={L} prompt_tokens={pt} wall {wall:.1f}s scopes {c1['scopes'] - c0['scopes']} rows {c1['rows'] - c0['rows']} gemm calls {sum(diff.values())}", flush=True)
    finally:
        _stop(proc)
    untuned = {}
    for f in sorted(os.listdir(out)):
        if f.startswith("untuned") and f.endswith(".csv") and f != "untuned_sorted.csv":
            untuned.update(read_table(os.path.join(out, f)))
    cen = census_from(per_len, untuned, read_table(shipped_path))
    cen.update(meta=meta, shipped_file=shipped_path, lengths=list(per_len))
    json.dump(cen, open(os.path.join(out, "census.json"), "w"), indent=1)
    lines = sorted_untuned(cen, untuned)
    open(os.path.join(out, "untuned_sorted.csv"), "w").write("".join(ln + "\n" for ln in lines))
    tn_unt = sum(1 for r in cen["shapes"] if not r["shipped"])
    print(f"census: {len(cen['shapes'])} shapes ({tn_unt} not in the shipped table), {len(lines)} untuned lines -> {out}/census.json", flush=True)


def _shipped_default():
    return os.path.join(ROOT, "kyojin_core", "backends", "tunable", "tunableop_gfx1151.csv")


# ------------------------------------------------------------------------------------------------ merge
def merge(census_list: list) -> dict:
    rows, lines = {}, []
    for c in census_list:
        tag = os.path.basename(os.path.dirname(c.get("_path", ""))) or c.get("meta", {}).get("pack", "?")
        for r in c["shapes"]:
            k = row_key(r)
            m = rows.setdefault(k, {**key_row(k), "id": r["id"], "shipped": r["shipped"], "untuned": [], "calls": {}, "by": {}})
            m["by"][tag] = {L: n for L, n in r["calls"].items()}
            for L, n in r["calls"].items():
                m["calls"][L] = m["calls"].get(L, 0) + n
            for ln in r["untuned"]:
                if ln not in m["untuned"]:
                    m["untuned"].append(ln)
    out = list(rows.values())
    for r in out:
        r["calls_total"] = sum(r["calls"].values())
        r["gflop_total"] = round(flops(r) * r["calls_total"] / 1e9, 3)
    out.sort(key=lambda r: -r["gflop_total"])
    for r in out:
        for ln in r["untuned"]:
            if ln not in lines:
                lines.append(ln)
    return {"shapes": out, "models": [os.path.basename(os.path.dirname(c.get("_path", ""))) for c in census_list], "untuned_lines": lines}


def cmd_merge(a):
    cs = []
    for p in a.census:
        c = json.load(open(p))
        c["_path"] = os.path.abspath(p)
        cs.append(c)
    m = merge(cs)
    json.dump(m, open(a.out, "w"), indent=1)
    unt = os.path.splitext(a.out)[0] + ".untuned.csv"
    open(unt, "w").write("".join(ln + "\n" for ln in m["untuned_lines"]))
    print(f"merged {len(cs)} census: {len(m['shapes'])} shapes, {len(m['untuned_lines'])} untuned lines -> {a.out}, {unt}")


# ------------------------------------------------------------------------------------------------ buckets
def bucket_lines(census_list: list, bucket: int = 128, max_m: int = 4096, min_m: int = 128, have: dict | None = None) -> list:
    have = have or {}
    cls = {}
    for c in census_list:
        for r in c["shapes"]:
            if r["B"] > 1 or r["op"] in ("bmm", "baddbmm") or r["M"] < min_m or r["M"] % bucket == 0:
                continue
            k = (r["dtype"], r["layout"], r["N"], r["K"], r["lda"], r["ldb"], r["ldc"])
            cls[k] = cls.get(k, 0) + r.get("calls_total", 1)
    out = []
    for (dt, lay, N, K, lda, ldb, ldc), calls in cls.items():
        for M in range(bucket, max_m + 1, bucket):
            r = {"op": "mm", "dtype": dt, "layout": lay, "N": N, "M": M, "K": K, "B": 1, "lda": lda, "ldb": ldb, "ldc": ldc}
            ln = f"GemmTunableOp_{dt}_{lay},{lay.lower()}_{N}_{M}_{K}_ld_{lda}_{ldb}_{ldc}"
            if ln not in have:
                out.append((M % (2 * bucket) != 0, -calls * flops(r), ln))
    out.sort()
    return [x[-1] for x in out]


def cmd_buckets(a):
    cs = [json.load(open(p)) for p in a.census]
    lines = bucket_lines(cs, a.bucket, a.max_m, a.min_m, read_table(a.have) if a.have else {})
    open(a.out, "w").write("".join(ln + "\n" for ln in lines))
    print(f"buckets: {len(lines)} lines -> {a.out}")


# ------------------------------------------------------------------------------------------------ tune
def pending(untuned_lines: list, have: dict) -> list:
    """untuned lines whose (op sig, params) key is not in the results table yet, in order"""
    out, seen = [], set()
    for ln in untuned_lines:
        p = parse_line(ln)
        if p is None:
            continue
        k = p["sig"] + "," + p["params"]
        if k not in have and k not in seen:
            seen.add(k)
            out.append(p["sig"] + "," + p["params"])
    return out


def _lines(path):
    return [ln.strip() for ln in open(path) if ln.strip()] if os.path.isfile(path) else []


def _write(path, lines):
    open(path, "w").write("".join(ln + "\n" for ln in lines))


def plan_batch(todo: list, inflight: list, suspects: list, skip: list, max_lines: int):
    """resume rule after a crash (torch writes results only at a clean exit, so a crashed batch has no results): the crashed batch becomes
    the suspects, tuned ONE line per run; a suspect that crashes alone is skipped. -> (batch, suspects, skip)"""
    skip = list(skip)
    if len(inflight) == 1:
        skip += [ln for ln in inflight if ln not in skip]
        suspects = [ln for ln in suspects if ln not in inflight]
    elif inflight:
        suspects = inflight + [ln for ln in suspects if ln not in inflight]
    left = [ln for ln in todo if ln not in skip]
    suspects = [ln for ln in suspects if ln in left]
    return (suspects[:1] if suspects else left[:max_lines]), suspects, skip


def cmd_tune(a):
    out, base = os.path.abspath(a.out), os.path.abspath(a.base)
    if os.path.realpath(out) == os.path.realpath(base):
        sys.exit("tune: --out must differ from --base (the shipped table is never written)")
    if not os.path.isfile(out):
        shutil.copyfile(base, out)
    st = {k: out + "." + k for k in ("inflight", "suspects", "skip")}
    todo = pending(_lines(a.untuned), read_table(out))
    batch, sus, skip = plan_batch(todo, _lines(st["inflight"]), _lines(st["suspects"]), _lines(st["skip"]), a.max_lines)
    _write(st["suspects"], sus)
    _write(st["skip"], skip)
    if not batch:
        print(f"tune: nothing left ({len(skip)} skipped lines in {st['skip']})", flush=True)
        sys.exit(3)
    _write(st["inflight"], batch)
    import torch
    import torch.cuda.tunable as tu
    tmp = out + ".batch.csv"
    _write(tmp, batch)
    tu.set_filename(out, insert_device_ordinal=False)
    tu.read_file(out)
    n0 = len(tu.get_results())
    tu.enable(True)
    tu.tuning_enable(True)
    tu.record_untuned_enable(False)
    tu.set_max_tuning_iterations(a.iters)
    tu.set_max_tuning_duration(a.duration_ms)
    tu.set_rotating_buffer_size(a.rotating_mb)
    if a.check > 0:
        tu.set_numerical_check_tolerances(True, a.check, a.check)
    t = time.time()
    tu.tune_gemm_in_file(tmp)
    torch.cuda.synchronize()
    got = {r[0] + "," + r[1] for r in tu.get_results()}
    none = [ln for ln in batch if ln not in got]                   # finished without a result (torch skips GEMMs it cannot tune offline)
    _write(st["skip"], skip + none)
    _write(st["suspects"], [ln for ln in sus if ln not in batch])
    os.remove(st["inflight"])
    os.remove(tmp)
    print(f"tune: {len(batch)} lines in {time.time() - t:.0f} s ({len(none)} without result), results {n0} -> {len(got)}, "
          f"{len(todo) - len(batch)} left; {out} is written at exit", flush=True)


# ------------------------------------------------------------------------------------------------ cli
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "serve":
        return cmd_serve(argv[2:] if len(argv) > 1 and argv[1] == "--" else argv[1:])
    server_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, server_args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--pack", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--port", type=int, default=8941)
    s.add_argument("--ctx", type=int, default=40960)
    s.add_argument("--chunk", type=int, default=4096)
    s.add_argument("--bucket", type=int, default=128)
    s.add_argument("--lengths", type=int, nargs="+")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--shipped", help="results table the census marks as covered (default: the shipped gfx1151 table)")
    m = sub.add_parser("merge")
    m.add_argument("out")
    m.add_argument("census", nargs="+")
    bk = sub.add_parser("buckets")
    bk.add_argument("out")
    bk.add_argument("census", nargs="+")
    bk.add_argument("--bucket", type=int, default=128)
    bk.add_argument("--max-m", type=int, default=4096)
    bk.add_argument("--min-m", type=int, default=128)
    bk.add_argument("--have", help="results table whose keys are left out (e.g. the shipped one)")
    t = sub.add_parser("tune")
    t.add_argument("--untuned", required=True)
    t.add_argument("--base", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--max-lines", type=int, default=24)
    t.add_argument("--iters", type=int, default=30)
    t.add_argument("--duration-ms", type=int, default=60)
    t.add_argument("--rotating-mb", type=int, default=256)
    t.add_argument("--check", type=float, default=0.0)
    a = ap.parse_args(argv)
    if a.cmd == "sweep":
        return cmd_sweep(a, server_args)
    if a.cmd == "merge":
        return cmd_merge(a)
    if a.cmd == "buckets":
        return cmd_buckets(a)
    return cmd_tune(a)


if __name__ == "__main__":
    main()
