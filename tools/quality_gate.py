#!/usr/bin/env python3
"""Common quality gate (G9, "quality without loss"): teacher-forced KL + top-1 against a reference, judged against the
run-to-run noise floor of the candidate itself. One JSON per model/machine.

Metric names (kl_mean, kl_p99, kl_max, top1_agree) match the Mac kl_exact rows, so old and new numbers compare directly.
Teacher forcing: the same token ids are fed to reference and candidate; the full next-token distributions are compared at
every position (no sampling, so no sampling noise). Per prompt group (short / long) and overall:
  kl_mean, kl_p99, kl_max   KL(ref || cand) in nats per position
  top1_agree                fraction of positions with the same argmax
Noise floor: the candidate is run twice (same inputs); KL(run1 || run2) and top-1 flips between the runs are the
nondeterminism floor (kernel order, atomics, graph vs eager...). A deterministic engine has floor 0; then only
--kl-abs / --top1-abs tolerance remains. If the reference store holds its own two runs, its floor counts too (max of both).
Verdict PASS when, in every group:  kl_mean <= max(noise_kl_mean * NOISE_MULT, kl_abs)  and
                                    top1_flip <= max(noise_top1_flip * NOISE_MULT, top1_abs)
Otherwise FAIL (exit 2). VOID: floor (exit 3) when the OFF-vs-OFF floor (candidate or reference) exceeds FLOOR_KL = 1e-4
nats: the run cannot judge anything, fix the floor first (never PASS under it). The reference may be BF16 or the previous pack, on any machine: it is stored as a small file.

Reference store (npz): per prompt the ids, the top-K log-probs of the reference and the log-mass of the remaining tail.
KL is computed with the tail grouped into one bucket (a coarse-graining of the exact KL, so it never over-reports; with
--topk 0 the full vocabulary is stored and the KL is exact).

Usage:
  python tools/quality_gate.py make-ref  --adapter MOD:FACTORY --arg PATH --out ref.npz [--repeat 2]
  python tools/quality_gate.py check     --adapter MOD:FACTORY --arg PATH --ref ref.npz --out report.json \
                                         --model NAME --machine LABEL
Adapter: `MOD:FACTORY` is imported; FACTORY(arg) must return an object with
  tokenize(text) -> list[int]                      and
  logits(ids: list[int]) -> array [len(ids), V]    (float; torch / numpy / mlx arrays are all accepted)
`hf:<path>` is a built-in adapter for a transformers causal LM (CPU or cuda, optional dependency).
"""
import argparse, hashlib, importlib, json, os, platform, subprocess, sys, time
import numpy as np

NOISE_MULT = 2.0          # a candidate that differs from the reference by less than 2x its own run-to-run noise passes
KL_ABS = 1e-4             # nats; floor for a bit-deterministic candidate (cast/rounding level)
TOP1_ABS = 0.002          # allowed top-1 flip rate floor
FLOOR_KL = 1e-4           # nats; OFF-vs-OFF floor above this = VOID (exit 3): fix the floor first, never judge a kernel under it (R15)
PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quality_gate_prompts.json")


def log_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    m = x.max(-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def to_np(a):
    if getattr(a, "lazy_rows", False): return a                         # row-sliceable compact logits (adapters.LazyTopK): never densified whole
    if hasattr(a, "detach"): a = a.detach().float().cpu().numpy()      # torch
    return np.asarray(a, dtype=np.float32)                              # numpy / mlx (via __array__)


def pack_ref(logits, topk, chunk=128):
    parts = [_pack_ref(logits[i:i + chunk], topk) for i in range(0, len(logits), chunk)]
    return tuple(np.concatenate(x) for x in zip(*parts))


def _pack_ref(logits, topk):
    """logits [T,V] -> (idx [T,K] int32, lp [T,K] float32 log-probs, tail [T] float32 log-mass of the rest; -inf if none)."""
    lp = log_softmax(logits)
    V = lp.shape[-1]
    K = V if topk <= 0 or topk >= V else topk
    if K == V:
        idx = np.argsort(-lp, axis=-1)
    else:                                                  # partial selection, then order only the K kept (no full-vocab sort)
        idx = np.argpartition(-lp, K - 1, axis=-1)[:, :K]
        idx = np.take_along_axis(idx, np.argsort(-np.take_along_axis(lp, idx, -1), axis=-1), -1)
    top = np.take_along_axis(lp, idx, -1)
    if K == V:
        tail = np.full(lp.shape[0], -np.inf)
    else:
        mass = np.clip(1.0 - np.exp(top).sum(-1), 0.0, 1.0)
        tail = np.log(np.maximum(mass, 1e-30)); tail[mass <= 1e-12] = -np.inf
    return idx.astype(np.int32), top.astype(np.float32), tail.astype(np.float32)


def target_lp(logits, ids, chunk=128):
    """log-prob of the next token at every position [len(ids)-1] (teacher forced). An adapter may carry the exact values (`.tgt`, set when it keeps only top-K rows)."""
    if getattr(logits, "tgt", None) is not None: return np.asarray(logits.tgt, dtype=np.float64)[:len(ids) - 1]
    ids = np.asarray(ids, dtype=np.int64); out = []
    for i in range(0, len(ids) - 1, chunk):
        j = min(i + chunk, len(ids) - 1)
        lp = log_softmax(np.asarray(logits[i:j]))
        out.append(lp[np.arange(j - i), ids[i + 1:j + 1]])
    return np.concatenate(out) if out else np.zeros(0)


def ppl_stats(ref_lp, cand_lp):
    """delta perplexity of the candidate vs the reference on the same tokens: (exp(mean nll_cand - mean nll_ref) - 1) * 100."""
    r, c = np.asarray(ref_lp, dtype=np.float64), np.asarray(cand_lp, dtype=np.float64)
    nr, nc = -r.mean(), -c.mean()
    return {"tokens": int(r.size), "ppl_ref": float(np.exp(nr)), "ppl_cand": float(np.exp(nc)), "delta_ppl_pct": float((np.exp(nc - nr) - 1.0) * 100.0)}


def kl_vs_pack(idx, top, tail, cand_logits, chunk=128):
    parts = [_kl_vs_pack(idx[i:i + chunk], top[i:i + chunk], tail[i:i + chunk], cand_logits[i:i + chunk]) for i in range(0, len(idx), chunk)]
    return np.concatenate([x[0] for x in parts]), np.concatenate([x[1] for x in parts])


def _kl_vs_pack(idx, top, tail, cand_logits):
    """Per-position KL(ref || cand) with the ref tail grouped, and per-position top-1 agreement."""
    q = log_softmax(cand_logits)
    qtop = np.take_along_axis(q, idx.astype(np.int64), -1)
    p = np.exp(top.astype(np.float64))
    kl = (p * (top - qtop)).sum(-1)
    qtail_mass = np.clip(1.0 - np.exp(qtop).sum(-1), 1e-30, 1.0)
    pt = np.exp(tail.astype(np.float64))
    has = np.isfinite(tail)
    kl = kl + np.where(has, pt * (np.where(has, tail, 0.0) - np.log(qtail_mass)), 0.0)
    kl = np.maximum(kl, 0.0)
    # tie-aware: the reference top token is kept when the candidate gives it the maximal log-prob (quantised packs have exact logit ties; an argmax tie-break is not a flip)
    top1 = qtop[:, 0] >= q.max(-1) - 1e-6
    return kl, top1


def stats(kl, top1):
    kl = np.asarray(kl); top1 = np.asarray(top1)
    return {"positions": int(kl.size), "kl_mean": float(kl.mean()), "kl_p99": float(np.percentile(kl, 99)),
            "kl_max": float(kl.max()), "top1_agree": float(top1.mean()), "top1_flip": float(1.0 - top1.mean())}


def load_prompts(long_tokens, short_max):
    d = json.load(open(PROMPTS, encoding="utf-8"))
    return d["short"][:short_max], d["long_seed"], long_tokens


def load_rows(path, n=0, length=0):
    """Token rows from a file: .npy / .npz (key input_ids or first array) [N, L], .safetensors (key input_ids), .jsonl (a list or {"ids": [...]} per line)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy": arr = np.load(path, allow_pickle=False)
    elif ext == ".npz":
        z = np.load(path, allow_pickle=False); arr = z["input_ids"] if "input_ids" in z.files else z[z.files[0]]
    elif ext == ".safetensors":
        from safetensors.numpy import load_file
        arr = load_file(path)["input_ids"]
    elif ext in (".jsonl", ".json"):
        arr = []
        for l in open(path, encoding="utf-8"):
            l = l.strip()
            if l:
                r = json.loads(l); arr.append(r["ids"] if isinstance(r, dict) else r)
    else: raise ValueError("--rows: unsupported file type " + ext)
    rows = [[int(x) for x in r] for r in arr]
    if n > 0: rows = rows[:n]
    if length > 0: rows = [r[:length] for r in rows]
    if not rows or any(len(r) < 2 for r in rows): raise ValueError("--rows: need at least one row with >= 2 tokens")
    return rows


def build_inputs(ad, long_tokens=4096, short_max=64, rows=None, builtin=True):
    items = []
    if builtin:
        shorts, seed, lt = load_prompts(long_tokens, short_max)
        items = [("short", i, ad.tokenize(t)) for i, t in enumerate(shorts)]
        base = []
        for t in seed: base += ad.tokenize(t)
        if base and lt > 0:
            ids = (base * (lt // len(base) + 1))[:lt]
            items.append(("long", 0, ids))
    for i, r in enumerate(rows or []): items.append(("rows", i, list(r)))
    return items


def run_all(ad, items):
    return [to_np(ad.logits(ids)) for _, _, ids in items]


def make_ref(ad, out, topk, repeat, long_tokens=4096, short_max=64, rows=None, builtin=True):
    items = build_inputs(ad, long_tokens, short_max, rows, builtin)
    arrs = {}
    for n, (g, i, ids) in enumerate(items):        # one prompt at a time: never more than two logits matrices alive (a 4k prompt is ~1.7 GB each)
        lg = to_np(ad.logits(ids))
        idx, top, tail = pack_ref(lg, topk)
        arrs[f"ids{n}"] = np.asarray(ids, dtype=np.int32); arrs[f"idx{n}"] = idx; arrs[f"top{n}"] = top; arrs[f"tail{n}"] = tail
        arrs[f"tgt{n}"] = target_lp(lg, ids).astype(np.float32)
        del lg
        if repeat > 1:
            kl, t1 = kl_vs_pack(idx, top, tail, to_np(ad.logits(ids))); arrs[f"selfkl{n}"] = kl.astype(np.float32); arrs[f"selft1{n}"] = t1
    meta = {"groups": [g for g, _, _ in items], "topk": topk, "n": len(items), "created": int(time.time()),
            "long_tokens": long_tokens, "short_max": short_max, "builtin": bool(builtin), "n_rows": len(rows or []),
            "prompts_sha": hashlib.sha256(open(PROMPTS, "rb").read()).hexdigest()[:16]}
    np.savez_compressed(out, meta=json.dumps(meta), **arrs)
    return meta


def group_stats(rows):
    """rows: list of (group, kl, top1) -> {group: stats, 'all': stats}"""
    out = {}
    for g in sorted(set(r[0] for r in rows)) + ["all"]:
        sel = [r for r in rows if g == "all" or r[0] == g]
        out[g] = stats(np.concatenate([r[1] for r in sel]), np.concatenate([r[2] for r in sel]))
    return out


def verdict(vs_ref, noise, kl_abs=KL_ABS, top1_abs=TOP1_ABS, mult=NOISE_MULT, dither_kl=0.0, dither_top1=0.0):
    """dither_kl / dither_top1: sensitivity floor (KL / top-1 flips between the candidate and its +-1 ULP dithered twin); 0 = no change."""
    res = {}; ok = True
    for g, s in vs_ref.items():
        n = noise.get(g, {"kl_mean": 0.0, "top1_flip": 0.0})
        kl_lim = max(n["kl_mean"] * mult, dither_kl * mult, kl_abs); fl_lim = max(n["top1_flip"] * mult, dither_top1 * mult, top1_abs)
        p = s["kl_mean"] <= kl_lim and s["top1_flip"] <= fl_lim
        res[g] = {"pass": bool(p), "kl_mean": s["kl_mean"], "kl_limit": kl_lim, "top1_flip": s["top1_flip"], "top1_flip_limit": fl_lim}
        ok = ok and p
    return ok, res


def dither_floor(z, run, dither_run):
    """Sensitivity floor: KL(candidate || dithered candidate) and top-1 flips, worst prompt group (the groups' own 'all' row excluded)."""
    meta = json.loads(str(z["meta"])); rows = []
    for n, g in enumerate(meta["groups"]):
        ci, ct, cz = pack_ref(run[n], meta["topk"]); kl, t1 = kl_vs_pack(ci, ct, cz, dither_run[n]); rows.append((g, kl, t1))
    st = {g: s for g, s in group_stats(rows).items() if g != "all"}
    return {"kl_mean": max(s["kl_mean"] for s in st.values()), "top1_flip": max(s["top1_flip"] for s in st.values()), "per_group": st}


def ni_bound(a, b, delta=0.1, boot=1000, seed=0, blocks=None):
    """Paired one-sided non-inferiority of per-position values `a` (candidate) vs `b` (baseline): 95 % bootstrap upper bound of mean(a - (1 + delta) b) <= 0.
    blocks: one label per position; the bootstrap then resamples whole blocks (positions of one pass are correlated), else positions."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = a - (1.0 + delta) * b; n = d.size; m = d.mean()
    rng = np.random.default_rng(seed)
    if blocks is None:
        bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(boot)])
    else:
        inv = np.unique(np.asarray(blocks), return_inverse=True)[1]
        tot, cnt = np.bincount(inv, weights=d), np.bincount(inv).astype(np.float64); k = tot.size
        bs = np.array([tot[i].sum() / cnt[i].sum() for i in (rng.integers(0, k, k) for _ in range(boot))])
    hi = float(np.percentile(bs, 95))
    return {"margin_mean": float(m), "upper95": hi, "noninferior": bool(hi <= 0.0)}


def noninferiority(z, runs, v1_runs, delta=0.1, boot=1000, seed=0):
    """Paired non-inferiority of the candidate vs a V1 arm, both judged against the SAME reference (never V2 vs V1 directly):
    mean KL(ref||V2) <= (1+delta) * mean KL(ref||V1), and the same for top-1 flips; one-sided 95 % bootstrap bound over positions (paired)."""
    meta = json.loads(str(z["meta"])); a_kl, b_kl, a_f, b_f = [], [], [], []
    for n in range(len(meta["groups"])):
        idx, top, tail = z[f"idx{n}"], z[f"top{n}"], z[f"tail{n}"]
        k2, t2 = kl_vs_pack(idx, top, tail, runs[0][n]); k1, t1 = kl_vs_pack(idx, top, tail, v1_runs[0][n])
        a_kl.append(k2); b_kl.append(k1); a_f.append(1.0 - t2); b_f.append(1.0 - t1)
    out = {"delta": delta, "boot": boot}; ok = True
    for name, a, b in (("kl", np.concatenate(a_kl), np.concatenate(b_kl)), ("top1_flip", np.concatenate(a_f).astype(np.float64), np.concatenate(b_f).astype(np.float64))):
        r = ni_bound(a, b, delta, boot, seed)
        out[name] = {"v2_mean": float(a.mean()), "v1_mean": float(b.mean()), **r}; ok = ok and r["noninferior"]
    out["noninferior"] = bool(ok); return out


def evaluate(z, runs, kl_abs=KL_ABS, top1_abs=TOP1_ABS, mult=NOISE_MULT, floor_kl=FLOOR_KL, dither=None, v1_runs=None, ni_delta=0.1):
    """z: loaded reference npz; runs: list (>=1) of candidate logit lists. Returns the report core.
    dither: optional {"kl_mean", "top1_flip"} sensitivity floor (see dither_floor); v1_runs: optional V1 arm logits -> "noninferiority" summary (informational, not in the verdict).
    verdict = "VOID: floor" (never PASS) when the OFF-vs-OFF noise floor (candidate or reference) exceeds floor_kl KL."""
    meta = json.loads(str(z["meta"])); groups = meta["groups"]
    rows, nrows, refnoise = [], [], []
    for n, g in enumerate(groups):
        idx, top, tail = z[f"idx{n}"], z[f"top{n}"], z[f"tail{n}"]
        kl, t1 = kl_vs_pack(idx, top, tail, runs[0][n]); rows.append((g, kl, t1))
        if len(runs) > 1:                                  # candidate vs itself: its own nondeterminism
            ci, ct, cz = pack_ref(runs[0][n], meta["topk"])
            k2, t2 = kl_vs_pack(ci, ct, cz, runs[1][n]); nrows.append((g, k2, t2))
        if f"selfkl{n}" in z.files: refnoise.append((g, z[f"selfkl{n}"], z[f"selft1{n}"]))
    vs = group_stats(rows)
    ppl = {}
    if all(f"tgt{n}" in z.files for n in range(len(groups))):
        pr = {}
        for n, g in enumerate(groups):
            pr.setdefault(g, []).append((z[f"tgt{n}"], target_lp(runs[0][n], z[f"ids{n}"])))
        for g, v in list(pr.items()) + [("all", [x for vv in pr.values() for x in vv])]:
            ppl[g] = ppl_stats(np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v]))
    noise = {}
    if nrows: noise = group_stats(nrows)
    if refnoise:                                           # the reference's own floor counts too: max of both
        rn = group_stats(refnoise)
        for g, s in rn.items():
            c = noise.get(g)
            noise[g] = s if c is None else {"kl_mean": max(c["kl_mean"], s["kl_mean"]), "top1_flip": max(c["top1_flip"], s["top1_flip"])}
    ok, per = verdict(vs, noise, kl_abs, top1_abs, mult, (dither or {}).get("kl_mean", 0.0), (dither or {}).get("top1_flip", 0.0))
    floor = max((s["kl_mean"] for g, s in noise.items() if g != "all"), default=0.0)
    v = "VOID: floor" if floor > floor_kl else ("PASS" if ok else "FAIL")
    rep = {"verdict": v, "per_group": per, "vs_ref": vs, "ppl": ppl, "noise_floor": noise, "floor_kl_mean": floor, "floor_kl_max": floor_kl,
           "noise_runs": len(runs), "ref_meta": meta}
    if dither is not None: rep["dither_floor"] = dither
    if v1_runs is not None: rep["noninferiority"] = noninferiority(z, runs, v1_runs, ni_delta)
    return rep


def git_sha():
    try: return subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "--short", "HEAD"],
                               capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception: return None


def load_adapter(spec, arg):
    if spec.startswith("hf:"): return HFAdapter(spec[3:] or arg)
    mod, fn = spec.split(":")
    sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return getattr(importlib.import_module(mod), fn)(arg)


class HFAdapter:
    """Built-in adapter: transformers causal LM, eager forward on the whole sequence."""
    def __init__(self, path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(dev).eval(); self.dev = dev
    def tokenize(self, t): return self.tok(t, add_special_tokens=False)["input_ids"]
    def logits(self, ids):
        with self.torch.no_grad():
            return self.m(self.torch.tensor([ids], device=self.dev)).logits[0].float().cpu()


def det_default(no_det=False):
    """sharp gate: KYOJIN_DETERMINISTIC=1 for BOTH arms (reference and candidate run in this process), so run-to-run atomics noise does not widen the floor.
    An explicit value in the environment wins; --no-det / KYOJIN_GATE_DET=0 leaves it alone (serving keeps it OFF: decode +7.6 %, prefill -17.7 % on Strix)."""
    if no_det or os.environ.get("KYOJIN_GATE_DET", "1") == "0":
        return False
    os.environ.setdefault("KYOJIN_DETERMINISTIC", "1")
    pin_bf16_reduction()
    return os.environ["KYOJIN_DETERMINISTIC"] == "1"


def pin_bf16_reduction():
    """both arms: torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False (torch's default True lets a bf16 GEMM split-K reduce in bf16: a noise source the gate must not
    measure). Serving keeps torch's default. KYOJIN_GATE_BF16_REDUCE=1 leaves it alone. Returns True when pinned."""
    if os.environ.get("KYOJIN_GATE_BF16_REDUCE", "0") == "1":
        return False
    try:
        import torch
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        return True
    except Exception:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-det", action="store_true", help="do not set KYOJIN_DETERMINISTIC (default: ON for both arms)")
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("make-ref"); a.add_argument("--adapter", required=True); a.add_argument("--arg", default=""); a.add_argument("--out", required=True)
    a.add_argument("--topk", type=int, default=256, help="0 = full vocabulary (exact KL)"); a.add_argument("--repeat", type=int, default=2, help="2 = also record the reference's own noise")
    a.add_argument("--ctx-long", type=int, default=4096, help="tokens of the long prompt (0 = no long group)"); a.add_argument("--max-short", type=int, default=64, help="max short prompts")
    a.add_argument("--rows", default=None, help="token rows file (.npy/.npz/.safetensors [N,L] or .jsonl) added as group 'rows'; the ids are stored in the reference, so the candidate needs no tokenizer and no file")
    a.add_argument("--rows-n", type=int, default=0, help="first N rows only"); a.add_argument("--rows-len", type=int, default=0, help="first L tokens of each row")
    a.add_argument("--rows-only", action="store_true", help="skip the built-in prompts (no tokenizer needed at all)")
    c = sp.add_parser("check"); c.add_argument("--adapter", required=True); c.add_argument("--arg", default=""); c.add_argument("--ref", required=True)
    c.add_argument("--out", required=True); c.add_argument("--model", default="unnamed"); c.add_argument("--machine", default="unlabeled")
    c.add_argument("--runs", type=int, default=2, help="candidate runs; >=2 gives the noise floor"); c.add_argument("--kl-abs", type=float, default=KL_ABS)
    c.add_argument("--top1-abs", type=float, default=TOP1_ABS); c.add_argument("--noise-mult", type=float, default=NOISE_MULT)
    c.add_argument("--rows", default=None, help="optional: the rows file again (checked against the ids stored in the reference); default = use the stored ids")
    c.add_argument("--ctx-long", type=int, default=None, help="default: the value stored in the reference (else 4096)"); c.add_argument("--max-short", type=int, default=None, help="default: the value stored in the reference (else 64)")
    c.add_argument("--dither-kl", type=float, default=0.0, help="sensitivity floor: KL(cand || cand +-1 ULP dither) in nats; limit = max(noise, dither) * mult, kl_abs (0 = off)")
    c.add_argument("--dither-top1-flip", type=float, default=0.0, help="sensitivity floor: top-1 flip rate between the candidate and its dithered twin (0 = off)")
    c.add_argument("--dither-adapter", default=None, help="MOD:FACTORY of the dithered candidate; measures the floor itself (max with --dither-kl / --dither-top1-flip)"); c.add_argument("--dither-arg", default="")
    c.add_argument("--v1-adapter", default=None, help="MOD:FACTORY of a V1 arm: adds a paired non-inferiority summary vs the same reference (informational)"); c.add_argument("--v1-arg", default="")
    c.add_argument("--ni-delta", type=float, default=0.1, help="non-inferiority margin: V2 <= (1+delta) * V1")
    args = ap.parse_args(argv)
    deterministic = det_default(args.no_det)
    if args.cmd == "make-ref":
        rows = load_rows(args.rows, args.rows_n, args.rows_len) if args.rows else None
        if args.rows_only and not rows: print("quality_gate: --rows-only needs --rows", file=sys.stderr); return 3
        meta = make_ref(load_adapter(args.adapter, args.arg), args.out, args.topk, args.repeat, args.ctx_long, args.max_short, rows, not args.rows_only)
        print(json.dumps(meta)); return 0
    z = np.load(args.ref, allow_pickle=False)
    ad = load_adapter(args.adapter, args.arg)
    meta = json.loads(str(z["meta"]))
    nb = sum(1 for g in meta["groups"] if g != "rows")
    stored = [[int(x) for x in z[f"ids{n}"]] for n, g in enumerate(meta["groups"]) if g == "rows"]
    rows = load_rows(args.rows) if args.rows else stored       # cross-device: the ids travel inside the reference
    items = build_inputs(ad, args.ctx_long if args.ctx_long is not None else meta.get("long_tokens", 4096),
                         args.max_short if args.max_short is not None else meta.get("short_max", 64), rows, meta.get("builtin", nb > 0))
    if [g for g, _, _ in items] != meta["groups"] or any(not np.array_equal(z[f"ids{n}"], np.asarray(it[2], dtype=np.int32)) for n, it in enumerate(items)):
        print("quality_gate: the candidate tokenizer does not give the reference token ids; use one tokenizer for both", file=sys.stderr); return 3
    t0 = time.time()
    runs = [run_all(ad, items) for _ in range(max(1, args.runs))]
    if args.dither_adapter or args.v1_adapter:
        import gc
        del ad
        gc.collect()
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
            sys.modules["torch"].cuda.empty_cache()
    dither = None
    if args.dither_kl > 0 or args.dither_top1_flip > 0 or args.dither_adapter:
        dither = {"kl_mean": args.dither_kl, "top1_flip": args.dither_top1_flip}
        if args.dither_adapter:
            dad = load_adapter(args.dither_adapter, args.dither_arg)
            m = dither_floor(z, runs[0], run_all(dad, items))
            del dad
            import gc
            gc.collect()
            if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
                sys.modules["torch"].cuda.empty_cache()
            dither = {"kl_mean": max(dither["kl_mean"], m["kl_mean"]), "top1_flip": max(dither["top1_flip"], m["top1_flip"]), "per_group": m["per_group"]}
    v1_runs = run_all(load_adapter(args.v1_adapter, args.v1_arg), items) if args.v1_adapter else None
    rep = evaluate(z, runs, args.kl_abs, args.top1_abs, args.noise_mult, dither=dither, v1_runs=[v1_runs] if v1_runs else None, ni_delta=args.ni_delta)
    rep.update({"model": args.model, "machine": args.machine, "adapter": args.adapter.split(":")[0], "git": git_sha(), "python": platform.python_version(),
                "seconds": round(time.time() - t0, 1), "created": int(time.time()), "tool": "quality_gate/1", "deterministic": deterministic})
    if args.runs < 2: rep["warning"] = "single run: no candidate noise floor, only the absolute tolerances apply"
    json.dump(rep, open(args.out, "w"), indent=1)
    print(rep["verdict"], {g: (round(v["kl_mean"], 6), round(v["top1_flip"], 4)) for g, v in rep["per_group"].items()})
    return 3 if rep["verdict"].startswith("VOID") else (0 if rep["verdict"] == "PASS" else 2)


if __name__ == "__main__":
    sys.exit(main())
