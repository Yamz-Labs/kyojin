"""Spec policy A/B on core, ONE process, arms switched by env at call time (spec/policy.py reads its flags per generate()).

One pack load, one SessionPool session with the server's own decoder (built with the policy on, so its verify rows are armed up to maxd + 1),
plus one plain session (KYOJIN_SPEC=0) for the greedy reference. Per prompt every arm runs back to back (same minute), so drift cannot open a gap.
Prompt classes: nprose / ncode = matrix_bench natural corpus Haystack (--mb-dir: a tools/ dir whose matrix_bench.py has the natural corpus, trunk
644f2b50+) sent raw as matrix_bench sends it; hay = the old random-word Haystack of this tree; corpus = the spec_round_prof prompt (repo docs +
"Write a 300-word story"); code / prose = the corpus file (--corpus-dir: code.txt / prose.txt) + a code / a prose request (chat template).
A greedy diff is reported with the plain top-2 logit margin at that position (a near tie or not).

  spec_policy_ab.py PACK OUT.txt [--ctx 1024,5120,32768] [--classes hay,corpus,code,prose] [--new 128] [--ctx32-classes hay,corpus]
Arms: SPA_ARMS='name=K=V+K2=V2;...' (default: fixed=KYOJIN_SPEC_POLICY=0;policy=); plain runs where --plain-ctx lists the context.
Per cell: tok/s (emit stamps 5 .. last), accepted / drafted, tokens per verify round, policy stats, first greedy diff vs plain (or vs the first arm).
"""
import argparse, json, os, sys, time

os.environ.setdefault("KYOJIN_SPEC_POLICY", "1")                 # opt-in policy: the decoder is built with it (arms switch it per call)
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ASK = {"corpus": "\n\nWrite a 300-word story about a lighthouse.",
       "code": "\n\nWrite a Python class implementing an LRU cache with get, put and a capacity, with docstrings and three unit tests.",
       "prose": "\n\nWrite a 300-word story about a lighthouse keeper who finds a letter."}


def docs_corpus():
    import glob
    fs = [os.path.join(ROOT, "README.md")] + sorted(glob.glob(os.path.join(ROOT, "docs", "**", "*.md"), recursive=True))
    t = "\n\n".join(open(f, errors="replace").read() for f in fs if os.path.isfile(f))
    return (t + "\n\n") * (200000 // max(len(t), 1) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack"); ap.add_argument("out")
    ap.add_argument("--ctx", default="1024,5120,32768"); ap.add_argument("--classes", default="hay,corpus,code,prose")
    ap.add_argument("--ctx32-classes", default="hay,corpus"); ap.add_argument("--plain-ctx", default="1024,5120")
    ap.add_argument("--new", type=int, default=128); ap.add_argument("--corpus-dir", default=""); ap.add_argument("--mb-dir", default="")
    ap.add_argument("--margin-max-ctx", type=int, default=8192)
    ap.add_argument("--reps", type=int, default=1, help="ABAB: every arm runs --reps times per prompt, interleaved (A B A B ...)")
    a = ap.parse_args()
    from kyojin_core.server.graph_engine import load_pack
    from kyojin_core.graph.sessions import SessionPool
    from kyojin_core.chat import registry
    from matrix_bench import Haystack
    import subprocess
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or "nogit"
    out = open(a.out, "w")

    def say(s):
        print(s, flush=True); out.write(s + "\n"); out.flush()
    t_start = time.time()
    say(f"tree {ROOT} sha {sha}")
    pk = load_pack(a.pack, "cuda", None)
    def raw(s):
        e = pk.tokenizer.encode(s)
        return list(getattr(e, "ids", e))                             # a tokenizers.Tokenizer returns an Encoding
    try:
        fam = registry.get_family(pk.family, tokenizer=pk.tokenizer, model_dir=a.pack)
        fam.render({"messages": [{"role": "user", "content": "hi"}]})
        chat = lambda s: pk.tokenizer.encode(fam.render({"messages": [{"role": "user", "content": s}]}).prompt)
    except Exception as e:                                            # a pack without a chat family (raw classes only)
        say(f"no chat family ({type(e).__name__}: {e}): chat classes use the raw text")
        chat = raw
    texts = {"corpus": docs_corpus()}
    if "hay" in a.classes.split(","):                               # the old random-word Haystack (trees before the natural corpus)
        texts["hay"] = Haystack(seed=0).prefix(400000)
    if a.mb_dir:
        import importlib.util
        spec = importlib.util.spec_from_file_location("mb_nat", os.path.join(a.mb_dir, "matrix_bench.py"))
        mb = importlib.util.module_from_spec(spec); spec.loader.exec_module(mb)
        for kind in ("prose", "code"):
            h = mb.Haystack(seed=0, kind=kind)
            n = 1 << 21
            while n > 1000:
                try:
                    texts["n" + kind] = h.prefix(n); break
                except Exception:
                    n //= 2
            say(f"natural {kind}: {len(texts.get('n' + kind, ''))} chars")
    for c in ("code", "prose"):
        f = os.path.join(a.corpus_dir, f"{c}.txt")
        if os.path.isfile(f):
            t = open(f, errors="replace").read()
            texts[c] = (t + "\n\n") * (400000 // max(len(t), 1) + 1)

    def prompt(cls, d):
        rawc = cls in ("hay", "nprose", "ncode")
        enc = raw if rawc else chat
        body = texts[cls]
        n = d * 4
        if rawc and len(body) < d * 3:
            return None
        mk = (lambda n: enc(body[:n])) if rawc else (lambda n: enc(body[:n] + ASK[cls]))
        ids = mk(n)
        while abs(len(ids) - d) > 64 and n > 100:
            n = int(n * d / len(ids)); ids = mk(n)
        return ids
    ctxs = [int(x) for x in a.ctx.split(",") if x]
    arms = {}
    for part in (os.environ.get("SPA_ARMS") or "fixed=KYOJIN_SPEC_POLICY=0;policy=").split(";"):
        nm, _, env = part.partition("=")
        arms[nm] = dict(kv.split("=", 1) for kv in env.split("+") if "=" in kv)
    keys = sorted({k for e in arms.values() for k in e})
    base_env = {k: os.environ.get(k) for k in keys}
    pool = SessionPool(pk.graph, pk.backend, pk.weights, pk.new_state, max_ctx=max(ctxs) + 4096, max_sessions=2)
    sid = pool.open(); gs = pool.decoder(sid)
    warm = chat("Say hello.")
    cost = gs.warmup(warm, extra=2048) if hasattr(gs, "warmup") else {}
    say(f"decoder {type(gs).__name__} depth {getattr(gs, 'depth', None)} vdepth {getattr(gs, 'vdepth', None)} pcap {getattr(gs, 'pcap', None)} "
        f"warmup ms {json.dumps({str(k): round(v * 1e3, 2) for k, v in cost.items()})}")
    os.environ["KYOJIN_SPEC"] = "0"
    psid = pool.open(); pd = pool.decoder(psid)
    os.environ.pop("KYOJIN_SPEC")
    say(f"plain decoder {type(pd).__name__}")
    rep = chat("Repeat this list exactly three times: alpha beta gamma delta epsilon zeta eta theta iota kappa.")
    for _ in range(2):
        pool.stream(sid, rep, 96, reserve_ahead=2048)           # drafter graphs of every R + the deep tier, outside the timed cells
    pool.stream(psid, warm, 8, reserve_ahead=2048)

    def run(s, ids):
        stamps, tt = [], []

        def em(x):
            for t in x:
                stamps.append(time.perf_counter()); tt.append(int(t))
            return len(tt) >= a.new
        t_call = time.perf_counter()
        pool.stream(s, ids, a.new + 1, emit=em, reserve_ahead=2048)
        dec = (len(stamps) - 5) / (stamps[-1] - stamps[4]) if len(stamps) > 8 else float("nan")
        run.pf = len(ids) / (stamps[0] - t_call) if stamps else float("nan")      # prefill tok/s (prompt / time to first token)
        return dec, tt
    res = []
    for d in ctxs:
        for cls in [c for c in a.classes.split(",") if c in texts]:
            if d > 16384 and cls not in a.ctx32_classes.split(","):
                continue
            ids = prompt(cls, d)
            if ids is None:
                say(f"cell {cls} {d}: corpus too short, skipped")
                continue
            ref = None
            if str(d) in a.plain_ctx.split(","):
                pdec, ref = run(psid, ids)
                say(f"cell {cls} {len(ids)} plain {pdec:.2f} tok/s")
                res.append(dict(cls=cls, ctx=len(ids), arm="plain", tok_s=pdec, prefill_tok_s=round(run.pf, 1)))
            first = None
            for rep_i, (arm, env) in [(r_, ae) for r_ in range(a.reps) for ae in arms.items()]:
                for k in keys:
                    os.environ.pop(k, None)
                    if base_env[k] is not None:
                        os.environ[k] = base_env[k]
                os.environ.update(env)
                dec, tt = run(sid, ids)
                sst = pool.sess[sid].get("spec_stats") or {}
                ps = {k: v for k, v in (gs.stats() if hasattr(gs, "stats") else {}).items() if k.startswith(("ng_", "head_", "deep_", "plain_", "off_", "probes", "fill_ms", "step_ms"))}
                first = first or tt
                cmp = ref if ref is not None else first
                fd = next((j for j, (x, y) in enumerate(zip(tt, cmp)) if x != y), None)
                margin = None
                if fd is not None and len(ids) <= a.margin_max_ctx:       # plain logits at the diverging position: top-2 gap (a near tie flips on row count)
                    cap = {}

                    def pick(row):
                        v = row.float().reshape(-1).topk(2)
                        cap["m"] = float(v.values[0] - v.values[1]); return int(v.indices[0])
                    pool.stream(psid, ids + cmp[:fd], 1, pick=pick, reserve_ahead=16)
                    margin = round(cap.get("m", float("nan")), 4)
                vr = max(1, sst.get("verify_rounds", 0) or 0)
                row = dict(cls=cls, ctx=len(ids), arm=arm, tok_s=round(dec, 2), prefill_tok_s=round(run.pf, 1), acc=sst.get("accepted"), drafted=sst.get("drafted"), vrounds=sst.get("verify_rounds"),
                           tok_per_verify=round((sst.get("accepted", 0) + sst.get("verify_rounds", 0)) / vr, 2), first_diff=fd, margin=margin, vs="plain" if ref is not None else "first_arm", rep=rep_i, **ps)
                res.append(row)
                say("cell " + json.dumps(row))
            for k in keys:
                os.environ.pop(k, None)
                if base_env[k] is not None:
                    os.environ[k] = base_env[k]
    say("summary tok/s (cls ctx: arm=tok/s)")
    cells = {}
    for r in res:
        cells.setdefault((r["cls"], r["ctx"]), {}).setdefault(r["arm"], []).append(r["tok_s"])
    for (c, n), v in cells.items():
        say(f"  {c:7s} {n:6d}: " + "  ".join(f"{k}={sum(x) / len(x):.1f}" + (f" [{'/'.join(f'{y:.1f}' for y in x)}]" if len(x) > 1 else "") for k, x in v.items()))
    say(f"wall {time.time() - t_start:.0f} s")
    out.close()


if __name__ == "__main__":
    main()
