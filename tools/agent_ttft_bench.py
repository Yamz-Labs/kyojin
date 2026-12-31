"""G7 over HTTP: agent-style TTFT / prefix-cache bench on any OpenAI-compatible server (kyojin_core.server, llama-server, ...).  Stdlib only.

Usage: agent_ttft_bench.py URL [--bands 2K,8K,32K,64K,128K] [--agents 1,2,4] [--blob-tokens 2000] [--n-new 48] [--system-tokens 1000]
          [--replay SESSION.json] [--turn2] [--turn2-tokens 200] [--no-cases] [--no-cold] [--seed S] [--model M] [--json OUT.json] [--md OUT.md] [--verbose]

Modes (all greedy, temperature 0, stream + include_usage; TTFT = first streamed content/reasoning_content delta; prefill tok/s = (prompt-cached)/TTFT):
 grow (default)  simulated agent: turn 0 = system + task, every turn resends the WHOLE conversation = previous messages + the assistant reply (as streamed)
                 + a new tool-result blob (<= --blob-tokens, shrunk so the prompt lands on the next band).  A band is reached at the first turn with
                 prompt_tokens >= 0.97 * target.  At every band turn:
                   warm  = that turn (cache of the previous turn);   cold = SAME messages with a random nonce at the start of the system prompt (new
                   nonce per request), run after the growth pass;   first_diff = warm vs cold greedy text (None = identical).
                   edit    = same messages, ONE early-middle tool result changed -> expect a PARTIAL hit; reports cached fraction vs the expected one
                             (share of the prompt before the edit).
                   compact = old turns replaced by a short summary (system + summary + last message) -> new prefix; reports cached tokens/TTFT vs cold.
 --replay FILE   replay a recorded agent session: JSON {"messages": [...], "tools": [...]?}; one request per assistant message (messages before it, the
                 recorded assistant reply is NOT regenerated: history = the recording), plus the full list if it ends on a non-assistant message.
                 Reports per-turn cached/TTFT and the session reuse (sum cached / sum prompt, gufo's "95.9%"); cold/edit/compact cases at the last turn.
 --turn2         per band, fresh conversation: turn 1 = one prompt of ~band tokens (cold prefill), turn 2 = + reply + --turn2-tokens new tokens: cold vs turn-2 TTFT.
 --agents 1,2,4  runs the chosen mode with N concurrent agents (distinct conversations, one run per N); per-agent decode tok/s, TTFT p50/p90/p95.
Output: JSON (args, runs[]: rows, cases, turns, summary, errors) + markdown tables on stdout.  Exit 1 if any request failed.
Server needed: ctx >= largest band + blob + n_new (128K band -> --ctx ~135000; 250K -> ~255000), prefix cache on.  Rerunning is safe: the seed is in the system prompt."""
import argparse, hashlib, json, random, statistics, sys, threading, time, urllib.request

WORDS = ("alpha bravo cargo delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango uniform victor "
         "whiskey xray yankee zulu error warn info debug trace socket thread buffer cache queue stream parse token index offset module config "
         "result status path file line column value key hash match patch build test deploy retry timeout mutex lock page frame block chunk").split()


def parse_size(s):
    s = s.strip().upper()
    return int(float(s[:-1]) * 1024) if s.endswith("K") else int(s)


def make_blob(rng, tokens, tpc):
    """A tool-result-looking text of about `tokens` tokens (tpc = tokens per char, calibrated from the server)."""
    n_chars = max(int(tokens / max(tpc, 1e-3)), 40)
    out, n, i = [], 0, rng.randrange(10 ** 6)
    while n < n_chars:
        i += 1
        ln = f"{i:06d} {rng.choice(WORDS)}{rng.randrange(1000)} {rng.choice(WORDS)} {rng.choice(WORDS)}{rng.randrange(100)} 0x{rng.randrange(1 << 32):08x} {rng.choice(WORDS)}"
        out.append(ln); n += len(ln) + 1
    return "\n".join(out)


def clen(m):
    c = m.get("content")
    return len(c) if isinstance(c, str) else len(json.dumps(m))


def prefix_system(msgs, text):
    """Copy of msgs with `text` at the very start of the system prompt (a new system message if there is none / it is not a plain string)."""
    m = [dict(x) for x in msgs]
    if m and m[0].get("role") == "system" and isinstance(m[0].get("content"), str):
        m[0]["content"] = text + m[0]["content"]
    else:
        m.insert(0, {"role": "system", "content": text})
    return m


def chat(args, messages, n_new=None, timeout=7200):
    """One streamed greedy request.  Returns dict(text, content, ttft, total, decode_tok_s, prompt_tokens, cached_tokens, completion_tokens, sha)."""
    body = {"messages": messages, "max_tokens": n_new or args.n_new, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    body.update(args.extra)
    if args.model:
        body["model"] = args.model
    t0 = time.time()
    r = urllib.request.Request(args.url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    reason, content, first, nchunk, usage = [], [], None, 0, {}
    with urllib.request.urlopen(r, timeout=timeout) as f:
        for line in f:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            j = json.loads(line[6:])
            if j.get("usage"):
                usage = j["usage"]
            ch = j.get("choices") or []
            dl = ch[0].get("delta", {}) if ch else {}
            rc, c = dl.get("reasoning_content"), dl.get("content")
            if rc or c:                                              # a thinking model streams its text as reasoning_content: count it too
                first = first or time.time(); nchunk += 1
                if rc: reason.append(rc)
                if c: content.append(c)
    t1, first = time.time(), (first or time.time())
    ncomp = usage.get("completion_tokens") or nchunk
    text = "".join(reason) + "".join(content)
    return dict(text=text, content="".join(content) or "".join(reason), ttft=first - t0, total=t1 - t0,
                decode_tok_s=((ncomp - 1) / (t1 - first)) if ncomp > 1 and t1 > first else None,
                prompt_tokens=usage.get("prompt_tokens"), completion_tokens=ncomp, sha=hashlib.sha256(text.encode()).hexdigest()[:16],
                cached_tokens=((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)


def brief(r):
    P = r["prompt_tokens"]
    return dict(prompt_tokens=P, cached_tokens=r["cached_tokens"], cached_frac=(r["cached_tokens"] / P if P else None), ttft=r["ttft"], decode_tok_s=r["decode_tok_s"])


def first_diff(a, b):
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return k if k is not None else (None if len(a) == len(b) else min(len(a), len(b)))


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs: return None
    k = (len(xs) - 1) * p / 100
    lo = int(k); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


# ------------------------------------------------------------------ cases at a point of the conversation (edit-in-the-middle, compaction)
def run_cases(args, msgs, n, rng, tpc):
    """After the warm request for msgs[:n] (cache holds it): edit one middle message, and a compacted conversation.  Does not touch msgs."""
    m = msgs[:n]
    cand = [i for i in range(1, n - 1) if m[i].get("role") != "assistant" and isinstance(m[i].get("content"), str)]
    out, compact_msgs = {}, None
    if cand:
        e = min(cand, key=lambda i: abs(i - n // 2))
        ed = [dict(x) for x in m]; ed[e]["content"] = "[edited] " + ed[e]["content"]
        tot = sum(clen(x) for x in m)
        r = chat(args, ed)
        out["edit"] = dict(brief(r), edit_msg=e, expected_frac=sum(clen(x) for x in m[:e]) / tot)
    if n >= 3:
        summ = "Summary of the work so far: " + make_blob(rng, args.summary_tokens, tpc)
        compact_msgs = [dict(m[0]), {"role": "user", "content": summ}, dict(m[-1])]
        r = chat(args, compact_msgs)
        out["compact"] = brief(r)
    return out, compact_msgs


def mark_point(args, st, label, n, r, rng, tpc):
    bt = dict(band=label, turn=r["turn"], n_msgs=n, warm_text=r["text"])
    if args.cases:
        bt["cases"], bt["compact_msgs"] = run_cases(args, st["msgs"], n, rng, tpc)
    st["band_turns"].append(bt)


# ------------------------------------------------------------------ warm pass of one agent
def run_agent(a, args, bands, replay, seed, res):
    rng = random.Random(f"{seed}-{a}")
    tag = f"[session {seed}-{a}] "
    tpc = 0.3                                                         # tokens per char, first guess; recalibrated after each turn
    st = dict(turns=[], band_turns=[], msgs=[], error=None)
    res[a] = st
    try:
        if replay:
            full = prefix_system(replay["messages"], tag)
            idx = [i for i, m in enumerate(full) if m.get("role") == "assistant" and i > 0]
            if full[-1].get("role") != "assistant":
                idx.append(len(full))
            st["msgs"] = full
            for k, n in enumerate(idx):
                r = chat(args, full[:n]); r.update(turn=k, n_msgs=n)
                st["turns"].append({x: v for x, v in r.items() if x != "text"})
                P = r["prompt_tokens"] or 0
                tpc = P / max(sum(clen(x) for x in full[:n]), 1) if P else tpc
                if k == len(idx) - 1:
                    mark_point(args, st, P, n, r, rng, tpc)
                if args.verbose:
                    print(f"  agent {a} replay turn {k}: prompt {P} cached {r['cached_tokens']} ttft {r['ttft']:.2f}s", flush=True)
            return
        msgs = st["msgs"]
        msgs += [{"role": "system", "content": tag + "You are a coding agent working in a large repository. Use the tool results below to answer. Keep replies short.\n"
                  + make_blob(rng, args.system_tokens, tpc)},
                 {"role": "user", "content": f"Task {a}: find why the build is slow and say what to change. Reply in one short sentence."}]
        i = 0
        while i < len(bands):
            r = chat(args, msgs); r.update(turn=len(st["turns"]), n_msgs=len(msgs))
            st["turns"].append({x: v for x, v in r.items() if x != "text"})
            P = r["prompt_tokens"] or 0
            tpc = P / max(sum(clen(x) for x in msgs), 1) if P else tpc
            while i < len(bands) and P >= 0.97 * bands[i]:           # one turn may cover several bands
                mark_point(args, st, bands[i], len(msgs), r, rng, tpc); i += 1
            if i >= len(bands):
                break
            msgs.append({"role": "assistant", "content": r["content"]})
            blob = min(args.blob_tokens, max(bands[i] - P - r["completion_tokens"] - 30, 64))
            msgs.append({"role": "user", "content": f"Tool result (call {len(st['turns'])}):\n" + make_blob(rng, blob, tpc) + "\nContinue; one short sentence."})
            if args.verbose:
                print(f"  agent {a} turn {r['turn']}: prompt {P} cached {r['cached_tokens']} ttft {r['ttft']:.2f}s", flush=True)
    except Exception as e:                                            # keep what we have; the report says where it stopped
        st["error"] = repr(e)


def run_cold(a, args, st, errs):
    """Cold pass for agent `a`: replay each point's exact messages, nonce at the start of the system prompt (new nonce per request)."""
    for bt in st["band_turns"]:
        try:
            bt["cold"] = chat(args, prefix_system(st["msgs"][:bt["n_msgs"]], f"[nonce {random.getrandbits(64):016x}] "))
            if bt.get("compact_msgs"):
                bt["compact_cold"] = chat(args, prefix_system(bt["compact_msgs"], f"[nonce {random.getrandbits(64):016x}] "))
        except Exception as e:
            bt.setdefault("cold", dict(error=repr(e))); errs.append(f"agent {a} cold: {e!r}")


# ------------------------------------------------------------------ turn-2 mode
def run_turn2(a, args, bands, seed, res):
    rng = random.Random(f"{seed}-{a}")
    st = res[a] = dict(rows=[], error=None)
    try:
        probe = make_blob(rng, 1500, 0.3)                              # small request to calibrate tokens per char (cheap, before any 100K+ prefill)
        P0 = chat(args, [{"role": "system", "content": f"[probe {seed}-{a}] " + probe}, {"role": "user", "content": "ok?"}], 4)["prompt_tokens"]
        tpc = P0 / (len(probe) + 30)
        for b in bands:
            sysm = f"[turn2 {seed}-{a}-{b}] You are a coding agent.\n" + make_blob(rng, max(b - 80, 100), tpc)
            msgs = [{"role": "system", "content": sysm}, {"role": "user", "content": "Summarise the log in one sentence."}]
            r1 = chat(args, msgs)
            msgs += [{"role": "assistant", "content": r1["content"]}, {"role": "user", "content": "Tool result:\n" + make_blob(rng, args.turn2_tokens, tpc) + "\nContinue."}]
            r2 = chat(args, msgs)
            st["rows"].append(dict(agent=a, band=b, prompt1=r1["prompt_tokens"], prompt2=r2["prompt_tokens"], cached2=r2["cached_tokens"],
                                   cached_frac2=(r2["cached_tokens"] / r2["prompt_tokens"] if r2["prompt_tokens"] else None), ttft1=r1["ttft"], ttft2=r2["ttft"],
                                   speedup=(r1["ttft"] / r2["ttft"] if r2["ttft"] else None), cached1=r1["cached_tokens"],
                                   prefill_tok_s1=(r1["prompt_tokens"] - r1["cached_tokens"]) / r1["ttft"] if r1["ttft"] and r1["prompt_tokens"] else None,
                                   decode_tok_s=r2["decode_tok_s"]))
    except Exception as e:
        st["error"] = repr(e)


# ------------------------------------------------------------------ reporting
def build_rows(res):
    rows = []
    for a in sorted(res):
        st = res[a]
        for bt in st["band_turns"]:
            w, c = st["turns"][bt["turn"]], bt.get("cold") or {}
            P, ca = w["prompt_tokens"], w["cached_tokens"]
            suf = (P - ca) if P else None
            row = dict(agent=a, band=bt["band"], turn=bt["turn"], prompt_tokens=P, cached_tokens=ca, cached_frac=(ca / P if P else None),
                       warm_ttft=w["ttft"], cold_ttft=c.get("ttft"), cold_cached_tokens=c.get("cached_tokens"), cold_prompt_tokens=c.get("prompt_tokens"),
                       speedup=(c["ttft"] / w["ttft"] if c.get("ttft") and w["ttft"] else None), suffix_tokens=suf,
                       warm_prefill_tok_s=(suf / w["ttft"] if suf and w["ttft"] else None),
                       cold_prefill_tok_s=(c["prompt_tokens"] / c["ttft"] if c.get("ttft") and c.get("prompt_tokens") else None),
                       decode_tok_s=w["decode_tok_s"], first_diff=(first_diff(bt["warm_text"], c["text"]) if "text" in c else "n/a"),
                       warm_sha=hashlib.sha256(bt["warm_text"].encode()).hexdigest()[:16], cold_sha=c.get("sha"), error=c.get("error"))
            cs = bt.get("cases") or {}
            if "edit" in cs:
                row["edit"] = dict(cs["edit"], cold_ttft=c.get("ttft"), speedup=(c["ttft"] / cs["edit"]["ttft"] if c.get("ttft") else None))
            if "compact" in cs:
                cc = bt.get("compact_cold") or {}
                row["compact"] = dict(cs["compact"], cold_ttft=cc.get("ttft"), cold_cached_tokens=cc.get("cached_tokens"))
            rows.append(row)
    return rows


def summarize(res):
    per, allt, allt_w = {}, [], []
    for a, st in sorted(res.items()):
        T = st["turns"]
        tt = [t["ttft"] for t in T[1:]]                                # turn 0 is always cold: excluded from the warm percentiles
        per[a] = dict(turns=len(T), ttft_p50=pct(tt, 50), ttft_p90=pct(tt, 90), ttft_p95=pct(tt, 95),
                      decode_tok_s=pct([t["decode_tok_s"] for t in T], 50), prompt_tokens=sum(t["prompt_tokens"] or 0 for t in T),
                      cached_tokens=sum(t["cached_tokens"] for t in T))
        per[a]["reuse"] = per[a]["cached_tokens"] / per[a]["prompt_tokens"] if per[a]["prompt_tokens"] else None
        allt += tt
    d = [p["decode_tok_s"] for p in per.values() if p["decode_tok_s"]]
    return dict(per_agent=per, ttft_p50=pct(allt, 50), ttft_p90=pct(allt, 90), ttft_p95=pct(allt, 95), decode_tok_s_sum=sum(d) if d else None,
                reuse=(sum(p["cached_tokens"] for p in per.values()) / max(sum(p["prompt_tokens"] for p in per.values()), 1)))


def f(x, p=2, none="-"):
    return none if x is None else f"{x:.{p}f}"


def kb(b):
    return f"{b / 1024:.0f}K" if b >= 1024 else str(b)


def markdown(run):
    n, L = run["agents"], []
    L.append(f"### {n} agent(s)" + (f"  (wall {run['wall_s']} s)" if run.get("wall_s") else ""))
    if run["rows"]:
        L.append("| band | agent | turn | prompt tok | cached frac | cold TTFT s | warm TTFT s | speedup | warm prefill tok/s (suffix) | decode tok/s | first_diff |\n|---|---|---|---|---|---|---|---|---|---|---|")
        L += [f"| {kb(r['band'])} | {r['agent']} | {r['turn']} | {r['prompt_tokens']} | {f(r['cached_frac'], 3)} | {f(r['cold_ttft'])} | {f(r['warm_ttft'])} | "
              f"{f(r['speedup'], 1)}x | {f(r['warm_prefill_tok_s'], 0)} | {f(r['decode_tok_s'], 1)} | {r['first_diff']} |" for r in run["rows"]]
        cs = [r for r in run["rows"] if "edit" in r or "compact" in r]
        if cs:
            L.append("\nEdit-in-the-middle (one early tool result changed) and compaction (old turns -> summary):\n")
            L.append("| band | agent | edit: cached frac | expected frac | edit TTFT s | cold TTFT s | compact: prompt tok | cached tok | compact TTFT s | compact cold TTFT s |\n|---|---|---|---|---|---|---|---|---|---|")
            for r in cs:
                e, c = r.get("edit") or {}, r.get("compact") or {}
                L.append(f"| {kb(r['band'])} | {r['agent']} | {f(e.get('cached_frac'), 3)} | {f(e.get('expected_frac'), 3)} | {f(e.get('ttft'))} | {f(e.get('cold_ttft'))} | "
                         f"{c.get('prompt_tokens', '-')} | {c.get('cached_tokens', '-')} | {f(c.get('ttft'))} | {f(c.get('cold_ttft'))} |")
    if run.get("turn2"):
        L.append("| band | agent | turn-1 prompt | turn-1 (cold) TTFT s | turn-2 prompt | cached frac | turn-2 TTFT s | speedup | decode tok/s |\n|---|---|---|---|---|---|---|---|---|")
        L += [f"| {kb(r['band'])} | {r['agent']} | {r['prompt1']} | {f(r['ttft1'])} | {r['prompt2']} | {f(r['cached_frac2'], 3)} | {f(r['ttft2'])} | {f(r['speedup'], 1)}x | {f(r['decode_tok_s'], 1)} |" for r in run["turn2"]]
    s = run.get("summary")
    if s:
        L.append("\n| agent | turns | TTFT p50 s | p90 | p95 | decode tok/s | reuse (cached/prompt tok) |\n|---|---|---|---|---|---|---|")
        L += [f"| {a} | {p['turns']} | {f(p['ttft_p50'])} | {f(p['ttft_p90'])} | {f(p['ttft_p95'])} | {f(p['decode_tok_s'], 1)} | {f(p['reuse'], 3)} |" for a, p in s["per_agent"].items()]
        L.append(f"| all | | {f(s['ttft_p50'])} | {f(s['ttft_p90'])} | {f(s['ttft_p95'])} | {f(s['decode_tok_s_sum'], 1)} (sum) | {f(s['reuse'], 3)} |")
    for e in run["errors"]:
        L.append(f"\n**ERROR** {e}")
    return "\n".join(L)


def run_once(args, n, bands, replay):
    seed = f"{args.seed}-n{n}"
    t0, res, errs = time.time(), {}, []
    if args.turn2:
        ts = [threading.Thread(target=run_turn2, args=(a, args, bands, seed, res)) for a in range(n)]
        [t.start() for t in ts]; [t.join() for t in ts]
        errs = [f"agent {a}: {s['error']}" for a, s in sorted(res.items()) if s["error"]]
        return dict(agents=n, wall_s=round(time.time() - t0, 1), rows=[], turn2=[r for a in sorted(res) for r in res[a]["rows"]], errors=errs)
    ts = [threading.Thread(target=run_agent, args=(a, args, bands, replay, seed, res)) for a in range(n)]
    [t.start() for t in ts]; [t.join() for t in ts]
    errs = [f"agent {a}: {s['error']}" for a, s in sorted(res.items()) if s["error"]]
    if not args.no_cold:
        ts = [threading.Thread(target=run_cold, args=(a, args, res[a], errs)) for a in res]
        [t.start() for t in ts]; [t.join() for t in ts]
    return dict(agents=n, wall_s=round(time.time() - t0, 1), rows=build_rows(res), summary=summarize(res), errors=errs,
                turns={a: s["turns"] for a, s in res.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("url"); ap.add_argument("--bands", default="2K,8K,32K,64K,128K"); ap.add_argument("--agents", default="1", help="e.g. 1 or 1,2,4")
    ap.add_argument("--blob-tokens", type=int, default=2000); ap.add_argument("--system-tokens", type=int, default=1000); ap.add_argument("--n-new", type=int, default=48)
    ap.add_argument("--summary-tokens", type=int, default=300); ap.add_argument("--turn2-tokens", type=int, default=200)
    ap.add_argument("--replay", default=None); ap.add_argument("--turn2", action="store_true"); ap.add_argument("--no-cases", action="store_true")
    ap.add_argument("--no-cold", action="store_true"); ap.add_argument("--seed", default=None); ap.add_argument("--model", default=None)
    ap.add_argument("--json", default=None); ap.add_argument("--md", default=None); ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    args.url = args.url.rstrip("/")
    args.cases = not args.no_cases
    args.seed = args.seed or f"{int(time.time())}"                    # the seed is in the system prompt: a rerun never hits the previous run's cache
    bands = sorted(parse_size(b) for b in args.bands.split(","))
    replay = json.load(open(args.replay)) if args.replay else None
    args.extra = {k: replay[k] for k in ("tools", "tool_choice") if replay and k in replay}
    runs = []
    for n in [int(x) for x in str(args.agents).split(",")]:
        runs.append(run_once(args, n, bands, replay))
        print(markdown(runs[-1]), flush=True)
    out = dict(args={k: v for k, v in vars(args).items() if k != "extra"}, bands=bands, runs=runs, errors=[e for r in runs for e in r["errors"]])
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)
    if args.md:
        open(args.md, "w").write("\n\n".join(markdown(r) for r in runs) + "\n")
    return out


if __name__ == "__main__":
    o = main()
    sys.exit(1 if o["errors"] else 0)
