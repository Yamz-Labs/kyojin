"""G5 gate over HTTP: N concurrent clients on one kyojin_core.server (any model). Usage: serve_users_bench.py URL [USERS=1,2,4,8] [N_NEW=128] [CTX_WORDS=0] [OUT.json]
Per N: every client streams a different greedy (temperature 0) chat request at once; reports aggregate tok/s (all tokens / wall time of the whole wave),
per-user tok/s, TTFT (min / median / max) under load, and whether each output equals the same request run ALONE (first differing char or None).
Start the server twice for the A/B:  --slots 1 (old, one at a time)  vs  --slots 8 (continuous batching).  CTX_WORDS > 0 prepends that many words of filler (a long prompt)."""
import json, statistics, sys, threading, time, urllib.request

url = sys.argv[1].rstrip("/")
USERS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,2,4,8").split(",")]
NN = int(sys.argv[3]) if len(sys.argv) > 3 else 128
CW = int(sys.argv[4]) if len(sys.argv) > 4 else 0
OUT = sys.argv[5] if len(sys.argv) > 5 else None
QS = ["Write a Python class Stack with push, pop, peek and is_empty.", "Explain what a hash table is.", "What is 17 times 23? Show the steps.",
      "Summarise the plot of Romeo and Juliet.", "List the days of the week in French and explain their origin.", "Give three tips to learn the guitar.",
      "Why is the sky blue?", "Write a short story about a lighthouse keeper."]
FILL = "The quick brown fox jumps over the lazy dog while the river keeps flowing past the old stone bridge. "


def req(i):
    q = QS[i % len(QS)]
    if CW:
        q = (FILL * (CW // 18 + 1))[:CW * 6] + f"\n\nIgnore the text above (user {i}). " + q
    return {"messages": [{"role": "user", "content": q}], "max_tokens": NN, "temperature": 0, "stream": True}


def one(i, res):
    t0 = time.time()
    r = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(req(i)).encode(), headers={"Content-Type": "application/json"})
    txt, first, n = [], None, 0
    with urllib.request.urlopen(r, timeout=3600) as f:
        for line in f:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ch = json.loads(line[6:]).get("choices") or []
            dl = ch[0]["delta"] if ch else {}
            d = dl.get("content") or dl.get("reasoning_content")          # a thinking model streams its text as reasoning_content
            if d:
                first = first or time.time(); txt.append(d); n += 1
    res[i] = dict(text="".join(txt), ttft=(first or time.time()) - t0, t_end=time.time(), t0=t0, n=n)


def wave(n):
    res = {}
    ts = [threading.Thread(target=one, args=(i, res)) for i in range(n)]
    t0 = time.time()
    [t.start() for t in ts]; [t.join() for t in ts]
    return res, max(r["t_end"] for r in res.values()) - t0


out = {}
# each prompt alone first: the identity reference and the single-user rate
solo_res = {}
for i in range(max(USERS)):
    d = {}; one(i, d); solo_res[i] = d[i]
s1 = solo_res[0]
print(f"solo user 0: {s1['n']} tok, ttft {s1['ttft']:.2f}s, {s1['n'] / max(s1['t_end'] - s1['t0'] - s1['ttft'], 1e-9):.1f} tok/s decode", flush=True)
for n in USERS:
    res, dt = wave(n)
    toks = sum(r["n"] for r in res.values())
    diffs = [next((k for k, (a, b) in enumerate(zip(res[i]["text"], solo_res[i]["text"])) if a != b), None if len(res[i]["text"]) == len(solo_res[i]["text"]) else min(len(res[i]["text"]), len(solo_res[i]["text"]))) for i in range(n)]
    tt = sorted(r["ttft"] for r in res.values())
    out[n] = dict(agg_tok_s=round(toks / dt, 2), per_user_tok_s=round(toks / dt / n, 2), wall_s=round(dt, 2), tokens=toks,
                  ttft_min=round(tt[0], 3), ttft_med=round(statistics.median(tt), 3), ttft_max=round(tt[-1], 3), first_diff_vs_solo=diffs)
    print(n, out[n], flush=True)
    if OUT:
        json.dump(out, open(OUT, "w"), indent=1)
