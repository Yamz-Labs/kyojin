"""Fast multi-user served check (no solo identity pass): N concurrent streaming greedy chats, aggregate tok/s of the wave and of its decode phase.
usage: users_wave.py URL USERS=8,32,100 [N_NEW=256] [OUT.json]
decode tok/s = tokens after every client got its first token / time from the last first-token to the last end."""
import json, sys, threading, time, urllib.request

url = sys.argv[1].rstrip("/")
USERS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "8").split(",")]
NN = int(sys.argv[3]) if len(sys.argv) > 3 else 256
OUT = sys.argv[4] if len(sys.argv) > 4 else None
QS = ["Write a Python class Stack with push, pop, peek and is_empty.", "Explain what a hash table is.", "What is 17 times 23? Show the steps.",
      "Summarise the plot of Romeo and Juliet.", "List the days of the week in French and explain their origin.", "Give three tips to learn the guitar.",
      "Why is the sky blue?", "Write a short story about a lighthouse keeper."]


def one(i, res):
    body = {"messages": [{"role": "user", "content": QS[i % len(QS)] + f" (user {i})"}], "max_tokens": NN, "temperature": 0, "stream": True}
    r = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    first, n = None, 0
    with urllib.request.urlopen(r, timeout=3600) as f:
        for line in f:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            ch = json.loads(line[6:]).get("choices") or []
            dl = ch[0]["delta"] if ch else {}
            if dl.get("content") or dl.get("reasoning_content"):
                first = first or time.time()
                n += 1
    res[i] = (first or time.time(), time.time(), n)


out = {}
for n in USERS:
    res = {}
    ts = [threading.Thread(target=one, args=(i, res)) for i in range(n)]
    t0 = time.time()
    [t.start() for t in ts]
    [t.join() for t in ts]
    end = max(r[1] for r in res.values())
    toks = sum(r[2] for r in res.values())
    lf = max(r[0] for r in res.values())
    dec = sum(max(0, r[2] - 1) for r in res.values() if r[1] > lf)
    row = {"users": n, "tokens": toks, "wall": round(end - t0, 2), "agg": round(toks / (end - t0), 1), "ttft_max": round(lf - t0, 2),
           "dec_agg": round(dec / max(1e-9, end - lf), 1)}
    out[n] = row
    print(json.dumps(row), flush=True)
if OUT:
    json.dump(out, open(OUT, "w"), indent=1)
