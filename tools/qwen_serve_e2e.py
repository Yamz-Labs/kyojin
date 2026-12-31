"""End-to-end over HTTP: start `python -m kyojin_core.server` on a pack (spec default ON), run a stdlib client against it, stop it; optionally the same with
KYOJIN_SPEC=0 (plain graph decode) for the A/B. Usage: PACK OUT.json [PORT (default $OD_PORT)] [N_NEW 256] [CTX_LONG 32768] [AB 1]
Measures per request: TTFT (first streamed delta), client decode tok/s ((n - 1) / (t_last - t_first)), the server's timings, the text (sanity), tool calls."""
import json, os, subprocess, sys, time, urllib.request

a = sys.argv
PACK, OUT = a[1], a[2]
PORT = int(a[3]) if len(a) > 3 and a[3] != "-" else int(os.environ.get("OD_PORT", "8440"))
N = int(a[4]) if len(a) > 4 else 256
CTXL = int(a[5]) if len(a) > 5 else 32768
AB = (a[6] if len(a) > 6 else "1") == "1"
URL = f"http://127.0.0.1:{PORT}"
assert 8430 <= PORT <= 8449, PORT
NOTHINK = {"enable_thinking": False}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                                                          "required": ["city"]}}}]
SHORT = [("stack", {"messages": [{"role": "user", "content": "Write a Python class Stack with push, pop, peek and is_empty, with docstrings and a short usage example."}]}),
         ("hash", {"messages": [{"role": "user", "content": "Explain what a hash table is in two sentences."}]}),
         ("romeo", {"messages": [{"role": "user", "content": "Summarise the plot of Romeo and Juliet."}]}),
         ("tool", {"messages": [{"role": "user", "content": "What is the weather in Paris right now, in celsius? Use the tool."}], "tools": TOOLS})]


def long_prompt(n_tok):
    """~n_tok tokens (pack tokenizer) of a ledger (varied numbers) and one question about a line in the middle"""
    from tokenizers import Tokenizer
    tj = Tokenizer.from_file(os.path.join(PACK, "tokenizer.json"))
    line = lambda k: f"Entry {k}: warehouse {k % 97} shipped {(k * 7919) % 10007} crates of item {(k * 104729) % 50021} on day {k % 365}."
    per = len(tj.encode("\n".join(line(k) for k in range(1000, 1200)), add_special_tokens=False).ids) / 200
    lines = [line(k) for k in range(int(n_tok / per))]
    mid = len(lines) // 2
    q = f"\n\nQuestion: according to the ledger above, how many crates did Entry {mid} ship, and of which item? Answer in one sentence."
    return "Here is a shipping ledger.\n" + "\n".join(lines) + q, f"{(mid * 7919) % 10007}", f"{(mid * 104729) % 50021}"


def post(body, stream, timeout=900):
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = urllib.request.urlopen(req, timeout=timeout)
    if not stream:
        js = json.loads(r.read())
        return {"wall_s": time.time() - t0, "resp": js}
    t_first = t_last = None
    n_delta, content, reasoning, calls, final, usage = 0, [], [], [], None, None
    buf = b""
    for line in r:
        line = line.strip()
        if not line.startswith(b"data: "):
            continue
        d = line[6:]
        if d == b"[DONE]":
            break
        js = json.loads(d)
        if js.get("error"):
            return {"error": js["error"], "wall_s": time.time() - t0}
        if js.get("usage") and not js.get("choices"):
            usage = js["usage"]
            continue
        ch = js["choices"][0]
        dl = ch.get("delta") or {}
        got = dl.get("content") or dl.get("reasoning_content") or dl.get("tool_calls")
        if got:
            now = time.time()
            t_first = t_first or now
            t_last = now
            n_delta += 1
            content.append(dl.get("content") or ""); reasoning.append(dl.get("reasoning_content") or "")
            if dl.get("tool_calls"):
                calls.append(dl["tool_calls"])
        if ch.get("finish_reason"):
            final = js
    n = (usage or {}).get("completion_tokens", 0)
    tm = (final or {}).get("timings", {})
    dec = (n - 1) / (t_last - t_first) if n > 1 and t_last and t_last > t_first else None
    return {"ttft_s": None if t_first is None else t_first - t0, "wall_s": time.time() - t0, "completion_tokens": n, "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "client_tok_s": dec, "server_timings": tm, "finish": (final or {}).get("choices", [{}])[0].get("finish_reason"),
            "content": "".join(content), "reasoning": "".join(reasoning), "tool_call_deltas": calls}


def wait_up(proc, t_max=900):
    t0 = time.time()
    while time.time() - t0 < t_max:
        if proc.poll() is not None:
            raise SystemExit(f"server exited rc={proc.returncode}")
        try:
            urllib.request.urlopen(URL + "/health", timeout=3).read()
            return time.time() - t0
        except Exception:
            time.sleep(2)
    raise SystemExit("server did not come up")


def gpu_mib():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def session(label, spec, long_ctx):
    env = dict(os.environ, KYOJIN_SPEC=spec)
    log = open(OUT + f".{label}.server.log", "w")
    proc = subprocess.Popen([sys.executable, "-u", "-m", "kyojin_core.server", "--model", PACK, "--device", "cuda", "--port", str(PORT), "-c", str(CTXL + 4096)],
                            env=env, stdout=log, stderr=subprocess.STDOUT)
    res = {"spec_env": spec}
    try:
        res["startup_s"] = wait_up(proc)
        res["gpu_mib_idle"] = gpu_mib()
        res["health"] = json.loads(urllib.request.urlopen(URL + "/health", timeout=5).read())
        rows = []
        for name, body in SHORT:
            b = dict(body, max_tokens=N, temperature=0, stream=True, stream_options={"include_usage": True}, chat_template_kwargs=NOTHINK)
            r = post(b, True); r["name"] = name; rows.append(r)
            print(label, name, {k: r.get(k) for k in ("ttft_s", "client_tok_s", "completion_tokens", "finish")}, repr((r.get("content") or "")[:160]), r.get("tool_call_deltas")[:2] if r.get("tool_call_deltas") else "", flush=True)
        res["short"] = rows
        if long_ctx:
            nb = dict(SHORT[1][1], max_tokens=128, temperature=0, chat_template_kwargs=NOTHINK)          # non-stream + tool call non-stream
            res["nonstream"] = post(nb, False)
            res["tool_nonstream"] = post(dict(SHORT[3][1], max_tokens=N, temperature=0, chat_template_kwargs=NOTHINK), False)
            print(label, "nonstream", json.dumps(res["nonstream"]["resp"]["choices"][0])[:300], flush=True)
            print(label, "tool nonstream", json.dumps(res["tool_nonstream"]["resp"]["choices"][0])[:400], flush=True)
            res["think"] = post(dict(SHORT[1][1], max_tokens=N, temperature=0, stream=True, stream_options={"include_usage": True}), True)
            print(label, "think", {k: res["think"].get(k) for k in ("ttft_s", "client_tok_s", "completion_tokens")}, repr(res["think"]["reasoning"][:120]), repr(res["think"]["content"][:120]), flush=True)
            res["sampled"] = post(dict(SHORT[2][1], max_tokens=128, temperature=0.7, top_p=0.9, seed=1, stream=True, stream_options={"include_usage": True}, chat_template_kwargs=NOTHINK), True)
            print(label, "sampled", {k: res["sampled"].get(k) for k in ("ttft_s", "client_tok_s", "completion_tokens")}, repr(res["sampled"]["content"][:120]), flush=True)
            m1 = [{"role": "user", "content": "My name is Ada. Remember it."}]
            r1 = post({"messages": m1, "max_tokens": 64, "temperature": 0, "chat_template_kwargs": NOTHINK}, False)
            m2 = m1 + [{"role": "assistant", "content": r1["resp"]["choices"][0]["message"]["content"]}, {"role": "user", "content": "What is my name?"}]
            r2 = post({"messages": m2, "max_tokens": 32, "temperature": 0, "chat_template_kwargs": NOTHINK}, False)
            res["multiturn"] = {"turn2": r2["resp"]["choices"][0]["message"]["content"], "usage2": r2["resp"]["usage"], "timings2": r2["resp"].get("timings")}
            print(label, "multiturn", res["multiturn"], flush=True)
            text, crates, item = long_prompt(CTXL - 600)
            r = post({"messages": [{"role": "user", "content": text}], "max_tokens": N, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                      "chat_template_kwargs": NOTHINK}, True, timeout=1800)
            r["expect"] = [crates, item]; r["correct"] = crates in (r.get("content") or "") and item in (r.get("content") or "")
            r["gpu_mib_after"] = gpu_mib()
            res["long"] = r
            print(label, "long", {k: r.get(k) for k in ("prompt_tokens", "ttft_s", "client_tok_s", "completion_tokens", "correct", "gpu_mib_after")}, repr((r.get("content") or "")[:200]), flush=True)
            # the first request at a new KV cap recaptures the decode / verify / draft graphs (kv/live.py page buckets): a second long request at the same cap
            # with a long answer measures the steady decode at ~32K, then a short request on the grown cap
            ask = text.rsplit("\n\nQuestion:", 1)[0] + "\n\nWrite a 300-word story about the busiest warehouse in this ledger, naming three entries and their items."
            r2 = post({"messages": [{"role": "user", "content": ask}], "max_tokens": N, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                       "chat_template_kwargs": NOTHINK}, True, timeout=1800)
            r2["gpu_mib_after"] = gpu_mib()
            res["long2"] = r2
            print(label, "long2", {k: r2.get(k) for k in ("prompt_tokens", "ttft_s", "client_tok_s", "completion_tokens", "gpu_mib_after")}, repr((r2.get("content") or "")[:200]), flush=True)
            b = dict(SHORT[0][1], max_tokens=N, temperature=0, stream=True, stream_options={"include_usage": True}, chat_template_kwargs=NOTHINK)
            r3 = post(b, True)
            res["short_after_long"] = r3
            print(label, "short_after_long", {k: r3.get(k) for k in ("ttft_s", "client_tok_s", "completion_tokens")}, flush=True)
            try:
                urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps({"messages": [{"role": "user", "content": "word " * (CTXL + 8000)}], "max_tokens": 8}).encode(),
                                                              headers={"Content-Type": "application/json"}), timeout=120)
                res["too_long"] = "200 (unexpected)"
            except urllib.error.HTTPError as e:
                res["too_long"] = f"{e.code} {e.read()[:200]!r}"
            print(label, "too_long", res["too_long"], flush=True)
            res["health_end"] = json.loads(urllib.request.urlopen(URL + "/health", timeout=5).read())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()
        log.close()
    ok = [r["client_tok_s"] for r in res.get("short", []) if r.get("client_tok_s")]
    res["short_mean_tok_s"] = sum(ok) / len(ok) if ok else None
    res["short_mean_ttft_s"] = sum(r["ttft_s"] for r in res.get("short", []) if r.get("ttft_s")) / max(1, len(res.get("short", [])))
    return res


import urllib.error  # noqa: E402
out = {"pack": PACK, "n": N, "ctx_long": CTXL, "on": session("on", "1", True)}
json.dump(out, open(OUT, "w"), indent=1)
if AB:
    out["off"] = session("off", "0", False)
    json.dump(out, open(OUT, "w"), indent=1)
print("SUMMARY", json.dumps({k: {kk: v.get(kk) for kk in ("short_mean_tok_s", "short_mean_ttft_s", "startup_s")} for k, v in out.items() if isinstance(v, dict)}), flush=True)
if "long" in out["on"]:
    L = out["on"]["long"]
    print("SUMMARY long", {k: L.get(k) for k in ("prompt_tokens", "ttft_s", "client_tok_s", "correct")}, flush=True)
