#!/usr/bin/env python3
"""stress_users: N concurrent users against ONE running OpenAI-compatible kyojin_core.server (any machine, any model; stdlib only).
    python3 tools/stress_users.py --url http://127.0.0.1:8080 --users 1,2,4,10 [--n-new 96] [--mix 20,400,3000] [--prefix-share 0.5]
        [--prefix-words 800] [--rounds 2] [--server-pid PID] [--swap-abort-mb 2048] [--out r.json]
    python3 tools/stress_users.py --mock --users 1,2,4,10        (CPU self-test: spawns a fake streaming server on a free port)
Per N: every user streams its own greedy chat request at once, `rounds` waves per N. User i gets a prompt of mix[i % len(mix)] filler words;
a `prefix-share` fraction of the users start with the SAME `prefix-words`-word system prefix (prefix-cache reuse) and the rest a unique one.
Reports per N: aggregate tok/s, per-user tok/s (min/median/max), TTFT (median/max), errors, and the peak of the server process RSS and of the
GPU memory (nvidia-smi / rocm-smi when present; Apple unified memory = RSS) sampled every second.
Swap guard: swap in use growing more than --swap-abort-mb above its start aborts the run at once (exit 3, partial JSON written);
exit 1 on any request error, 0 otherwise. Tokens = usage.completion_tokens of the stream's last chunk when the server sends it (stream_options include_usage), else the streamed
content / reasoning_content chunks (one chunk per token on kyojin_core.server)."""
from __future__ import annotations
import argparse, json, os, re, shutil, statistics, subprocess, sys, threading, time, urllib.request

WORDS = ["alpha", "bravo", "cedar", "delta", "ember", "fjord", "grain", "haven", "ivory", "jolly", "karma", "lumen"]


def filler(n, seed):
    return " ".join(WORDS[(i * 7 + seed) % len(WORDS)] + str(i % 50) for i in range(n))


def build_prompt(i, a, words):
    shared = i < round(a.prefix_share * a.n_users)
    pre = filler(a.prefix_words, 0) if shared else filler(a.prefix_words, 1000 + i)
    return [{"role": "system", "content": "You are a concise assistant. Context: " + pre},
            {"role": "user", "content": f"Notes: {filler(words, 5 + i)}\n\nWrite a short story about user {i}, at least 200 words."}]


def one_user(base, model, msgs, n_new, timeout, res, i, stop):
    body = {"model": model, "messages": msgs, "max_tokens": n_new, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    r = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); t1 = None; n = 0; err = None; usage_n = None; fin = None
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f:
            for raw in f:
                if stop.is_set():
                    err = "aborted"; break
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                try:
                    obj = json.loads(line[5:])
                except ValueError:
                    continue
                if obj.get("error"):
                    err = "engine error: " + str(obj["error"])[:120]
                if (obj.get("usage") or {}).get("completion_tokens"):
                    usage_n = int(obj["usage"]["completion_tokens"])      # the server's own count wins over chunk counting
                if not obj.get("choices"):
                    continue
                fin = obj["choices"][0].get("finish_reason") or fin
                dl = obj["choices"][0].get("delta") or {}
                if dl.get("content") or dl.get("reasoning_content"):
                    if t1 is None:
                        t1 = time.time()
                    n += 1
    except Exception as e:                                        # noqa: BLE001  any transport / HTTP error is a result, not a crash
        err = f"{type(e).__name__}: {str(e)[:120]}"
    t2 = time.time()
    n = usage_n if usage_n is not None else n
    if err is None and fin == "error":
        err = "finish_reason=error"
    if err is None and n < max(1, n_new // 2) and fin not in ("stop", "eos"):
        err = f"short stream: {n}/{n_new} tokens, finish_reason={fin}"   # a request cut short without a natural stop is a failure, not an OK
    res[i] = dict(tokens=n, ttft=(t1 - t0) if t1 else None, tps=((n - 1) / (t2 - t1)) if (t1 and n > 1 and t2 > t1) else None, wall=t2 - t0, err=err)


def swap_used_mb():
    try:
        if sys.platform == "darwin":
            m = re.search(r"used = ([\d.]+)M", subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout)
            return float(m.group(1)) if m else 0.0
        kv = {k: int(v.split()[0]) for k, v in (l.split(":", 1) for l in open("/proc/meminfo"))}
        return (kv["SwapTotal"] - kv["SwapFree"]) / 1024.0
    except Exception:                                             # noqa: BLE001
        return 0.0


def rss_mb(pid):
    try:
        return int(subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip() or 0) / 1024.0
    except Exception:                                             # noqa: BLE001
        return 0.0


def gpu_mb():
    try:
        if shutil.which("nvidia-smi"):
            o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
            return sum(float(x) for x in o.split())
        if shutil.which("rocm-smi"):
            o = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"], capture_output=True, text=True, timeout=5).stdout
            return sum(int(v) for d in json.loads(o).values() for k, v in d.items() if k.endswith("Total Used Memory (B)")) / 2**20
    except Exception:                                             # noqa: BLE001
        pass
    return 0.0


def find_pid(port):
    try:
        o = subprocess.run(["lsof", "-t", "-iTCP:%d" % port, "-sTCP:LISTEN"], capture_output=True, text=True, timeout=10).stdout.split()
        return int(o[0]) if o else None
    except Exception:                                             # noqa: BLE001
        return None


class Sampler(threading.Thread):
    def __init__(self, pid, swap_abort_mb, stop):
        super().__init__(daemon=True)
        self.pid, self.lim, self.stop_ev = pid, swap_abort_mb, stop
        self.swap0 = swap_used_mb(); self.peak_rss = self.peak_gpu = 0.0; self.swap_peak = self.swap0; self.tripped = False; self.halt = threading.Event()

    def run(self):
        while not self.halt.is_set():
            if self.pid:
                self.peak_rss = max(self.peak_rss, rss_mb(self.pid))
            self.peak_gpu = max(self.peak_gpu, gpu_mb())
            s = swap_used_mb(); self.swap_peak = max(self.swap_peak, s)
            if s - self.swap0 > self.lim:
                self.tripped = True; self.stop_ev.set(); return
            self.halt.wait(1.0)


def q(v, f):
    v = [x for x in v if x is not None]
    return round(f(v), 2) if v else None


def wave(a, base, model, n_users, stop):
    a.n_users = n_users
    res = [None] * n_users
    ths = [threading.Thread(target=one_user, args=(base, model, build_prompt(i, a, a.mix[i % len(a.mix)]), a.n_new, a.timeout, res, i, stop)) for i in range(n_users)]
    t0 = time.time()
    [t.start() for t in ths]; [t.join() for t in ths]
    return res, time.time() - t0


def mock_server(mode="content"):
    """mode: content (1 chunk = 1 token) | reasoning (reasoning_content deltas only) | usage (2 tokens per chunk, usage.completion_tokens in the last chunk)"""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def do_GET(self):
            b = json.dumps({"data": [{"id": "mock"}]}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            nmax = req.get("max_tokens", 8)
            if mode == "short":
                nmax = 2                                              # stream cut short, finish_reason "length" (an engine that died mid-request)
            for k in range(nmax):
                time.sleep(0.004)
                key = "reasoning_content" if mode == "reasoning" else "content"
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {key: "t%d " % k}}]}).encode() + b"\n\n"); self.wfile.flush()
            if mode == "error":
                self.wfile.write(b"data: " + json.dumps({"error": {"message": "engine failed"}}).encode() + b"\n\n")
            if mode == "usage":
                n = req.get("max_tokens", 8)
                self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": {"completion_tokens": 2 * n}}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")

    ThreadingHTTPServer.request_queue_size = 128
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, "http://127.0.0.1:%d" % s.server_address[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8080"); ap.add_argument("--model", default=None)
    ap.add_argument("--users", default="1,2,4,10"); ap.add_argument("--n-new", type=int, default=96)
    ap.add_argument("--mix", default="20,400,3000", help="filler words of the user prompts, cycled over the users")
    ap.add_argument("--prefix-share", type=float, default=0.5); ap.add_argument("--prefix-words", type=int, default=800)
    ap.add_argument("--rounds", type=int, default=2); ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--server-pid", type=int, default=None, help="default: the listener of the --url port (lsof)")
    ap.add_argument("--swap-abort-mb", type=float, default=2048.0); ap.add_argument("--out", default=None); ap.add_argument("--mock", action="store_true"); ap.add_argument("--mock-mode", default="content", choices=["content", "reasoning", "usage", "short", "error"])
    a = ap.parse_args()
    a.mix = [int(x) for x in a.mix.split(",")]
    srv = None
    if a.mock:
        srv, a.url = mock_server(a.mock_mode); a.server_pid = os.getpid()
    base = a.url.rstrip("/")
    model = a.model or json.load(urllib.request.urlopen(base + "/v1/models", timeout=30))["data"][0]["id"]
    pid = a.server_pid or find_pid(int(base.rsplit(":", 1)[1].split("/")[0]))
    stop = threading.Event(); smp = Sampler(pid, a.swap_abort_mb, stop); smp.start()
    out = dict(url=base, model=model, server_pid=pid, swap_start_mb=round(smp.swap0), runs=[]); bad = 0
    for n in [int(x) for x in a.users.split(",")]:
        for rd in range(a.rounds):
            if stop.is_set():
                break
            smp.peak_rss = smp.peak_gpu = 0.0
            res, wall = wave(a, base, model, n, stop)
            toks = sum(r["tokens"] for r in res); errs = [r["err"] for r in res if r["err"]]
            bad += len(errs) + (toks == 0)
            for e in errs[:3]:
                print(f"STRESS FAIL users={n} round={rd}: {e}", file=sys.stderr, flush=True)
            row = dict(users=n, round=rd, agg_tps=round(toks / wall, 2), tps_min=q([r["tps"] for r in res], min), tps_med=q([r["tps"] for r in res], statistics.median),
                       tps_max=q([r["tps"] for r in res], max), ttft_med=q([r["ttft"] for r in res], statistics.median), ttft_max=q([r["ttft"] for r in res], max),
                       tokens=toks, wall=round(wall, 2), peak_rss_mb=round(smp.peak_rss), peak_gpu_mb=round(smp.peak_gpu), errors=errs[:3])
            out["runs"].append(row)
            print(json.dumps(row), flush=True)
    smp.halt.set()
    out["swap_peak_mb"] = round(smp.swap_peak); out["swap_abort"] = smp.tripped
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    if srv:
        srv.shutdown()
    if smp.tripped:
        print(f"SWAP GUARD: swap grew > {a.swap_abort_mb:.0f} MB (start {smp.swap0:.0f}, peak {smp.swap_peak:.0f}), aborted", file=sys.stderr); sys.exit(3)
    print("STRESS", "FAIL errors=%d" % bad if bad else "OK"); sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
