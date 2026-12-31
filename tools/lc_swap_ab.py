#!/usr/bin/env python3
"""Long-context decode A/B across serving trees and extension binaries (one GPU job).

Each arm = (tree, launch command). Arms run in the given order (e.g. ABCDDCBA) in one session; every arm loads a fresh
server, sends the SAME prompts (fixed tags, so greedy text and draft acceptance are comparable across arms), and records
per depth: decode tok/s (from chunk timestamps, the noreg_gate rule), server-side accepted / rejected draft tokens, and
the first 200 chars of text.

  lc_swap_ab.py --gate <tree>/tools/release/noreg_gate.py --arms arms.json --order ABCDDCBA --out out.json --port 8445

arms.json: {"A": {"cwd": DIR, "cmd": "... --port {port} ...", "env": {...}}, ...}
"""
import argparse, json, os, signal, subprocess, sys, time, urllib.request


def stream(url, body, timeout=3600):
    body = dict(body, stream=True, stream_options={"include_usage": True})
    rq = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); stamps = []; text = ""; usage = None; timings = None
    with urllib.request.urlopen(rq, timeout=timeout) as r:
        for raw in r:
            ln = raw.decode("utf8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            ln = ln[5:].strip()
            if ln == "[DONE]":
                break
            try:
                d = json.loads(ln)
            except ValueError:
                continue
            usage = d.get("usage") or usage
            timings = d.get("timings") or timings
            ch = (d.get("choices") or [{}])[0]
            piece = ch.get("text") or (ch.get("delta") or {}).get("content") or (ch.get("delta") or {}).get("reasoning_content") or ""
            if piece:
                stamps.append(time.time()); text += piece
    return t0, stamps, text, usage, timings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True); ap.add_argument("--arms", required=True); ap.add_argument("--order", default="ABBA")
    ap.add_argument("--out", required=True); ap.add_argument("--port", type=int, default=8445)
    ap.add_argument("--depths", default="5120,32768"); ap.add_argument("--reps", type=int, default=2); ap.add_argument("--max-tokens", type=int, default=128)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(a.gate))
    import noreg_gate as G
    arms = json.load(open(a.arms)); depths = [int(x) for x in a.depths.split(",")]
    res = {"order": a.order, "arms": arms, "runs": []}
    logdir = os.path.splitext(a.out)[0] + "_logs"; os.makedirs(logdir, exist_ok=True)
    for i, k in enumerate(a.order):
        arm = arms[k]; env = dict(os.environ); env.update(arm.get("env", {}))
        log = os.path.join(logdir, f"{i}_{k}.log")
        p = subprocess.Popen(["bash", "-c", arm["cmd"].format(port=a.port)], cwd=arm["cwd"], env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
        url = f"http://127.0.0.1:{a.port}"; run = {"idx": i, "arm": k, "cells": {}}
        try:
            t0 = time.time()
            while True:
                if p.poll() is not None:
                    raise RuntimeError(f"server exited rc={p.returncode}")
                if time.time() - t0 > 900:
                    raise RuntimeError("load timeout")
                try:
                    G.http(url + "/health", timeout=10); break
                except Exception:
                    time.sleep(3)
            model = G.http(url + "/v1/models")["data"][0]["id"]
            co = G.Corpus(); co.calibrate(url, model)
            chat = url + "/v1/chat/completions"

            def one(depth, tag, mx):
                pr = co.prompt(depth, tag, G.DECODE_Q)
                t0_, st, txt, us, tm = stream(chat, {"model": model, "messages": [{"role": "user", "content": pr}], "max_tokens": mx, "temperature": 0})
                n = (us or {}).get("completion_tokens") or len(st)
                return {"decode": G.decode_rate(st, n), "ttft": (st[0] - t0_) if st else None, "n": n, "pt": (us or {}).get("prompt_tokens"),
                        "acc": (tm or {}).get("accepted_draft_tokens"), "rej": (tm or {}).get("rejected_draft_tokens"), "text": txt[:200]}

            for w in range(2):
                one(8192, f"warm{w}", 16)
            for d in depths:
                run["cells"][str(d)] = [one(d, f"d{d}r{r}", a.max_tokens) for r in range(a.reps)]   # same tag in every arm
        except Exception as e:
            run["error"] = f"{type(e).__name__}: {e}"
        finally:
            for sg in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(p.pid, sg)
                except ProcessLookupError:
                    break
                for _ in range(40):
                    if p.poll() is not None:
                        break
                    time.sleep(0.5)
            time.sleep(8)
        res["runs"].append(run)
        print(json.dumps({"arm": k, "idx": i, "err": run.get("error"), "dec": {d: [c["decode"] and round(c["decode"], 1) for c in v] for d, v in run["cells"].items()},
                          "acc": {d: [(c["acc"], c["rej"]) for c in v] for d, v in run["cells"].items()}}), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if all("error" not in r for r in res["runs"]) else 7


if __name__ == "__main__":
    sys.exit(main())
