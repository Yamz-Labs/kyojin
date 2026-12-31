#!/usr/bin/env python3
"""served_parity_smoke: the <= 5 min served check to run after a risky engine hoist (stdlib only, against a RUNNING OpenAI-compatible server).

    python3 tools/served_parity_smoke.py --base http://127.0.0.1:18490 [--golden smoke_golden.json [--record]] [--passkey-tokens 32768]

  1. greedy:  3 fixed prompts, 64 tokens, temperature 0  -> text compared to the golden (record it on the reference sha, check it on the branch)
  2. fork:    one ~--fork-tokens shared prefix; 4 users with different last questions. Each user's text solo (prefix warm) == its text when the 4 run
              concurrently; the concurrent ones must report cached_tokens > 0 (the fork reuses the prefix)
  2b. spec wave: the same 4-user fork wave as SSE streams (stream_options.include_usage), run once with speculation ON (KYOJIN_SPEC unset) and once OFF (0)
              (POST /admin/flags -> needs the server started with KYOJIN_ADMIN_FLAGS=1 on loopback): every concurrent stream text ==
              its solo text, cached_tokens > 0, 0 error events in the streams (the multi-user + speculation gate of the one engine)
  3. passkey: tools/ctx_passkey.py at --passkey-tokens (default 32768, one depth); 0 = skip
Prints one line per check and `PARITY-SMOKE PASS|FAIL <n fail>`; exit 0 only on PASS. Greedy text may differ on a near-tie between two builds that are
numerically different on purpose: then the golden is re-recorded by the owner of that change, not silently.
"""
import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPTS = ["Explain in two sentences why the sky is blue.", "List the first twelve prime numbers, comma separated.", "Write a Python function that reverses a linked list."]
QUESTIONS = ["What is the first topic?", "Name the third section.", "How many sections are there?", "Which section talks about rivers?"]


def post(base, path, body, timeout):
    r = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.load(f)


def chat(base, model, messages, n, timeout):
    d = post(base, "/v1/chat/completions", {"model": model, "messages": messages, "max_tokens": n, "temperature": 0, "top_p": 1, "top_k": 0, "seed": 0}, timeout)
    m = d["choices"][0]["message"]
    u = d.get("usage", {})
    # a reasoning pack spends a short budget on its thinking (reasoning_content): the compared text is content + reasoning
    return (m.get("content") or "") + "\u241f" + (m.get("reasoning_content") or ""), int((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)), u


def admin_set(base, name, val, timeout=180.0):
    """POST /admin/flags: val None = unset the flag (its default, for KYOJIN_SPEC the default ON); else set. The flag is applied between two
    requests (the engine re-warms); raises HTTPError when refused"""
    body = {"unset": [name]} if val is None else {"set": {name: val}}
    r = urllib.request.Request(base + "/admin/flags", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.load(f)


def chat_stream(base, model, messages, n, timeout):
    """the same request as chat() streamed (SSE, include_usage): -> text, cached_tokens, usage, error_events"""
    body = {"model": model, "messages": messages, "max_tokens": n, "temperature": 0, "top_p": 1, "top_k": 0, "seed": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    r = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    content, reasoning, usage, errs = [], [], {}, 0
    with urllib.request.urlopen(r, timeout=timeout) as f:
        for raw in f:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except ValueError:
                continue
            if "error" in obj:
                errs += 1
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for c in obj.get("choices") or []:
                d = c.get("delta") or {}
                if d.get("content"):
                    content.append(d["content"])
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
    return "".join(content) + "\u241f" + "".join(reasoning), int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)), usage, errs


def first_diff(x, y):
    """index of the first differing char of two texts, None if equal"""
    at = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
    return min(len(x), len(y)) if at is None and len(x) != len(y) else at


def doc(tokens):
    """a numbered-section document of about `tokens` tokens (~14 tokens a line)"""
    return "\n".join(f"Section {i}: the rivers of region {i} flow towards the sea and feed {i % 7 + 2} villages." for i in range(max(2, tokens // 14)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default=None)
    ap.add_argument("--golden", default=None, help="json with the greedy texts of the reference sha (written with --record, else compared)")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--fork-tokens", type=int, default=3000)
    ap.add_argument("--passkey-tokens", type=int, default=32768)
    ap.add_argument("--early-chars", type=int, default=60, help="a concurrent-vs-solo / golden diff before this char is a failure, after it a near-tie")
    ap.add_argument("--timeout", type=float, default=600.0)
    a = ap.parse_args()
    if a.model is None:
        with urllib.request.urlopen(a.base + "/v1/models", timeout=30) as f:
            a.model = json.load(f)["data"][0]["id"]
    fails, t_all, rows = 0, time.time(), {}

    def line(ok, name, extra=""):
        nonlocal fails
        fails += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {extra}", flush=True)

    # 1. greedy x 3 + the golden
    gold = json.loads(Path(a.golden).read_text()) if a.golden and Path(a.golden).exists() and not a.record else None
    t0, texts = time.time(), []
    for i, p in enumerate(PROMPTS):
        txt, _, u = chat(a.base, a.model, [{"role": "user", "content": p}], a.tokens, a.timeout)
        texts.append(txt)
        line(len(txt) > 8, f"greedy[{i}] non-empty", f"{u.get('completion_tokens')} tok")
    rows["greedy"] = texts
    again, _, _ = chat(a.base, a.model, [{"role": "user", "content": PROMPTS[0]}], a.tokens, a.timeout)
    at = first_diff(again, texts[0])
    line(at is None or at >= a.early_chars, f"greedy[0] repeat == first run (cached prefix path, first {a.early_chars} chars)", "identical" if at is None else f"first diff at char {at}")
    print(f"      greedy {time.time() - t0:.0f} s")

    # 2. fork
    t0 = time.time()
    sysm = {"role": "system", "content": "You answer questions about this document.\n" + doc(a.fork_tokens)}
    msgs = [[sysm, {"role": "user", "content": q}] for q in QUESTIONS]
    chat(a.base, a.model, msgs[0], 8, a.timeout)                      # warm the prefix
    sres = [chat(a.base, a.model, m, a.tokens, a.timeout) for m in msgs]
    solo = [r[0] for r in sres]
    solo_c = [r[1] for r in sres]
    got = [None] * 4

    def one(k):
        got[k] = chat(a.base, a.model, msgs[k], a.tokens, a.timeout)
    ts = [threading.Thread(target=one, args=(k,)) for k in range(4)]
    [t.start() for t in ts]
    [t.join(a.timeout) for t in ts]
    rows["fork_solo"] = solo
    for k in range(4):
        if got[k] is None:
            line(False, f"fork[{k}] answered")
            continue
        at = first_diff(got[k][0], solo[k])
        # a batched row and a solo row are not bit-equal on a real quantized pack: a flip late in the text is a near-tie (reported), an early one is a
        # bug, whatever prefix point the lane continued from (a lane with a shorter cached point than its solo run names the op that is not
        # row-invariant: the check is never relaxed for it)
        what = "identical" if at is None else f"first diff at char {at}" + (" (near-tie, info)" if at >= a.early_chars else " EARLY")
        if at is not None and at < a.early_chars and got[k][1] != solo_c[k]:
            what += f" | prefix points differ: fork cached {got[k][1]}, solo {solo_c[k]}"
        line(at is None or at >= a.early_chars, f"fork[{k}] concurrent == solo (first {a.early_chars} chars)", what)
        line(got[k][1] > 0, f"fork[{k}] cached_tokens > 0", f"cached {got[k][1]} of {got[k][2].get('prompt_tokens')}")
    print(f"      fork {time.time() - t0:.0f} s")

    # 2b. spec wave: the 4-user fork as streams, speculation ON (KYOJIN_SPEC unset: the default, measured controller) then OFF (0); a live flip
    # through POST /admin/flags. Strict: every lane's text == its solo text (first early_chars), cached_tokens > 0 (it continues from the prompt-end
    # mark its solo run left, never a shorter coalesced prefix or 0), 0 error events.
    for arm, tag in ((None, "ON"), ("0", "OFF")):
        t0 = time.time()
        try:
            admin_set(a.base, "KYOJIN_SPEC", arm)
        except urllib.error.HTTPError as e:
            line(False, f"spec[{tag}] KYOJIN_SPEC={'unset' if arm is None else arm} applied live", f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:120]}")
            continue
        except Exception as e:                                        # noqa: BLE001  (server without /admin/flags: KYOJIN_ADMIN_FLAGS=1)
            line(False, f"spec[{tag}] KYOJIN_SPEC={'unset' if arm is None else arm} applied live", f"{type(e).__name__}: {str(e)[:120]}")
            continue
        sysm2 = {"role": "system", "content": "You answer questions about this document.\n" + doc(a.fork_tokens)}
        msgs2 = [[sysm2, {"role": "user", "content": q}] for q in QUESTIONS]
        chat(a.base, a.model, msgs2[0], 8, a.timeout)                  # warm the shared prefix for this arm
        sres2 = [chat(a.base, a.model, m, a.tokens, a.timeout) for m in msgs2]
        solo2 = [r[0] for r in sres2]
        solo_c2 = [r[1] for r in sres2]
        got2 = [None] * 4

        def stream_one(k):
            try:
                got2[k] = chat_stream(a.base, a.model, msgs2[k], a.tokens, a.timeout)
            except Exception as e:                                    # noqa: BLE001
                got2[k] = ("", 0, {}, 1, f"{type(e).__name__}: {str(e)[:120]}")
        ts = [threading.Thread(target=stream_one, args=(k,)) for k in range(4)]
        [t.start() for t in ts]
        [t.join(a.timeout) for t in ts]
        err_streams = 0
        for k in range(4):
            if got2[k] is None:
                line(False, f"spec[{tag}][{k}] answered")
                err_streams += 1
                continue
            txt, cached, usage, errs = got2[k][:4]
            err_streams += errs + (0 if len(txt) > 8 else 1)
            line(errs == 0 and len(txt) > 8, f"spec[{tag}][{k}] stream ok", f"{usage.get('completion_tokens')} tok, {errs} error events")
            at = first_diff(txt, solo2[k])
            extra = "identical" if at is None else f"first diff at char {at}" + (" (near-tie, info)" if at >= a.early_chars else " EARLY")
            if at is not None:
                extra += f" | fork={txt[max(0, at - 15):at + 25]!r} solo={solo2[k][max(0, at - 15):at + 25]!r}"
            if at is not None and at < a.early_chars and cached != solo_c2[k]:
                extra += f" | prefix points differ: fork cached {cached}, solo {solo_c2[k]}"
            line(at is None or at >= a.early_chars, f"spec[{tag}][{k}] fork == solo (first {a.early_chars} chars)", extra)
            line(cached > 0, f"spec[{tag}][{k}] cached_tokens > 0", f"cached {cached} of {usage.get('prompt_tokens')}")
        rows.setdefault("spec", {})[tag] = {"solo": solo2, "fork": [g[0] if g else None for g in got2]}
        print(f"      spec[{tag}] {time.time() - t0:.0f} s")
    try:
        admin_set(a.base, "KYOJIN_SPEC", None)                         # leave speculation in its default state (unset)
    except Exception:                                                 # noqa: BLE001
        pass

    # 3. golden
    if a.golden:
        if gold is None:
            Path(a.golden).write_text(json.dumps({"model": a.model, **rows}, indent=1) + "\n")
            print(f"      golden recorded -> {a.golden}")
        else:
            for k in ("greedy", "fork_solo"):
                for i, (x, y) in enumerate(zip(rows[k], gold.get(k, []))):
                    at = first_diff(x, y)
                    line(at is None or at >= a.early_chars, f"{k}[{i}] == golden (first {a.early_chars} chars)", "identical" if at is None else f"first diff at char {at}")

    # 4. passkey
    if a.passkey_tokens > 0:
        t0 = time.time()
        r = subprocess.run([sys.executable, str(Path(__file__).with_name("ctx_passkey.py")), "--base", a.base, "--model", a.model, "--tokens", str(a.passkey_tokens),
                            "--depths", "0.5", "--timeout", str(int(a.timeout))], capture_output=True, text=True)
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        line(r.returncode == 0, f"passkey {a.passkey_tokens}", f"{tail} {time.time() - t0:.0f} s")
    print(f"PARITY-SMOKE {'PASS' if not fails else 'FAIL'} {fails} fail, {time.time() - t_all:.0f} s")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
