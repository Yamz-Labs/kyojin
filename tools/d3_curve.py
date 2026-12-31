#!/usr/bin/env python3
"""d3_curve: the fast D3 curve runner (decode + prefill vs context) over the official HTTP API of ONE served model (one server load).

  python3 tools/d3_curve.py run --base-url http://127.0.0.1:PORT/v1 --model NAME --max-ctx 262144 --out DIR \\
      [--ctxs 4K,32K,128K,max] [--chunk 16384] [--ceiling-gbps 230 --weights-gb 3.1 --kv-bytes-per-token 14336] \\
      [--golden-dir DIR_OF_--slot-save-path --golden-meta DIR] [--use-golden]
  python3 tools/d3_curve.py report DIR/d3_curve.json

What it does (one pass, ascending, every request extends the previous prompt so the prefix cache prefills only the NEW tokens):
  (a) ctx ladder 4K -> 32K -> 128K -> max (labels or token counts). Going from one ctx to the next prefills the delta in chunks of
      --chunk tokens: every chunk is one request (max_tokens 1) whose tok/s = new tokens / TTFT, so the prefill curve is per chunk
      (position -> tok/s), not one average. A chunk that reports fewer cached tokens than the previous prompt is flagged "no delta".
  (b) golden checkpoint: after the max-ctx prefill (state = the pure prompt) POST /slots/0?action=save golden_<key>.bin, key = hash of
      (model, backend, max ctx, KV / TQ / spec identity from /health, prompt chars); a sidecar JSON in --golden-meta keeps the chars of the
      prompt. A later gate with --use-golden restores it (ms, the server refuses a file of another namespace) and measures decode at max ctx
      with no prefill. Needs the server started with --slot-save-path DIR (torch engines; MLX: the file is its live state).
  (c) adaptive reps: a decode window of --decode-tokens tokens repeated until the half-range spread of the last 3 reps is below --tol
      (default 2 %), at least 2 and at most --max-reps reps; the cell is the median of the stable window, UNSTABLE when it never settles.
      Roofline: with --ceiling-gbps (tools/roofline.py), --weights-gb (bytes read per decoded token, active weights) and
      --kv-bytes-per-token the ceiling tok/s per ctx = ceiling / (weights + kv_bytes * ctx), and the cell reports % of it.
      Pass key at the max ctx (chat, think-aware, same check as matrix_bench).
Greedy, streamed, standard library only; reuses matrix_bench's client, text and decode metrics. Refuses the family lane ports."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matrix_bench as mb  # noqa: E402

SCHEMA = "d3_curve/1"
LABELS = {"4K": 4096, "8K": 8192, "16K": 16384, "32K": 32768, "64K": 65536, "128K": 131072, "256K": 262144, "512K": 524288, "1M": 1048576}
HEALTH_KEYS = ("kv", "tq", "ctx", "slots", "quant", "spec", "draft", "family", "backend", "dtype")


def parse_ctxs(spec: str, max_ctx: int, reserve: int) -> list:
    """ascending token targets; 'max' = max_ctx - reserve; anything above that is dropped; the top rung is always the max"""
    top = max_ctx - reserve
    out = []
    for tok in [t.strip() for t in spec.split(",") if t.strip()]:
        t = tok.upper()
        n = top if t == "MAX" else LABELS.get(t) or (int(t[:-1]) * 1024 if t.endswith("K") else int(t))
        if n < top:
            out.append(n)
    out.append(top)
    return sorted(set(out))


def label(n: int) -> str:
    return f"{n // 1024}K" if n % 1024 == 0 else str(n)


def half_range(xs) -> float:
    m = statistics.median(xs)
    return (max(xs) - min(xs)) / 2 / m if m else 0.0


def adaptive_median(measure, tol: float, min_reps: int = 2, max_reps: int = 8, window: int = 3) -> dict:
    """measure() -> value (tok/s). Stop once the last `window` values (2 when only min_reps are in) have half-range spread < tol."""
    xs, attempts, consec_fail = [], 0, 0
    while len(xs) < max_reps and attempts < max_reps:
        attempts += 1
        v = measure()
        if v is None:
            consec_fail += 1
            if consec_fail >= 2:
                break
            continue
        consec_fail = 0
        xs.append(v)
        if len(xs) >= min_reps:
            tail = xs[-window:]
            if len(tail) >= 2 and half_range(tail) < tol:
                return {"value": round(statistics.median(tail), 3), "reps": len(xs), "spread": round(half_range(tail), 4), "stable": True, "all": [round(x, 3) for x in xs]}
    tail = xs[-window:] if xs else []
    return {"value": round(statistics.median(tail), 3) if tail else None, "reps": len(xs), "spread": round(half_range(tail), 4) if len(tail) > 1 else None,
            "stable": False, "all": [round(x, 3) for x in xs]}


def ceiling_tok_s(a, ctx: int):
    if not (a.ceiling_gbps and a.weights_gb):
        return None
    per_tok = a.weights_gb * 1e9 + (a.kv_bytes_per_token or 0) * ctx
    return round(a.ceiling_gbps * 1e9 / per_tok, 2)


def layout_key(model: str, health: dict, max_ctx: int, chars: int) -> str:
    ident = {k: v for k, v in sorted((health or {}).items())
             if any(h in k.lower() for h in HEALTH_KEYS) and "sha" not in k.lower() and isinstance(v, (str, int, float, bool, type(None)))}
    blob = json.dumps({"model": model, "max_ctx": max_ctx, "chars": chars, "ident": ident}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


class Slots:
    def __init__(self, client: mb.Client):
        self.c = client

    def call(self, action: str, filename: str = "") -> dict:
        c = self.c._conn()
        try:
            body = json.dumps({"filename": filename}) if filename else "{}"
            c.request("POST", f"/slots/0?action={action}", body, self.c.headers)
            r = c.getresponse()
            raw = r.read()
            if r.status != 200:
                raise RuntimeError(f"slot {action} HTTP {r.status}: {raw[:200].decode('utf-8', 'replace')}")
            return json.loads(raw or b"{}")
        finally:
            c.close()


class Curve:
    def __init__(self, a, client: mb.Client, log=None):
        self.a, self.c = a, client
        self.log = log or (lambda s: print(s, flush=True))
        self.hay = mb.Haystack(seed=0, kind="prose", corpus_dir=a.corpus_dir)
        self.cpt = 3.0
        self.cells: dict = {}
        self.prefill_chunks: list = []

    def calibrate(self):
        h = mb.Haystack(seed=99, kind="prose", corpus_dir=self.a.corpus_dir)
        txt = h.prefix(min(6000, max(700, self.a.max_ctx // 4)))
        r = self.c.stream(txt, 1, ignore_eos=False)
        if r.get("prompt_tokens"):
            self.cpt = len(txt) / r["prompt_tokens"]
        self.log(f"calibration: {self.cpt:.2f} chars/token")

    def text(self, tokens: int) -> str:
        return self.hay.prefix(int(tokens * self.cpt))

    def prefill_to(self, prev_tokens: int, target: int, prev_prompt_tokens: int):
        """prefill the delta prev -> target in chunks; returns (prompt text, prompt tokens) of the last chunk"""
        n, last, last_pt = prev_tokens, "", prev_prompt_tokens
        while n < target:
            n = min(target, n + self.a.chunk)
            txt = self.text(n)
            r = self.c.stream(txt, 1, ignore_eos=False)
            pf = mb.prefill_stats(r)
            err = r.get("error") or ("" if pf["prompt_tokens"] else "empty prefill response (OOM or server error)")
            row = {"from": last_pt, "to": pf["prompt_tokens"], "new_tokens": pf["new_tokens"], "ttft_s": pf["ttft_s"], "tok_s": pf["tok_s"], "cached": pf["cached_tokens"]}
            if err:
                row["error"] = str(err)[:160]
                self.prefill_chunks.append(row)
                self.log(f"  prefill chunk {row['from']} -> target {n}: ERROR {row['error']}")
                return last, last_pt, row["error"]
            if last_pt and (pf["cached_tokens"] or 0) < 0.9 * last_pt:
                row["flag"] = "no delta: the prefix cache did not answer for the previous prompt, this chunk is a full prefill"
            self.prefill_chunks.append(row)
            self.log(f"  prefill chunk {row['from']} -> {row['to']}: {row['new_tokens']} new, {row['ttft_s']} s, {row['tok_s']} tok/s" + (f"  [{row['flag'][:8]}]" if "flag" in row else ""))
            last, last_pt = txt, pf["prompt_tokens"] or last_pt
        return last, last_pt, None

    def decode_cell(self, prompt: str, ctx: int) -> dict:
        taus = []

        def one():
            r = self.c.stream(prompt, self.a.decode_tokens, ignore_eos=True)
            d = mb.decode_stats(r)
            if d.get("spec", {}).get("accept_rate") is not None:
                taus.append(d["spec"]["accept_rate"])
            return d.get("tok_s")

        cell = adaptive_median(one, self.a.tol, min_reps=2, max_reps=self.a.max_reps)
        cell["ctx"] = ctx
        if taus:
            cell["accept_rate_med"] = round(statistics.median(taus), 3)
        ceil = ceiling_tok_s(self.a, ctx)
        if ceil and cell["value"]:
            cell["ceiling_tok_s"], cell["pct_of_ceiling"] = ceil, round(100 * cell["value"] / ceil, 1)
        return cell

    def passkey(self, prompt: str) -> dict:
        q = self.c.stream(prompt + mb.QUESTION, self.a.passkey_tokens, ignore_eos=False, api="chat")
        ans = mb.answer_part(q)
        return {"correct": self.hay.key in ans, "answer": ans.strip()[:60], "completion_tokens": q.get("completion_tokens")}

    def run(self) -> dict:
        a = self.a
        rungs = parse_ctxs(a.ctxs, a.max_ctx, max(mb.RESERVE, a.passkey_tokens))
        health = self.c.health() or {}
        self.calibrate()
        slots, gold = Slots(self.c), None
        meta_path = ""
        restored = None
        if a.use_golden:                                                   # fast path: restore the golden max-ctx checkpoint, decode at max only
            for mp in sorted(os.listdir(a.golden_meta)) if os.path.isdir(a.golden_meta) else []:
                m = json.load(open(os.path.join(a.golden_meta, mp)))
                if m.get("model") != a.model or m.get("max_ctx") != a.max_ctx:
                    continue
                key = layout_key(a.model, health, a.max_ctx, m["chars"])
                if m.get("key") != key:
                    self.log(f"golden {mp}: layout key differs ({m.get('key')} vs {key}), not used")
                    continue
                t0 = time.perf_counter()
                try:
                    res = slots.call("restore", m["filename"])
                except RuntimeError as e:
                    self.log(f"golden restore refused: {str(e)[:160]}")
                    continue
                restored = {"filename": m["filename"], "restore_s": round(time.perf_counter() - t0, 3), "n_restored": res.get("n_restored"), "chars": m["chars"]}
                self.log(f"golden restored: {restored}")
                break
        t_start = time.perf_counter()
        if restored:
            # the restored state holds EXACTLY these ids; a request of exactly the same ids cannot reuse it (the engine needs >= 1 new token for the
            # logits and a state that cannot be cut back cannot step back), so it re-prefilled all 974K tokens: add a short tail past the golden
            prompt = self.hay.prefix(restored["chars"]) + "\n\nQuestion: ok?"
            r = self.c.stream(prompt, 1, ignore_eos=False)
            pf = mb.prefill_stats(r)
            restored["first_request"] = pf
            top = rungs[-1]
            self.cells[label(top)] = {"decode": self.decode_cell(prompt, pf["prompt_tokens"] or top), "prompt_tokens": pf["prompt_tokens"], "from_golden": True}
            self.cells[label(top)]["passkey"] = self.passkey(prompt)
        else:
            prev_n, prev_pt, prompt = 0, 0, ""
            for tgt in rungs:
                self.log(f"== ctx {label(tgt)}")
                prompt, pt, pf_err = self.prefill_to(prev_n, tgt, prev_pt)
                prev_n, prev_pt = tgt, pt
                if pf_err:
                    self.cells[label(tgt)] = {"prompt_tokens": pt, "error": pf_err}
                    self.log(f"  aborting ladder at {label(tgt)}: {pf_err}")
                    break
                cell = {"prompt_tokens": pt}
                if tgt == rungs[-1] and a.golden_dir and a.golden_meta:     # save BEFORE decode / pass key: the state is the pure prompt
                    chars = len(prompt)
                    key = layout_key(a.model, health, a.max_ctx, chars)
                    fn = f"golden_{key}.bin"
                    try:
                        sv = slots.call("save", fn)
                        os.makedirs(a.golden_meta, exist_ok=True)
                        meta_path = os.path.join(a.golden_meta, f"golden_{key}.json")
                        json.dump({"model": a.model, "max_ctx": a.max_ctx, "chars": chars, "key": key, "filename": fn, "prompt_tokens": pt,
                                   "saved": dt.datetime.now().isoformat(timespec="seconds")}, open(meta_path, "w"))
                        gold = {"filename": fn, "key": key, "n_saved": sv.get("n_saved"), "bytes": sv.get("n_written"), "save_ms": (sv.get("timings") or {}).get("save_ms")}
                        self.log(f"golden saved: {gold}")
                    except RuntimeError as e:
                        gold = {"error": str(e)[:200]}
                        self.log(f"golden save failed: {gold['error']}")
                cell["decode"] = self.decode_cell(prompt, pt)
                self.log(f"  decode {cell['decode']['value']} tok/s (reps {cell['decode']['reps']}, spread {cell['decode']['spread']}"
                         + (f", {cell['decode'].get('pct_of_ceiling')}% of ceiling" if cell["decode"].get("pct_of_ceiling") else "") + ")")
                if a.users > 1:
                    cell["users"] = u = mb.Bench(self.c, a, log=self.log).users(prompt, a.users)
                    self.log(f"  {a.users} users on this text: {u.get('agg_wall_tok_s')} tok/s in total, slowest first token {max(u.get('ttft_s') or [0])} s" + (f" ERROR {u['error']}" if u.get("error") else ""))
                if tgt == rungs[-1]:
                    cell["passkey"] = self.passkey(prompt)
                    self.log(f"  passkey {cell['passkey']}")
                self.cells[label(tgt)] = cell
        return {"rungs": [label(x) for x in rungs], "cells": self.cells, "prefill_chunks": self.prefill_chunks, "golden_saved": gold,
                "golden_restored": restored, "wall_s": round(time.perf_counter() - t_start, 1), "cpt": round(self.cpt, 3)}


def render(rep: dict) -> str:
    lines = [f"D3 curve {rep.get('model_label') or rep.get('model')} @ {rep.get('machine')}  max_ctx {rep.get('max_ctx')}  wall {rep.get('wall_s')} s"
             + ("  (golden restore)" if rep.get("golden_restored") else "")]
    lines.append("ctx      decode tok/s  reps  spread   %ceil   passkey  users total tok/s")
    for lb in rep["rungs"]:
        c = rep["cells"].get(lb)
        if not c:
            continue
        if "decode" not in c:
            lines.append(f"{lb:<8} {'ERROR':>12}  {c.get('error', '')[:60]}")
            continue
        d = c["decode"]
        pk = c.get("passkey")
        lines.append(f"{lb:<8} {mb.fmt(d['value']):>12}  {d['reps']:>4}  {mb.fmt(d['spread'], 3):>6}{'' if d['stable'] else ' UNSTABLE':<9}"
                     f"{mb.fmt(d.get('pct_of_ceiling'), 1):>6}   {'' if pk is None else ('OK' if pk['correct'] else 'FAIL'):<7}"
                     + (f"  {c['users']['users']}u {mb.fmt(c['users'].get('agg_wall_tok_s'))}" if c.get("users") else ""))
    ch = rep.get("prefill_chunks") or []
    if ch:
        lines.append("prefill chunks (from -> to: tok/s):  " + "  ".join(f"{c['from']}->{c['to']}: {mb.fmt(c['tok_s'], 0)}" + ("!" if "flag" in c else "") for c in ch))
    return "\n".join(lines)


def cmd_run(a) -> int:
    mb.check_port(a.base_url, a.deny_port)
    c = mb.Client(a.base_url, a.model, api="completions", api_key=os.environ.get(a.api_key_env, "") if a.api_key_env else "")
    os.makedirs(a.out, exist_ok=True)
    rep = Curve(a, c).run()
    idn = mb.identity_of(c.health())
    rep.update(schema=SCHEMA, date=dt.datetime.now().isoformat(timespec="seconds"), model=a.model, model_label=a.model_label or a.model, machine=a.machine,
               max_ctx=a.max_ctx, identity=idn, decode_tokens=a.decode_tokens, tol=a.tol,
               roofline={"ceiling_gbps": a.ceiling_gbps, "weights_gb": a.weights_gb, "kv_bytes_per_token": a.kv_bytes_per_token})
    path = os.path.join(a.out, "d3_curve.json")
    json.dump(rep, open(path, "w"), indent=1)
    print(render(rep))
    print(f"\njson: {path}")
    return 0


def cmd_report(a) -> int:
    for p in a.files:
        print(render(json.load(open(p))))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base-url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--max-ctx", type=int, required=True, help="the server's context (-c); the top rung is max-ctx minus the pass-key reserve")
    r.add_argument("--ctxs", default="4K,32K,128K,max")
    r.add_argument("--chunk", type=int, default=16384, help="tokens per prefill request: the prefill curve has one point per chunk")
    r.add_argument("--decode-tokens", type=int, default=48)
    r.add_argument("--tol", type=float, default=0.02, help="stop reps once the half-range spread of the last 3 is below this")
    r.add_argument("--max-reps", type=int, default=8)
    r.add_argument("--passkey-tokens", type=int, default=1024)
    r.add_argument("--users", type=int, default=0, help="also N users at once on the text of every rung, already read (server: --slots N)")
    r.add_argument("--users-tokens", type=int, default=mb.DECODE_TOKENS)
    r.add_argument("--ceiling-gbps", type=float, default=0.0, help="tools/roofline.py ceiling of this machine")
    r.add_argument("--weights-gb", type=float, default=0.0, help="GB of weights read per decoded token (active weights)")
    r.add_argument("--kv-bytes-per-token", type=float, default=0.0, help="KV bytes read per context token per decoded token")
    r.add_argument("--golden-dir", default="", help="set (any value) when the server runs with --slot-save-path: save the golden max-ctx slot")
    r.add_argument("--golden-meta", default="", help="local dir of the golden sidecar JSONs")
    r.add_argument("--use-golden", action="store_true", help="restore the golden checkpoint when its key matches, decode at max ctx only")
    r.add_argument("--corpus-dir", default="")
    r.add_argument("--machine", default="?")
    r.add_argument("--model-label", default=None)
    r.add_argument("--api-key-env", default="")
    r.add_argument("--deny-port", type=int, action="append", default=[])
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
