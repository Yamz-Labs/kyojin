#!/usr/bin/env python3
"""matrix_bench: the ONE speed tool for one MATRIX row, against any OpenAI-compatible URL (core server or an old engine).

One pass per server. One long text with a pass key near its start is sent as growing prefixes (1K -> 8K -> max ctx). Each request
extends the previous one, so a server with a prefix cache prefills only the NEW part (prefill tok/s per band = new tokens / TTFT)
and the total prefill work is the max ctx once. After each prefix: decode 32 tokens with per-event SSE arrival times. At 8K: 4
parallel requests on the cached prefix. At the max band: ask for the pass key. A cold 8K prefill (unique salt line first, so no
prefix can match) gives the clean "prefill @8K" number. A server without a prefix cache still works (cache: none, slower).

  python3 tools/matrix_bench.py run --base-url http://127.0.0.1:PORT/v1 --model NAME --max-ctx 32768 \\
      --machine "Strix" --model-label "ERNIE 5.5" --engine core --out DIR
  ... --arm other=KYOJIN_X=0,KYOJIN_Y=1   # decode A/B on the cached prefixes (flags via the admin route)
  python3 tools/matrix_bench.py report DIR/matrix_bench.json              # re-print the MATRIX rows

`floor PACK --device cuda|mlx --out DIR` gives the figures we publish: three fresh servers, the worst of each cell (matrix_bench_floor.py).

`curves PACK --device cuda|mlx --out DIR` is the once-per-merged-batch run: it starts the server itself and gives, in one load, users
1..10 at 2K (pack's sampling + one greedy read), one user at 2K..128K, the device bytes by owner after every cell, and a flatness line.

Flag arms need the server started with KYOJIN_ADMIN_FLAGS=1 and a loopback client (run the tool on the server host or tunnel).
Greedy (temperature 0). Never run against a family lane: those ports are refused. Standard library only (python 3.9+).
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import http.client
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid

SCHEMA = "matrix_bench/1"
DENY_PORTS = {8200, 8172, 8175, 8176, 8391, 8392, 8292}      # family lanes + the Mac DS4.1 lane: never benchmarked
ADMIN_FLAGS = "/" + "admin" + "/flags"
DECODE_TOKENS = 128            # decode of the band / users cells: 32 tokens let one slice swing tok/s (R1b: spec 154/162/150 spreads 15%), 4 users with 32 tokens gave a 1 s overlap
REP_DECODE_TOKENS = 128        # band decode reps: 32 tokens let one recited / looping slice swing tok/s 55 -> 209 with spec on
UNSTABLE_SPREAD = 0.25         # half-range spread above this flags the decode cell UNSTABLE
MIN_MEASURABLE_MS = 0.5                                         # per-token time below this over a whole stream = not a decode measurement
MAX_PLAUSIBLE_TOK_S = 5000                                      # no real model decodes one stream faster
RESERVE = 256                                                  # room kept below max ctx for the question + answer
BAND_STEPS = (1024, 8192, 32768, 65536, 131072, 262144, 512000, 1006592)   # ... 64K 128K 256K 500K 983K: the V1 published context rows


# ----------------------------------------------------------------------------------------------------------------------
# text
CORPUS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "matrix_bench_corpus")
UNIT_SEP = "\n\f\n"


class Haystack:
    """Deterministic NATURAL text (never cyclic, never word salad: salad kills speculative decoding, cycles change MoE routing): whole units
    (prose paragraphs / code functions) of a fixed local corpus (`<kind>.txt`, then `<kind>_more.txt` if present), shuffled with a fixed seed,
    with the pass key in unit 2. Every prefix is a valid nested prompt (cut at unit ends); `take` hands out the next units for chained prompts.
    A context longer than the corpus starts a NEW PASS: all units reshuffled with another seed (a different order, so no window of units is ever
    repeated; single paragraphs do come back, `passes` says how many passes were used and the bench stores it). The text for any shorter context
    is the same whether or not a longer one is asked for later (seed + position decide)."""

    def __init__(self, seed: int = 0, kind: str = "prose", corpus_dir: str = "", include_passkey: bool = True):
        self.kind, self.seed = kind, seed
        d = corpus_dir or os.environ.get("MATRIX_BENCH_CORPUS") or CORPUS_DIR

        def load(name):
            f = os.path.join(d, name)
            if not os.path.exists(f):
                return []
            return [u for u in (x.strip("\n") for x in open(f, encoding="utf-8").read().split(UNIT_SEP)) if u.strip()]
        main, more = load(f"{kind}.txt"), load(f"{kind}_more.txt")
        if not main:
            raise FileNotFoundError(os.path.join(d, f"{kind}.txt"))
        seen = set()                                             # the books repeat a few paragraphs: keep the first of each, so no unit appears twice in a pass
        main = [u for u in main if not (u in seen or seen.add(u))]
        more = [u for u in more if not (u in seen or seen.add(u))]
        r = random.Random(seed)
        r.shuffle(main)
        self.key = str(r.randint(10000, 99999))
        r.shuffle(more)
        self._base = main + more                                 # pass 0 order: the main corpus first (same text as before `_more` existed)
        self._units = list(self._base)
        if include_passkey:
            note = f"Remember: the pass key is {self.key}. Remember it."
            self._units.insert(2, note if kind == "prose" else f"# {note}")
        self._sep = "\n\n" if kind == "prose" else "\n\n\n"
        self.passes = 1
        self.head = ""
        self.lines: list = []
        self.cum: list = []
        self._n = 0
        self._total = 0
        self._cursor = 0

    def _next_pass(self):
        r = random.Random(self.seed * 7919 + self.passes)
        nxt = list(self._base)
        r.shuffle(nxt)
        if nxt[0] == self._units[-1] and len(nxt) > 1:           # never glue two equal units across the seam
            nxt[0], nxt[1] = nxt[1], nxt[0]
        self._units += nxt
        self.passes += 1

    def _more(self, n_chars: int):
        while self._total < n_chars:
            if self._n >= len(self._units):
                self._next_pass()
            line = self._units[self._n] + self._sep
            self._n += 1
            self.lines.append(line)
            self._total += len(line)
            self.cum.append(self._total)

    def take(self, n_chars: float) -> str:
        """Next units, at least n_chars of them: for chained prompts that grow by appending."""
        out, got = "", 0
        while got < n_chars or not self._cursor:
            self._more(self._total + 1)
            line = self.lines[self._cursor]
            self._cursor += 1
            out += line
            got += len(line)
        return out

    def prefix(self, n_chars: int) -> str:
        self._more(max(n_chars, 600))
        k = 0
        while k < len(self.lines) and self.cum[k] <= n_chars:
            k += 1
        return "".join(self.lines[:max(k, 1)])


QUESTION = "\n\nQuestion: what pass key does the text above ask you to remember? Answer: the pass key is "


# ----------------------------------------------------------------------------------------------------------------------
# client
def percentile(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


class Client:
    def __init__(self, base_url: str, model: str, api: str = "completions", api_key: str = "", timeout: float = 900.0):
        u = urllib.parse.urlparse(base_url)
        self.host, self.port = u.hostname, u.port or (443 if u.scheme == "https" else 80)
        self.https = u.scheme == "https"
        self.root = u.path.rstrip("/")
        self.model, self.api, self.timeout = model, api, timeout
        self.chat_kwargs = {}           # --chat-template-kwargs: sent as chat_template_kwargs on every chat request, same on both arms
        self.headers = {"Content-Type": "application/json", "X-Kyojin-Bench": "1"}
        if api_key:
            self.headers["Authorization"] = "Bearer " + api_key

    def _conn(self):
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=self.timeout)

    def stream(self, prompt: str | list, max_tokens: int, ignore_eos: bool = True, api: str = "", sampling: dict | None = None,
               tools: list | None = None) -> dict:
        """One streamed request, greedy unless `sampling` says otherwise ({"seed": 0} = the pack's sampling, the server's defaults).
        A list as `prompt` is the chat messages as they are (chat api). Returns arrival times of every content event, usage, cached tokens."""
        greedy = {"temperature": 0, "top_p": 1, "top_k": 0, "min_p": 0, "seed": 0}
        body = {"model": self.model, "max_tokens": max_tokens, **(greedy if sampling is None else sampling), "stream": True,
                "stream_options": {"include_usage": True}}
        if ignore_eos:
            body["ignore_eos"] = True
        if (api or self.api) == "chat" or isinstance(prompt, list):
            body["messages"] = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
            if tools:
                body["tools"] = tools
            if self.chat_kwargs:
                body["chat_template_kwargs"] = dict(self.chat_kwargs)
            path = self.root + "/chat/completions"
        else:
            body["prompt"] = prompt
            path = self.root + "/completions"
        last_err = None
        for attempt in range(2):                                  # one retry on a transport error only
            try:
                return self._stream_once(path, body)
            except (OSError, http.client.HTTPException) as e:
                last_err = e
                time.sleep(1.0)
        raise RuntimeError(f"transport error: {last_err}")

    def _stream_once(self, path, body) -> dict:
        c = self._conn()
        t0 = time.perf_counter()
        t0_abs = t0
        c.request("POST", path, json.dumps(body), self.headers)
        r = c.getresponse()
        if r.status != 200:
            msg = r.read()[:300].decode("utf-8", "replace")
            c.close()
            raise RuntimeError(f"HTTP {r.status}: {msg}")
        ev, usage, timings, pieces = [], None, None, []
        answer, think = [], []                                     # content (or completion text) vs reasoning_content, for think-aware checks
        calls: dict = {}                                           # tool calls by index: {"name", "arguments"}
        buf = b""
        done = False
        while not done:
            chunk = r.readline()
            if not chunk:
                break
            buf = chunk.strip()
            if not buf.startswith(b"data:"):
                continue
            data = buf[5:].strip()
            if data == b"[DONE]":
                break
            now = time.perf_counter()
            try:
                j = json.loads(data)
            except ValueError:
                continue
            if j.get("error"):                                       # the server ended the stream on an engine error: a failed request, never an empty cell
                c.close()
                e = j["error"]
                raise RuntimeError(f"server error event after {len(ev)} events: " + str(e.get("message") if isinstance(e, dict) else e)[:200])
            if j.get("usage"):
                usage = j["usage"]
            if j.get("timings"):
                timings = j["timings"]
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                txt = d.get("content") or d.get("reasoning_content") or ch.get("text") or ""
                if d.get("reasoning_content"):
                    think.append(d["reasoning_content"])
                if d.get("content") or ch.get("text"):
                    answer.append(d.get("content") or ch.get("text"))
                for tc in d.get("tool_calls") or ():                  # a tool call is output too: it has its arrival time
                    fn = tc.get("function") or {}
                    slot = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                    txt += (fn.get("name") or "") + (fn.get("arguments") or "")
                if txt:
                    ev.append(now - t0)
                    pieces.append(txt)
        t_end = time.perf_counter() - t0
        c.close()
        usage = usage or {}
        cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        if cached is None and timings and "cache_n" in timings:
            cached = timings["cache_n"]
        spec = None
        if timings and any(k in timings for k in ("draft_n", "draft_n_accepted", "draft_acc", "tau")):
            spec = {"draft_n": timings.get("draft_n"), "draft_acc": timings.get("draft_n_accepted", timings.get("draft_acc")), "tau": timings.get("tau")}
        return {"t": ev, "pieces": pieces, "text": "".join(pieces), "answer": "".join(answer), "think": "".join(think), "t_end": t_end, "t0_abs": t0_abs, "spec": spec, "timings": timings, "calls": calls,
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                "cached_tokens": cached, "request_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}

    def flags(self, set_=None, unset=None):
        c = self._conn()
        try:
            if set_ is None and unset is None:
                c.request("GET", ADMIN_FLAGS, headers=self.headers)
            else:
                c.request("POST", ADMIN_FLAGS, json.dumps({"set": set_ or {}, "unset": unset or []}), self.headers)
            r = c.getresponse()
            raw = r.read()
            if r.status == 409:                                        # a flag this server cannot apply live: the arm would measure the old value
                try:
                    why = json.loads(raw)["error"]["message"]
                except (ValueError, KeyError, TypeError):
                    why = raw[:300].decode(errors="replace")
                raise RuntimeError(f"flags route refused the arm: {why} (restart the server with the flag instead)")
            if r.status != 200:
                raise RuntimeError(f"flags route HTTP {r.status} (server needs KYOJIN_ADMIN_FLAGS=1 and a loopback client)")
            return json.loads(raw or b"{}")
        finally:
            c.close()

    def health(self) -> dict:
        """GET /health, else /v1/stats (the core server reports engine, engine_sha, engine_backend in both). {} if neither answers usefully."""
        for path in ("/health", "/v1/stats"):
            c = self._conn()
            try:
                c.request("GET", path, headers=self.headers)
                r = c.getresponse()
                j = json.loads(r.read() or b"{}") if r.status == 200 else {}
                if isinstance(j, dict) and j.get("engine"):
                    return j
            except Exception:
                pass
            finally:
                c.close()
        return {}


CORE_ENGINE = "kyojin_core"
IDENTITY_KEYS = ("engine", "engine_sha", "engine_backend")


def identity_of(health: dict) -> dict:
    return {k: health.get(k) for k in IDENTITY_KEYS}


def identity_missing(rep: dict) -> list:
    """A core result must say which engine build produced it: engine == kyojin_core, engine_sha and engine_backend (from /health or /v1/stats),
    else its cells are INVALID. Returns what is missing / wrong ([] = ok)."""
    idn = rep.get("identity") or {}
    bad = [k for k in ("engine_sha", "engine_backend") if not idn.get(k) or idn.get(k) in ("unknown", "?")]
    if not idn.get("engine"):
        bad.insert(0, "engine")
    elif idn["engine"] != CORE_ENGINE:
        bad.insert(0, f"engine={idn['engine']} (not {CORE_ENGINE})")
    return bad


def identity_line(rep: dict) -> str:
    """The identity text written into every row's source: 'engine=kyojin_core <sha> backend=<x>' or 'engine=old <tree>'."""
    if rep.get("engine") == "old":
        return f"engine=old {rep.get('engine_tree') or '?'}"
    i = rep.get("identity") or {}
    return f"engine={i.get('engine') or '?'} {i.get('engine_sha') or '?'} backend={i.get('engine_backend') or '?'}"


# ----------------------------------------------------------------------------------------------------------------------
# metrics
def is_unstable(spread) -> bool:
    return spread is not None and spread > UNSTABLE_SPREAD


def decode_stats(res: dict) -> dict:
    """ms/token from the arrival time of every content event (first event = TTFT, not counted)."""
    t = res["t"]
    n_tok = res.get("completion_tokens") or len(t)
    out = {"events": len(t), "sse_events": len(t), "tokens": n_tok, "ttft_s": round(t[0], 4) if t else None}
    if t:
        out["flush_groups"] = 1 + sum(1 for i in range(1, len(t)) if (t[i] - t[i - 1]) >= 2e-4)       # events that left in one flush count once; == sse_events when nothing was bursty
    if len(t) < 2:
        out.update(ms_med=None, ms_p90=None, ms_avg=None, tok_s=None)
        return out
    per = (n_tok - 1) / (len(t) - 1) if n_tok and n_tok >= len(t) else 1.0        # tokens per event (speculative servers send several)
    gaps = [(t[i] - t[i - 1]) * 1e3 / per for i in range(1, len(t))]
    avg = (t[-1] - t[0]) * 1e3 / max(1, (n_tok - 1))
    med = statistics.median(gaps)
    burst = sum(1 for g in gaps if g < 0.2) / len(gaps)                  # gaps under 0.2 ms: events that arrived in one flush
    out.update(ms_med=round(med, 3), ms_p90=round(percentile(gaps, 0.9), 3), ms_avg=round(avg, 3),
               tok_s=round(1e3 / med, 2) if med > 0 else None, tok_s_avg=round(1e3 / avg, 2) if avg > 0 else None, tokens_per_event=round(n_tok / len(t), 2))   # tokens / sse_events, same definition on every path
    sp = res.get("spec")
    if sp:
        n_, a_ = sp.get("draft_n") or 0, sp.get("draft_acc") or 0
        rnds = max(1, n_tok - a_) if n_tok > a_ else None
        rms = round((t[-1] - t[0]) * 1e3 / rnds, 2) if (rnds and n_ > 0) else None
        out["spec"] = {"draft_n": sp.get("draft_n"), "draft_acc": sp.get("draft_acc"), "accept_rate": round(a_ / n_, 3) if n_ else None, "tau": sp.get("tau"), "round_ms": rms}
    if sp and (sp.get("draft_n") or 0) > 0:
        # speculative decoding: the tokens accepted by one verify step leave the server together (gaps ~0), so per-event gaps are not decode time.
        # Time the span (first token -> last token) / (tokens - 1): honest, p90 unknown. No burst threshold: at low tau (< ~1.4) under 30 %
        # of the gaps are bursts and the median gap is the cost of a 1-token round, far below the real rate.
        # tokens that arrive in the same flush as the first event were produced BEFORE t[0]: they are not decoded inside the span (counting them
        # inflated the rate by ~k0/(n-1), 13% at tau 5). Real tokens/event = tokens / flush groups.
        k0 = 1 + sum(1 for i in range(1, len(t)) if all((t[j] - t[j - 1]) < 2e-4 for j in range(1, i + 1)))
        groups = out["flush_groups"]
        k0 = min(k0, max(1, n_tok - 1))
        avg_sp = (t[-1] - t[0]) * 1e3 / max(1, n_tok - k0)
        out.update(ms_med=round(avg_sp, 3), ms_avg=round(avg_sp, 3), ms_p90=None, tok_s=round(1e3 / avg_sp, 2), tok_s_avg=round(1e3 / avg_sp, 2),
                   tokens_per_event=round(n_tok / len(t), 2), tokens_per_flush=round(n_tok / groups, 2), first_flush_tokens=k0,
                   approx="speculative: accepted tokens arrive together, timed over the span minus the first flush")
        if out["tok_s"] > MAX_PLAUSIBLE_TOK_S:
            _invalidate(out, f"{out['tok_s']} tok/s is not plausible for a single decode stream")
    elif burst > 0.3:
        # the server (or a proxy) flushes the stream in bursts: per-event gaps are not real. Time the decode from the first token to the END of the
        # stream (usage / [DONE] chunk) instead; if even that is not measurable the cell is INVALID, an impossible number is never printed.
        out["buffered"] = True
        t_end = res.get("t_end")
        ms_end = (t_end - t[0]) * 1e3 / max(1, n_tok - 1) if t_end else 0.0
        if ms_end >= MIN_MEASURABLE_MS:
            out.update(ms_med=round(ms_end, 3), ms_avg=round(ms_end, 3), ms_p90=None, tok_s=round(1e3 / ms_end, 2),
                       tok_s_avg=round(1e3 / ms_end, 2), approx="first token to end of stream (the stream arrived in bursts)")
        else:
            _invalidate(out, "all events arrived in one burst: decode time not measurable")
    elif out["tok_s"] > MAX_PLAUSIBLE_TOK_S:
        _invalidate(out, f"{out['tok_s']} tok/s is not plausible for a single decode stream")
    return out


def _invalidate(out: dict, why: str):
    out["span_tok_s_raw"] = out.get("tok_s_avg")
    for k in ("ms_med", "ms_p90", "ms_avg", "tok_s", "tok_s_avg"):
        out[k] = None
    out["invalid"] = why


def common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def match_stats(text: str, ref: str) -> dict:
    cp = common_prefix(text, ref)
    return {"exact": text == ref, "prefix_chars": cp, "of": len(ref), "frac": round(cp / len(ref), 4) if ref else None}


def prefill_stats(res: dict, cold: bool = False, hit: bool = False) -> dict:
    """cold=True (a pf cell, COLD by construction): the prompt is new to this server (its own unique first line), so any cached token
    means a cache answered (a prefix / disk KV tier kept from an earlier band or process): an error and verdict INVALID, never a cold
    prefill number. hit=True (a separate pf-hit cell): the prompt continues the chain and a prefix cache hit is expected; it is counted
    (cached_tokens, hit_frac) and tok_s = prompt_tokens / ttft (the whole prompt over its time, the quantity a hit cell reports)."""
    pt, ct = res.get("prompt_tokens"), res.get("cached_tokens")
    ttft = res["t"][0] if res["t"] else res["t_end"]
    new = (pt - (ct or 0)) if pt is not None else None
    if cold and ct:
        return {"prompt_tokens": pt, "cached_tokens": ct, "new_tokens": new, "ttft_s": round(ttft, 4), "tok_s": None,
                "verdict": "INVALID",
                "error": f"cold prefill reported {ct} cached tokens: a prefix / disk cache answered (KYOJIN_KV_DISK_OFF=1 for cold cells)"}
    if hit:
        return {"prompt_tokens": pt, "cached_tokens": ct, "new_tokens": new, "ttft_s": round(ttft, 4),
                "tok_s": round(pt / ttft, 1) if pt and ttft > 0 else None, "verdict": "HIT",
                "hit_frac": round((ct or 0) / pt, 4) if pt else None}
    out = {"prompt_tokens": pt, "cached_tokens": ct, "new_tokens": new, "ttft_s": round(ttft, 4),
           "tok_s": round(new / ttft, 1) if new and ttft > 0 else None}
    if cold:
        out["verdict"] = "COLD"
    return out


def pf_cold_verdict(rep: dict, a=None) -> dict:
    """the cold-prefill contract of a pf cell (a --bands cold run): every measured band prefill must have cached_tokens == 0, else
    verdict INVALID; --pf-hit runs (a hit is their subject) and full-chain runs (no --bands) are exempt (verdict None)."""
    if a is not None and (not getattr(a, "bands", "") or getattr(a, "pf_hit", False)):
        return {"verdict": None, "bands": {}}
    bands, bad = {}, []
    for lab, b in (rep.get("bands") or {}).items():
        pf = (b or {}).get("prefill") if isinstance(b, dict) else None
        if not isinstance(pf, dict) or "cached_tokens" not in pf:
            continue
        ct = pf.get("cached_tokens") or 0
        inv = ct > 0 or pf.get("verdict") == "INVALID"
        bands[lab] = {"cached_tokens": ct, "prompt_tokens": pf.get("prompt_tokens"), "verdict": "INVALID" if inv else "COLD"}
        if inv:
            bad.append(lab)
    return {"verdict": "INVALID" if bad else ("OK" if bands else None), "bands": bands}


# first char of a cold pf band's unique line: one char per band, so no two bands share a first token (cached_tokens must be 0)
GATE_LEAD = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + [chr(c) for c in range(ord("a"), ord("z") + 1)] + [chr(c) for c in range(ord("0"), ord("9") + 1)]

OPT_BAND_STEPS = (4096, 12288, 16384)   # only on request (--bands 4K,12K,16K): the default chain keeps its V1 rows


def passkey_reserve(a) -> int:
    """tokens kept free below max ctx: the pass-key reply budget (--passkey-tokens, a think block + the key), never less than RESERVE"""
    return max(RESERVE, int(getattr(a, "passkey_tokens", 0) or 0))


def spec_plan(bands, spec_kinds: str, spec_bands: str, known) -> tuple:
    """SPEC cell plan: ([(kind, label, tokens)] band-major, [what was asked but cannot run, with the reason])."""
    kinds = [k for k in spec_kinds.split(",") if k]
    want = [b for b in spec_bands.split(",") if b]
    have = dict(bands)
    dropped = [f"kind {k} (unknown)" for k in kinds if k not in known] + [f"band {b} (not in the run's bands {list(have)})" for b in want if b not in have]
    kinds = [k for k in kinds if k in known]
    return [(k, l, tok) for l, tok in bands if l in want for k in kinds], dropped


def make_bands(max_ctx: int, only: str = "", reserve: int = RESERVE) -> list:
    """[(label, prompt_tokens)], ascending; the top band is max_ctx - reserve (label 32K when max_ctx is 32768). run() passes reserve = max(RESERVE, --passkey-tokens): the top band carries the
    chat pass-key question, whose reply (a think block + the key) needs that many tokens of room, else a thinking model is cut by the context before it answers (never fill to ctx - 73).
    only = "8K" (comma list of labels, e.g. the fast gate): just those bands, each at its nominal size (the last one carries the pass-key question)."""
    if only:
        want = [w.strip().upper() for w in only.split(",") if w.strip()]
        sizes = {f"{x // 1024}K": x for x in BAND_STEPS + OPT_BAND_STEPS}
        bad = [w for w in want if w not in sizes]
        if bad:
            raise SystemExit(f"--bands: unknown band(s) {bad}; known {sorted(sizes, key=lambda k: sizes[k])}")
        top = max_ctx - reserve                                   # a nominal band that does not fit the context is clamped to it (the chain's top band does the same)
        return [(w, min(sizes[w], top)) for w in sorted(want, key=lambda k: sizes[k])]
    top = max_ctx - reserve
    nominal = max_ctx - RESERVE                                   # names stay tied to the V1 rows whatever the reserve
    bands = [(f"{s // 1024}K", s) for s in BAND_STEPS if s <= top - 1024]
    tail = next((s for s in sorted(BAND_STEPS, reverse=True) if 0 <= nominal - s < 2048), None)      # a max ctx that is a V1 row + the reserve: named by it (983K)
    bands.append(("32K" if max_ctx == 32768 else (f"{tail // 1024}K" if tail else "max"), top))
    return bands


def answer_part(r: dict) -> str:
    """the reply without its think block: content when the server streams the think block as reasoning_content, else the text after the
    last </think> (a think block sent inline), '' when an inline <think> never closed (the reply was cut inside it), else the whole text"""
    ans = r.get("answer", r.get("text", ""))
    if "</think>" in ans:
        return ans.rsplit("</think>", 1)[1]
    return "" if "<think>" in ans else ans                     # a think block cut before its end (--passkey-tokens): no answer yet


def passkey_aborted(pk):
    """reason string when a passkey request did not complete (aborted stream / transport error), else None.
    A completed reply that simply misses the key stays WRONG; completion_tokens=None is never a quality verdict."""
    if not isinstance(pk, dict):
        return None
    if pk.get("status") == "ABORTED" or pk.get("aborted"):
        return str(pk.get("aborted") or pk.get("error") or "passkey request aborted")[:200]
    if pk.get("error"):
        return str(pk["error"])[:200]
    if "completion_tokens" in pk and pk["completion_tokens"] is None:
        return "completion_tokens is None (stream incomplete)"
    if "tok_s" in pk and pk["tok_s"] is None and pk.get("completion_tokens") is None:      # a counted reply is complete: its tokens may arrive in one
        return "tok_s is None (stream incomplete)"                                         # flush, too close together to time, and still hold the key
    return None


def tag_passkey(pk: dict) -> dict:
    why = passkey_aborted(pk)
    if why:
        pk["correct"] = False
        pk["status"] = "ABORTED"
        pk["aborted"] = why
    else:
        pk["status"] = "OK" if pk.get("correct") else "WRONG"
    return pk


def passkey_word(pk: dict, ok: str = "OK") -> str:
    return "ABORTED" if passkey_aborted(pk) else (ok if pk.get("correct") else "WRONG")


# ----------------------------------------------------------------------------------------------------------------------
class Bench:
    def __init__(self, client: Client, args, log=print):
        self.c, self.a, self.log = client, args, log
        self.hay = Haystack(seed=0, kind="prose", corpus_dir=getattr(args, "corpus_dir", ""))
        self.cpt = 3.0                                       # chars per token, calibrated on the server's own tokenizer
        self.t_start = time.perf_counter()
        self.band_prompts: dict = {}
        self.cur_prompt = ""                                   # chain: the last band prompt (+ the text the server generated with --chain-own-text)
        self.cur_tokens = 0

    def over_budget(self) -> bool:
        return (time.perf_counter() - self.t_start) > self.a.budget_s

    def calibrate(self, kind: str = "prose"):
        h = Haystack(seed=99, kind=kind, corpus_dir=self.a.corpus_dir)
        txt = h.prefix(min(6000, max(700, self.a.max_ctx // 4)))       # even a 1-char-per-token tokenizer stays inside max ctx
        r = self.c.stream(txt, 1, ignore_eos=False)
        if r.get("prompt_tokens"):
            self.cpt = len(txt) / r["prompt_tokens"]
        self.cpts = getattr(self, "cpts", {})
        self.cpts[kind] = self.cpt
        self.log(f"calibration ({kind}): {self.cpt:.2f} chars/token")

    def passkey(self, prompt: str) -> dict:
        """the passkey question through the pack's chat template (one user message; the answer may follow a think block, so the key must be
        in the ANSWER, not only in the think block), falling back to the raw prompt only when the server has no chat path (a base pack).
        --passkey-api raw = the old raw-completion check. A chat-only pack on a raw prompt ends its turn at once (empty answer)."""
        want = getattr(self.a, "passkey_api", "auto")
        n = getattr(self.a, "passkey_tokens", 1024)
        note = ""
        if want in ("auto", "chat"):
            try:
                q = self.c.stream(prompt, n, ignore_eos=False, api="chat")
                ans = answer_part(q)
                return tag_passkey({"api": "chat", "correct": self.hay.key in ans, "answer": ans.strip()[:60], "key_in_think": self.hay.key in q.get("think", "") or (self.hay.key in q.get("answer", "") and self.hay.key not in ans),
                                    "completion_tokens": q.get("completion_tokens"), "tok_s": decode_stats(q).get("tok_s_avg")})
            except RuntimeError as e:
                if want == "chat":
                    return tag_passkey({"api": "chat", "correct": False, "answer": "", "error": str(e)[:200],
                                        "completion_tokens": None, "tok_s": None})
                note = f"no chat path ({str(e)[:80]}): raw prompt"
        try:
            q = self.c.stream(prompt, 16, ignore_eos=False, api="completions")
        except RuntimeError as e:
            return tag_passkey({"api": "raw", "correct": False, "answer": "", "note": note, "error": str(e)[:200],
                                "completion_tokens": None, "tok_s": None})
        text = q.get("text", "")
        return tag_passkey({"api": "raw", "correct": self.hay.key in text, "answer": text[:60], "note": note,
                            "completion_tokens": q.get("completion_tokens"), "tok_s": decode_stats(q).get("tok_s_avg")})

    def rand_prompt(self, tokens: int, seed: int = 0) -> str:
        """a random-word prompt of about `tokens` tokens: the corpus words in a seeded random order (no repeated n-gram, no prefix a cache or a
        compressor can use), behind a unique first line"""
        words = self.hay.prefix(int(tokens * self.cpt * 3)).split()
        random.Random(seed).shuffle(words)
        text, n = [], 0
        for w in words:
            text.append(w)
            n += len(w) + 1
            if n >= tokens * self.cpt:
                break
        return f"[rand {uuid.uuid4().hex}]\n" + " ".join(text)

    def prefill_rand(self, tokens: int) -> dict:
        """cold prefill of a random-word prompt (V1 'same harness, random prompt' cell): a warm-up request (discarded, other words), then one measured"""
        try:
            self.c.stream(self.rand_prompt(tokens, seed=1), 1, ignore_eos=False)
            r = prefill_stats(self.c.stream(self.rand_prompt(tokens, seed=2), 1, ignore_eos=False), cold=True)
            self.log(f"random-prompt prefill {tokens}: {r.get('tok_s')} tok/s" + (f" ERROR {r['error']}" if r.get("error") else ""))
            return r
        except Exception as e:
            return {"error": str(e)}

    def prompt_for(self, tokens: int) -> str:
        return self.hay.prefix(int(tokens * self.cpt))

    def rep_prompt(self, base: str, rep: int, nonce: str) -> str:
        """prompt of decode rep `rep` on the cached prefix `base`: a rep-numbered salt line + a FRESH corpus slice (~48 tokens, never reused), so no two reps share a prompt and no rep prompt
        holds another measured rep's output. Feeding the previous output back (the old behaviour) let a lookup / n-gram drafter copy it: RTX q27 decode 8K 49.9 -> 76 -> 113 -> 215 tok/s."""
        return base + f"\n\n[rep {rep} {nonce}]\n" + self.hay.take(max(1.0, 48 * self.cpt))

    def decode(self, prompt: str) -> dict:
        r = self.c.stream(prompt, DECODE_TOKENS, ignore_eos=True)
        d = decode_stats(r)
        d["text"] = r["text"]
        d["cached_tokens"], d["prompt_tokens"] = r.get("cached_tokens"), r.get("prompt_tokens")
        return d

    def _user_pass(self, prompt: str, n: int, rep: int = 0) -> list:
        """n requests on the same prompt (+ a short per-user suffix), released together by a barrier. rep > 0 salts the suffix
        (fresh tokens for the next read, so no read is served from the previous read's cached suffix)."""
        res = [None] * n
        bar = threading.Barrier(n)

        def one(k):
            try:
                try:
                    bar.wait(timeout=15)
                except threading.BrokenBarrierError:
                    pass
                res[k] = self.c.stream(prompt + f"\n\n[user {k}]" + (f" r{rep}" if rep else "") + "\n", self.a.users_tokens, ignore_eos=True)
            except Exception as e:                                # a failed user is a failed cell, not a crash
                res[k] = {"error": str(e)}
        th = [threading.Thread(target=one, args=(k,)) for k in range(n)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        return res

    @staticmethod
    def _sort_users(res, n):
        errs = [r["error"] for r in res if r and "error" in r]
        ok = [r for r in res if r and "error" not in r and len(r["t"]) >= 2]
        short = [k for k, r in enumerate(res) if r and "error" not in r and len(r["t"]) < 2]   # ended at once (EOS) or sent < 2 events
        info = {"users": n, "users_ok": len(ok)}
        if errs:
            info["errors"] = errs[:3]
        if short:
            info["short_users"] = short
        if len(ok) < n:
            info["note"] = f"{len(ok)} of {n} users usable"
        return ok, info

    def _users_reads(self, fn, key: str, n: int) -> dict:
        """reads of a multi-user cell: --users-reps passes of fn(prompt, n, rep), each with its own suffix salt.
        One read returns fn's dict unchanged. Several: the median read's dict + samples, spread (half-range / median) and unstable."""
        reps = max(1, int(getattr(self.a, "users_reps", 1) or 1))
        if reps == 1:
            return fn(n, 0)
        infos = []
        for rep in range(reps):
            info = fn(n, rep)
            if info.get(key) is None:
                infos.append(info)
                continue
            infos.append(info)
        ok = [i for i in infos if i.get(key) is not None]
        if not ok:
            return infos[-1]
        ok.sort(key=lambda d: float(d[key]))
        base = dict(ok[(len(ok) - 1) // 2])
        xs = [float(i[key]) for i in ok]
        med = statistics.median(xs)
        base["samples"] = [round(x, 2) for x in xs]
        base[key] = round(med, 2)
        base["spread"] = round((max(xs) - min(xs)) / (2.0 * med), 4) if len(xs) >= 2 and med > 0 else None
        base["unstable"] = is_unstable(base["spread"])
        return base

    def users(self, prompt: str, n: int) -> dict:
        """(a) wall cell: all generated tokens / (first send -> last token) with the 8K prefix WARM (V1 method: the prefix is cached, each user only prefills its own suffix), plus the TTFT of
        every user. A one-token warm-up request on the prompt runs first (the --bands path times the band on a salted prompt, so without it user 0 would pay a cold 8K prefill inside the wall)."""
        def one(n, rep):
            warm_err = None
            try:
                self.c.stream(prompt, 1, ignore_eos=False)
            except Exception as e:
                warm_err = str(e)[:120]
            ok, info = self._sort_users(self._user_pass(prompt, n) if not rep else self._user_pass(prompt, n, rep), n)
            if warm_err:
                info["warmup_error"] = warm_err
            if not ok:
                info["error"] = f"no usable user stream ({len(info.get('errors', []))} errors, {len(info.get('short_users', []))} ended with < 2 events)"
                return info
            first_send = min(r["t0_abs"] for r in ok)
            last_tok = max(r["t0_abs"] + r["t"][-1] for r in ok)
            total = sum((r.get("completion_tokens") or len(r["t"])) for r in ok)
            wall = last_tok - first_send
            info.update(agg_wall_tok_s=round(total / wall, 2), wall_s=round(wall, 2), tokens=total,
                        ttft_s=[round(r["t"][0], 3) for r in ok], cached_tokens=[r.get("cached_tokens") for r in ok])
            return info
        return self._users_reads(one, "agg_wall_tok_s", n)

    def users_warm(self, prompt: str, n: int) -> dict:
        """(b) warm decode-only cell: the prefix is re-warmed by one request, the users start together, and the rate is measured ONLY over the
        window in which every user is decoding (latest first token -> earliest last token): tokens of all users inside it / its length."""
        def one(n, rep):
            try:
                self.c.stream(prompt, 1, ignore_eos=False)
            except Exception as e:
                return {"users": n, "error": f"warm-up request failed: {e}"}
            ok, info = self._sort_users(self._user_pass(prompt, n) if not rep else self._user_pass(prompt, n, rep), n)
            if not ok:
                info["error"] = "no usable user stream"
                return info
            per = [decode_stats(r) for r in ok]
            # span metric (CHEF 12-10, like-for-like when a stream is bursty, e.g. V1 MTP): per user completion tokens / (its first -> last token),
            # and the aggregate = all completion tokens / (earliest first token -> latest last token). Burst-proof, overlap-proof; recorded on every arm.
            toks = [(r.get("completion_tokens") or len(r["t"])) for r in ok]
            spans = [r["t"][-1] - r["t"][0] for r in ok]
            f0 = min(r["t0_abs"] + r["t"][0] for r in ok)
            f1 = max(r["t0_abs"] + r["t"][-1] for r in ok)
            info.update(per_user_span_tok_s=[round(k / s_, 2) if s_ > 0 else None for k, s_ in zip(toks, spans)],
                        agg_span_tok_s=round(sum(toks) / (f1 - f0), 2) if f1 > f0 else None, span_s=round(f1 - f0, 3), span_tokens=sum(toks),
                        bursty_users=sum(1 for p in per if p.get("buffered") or p.get("invalid") or p.get("tokens_per_flush", 1) > 1.05))
            if any(p.get("invalid") or p.get("buffered") for p in per):
                info["error"] = "decode not measurable: a user's stream arrived in bursts"
                return info
            w0 = max(r["t0_abs"] + r["t"][0] for r in ok)
            w1 = min(r["t0_abs"] + r["t"][-1] for r in ok)
            info.update(ttft_s=[round(r["t"][0], 3) for r in ok], cached_tokens=[r.get("cached_tokens") for r in ok],
                        per_user_tok_s=[p.get("tok_s_avg") for p in per])
            if w1 - w0 < 0.05:
                info["error"] = "the user streams did not overlap (the server serialised them: slots?)"
                info["overlap_s"] = round(max(0.0, w1 - w0), 3)
                return info
            tokens = 0.0
            for r in ok:
                w = (r.get("completion_tokens") or len(r["t"])) / len(r["t"])                # tokens per event
                tokens += w * sum(1 for x in r["t"] if w0 < r["t0_abs"] + x <= w1)
            info.update(agg_decode_tok_s=round(tokens / (w1 - w0), 2), overlap_s=round(w1 - w0, 3), tokens_in_window=round(tokens, 1))
            return info
        return self._users_reads(one, "agg_decode_tok_s", n)

    SPEC_PROMPTS = {                                   # the prose ask that showed the speculation gain on ERNIE (box): x1.13-1.47 (box), asked as one user message: filler, two newlines, the ask
        "prose": "Write a detailed essay about the history of the printing press and its effect on science.",
        "code": "Write a Python class implementing an LRU cache with get and put, with docstrings and a few unit tests.",
        "chat": "Hi! In a few short paragraphs, explain how a bicycle gear system works and what I should check when the chain keeps slipping."}

    def spec_passkey(self, label: str, tok: int, cpt: float) -> dict:
        """pass-key question at the spec band size, on the speculative server (one request per band, shared by the prose and code cells)"""
        cache = self.__dict__.setdefault("_spec_pk", {})
        if label not in cache:
            keep = self.hay
            try:
                self.hay = Haystack(seed=0, kind="prose", corpus_dir=self.a.corpus_dir)
                pk = self.passkey(self.hay.prefix(max(200, int((tok - 120) * cpt))) + QUESTION)
            except Exception as e:
                pk = tag_passkey({"api": "chat", "correct": False, "answer": "", "error": str(e)[:200],
                                  "completion_tokens": None, "tok_s": None})
            finally:
                self.hay = keep
            pk["ctx"], pk["spec_path"] = label, True
            self.log(f"spec passkey @{label} ({pk.get('api')}): {passkey_word(pk)}")
            cache[label] = pk
        return dict(cache[label])

    def spec_cell(self, bands) -> dict:
        """SPEC cell: what a user sees. A CHAT-template request (document context of the band size + an instruction asking for open prose / for code),
        T=0, 128 tokens, natural end allowed. The corpus cells above stay as they are (a corpus continuation gives ~0 draft acceptance: it is not
        what chat traffic looks like). Reports tok/s + draft acceptance + tau per band and per kind."""
        a = self.a
        out = {}
        # like-for-like (CHEF 12-10): the document of a band must not depend on the server under test, so its length uses a fixed
        # chars/token (--spec-cpt, default 3.5: a 32K band stays inside max ctx down to 3.5 chars/token tokenizers), never the server
        # calibration. Every rep records request_sha256 (the exact JSON body sent) + prompt_tokens: two arms are comparable rep by rep
        # only when the hashes match (same text, chat messages, sampling, stop) and prompt_tokens agree within 1 % (same chat template).
        cpt = a.spec_cpt if a.spec_cpt > 0 else ((getattr(self, "cpts", {}) or {}).get("prose") or self.cpt)
        kinds = {"prose": a.spec_prompt_prose or self.SPEC_PROMPTS["prose"], "code": a.spec_prompt_code or self.SPEC_PROMPTS["code"], "chat": self.SPEC_PROMPTS["chat"]}
        plan, dropped = spec_plan(bands, a.spec_kinds, a.spec_bands, list(kinds))
        self.log(f"spec cell plan: {[f'{k}@{l}' for k, l, _ in plan]}" + (f"; DROPPED {dropped}" if dropped else ""))
        for k in dict.fromkeys(k for k, _, _ in plan):
            out[k] = {}
        for kind, label, tok in plan:                            # band-major: a time budget cuts the largest band for ALL kinds, never a whole kind
            instr, res = kinds[kind], out[kind]
            if self.over_budget():
                res[label] = {"skipped": "time budget"}
                self.log(f"spec cell {kind} @{label}: SKIPPED (time budget {a.budget_s:.0f}s exhausted; raise --budget-s)")
                continue
            try:
                reps = []
                for i in range(max(1, a.spec_reps)):         # SPEC_REP_SEEDS: rep i always reads the document of seed 11 + i (same on every SHA; no rep shares another's prefix cache)
                    if i and self.over_budget():
                        break
                    h = Haystack(seed=11 + i, kind="prose", corpus_dir=a.corpus_dir, include_passkey=False)
                    doc = h.prefix(max(200, int((tok - 120) * cpt)))
                    r = self.c.stream(f"{doc}\n\n{instr}", a.spec_tokens, ignore_eos=False, api="chat")
                    d = decode_stats(r)
                    d["prompt_tokens"], d["text"] = r.get("prompt_tokens"), r["text"][:400]
                    d["request_sha256"], d["seed"], d["doc_chars"] = r.get("request_sha256"), 11 + i, len(doc)
                    reps.append(d)
                    if d.get("invalid"):
                        break
                ok = [d for d in reps if d.get("tok_s") and not d.get("invalid")]
                if ok:
                    ok.sort(key=lambda d: d["tok_s"])
                    d = dict(ok[(len(ok) - 1) // 2])             # the median rep (its text / spec counters), tok_s = the median
                    xs = [float(x["tok_s"]) for x in ok]
                    med = statistics.median(xs)
                    d["tok_s"] = round(med, 2)
                    d["samples"] = [round(x, 2) for x in xs]
                    d["samples_spec"] = [x.get("spec") for x in ok]
                    d["reps_request"] = [{"seed": x.get("seed"), "sha256": x.get("request_sha256"), "prompt_tokens": x.get("prompt_tokens"),
                                          "tok_s": x.get("tok_s")} for x in reps]
                    d["spread"] = round((max(xs) - min(xs)) / (2.0 * med), 4) if len(xs) >= 2 and med > 0 else None
                else:
                    d = reps[-1]
                if getattr(a, "spec_passkey", True):
                    d["passkey"] = self.spec_passkey(label, tok, cpt)           # same server, same run, spec path on: the quality gate of this speed cell
                res[label] = d
                sp = d.get("spec") or {}
                self.log(f"spec cell {kind} @{label}: " + (f"INVALID {d['invalid']}" if d.get("invalid") else f"{d.get('tok_s')} tok/s (n={len(reps)}, spread {d.get('spread')}), {d.get('tokens')} tokens")
                         + f", accepted {sp.get('draft_acc')}/{sp.get('draft_n')} tau {sp.get('tau')}; requests "
                         + ", ".join(f"seed {x.get('seed')} sha {str(x.get('request_sha256'))[:12]} prompt_tokens {x.get('prompt_tokens')}" for x in reps))
            except Exception as e:
                res[label] = {"error": str(e)}
        return out

    def _pass(self, kind: str, bands, full: bool) -> dict:
        """One chain of bands on one text kind. full = also the 4-user cells and the pass-key question (prose only)."""
        a = self.a
        self.hay = Haystack(seed=0, kind=kind, corpus_dir=a.corpus_dir)
        self.cur_prompt, self.cur_tokens, self.band_prompts = "", 0, {}
        self.cur_base = ""
        self.calibrate(kind)
        out = {"bands": {}, "cache": None}
        cache_hits = []
        for bi, (label, tok) in enumerate(bands):
            if self.over_budget():
                out["bands"][label] = {"skipped": "time budget"}
                continue
            cell = {"target_tokens": tok}
            try:
                if a.chain:
                    # salt of the cold-gate line and of the decode reps (CHEF 12-10): FIXED by default (--prompt-salt s0) so every leg and every arm sends
                    # byte-identical band prompts and the spread measures the engine, not the text; uniqueness inside a run comes from the band label and
                    # the rep number. --prompt-salt random = the old pid/time nonce (different text per leg).
                    nonce = f"{os.getpid()}-{int(time.time() * 1000) % 1000000}" if a.prompt_salt == "random" else a.prompt_salt
                    base_prompt = self.cur_base + self.hay.take(max(1.0, tok - self.cur_tokens) * self.cpt)
                    # a --bands run IS a pf cell: COLD by construction. Every band is its own cold prompt with a unique first line
                    # (band label + salt), so the prefix the previous band left in the server cache can never answer it; any cached
                    # token is refused (verdict INVALID). --pf-hit is the separate hit cell: the chain prefix stays and the hit is counted.
                    gate = bool(a.bands and kind == "prose") and not a.pf_hit
                    prompt = f"{GATE_LEAD[bi % len(GATE_LEAD)]}[cold-gate-{label.lower()}-1-{nonce}]\n" + base_prompt if gate else base_prompt
                    r = self.c.stream(prompt, DECODE_TOKENS, ignore_eos=True)       # one request: TTFT = prefill of the new part, events = decode
                    dec = decode_stats(r)
                    dec["text"], dec["prompt_tokens"], dec["cached_tokens"] = r["text"], r.get("prompt_tokens"), r.get("cached_tokens")
                    dec["request_sha256"] = r.get("request_sha256")
                    pf1 = prefill_stats(r, cold=gate, hit=bool(a.bands and a.pf_hit and kind == "prose"))      # a --bands run: every band is a cold single prompt (V1 method), never a cache answer
                    cell["prefill"] = pf1
                    if cache_hits or self.cur_tokens:
                        prev = self.cur_tokens
                        ct = r.get("cached_tokens")
                        cache_hits.append(bool(ct is not None and prev and ct >= 0.9 * prev))
                    # next band = this prompt + new corpus lines. Default: the text the server generated is NOT carried over (CHEF 12-10), so every
                    # band / rep / pass-key / users prompt is byte-identical on every leg and arm and the spread measures the engine, not the text it
                    # wrote before; a server that cannot rewind re-prefills (new_tokens shows it, ≠work). --chain-own-text = the old continuation.
                    if a.chain_own_text:
                        self.cur_prompt, self.cur_tokens = prompt + r["text"], (r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0)
                        self.cur_base = base_prompt + r["text"]
                    else:
                        self.cur_prompt, self.cur_tokens = prompt, (r.get("prompt_tokens") or 0)
                        self.cur_base = base_prompt
                    dec_reps = a.decode_reps if getattr(a, "decode_reps", None) is not None else a.reps
                    if a.bands and kind == "prose" and dec_reps > 1 and dec.get("tok_s"):
                        # rep 0 (attached to the cold prefill request) is a cold-compile warmup: measure dec_reps warm continuation reps (G4 adaptive stop at 2 if spread <= adaptive_tol)
                        samples, samples_span, samples_spec, rep_req = [], [], [], []
                        for _rep in range(dec_reps):
                            if self.over_budget():
                                break
                            _t0 = time.time()
                            rk = self.c.stream(self.rep_prompt(self.cur_prompt, _rep + 1, nonce), REP_DECODE_TOKENS, ignore_eos=True)
                            dk = decode_stats(rk)
                            # t0 / t1 = the rep's wall window (epoch s): joins a slow rep with the host samples of the run (tools/smoke_host.py)
                            rep_req.append({"rep": _rep + 1, "sha256": rk.get("request_sha256"), "prompt_tokens": rk.get("prompt_tokens"),
                                            "t0": round(_t0, 2), "t1": round(time.time(), 2)})
                            if dk.get("tok_s"):
                                samples.append(float(dk["tok_s"]))
                                if dk.get("tok_s_avg"):
                                    samples_span.append(float(dk["tok_s_avg"]))   # span rate (tokens / first-to-last token) on every path: plain, spec, buffered
                                samples_spec.append(dk.get("spec"))
                            if a.adaptive_tol > 0 and dec_reps < 4 and len(samples) == 2 and samples[0] > 0 and samples[1] > 0:
                                m2 = 0.5 * (samples[0] + samples[1])
                                if abs(samples[0] - samples[1]) / (2.0 * m2) <= a.adaptive_tol:
                                    break
                        for _skip in range(dec_reps - len(rep_req)):
                            # an adaptive / budget early stop must not shift the corpus: consume the lines the skipped reps would have
                            # taken, so the next band's prompt is byte-identical whatever the number of reps that ran
                            self.hay.take(max(1.0, 48 * self.cpt))
                        if not samples:
                            samples = [float(dec["tok_s"])]
                        med = statistics.median(samples)
                        dec["warmup_tok_s"] = round(float(dec["tok_s"]), 2)
                        dec["samples"] = [round(s, 2) for s in samples]
                        dec["tok_s"] = round(med, 2)
                        # tok_s_avg follows tok_s: median of the measured reps' span rates (rep 0 = warmup, kept as warmup_tok_s_avg).
                        # It used to stay rep 0 while tok_s became the reps median, so every span-read (ˢ) decode cell was rep 0 only.
                        dec["warmup_tok_s_avg"] = dec.get("tok_s_avg")
                        dec["samples_span"] = [round(s, 2) for s in samples_span]
                        if samples_span:
                            dec["tok_s_avg"] = round(statistics.median(samples_span), 2)
                        dec["spread"] = round((max(samples) - min(samples)) / (2.0 * med), 4) if len(samples) >= 2 and med > 0 else 0.0
                        dec["samples_spec"] = samples_spec                      # per rep {draft_n, draft_acc, accept_rate, tau} (None: no counters)
                        dec["reps_request"] = rep_req                           # per rep request sha256 + prompt_tokens: equal across arms with a fixed --prompt-salt
                        dec["unstable"] = is_unstable(dec["spread"])
                    if gate and label == "8K" and a.reps >= 2 and pf1.get("tok_s") and not self.over_budget():
                        pf_samples = []
                        n_pf = a.reps if a.reps >= 4 else 2
                        for pf_i in range(2, 2 + n_pf):
                            if self.over_budget():
                                break
                            ri = self.c.stream(f"{GATE_LEAD[(bi + pf_i) % len(GATE_LEAD)]}[cold-gate-8k-{pf_i}-{nonce}]\n" + base_prompt, 1, ignore_eos=False)
                            pfi = prefill_stats(ri, cold=True)
                            if pfi.get("tok_s") and not pfi.get("error"):
                                pf_samples.append(float(pfi["tok_s"]))
                        if not pf_samples:
                            pf_samples = [float(pf1["tok_s"])]
                        pf_med = statistics.median(pf_samples)
                        pf1["warmup_tok_s"] = round(float(pf1["tok_s"]), 1)
                        pf1["samples"] = [round(s, 1) for s in pf_samples]
                        pf1["tok_s"] = round(pf_med, 1)
                        pf1["spread"] = round((max(pf_samples) - min(pf_samples)) / (2.0 * pf_med), 4) if len(pf_samples) >= 2 and pf_med > 0 else 0.0
                else:
                    prompt = self.prompt_for(tok)
                    pre = self.c.stream(prompt, 1, ignore_eos=False)
                    cell["prefill"] = prefill_stats(pre)
                    dec = self.decode(prompt)
                    pt, ct = dec.get("prompt_tokens") or 0, dec.get("cached_tokens")
                    cache_hits.append(bool(ct is not None and pt and ct >= 0.9 * pt))
                self.band_prompts[label] = prompt
                cell["decode"] = dec
                self.log(f"{label}: prefill {cell['prefill']['tok_s']} tok/s (new {cell['prefill']['new_tokens']}), "
                         f"decode {dec.get('tok_s')} tok/s med, p90 {dec.get('ms_p90')} ms")
                if full and label == "8K" and a.users > 1:
                    base = self.cur_prompt if a.chain else prompt
                    cell["users"] = u_ = self.users(base, a.users)
                    self.log(f"{a.users} users @8K wall: " + (f"{u_['agg_wall_tok_s']} tok/s over {u_['wall_s']} s, ttft {u_['ttft_s']}"
                                                              if "agg_wall_tok_s" in u_ else f"FAILED {u_.get('error')} {u_.get('errors', '')}"))
                    cell["users_warm"] = w_ = self.users_warm(base, a.users)
                    self.log(f"{a.users} users @8K warm decode: " + (f"{w_['agg_decode_tok_s']} tok/s over {w_['overlap_s']} s overlap"
                                                                    if "agg_decode_tok_s" in w_ else f"FAILED {w_.get('error')}"))
                if full and ((label, tok) == bands[-1] or getattr(a, "passkey_all", False)):
                    cell["passkey"] = self.passkey((self.cur_prompt if a.chain else prompt) + QUESTION)
                    pk = cell["passkey"]
                    self.log(f"passkey @{label} ({pk['api']}): {passkey_word(pk)}" + (f" [{pk['note']}]" if pk.get("note") else ""))
            except Exception as e:
                cell["error"] = str(e)
                self.log(f"{label}: ERROR {e}")
            out["bands"][label] = cell
        out["cache"] = ("?" if not cache_hits else "prefix" if all(cache_hits) else "none" if not any(cache_hits) else "partial")
        out["corpus_passes"] = self.hay.passes
        out["corpus_chars"] = self.hay._total
        return out

    def run(self) -> dict:
        a = self.a
        kinds = [k for k in a.text.split(",") if k]
        bands = make_bands(a.max_ctx, a.bands, passkey_reserve(a))
        out = self._pass("prose", bands, True) if "prose" in kinds else {"bands": {}, "cache": "?"}
        b8 = ((out.get("bands") or {}).get("8K") or {}).get("prefill")
        if a.bands and b8 and bands and bands[0][0] == "8K":
            out["prefill_cold_8K"] = b8                                  # the first (salted) band is the cold prefill: same JSON field as the full run
        elif not a.no_cold and not self.over_budget() and any(l == "8K" for l, _ in bands):
            try:
                p = f"[cold {uuid.uuid4().hex}]\n" + (self.band_prompts.get("8K") or self.prompt_for(8192))
                out["prefill_cold_8K"] = prefill_stats(self.c.stream(p, 1, ignore_eos=False), cold=True)
                self.log(f"cold 8K prefill: {out['prefill_cold_8K']['tok_s']} tok/s" + (f" ERROR {out['prefill_cold_8K']['error']}"
                                                                                       if out["prefill_cold_8K"].get("error") else ""))
            except Exception as e:
                out["prefill_cold_8K"] = {"error": str(e)}
        if a.prefill_rand and not self.over_budget():
            out["prefill_rand_8K"] = self.prefill_rand(8192)
        if a.arm or a.spec_arm:
            out["arms"] = self.arms(bands)
        if not a.no_spec_cell and not self.over_budget():
            out["spec_cell"] = self.spec_cell(bands)
        out["pf_cold"] = pf_cold_verdict(out, a)                      # a --bands cold pf cell: cached_tokens must be 0 per band, else INVALID
        out["wall_s"] = round(time.perf_counter() - self.t_start, 1)
        if "code" in kinds:
            want = set(a.code_bands.split(","))
            cb = [(l, t) for l, t in bands if l in want]
            if cb and not self.over_budget():
                out["code"] = self._pass("code", cb, False)
        out["wall_s"] = round(time.perf_counter() - self.t_start, 1)
        return out

    # ---- decode A/B on the cached prefixes: flags flipped per request through the admin route, ABBA order
    def arms(self, bands) -> dict:
        arms = {"base": {}}
        if self.a.spec_arm:
            arms["spec_off"] = {"KYOJIN_SPEC": "0"}
            if not self.a.arm_band:
                bands = [(l, t) for l, t in bands if l == "8K"] or bands[:1]       # one band is enough to show the spec gain
        if self.a.arm_band:
            bands = [(l, t) for l, t in bands if l in set(self.a.arm_band.split(","))]
        for spec in self.a.arm:
            name, _, kv = spec.partition("=")
            arms[name] = dict(p.split("=", 1) for p in kv.split(",") if "=" in p)
        before = {}
        try:
            before = self.c.flags()
            before = before.get("flags", before) if isinstance(before, dict) else {}
        except Exception as e:
            return {"error": str(e)}
        names = list(arms)
        order = []
        for rep in range(self.a.reps):
            seq = names if rep % 2 == 0 else names[::-1]
            order += seq
        res = {n: {l: [] for l, _ in bands} for n in names}
        all_keys = set().union(*[set(v) for v in arms.values()])
        try:
            for n in order:
                self._apply(arms[n], before, restore_all=all_keys)       # every other arm's flags go back to their pre-run value
                for label, tok in bands:
                    if self.over_budget():
                        break
                    prompt = self.band_prompts.get(label) or self.prompt_for(tok)
                    if self.a.prefill_arm and label == "8K":
                        p = f"[cold {uuid.uuid4().hex}]\n" + prompt
                        res[n].setdefault("prefill_cold_8K", []).append(prefill_stats(self.c.stream(p, 1, ignore_eos=False), cold=True))
                    res[n][label].append(self.decode(prompt))
        except RuntimeError as e:                                      # the server refused an arm (409: needs a restart): no arm numbers rather than
            return {"error": str(e)}                                   # the old value's numbers filed under the arm
        finally:
            self._apply({}, before, restore_all=all_keys)
        summary = {}
        for n in names:
            summary[n] = {"flags": arms[n]}
            for label, _ in bands:
                runs = res[n][label]
                if not runs:
                    continue
                meds = [r["ms_med"] for r in runs if r.get("ms_med")]
                base_txt = res["base"][label][0]["text"] if res["base"][label] else ""
                summary[n][label] = {"reps": len(runs), "ms_med_mean": round(statistics.mean(meds), 3) if meds else None,
                                     "ms_med_spread": round(max(meds) - min(meds), 3) if len(meds) > 1 else 0.0,
                                     "tok_s_mean": round(1e3 / statistics.mean(meds), 2) if meds else None,
                                     "match_vs_base": match_stats(runs[0]["text"], base_txt)}
                taus = [r["spec"]["tau"] for r in runs if (r.get("spec") or {}).get("tau") is not None]
                if taus:
                    summary[n][label]["tau_mean"] = round(statistics.mean(taus), 3)
            if "prefill_cold_8K" in res[n]:
                ts = [r["tok_s"] for r in res[n]["prefill_cold_8K"] if r.get("tok_s")]
                summary[n]["prefill_cold_8K_tok_s_mean"] = round(statistics.mean(ts), 1) if ts else None
        summary["reps_note"] = f"{self.a.reps} reps per arm; <12 reps = SCAN, not a ship/kill decision"
        return summary

    def _apply(self, want: dict, before: dict, restore_all=None):
        keys = set(want) | (restore_all or set())
        s = {k: v for k, v in want.items()}
        u = []
        for k in keys:
            if k not in want:
                if k in before:
                    s[k] = str(before[k])
                else:
                    u.append(k)
        self.c.flags(set_=s, unset=u)


# ----------------------------------------------------------------------------------------------------------------------
def fmt(x, nd=2):
    return "?" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def matrix_rows(rep: dict) -> list:
    """MATRIX.md rows (Model | Machine | Metric | Core | Old best | Ratio | Gate | Source)."""
    m, mc, eng = rep.get("model_label") or rep.get("model"), rep.get("machine") or "?", rep.get("engine", "core")
    src = f"matrix_bench {rep.get('date', '')[:16]} {rep.get('pack_info') or ''} {rep.get('tag') or ''} {identity_line(rep)}".replace("  ", " ").strip()
    b = rep.get("bands", {})

    miss = identity_missing(rep) if eng == "core" else []

    def row(metric, val, extra=""):
        if miss:
            val, extra = "INVALID", f"(engine identity: {', '.join(miss)}; a core number must come from a kyojin_core server that reports it)"
        core, old = (val, "?") if eng == "core" else ("?", val)
        return f"| {m} | {mc} | {metric} | {core} | {old} | ? | - | {src} {extra}".rstrip() + " |"
    rows = []
    def dec(d):
        return "INVALID" if d.get("invalid") else (fmt(d.get("tok_s")) + ("~" if d.get("approx") else ""))
    labels = [l for l in b if "decode" in b[l]]
    if labels:
        rows.append(row("decode @" + " / ".join(labels) + " (HTTP, prose, median)",
                        " / ".join(dec(b[l]["decode"]) for l in labels),
                        f"(p90 ms {' / '.join(fmt(b[l]['decode'].get('ms_p90'), 1) for l in labels)})"))
    sl = [l for l in labels if (b[l]["decode"].get("spec") or {}).get("draft_n") is not None]
    if sl:
        def acc(l):
            sp = b[l]["decode"]["spec"]
            return f"{sp.get('draft_acc')}/{sp.get('draft_n')} ({fmt((sp.get('accept_rate') or 0) * 100, 0)}%) tau {fmt(sp.get('tau'), 2)}"
        rows.append(row("spec accepted/proposed, tau @" + " / ".join(sl), " ; ".join(acc(l) for l in sl)))
    for kind, cells in (rep.get("spec_cell") or {}).items():
        ls = [l for l, d in cells.items() if d.get("tok_s") is not None or d.get("invalid")]
        if ls:
            def one(d):
                sp = d.get("spec") or {}
                acc = f"{sp.get('draft_acc')}/{sp.get('draft_n')}" if sp.get("draft_n") is not None else "no spec counters"
                pk = d.get("passkey")
                if isinstance(pk, dict) and passkey_aborted(pk):
                    acc += ", passkey ABORTED"
                return f"{dec(d)} ({acc}, tau {fmt(sp.get('tau'), 2)})"
            rows.append(row(f"SPEC cell, chat {kind}, T=0, {rep.get('spec_tokens', 128)} tok: decode @" + " / ".join(ls) + " (tok/s, accepted/proposed, tau)",
                            " ; ".join(one(cells[l]) for l in ls)))
    cb = (rep.get("code") or {}).get("bands", {})
    cl = [l for l in cb if "decode" in cb[l]]
    if cl:
        rows.append(row("decode @" + " / ".join(cl) + " (code text, median)", " / ".join(dec(cb[l]["decode"]) for l in cl)))
    cold = rep.get("prefill_cold_8K")
    if cold and cold.get("tok_s"):
        rows.append(row("prefill @8K (cold)", fmt(cold["tok_s"], 0)))
    pl = [l for l in b if (b[l].get("prefill") or {}).get("tok_s")]
    if pl:
        rows.append(row("prefill per band (new tokens only, cache: %s)" % rep.get("cache"),
                        " / ".join(f"{l} {fmt(b[l]['prefill']['tok_s'], 0)}" for l in pl)))
    pc = rep.get("pf_cold") or {}
    if pc.get("verdict") == "INVALID":
        rows.append(row("prefill per band (cold)", "INVALID", f"(cached tokens in band(s) {', '.join(l for l, v in pc['bands'].items() if v['verdict'] == 'INVALID')})"))
    uw, u = (b.get("8K") or {}).get("users_warm"), (b.get("8K") or {}).get("users")
    if uw and uw.get("agg_decode_tok_s"):
        rows.append(row("decode agg %d users @8K (warm prefix, overlap window)" % uw["users"], fmt(uw["agg_decode_tok_s"])))
    elif uw:
        rows.append(row("decode agg %d users @8K (warm prefix, overlap window)" % uw["users"], "INVALID", f"({uw.get('error')})"))
    if u and u.get("agg_wall_tok_s"):
        rows.append(row("%d users @8K wall (tokens / first send to last token, prefill included)" % u["users"], fmt(u["agg_wall_tok_s"]),
                        f"(ttft s {' / '.join(fmt(x, 1) for x in u.get('ttft_s', []))})"))
    top = list(b)[-1] if b else None
    pk = (b.get(top) or {}).get("passkey") if top else None
    if pk:
        d = b[top].get("decode", {})
        rows.append(row(f"max ctx {top}: decode tok/s, passkey", f"{dec(d)}, {passkey_word(pk, 'correct')} ({pk.get('api', 'raw')})"))
    pks = [(k, v["passkey"]) for k, v in b.items() if isinstance(v, dict) and v.get("passkey")]
    if len(pks) > 1:
        rows.append(row("passkey per band (quality gate)", " / ".join(f"{k} {passkey_word(pk)}" for k, pk in pks)))
    return rows


def render(rep: dict) -> str:
    lines = [f"# matrix_bench {rep.get('model')} @ {rep.get('base_url_host')} cache={rep.get('cache')} wall={rep.get('wall_s')}s", ""]
    lines += matrix_rows(rep)
    arms = rep.get("arms")
    if isinstance(arms, dict) and "base" in arms:
        lines += ["", "decode A/B (mean of per-rep median ms/token; match = greedy text vs base arm):"]
        for n, v in arms.items():
            if not isinstance(v, dict) or "flags" not in v:
                continue
            cells = [f"{l} {c['ms_med_mean']} ms (+-{c['ms_med_spread']}) match {c['match_vs_base']['frac']}"
                     for l, c in v.items() if isinstance(c, dict) and "ms_med_mean" in c]
            lines.append(f"- {n} {v['flags']}: " + "; ".join(cells))
        lines.append(f"- {arms.get('reps_note', '')}")
    return "\n".join(lines)


def check_port(base_url: str, extra_deny=()):
    port = urllib.parse.urlparse(base_url).port
    if port in DENY_PORTS or port in set(extra_deny):
        raise SystemExit(f"refused: port {port} is a family lane / reserved port, never benchmarked here")


def cmd_run(a) -> int:
    check_port(a.base_url, a.deny_port)
    c = Client(a.base_url, a.model, api=a.api, api_key=os.environ.get(a.api_key_env, "") if a.api_key_env else "")
    if a.chat_template_kwargs:
        c.chat_kwargs = json.loads(a.chat_template_kwargs)
    os.makedirs(a.out, exist_ok=True)
    b = Bench(c, a)
    idn = identity_of(c.health())
    print(f"server identity: {identity_line({'engine': a.engine, 'engine_tree': a.engine_tree, 'identity': idn})}")
    rep = b.run()
    rep["identity"] = idn
    cd = (c.health() or {}).get("chat_defaults")                    # the server's resolved reasoning default: a bench with another default is another prompt
    if isinstance(cd, dict):
        rep.setdefault("server_env", {})["KYOJIN_DEFAULT_REASONING_EFFORT"] = f"{cd.get('reasoning_effort')} ({cd.get('source')})"
    if a.engine == "core" and identity_missing(rep):
        print(f"WARNING: engine identity: {', '.join(identity_missing(rep))}: every core cell is INVALID (old server, or not a core server: use --engine old --engine-tree PATH)", file=sys.stderr)
    u = urllib.parse.urlparse(a.base_url)
    rep.update(schema=SCHEMA, date=dt.datetime.now().isoformat(timespec="seconds"), model=a.model, model_label=a.model_label,
               machine=a.machine, engine=a.engine, pack_info=a.pack_info, tag=a.tag, engine_tree=a.engine_tree, base_url_host=f"{u.hostname}:{u.port}",
               max_ctx=a.max_ctx, api=a.api, decode_tokens=DECODE_TOKENS, spec_tokens=a.spec_tokens)
    if a.ref:
        ref = json.load(open(a.ref))
        rep["match_vs_ref"] = {l: match_stats(v["decode"]["text"], ref["bands"][l]["decode"]["text"])
                               for l, v in rep["bands"].items() if "decode" in v and "decode" in (ref.get("bands", {}).get(l) or {})}
    path = os.path.join(a.out, "matrix_bench.json")
    json.dump(rep, open(path, "w"), indent=1)
    print(render(rep))
    print(f"\njson: {path}")
    return 0


# ----------------------------------------------------------------------------------------------------------------------
# curves: one server, one load: users 1..10 at 2K, context 2K..128K, device memory after every cell
CURVE_USERS, CURVE_CTX = "1,2,4,8,10", "2048,18432,65536,131072"
FLAT = 0.90                                            # a ratio under this is named NOT FLAT
TURN_TOKENS, CTX_DECODE = 500, 128
GIB = 2.0 ** 30
ASK = {"prose": "\n\nWrite a long, detailed commentary on the passage above: the people in it, what it argues, and how it could go on. At least 400 words.",
       "code": "\n```\n\nRewrite the code above with type hints and docstrings, then write unit tests for every function."}
MEM_COLS = ("held", "weights", "kv", "drafter", "vision", "graphs", "snapshots", "other", "cache", "runtime", "rest")
PACK_SAMPLING = {"seed": 0}                            # no sampling key: the server's defaults, the pack's


def device_used(device: str) -> int | None:
    """bytes in use on the card as its driver says, outside the server (None on MLX or when the driver says nothing)"""
    if device == "mlx":
        return None
    try:
        card = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", card],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return int(out.stdout.split()[0]) << 20
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    used = []
    for d in glob.glob("/sys/class/drm/card*/device"):               # amdgpu: an APU's device memory is GTT + its VRAM carve-out
        try:
            used.append(sum(int(open(os.path.join(d, f"mem_info_{k}_used")).read()) for k in ("gtt", "vram")))
        except (OSError, ValueError):
            pass
    return max(used) if used else None


def user_window(rs: list) -> dict:
    """tok/s in the window where every request of rs decodes (tokens of an arrival = its share of the text)"""
    import agentic_sessions_bench as ASB
    a, b = max(r["t0_abs"] + r["t"][0] for r in rs), min(r["t0_abs"] + r["t"][-1] for r in rs)
    if b - a < 0.25:
        return {"window_s": round(max(0.0, b - a), 3), "total": None, "per_user": None, "note": "the users never all decode together"}
    toks = sum(ASB.tokens_in({"usage": {"completion_tokens": r["completion_tokens"]},
                              "times": [(r["t0_abs"] + t, len(p)) for t, p in zip(r["t"], r["pieces"])]}, [(a, b, 0)]) for r in rs)
    return {"window_s": round(b - a, 3), "total": round(toks / (b - a), 1), "per_user": round(toks / (b - a) / len(rs), 1)}


def alone_rate(r: dict) -> float | None:
    t = r["t"]
    return round((r["completion_tokens"] - 1) / (t[-1] - t[0]), 1) if len(t) > 1 and t[-1] > t[0] else None


class Curves:
    def __init__(self, a, log=print):
        self.a, self.log = a, log
        self.users = [int(x) for x in a.users.split(",") if x]
        levels = [int(x) for x in a.ctx.split(",") if x]
        if a.max_ctx:
            levels += [x for x in (262144, 524288, 1048576) if x < a.max_ctx] + [a.max_ctx]
        self.levels = sorted(set(levels))
        self.text = {k: Haystack(seed=0, kind=k, include_passkey=False) for k in ("prose", "code")}
        self.long = Haystack(seed=5, kind="prose", include_passkey=False)
        self.cpt = {"prose": 4.0, "code": 3.2}
        self.p = self.c = None
        self.restarts, self.t0 = 0, time.time()
        os.makedirs(a.out, exist_ok=True)
        self.out = os.path.join(a.out, "curves.json")
        self.rep = {"schema": "curves/1", "pack": a.pack, "label": a.label or os.path.basename(os.path.normpath(a.pack or a.base_url)),
                    "device": a.device, "date": dt.datetime.now().isoformat(timespec="seconds"), "parts": a.parts, "users": {}, "greedy": {}, "ctx": {}, "errors": []}

    def save(self):
        self.rep["wall_s"] = round(time.time() - self.t0, 1)
        with open(self.out + ".tmp", "w") as f:
            json.dump(self.rep, f, indent=1)
        os.replace(self.out + ".tmp", self.out)

    # ---- the server
    def start(self):
        import serve_timeline as ST
        a = self.a
        if a.base_url:
            url = a.base_url.rstrip("/").removesuffix("/v1")
        else:
            if "idle_bytes" not in self.rep:
                self.rep["idle_bytes"] = device_used(a.device)
            port, log = ST.free_port(), os.path.join(a.out, f"server{self.restarts or ''}.log")
            env = {**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}
            argv = [sys.executable, "-u", "-m", "kyojin_core.server", "--device", a.device, "--model", a.pack, "--model-id", "m", "--port", str(port),
                    "--native-only", "-c", str(self.levels[-1] + 2048), "--slots", str(max(self.users)), *a.serve_arg]
            self.p, url = self.spawn(argv, env, log), f"http://127.0.0.1:{port}"
            h = ST.wait_ready(self.p, url, log, a.load_timeout)
            self.rep["server"] = {k: h.get(k) for k in ("engine", "engine_sha", "sha", "engine_backend", "native", "up_s", "slots", "ctx_plan", "kv_format")}
            self.rep["server"]["args"] = argv[argv.index("--native-only"):]
        self.url = url
        self.c = Client(url + "/v1", "m", api="chat", timeout=a.timeout)
        m = self.get("/v1/models")["data"][0]
        self.c.model, self.ctx = m["id"], int(m.get("max_model_len") or self.levels[-1])
        self.rep.setdefault("server", {})["max_model_len"] = self.ctx

    def spawn(self, argv: list, env: dict, log: str):
        return subprocess.Popen(argv, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)

    def get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=120) as r:
            return json.load(r)

    def stop(self):
        if self.p is not None:
            import serve_timeline as ST
            ST.stop(self.p)
            self.p = None

    # ---- one cell
    def cell(self, where: dict, key: str, fn):
        """run one cell, keep its error instead of its numbers, then read the memory; a server that died is started again (once)"""
        if self.a.budget_s and time.time() - self.t0 > self.a.budget_s:
            where[key] = {"error": "not run: over --budget-s"}
            return self.save()
        t = time.time()
        try:
            out = fn()
        except Exception as e:                                        # noqa: BLE001  a failed cell is a result
            out = {"error": f"{type(e).__name__}: {e}"[:600]}
        out["cell_s"] = round(time.time() - t, 1)
        where[key] = out
        try:
            out["memory"] = self.memory()
        except Exception as e:                                        # noqa: BLE001
            out["memory_error"] = f"{type(e).__name__}: {e}"[:300]
        self.log(f"[curves] {key}: " + json.dumps({k: v for k, v in out.items() if k not in ("memory", "requests", "stats")}))
        self.save()
        if self.p is not None and self.p.poll() is not None:
            self.rep["errors"].append(f"the server stopped in cell {key} (exit {self.p.returncode})")
            self.restarts += 1
            if self.restarts > 1:
                raise SystemExit("curves: the server stopped twice")
            self.start()

    def memory(self) -> dict:
        s = self.get("/v1/stats?memory=1")
        m = dict(s.get("memory") or {})
        m["other"] = m.pop("engine_other", 0) + m.pop("module_caches", 0)
        m["pc_snapshot_bytes"] = s.get("pc_snapshot_bytes")
        active, cache = m.get("active", 0), m.get("cache", 0)
        used, idle = device_used(self.a.device), self.rep.get("idle_bytes")
        m["held"] = used - idle if used is not None and idle is not None else m.get("device_used", active + cache)
        m["runtime"] = max(0, m["held"] - active - cache)                # outside the allocator: driver context, BLAS and compiler workspaces
        return m

    def telemetry(self) -> dict:
        return self.get("/v1/stats").get("telemetry") or {}

    def prompt(self, kind: str, tag: str, tokens: int) -> str:
        body = self.text[kind].take(tokens * self.cpt[kind])
        head = f"Document {tag}.\n\n" + ("```python\n" if kind == "code" else "")
        return head + body.rstrip() + ASK[kind]

    def wave(self, prompts: list, tokens: int, sampling: dict, together: bool = True) -> list:
        res, gate = [None] * len(prompts), threading.Barrier(len(prompts) if together else 1)

        def one(i):
            gate.wait()
            try:
                res[i] = self.c.stream(prompts[i], tokens, sampling={**sampling, "seed": i})
            except Exception as e:                                    # noqa: BLE001
                res[i] = e
        ts = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
        for t in ts:
            t.start()
            if not together:
                t.join()
        for t in ts:
            t.join()
        bad = [e for e in res if isinstance(e, Exception)]
        if bad:
            raise RuntimeError(f"{len(bad)} of {len(res)} requests failed: {bad[0]}")
        if any(not r["t"] for r in res):
            raise RuntimeError("a request gave no token")
        return res

    def user_cell(self, n: int) -> dict:
        kinds = ["prose", "code"] if n == 1 else [("prose", "code")[i % 2] for i in range(n)]      # 1 user: one of each, one after the other
        prompts = [self.prompt(k, f"{n}-{i}", self.a.user_ctx) for i, k in enumerate(kinds)]
        t0 = self.telemetry()
        rs = self.wave(prompts, self.a.tokens, PACK_SAMPLING, together=n > 1)
        t1 = self.telemetry()
        d = {k: int(t1.get(k) or 0) - int(t0.get(k) or 0) for k in ("spec_steps", "plain_steps", "spec_drafted", "spec_accepted")}
        if n == 1:
            span = sum(r["t"][-1] - r["t"][0] for r in rs)
            out = {"total": round(sum(r["completion_tokens"] - 1 for r in rs) / span, 1) if span > 0 else None, "by_kind": {k: alone_rate(r) for k, r in zip(kinds, rs)}}
            out["per_user"] = out["total"]
        else:
            out = user_window(rs)
        gates = t1.get("gate_prices") or {}
        out.update(rounds_plain=d["plain_steps"], rounds_drafted=d["spec_steps"],
                   drafts_per_round=round(d["spec_drafted"] / d["spec_steps"], 2) if d["spec_steps"] else 0.0,
                   accepted=round(d["spec_accepted"] / d["spec_drafted"], 3) if d["spec_drafted"] else None,
                   gate=(gates.get(str(n)) or {}).get("state"), gate_prices=gates,
                   prompt_tokens=[r["prompt_tokens"] for r in rs], cached_tokens=sum(r["cached_tokens"] or 0 for r in rs),
                   ttft_max_s=round(max(r["t"][0] for r in rs), 3), tokens=sum(r["completion_tokens"] or 0 for r in rs))
        return out

    def greedy_cell(self, kind: str) -> dict:
        r = self.wave([self.prompt(kind, f"greedy-{kind}", self.a.user_ctx)], self.a.tokens, {"temperature": 0})[0]
        sp = r["spec"] or {}
        return {"tok_s": alone_rate(r), "drafted": sp.get("draft_n"), "accepted_tokens": sp.get("draft_acc"), "tokens": r["completion_tokens"]}

    def ctx_cell(self, level: int) -> dict:
        target = min(level, self.ctx - 1200)
        grow = max(200, int((target - self.ctx_tokens) * self.ctx_cpt))
        self.ctx_prompt += self.long.take(grow)
        r = self.c.stream(self.ctx_prompt, CTX_DECODE, api="completions", sampling=PACK_SAMPLING)
        pt, cached, ttft = r["prompt_tokens"], r["cached_tokens"] or 0, r["t"][0]
        sp = r["spec"] or {}
        out = {"level": level, "prompt_tokens": pt, "cached_tokens": cached, "new_tokens": pt - cached, "ttft_s": round(ttft, 3),
               "prompt_tok_s": round((pt - cached) / ttft, 1), "decode_tok_s": alone_rate(r), "drafted": sp.get("draft_n"), "accepted_tokens": sp.get("draft_acc")}
        self.ctx_cpt = len(self.ctx_prompt) / max(1, pt)
        self.ctx_prompt += r["text"] + self.long.take(TURN_TOKENS * self.ctx_cpt)        # the next turn: what was said, then ~500 new tokens
        n = self.c.stream(self.ctx_prompt, 1, api="completions", sampling=PACK_SAMPLING)
        self.ctx_prompt += n["text"]
        self.ctx_tokens = n["prompt_tokens"] + 1
        out.update(turn_ttft_s=round(n["t"][0], 3) if n["t"] else round(n["t_end"], 3), turn_prompt_tokens=n["prompt_tokens"], turn_cached_tokens=n["cached_tokens"] or 0)
        return out

    def run(self):
        a = self.a
        self.start()
        files = [f for p in ("*.safetensors", "*.gguf") for f in glob.glob(os.path.join(a.pack or "", p))] if a.pack else []
        self.rep["pack_files_bytes"] = sum(os.path.getsize(f) for f in files)
        for k in ("prose", "code"):                                    # first calls pay the start of the server; chars per token of each kind
            doc = self.text[k].take(2000)
            r = self.c.stream(doc, 8, api="completions", sampling=PACK_SAMPLING)
            self.cpt[k] = len(doc) / max(1, r["prompt_tokens"])
        try:
            self.wave([self.prompt(("prose", "code")[i % 2], f"warm-{i}", 200) for i in range(max(self.users))], 16, PACK_SAMPLING)
        except Exception as e:                                         # noqa: BLE001
            self.rep["errors"].append(f"warm wave: {e}"[:600])
        self.log(f"[curves] server up, warm after {time.time() - self.t0:.0f} s: {json.dumps(self.rep.get('server'))}")
        self.cell(self.rep, "start", lambda: {})
        if "users" in a.parts:
            for n in self.users:
                self.cell(self.rep["users"], str(n), lambda n=n: self.user_cell(n))
            for k in ("code", "prose"):
                self.cell(self.rep["greedy"], k, lambda k=k: self.greedy_cell(k))
        if "ctx" in a.parts:
            self.ctx_prompt, self.ctx_tokens, self.ctx_cpt = "Document long.\n\n", 5, self.cpt["prose"]
            for level in self.levels:
                if level - 1200 > self.ctx and level != self.levels[0]:
                    self.rep["ctx"][str(level)] = {"error": f"not run: the server's context is {self.ctx}"}
                    self.save()
                    continue
                self.cell(self.rep["ctx"], str(level), lambda level=level: self.ctx_cell(level))


def flatness(rep: dict) -> list:
    """[(name, ratio or None, text)]: longest context / shortest, total tok/s of N users / of one"""
    out = []

    def add(name, hi, lo):
        r = round(hi / lo, 3) if hi and lo else None
        out.append((name, r, "no number" if r is None else f"{r:.2f}" + ("  NOT FLAT" if r < FLAT else "")))
    ctx = sorted(((int(k), v) for k, v in rep["ctx"].items() if "error" not in v))
    if len(ctx) > 1:
        (k0, v0), (k1, v1) = ctx[0], ctx[-1]
        add(f"decode {k1 // 1024}K / {k0 // 1024}K", v1.get("decode_tok_s"), v0.get("decode_tok_s"))
        add(f"prompt {k1 // 1024}K / {k0 // 1024}K", v1.get("prompt_tok_s"), v0.get("prompt_tok_s"))
    one = (rep["users"].get("1") or {}).get("total")
    for n, v in rep["users"].items():
        if n != "1":
            add(f"total {n} users / 1 user", v.get("total"), one)
    return out


def render_curves(rep: dict) -> str:
    g = lambda b: "-" if b is None else f"{b / GIB:.2f}"
    f = lambda x: "-" if x is None else str(x)
    srv = rep.get("server") or {}
    L = [f"== curves: {rep['label']} on {rep['device']}, {rep['date']}, engine={srv.get('engine')} {srv.get('engine_sha') or srv.get('sha')} "
         f"native={srv.get('native')}, load {srv.get('up_s')} s, run {rep.get('wall_s')} s, pack files {g(rep.get('pack_files_bytes'))} GiB"]
    if rep["users"]:
        L += ["", "users @2K, pack sampling | total tok/s | per user | window s | drafts/round | accepted | gate | rounds plain/drafted"]
        for n, v in rep["users"].items():
            L.append(f"{n:>5} | " + (f"FAILED {v['error']}" if "error" in v else " | ".join(f(v.get(k)) for k in ("total", "per_user", "window_s", "drafts_per_round", "accepted", "gate"))
                                     + f" | {v['rounds_plain']}/{v['rounds_drafted']}" + (f"  ({v['by_kind']})" if "by_kind" in v else "")))
        for k, v in rep["greedy"].items():
            L.append(f"1 user greedy, {k}: " + (f"FAILED {v['error']}" if "error" in v else f"{v['tok_s']} tok/s (drafted {v['drafted']}, accepted {v['accepted_tokens']})"))
    if rep["ctx"]:
        L += ["", "context | prompt tokens | new | prompt tok/s | decode tok/s | next turn TTFT s (new tokens) | drafted/accepted"]
        for k, v in rep["ctx"].items():
            L.append(f"{int(k) // 1024:>6}K | " + (f"FAILED {v['error']}" if "error" in v else
                     f"{v['prompt_tokens']} | {v['new_tokens']} | {v['prompt_tok_s']} | {v['decode_tok_s']} | {v['turn_ttft_s']} "
                     f"({v['turn_prompt_tokens'] - v['turn_cached_tokens']}) | {v['drafted']}/{v['accepted_tokens']}"))
    L += ["", "memory GiB after | " + " | ".join(MEM_COLS)]
    cells = [("start", rep.get("start") or {})] + [(f"{n} users", v) for n, v in rep["users"].items()] + [(f"greedy {k}", v) for k, v in rep["greedy"].items()] \
        + [(f"ctx {int(k) // 1024}K", v) for k, v in rep["ctx"].items()]
    for name, v in cells:
        if m := v.get("memory"):
            L.append(f"{name} | " + " | ".join(g(m.get(k)) for k in MEM_COLS))
    L += ["", "flatness: " + "; ".join(f"{n} = {t}" for n, _, t in flatness(rep))]
    L += [f"error: {e}" for e in rep["errors"]]
    return "\n".join(L)


def cmd_curves(a) -> int:
    if a.report:
        for p in a.report:
            print(render_curves(json.load(open(p))))
        return 0
    if not (a.out and (a.pack or a.base_url)):
        raise SystemExit("curves: PACK (or --base-url) and --out are needed")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    b = Curves(a)
    try:
        b.run()
    finally:
        b.stop()
        b.save()
        text = render_curves(b.rep)
        with open(os.path.join(a.out, "curves.txt"), "w") as f:
            f.write(text + "\n")
        print(text)
    return 0


def cmd_floor(a) -> int:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import matrix_bench_floor
    return matrix_bench_floor.cmd_floor(a)


def cmd_report(a) -> int:
    for p in a.files:
        print(render(json.load(open(p))))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="matrix_bench", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base-url", required=True, help="OpenAI-compatible root, e.g. http://127.0.0.1:8433/v1")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--bands", default="", help="fast gate: run only these bands (e.g. 8K): cold prefill + decode + pass key of that band, one request each, same JSON fields")
    r.add_argument("--pf-hit", action="store_true", help="pf-hit cell: band prompts continue the chain (a prefix cache hit is expected and recorded: "
                   "cached_tokens, hit_frac, tok_s = prompt_tokens / ttft). Default pf cells are COLD by construction: every band has its own "
                   "unique first line, cached_tokens must be 0 in the band JSON else pf_cold verdict INVALID")
    r.add_argument("--max-ctx", type=int, default=32768, help="routine 32768; the model's true max only nightly")
    r.add_argument("--api", choices=("completions", "chat"), default="completions",
                   help="completions = raw prompt, best prefix reuse; chat = the server's chat template (prefix reuse only if its template leaves the start unchanged)")
    r.add_argument("--no-chain", dest="chain", action="store_false",
                   help="default (chain): each band is ONE request whose prompt = previous prompt + the text the server generated + new lines, so every server (also ring / recurrent state, which cannot rewind) can reuse its kept session; --no-chain = separate prefill and decode requests on the same prompt (needs rewind)")
    r.add_argument("--text", default="prose,code", help="text kinds: prose = natural paragraphs (full chain), code = source code (decode/prefill bands only)")
    r.add_argument("--code-bands", default="1K,8K")
    r.add_argument("--corpus-dir", default="", help="dir with prose.txt / code.txt (default: the fixed corpus in the repo)")
    r.add_argument("--users", type=int, default=4)
    r.add_argument("--users-tokens", type=int, default=DECODE_TOKENS, help="tokens each user decodes; more tokens = longer overlap window")
    r.add_argument("--users-reps", type=int, default=1, help="reads of the multi-user wall (users) and warm (users_warm) cells: each read salts its user "
                   "suffix, the result is the median read with samples, spread (half-range / median) and unstable")
    r.add_argument("--budget-s", type=float, default=300.0, help="stop starting new bands after this many seconds")
    r.add_argument("--prefill-rand", action="store_true", help="add the cold random-word prompt prefill at 8K (JSON field prefill_rand_8K; scoreboard cell prefill_rand)")
    r.add_argument("--no-cold", action="store_true", help="skip the cold 8K prefill (cache bypassed by a unique first line)")
    r.add_argument("--arm", action="append", default=[], metavar="NAME=K=V[,K2=V2]", help="decode A/B arm (admin flags); 'base' is always arm 0")
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--decode-reps", type=int, default=None, help="override decode rep count (default: --reps; e.g. 5 for trimmed-3 spread)")
    r.add_argument("--adaptive-tol", type=float, default=0.01, help="stop after 2 decode reps if half-range spread <= this (0 disables; G4)")
    r.add_argument("--passkey-api", choices=("auto", "chat", "raw"), default="auto",
                   help="auto = the passkey question through the chat template (think-aware: the key must be in the answer), raw prompt only if the server has no chat path; raw = the old raw-completion check")
    r.add_argument("--no-spec-passkey", dest="spec_passkey", action="store_false", help="skip the pass-key question inside the spec cell (default: one per spec band, spec path on)")
    r.add_argument("--passkey-all", action="store_true", help="ask the passkey question at EVERY band (quality gate for each speed cell), not only the top band")
    r.add_argument("--passkey-tokens", type=int, default=1024, help="max tokens of the chat passkey reply (room for a think block)")
    r.add_argument("--no-spec-cell", action="store_true", help="skip the SPEC cell (chat-template prose / code requests, 128 tokens, with draft acceptance)")
    r.add_argument("--spec-bands", default="1K,8K,32K")
    r.add_argument("--spec-kinds", default="prose,code", help="SPEC cell text kinds (prose,code,chat); V1 published spec chat cells need chat")
    r.add_argument("--spec-tokens", type=int, default=128)
    r.add_argument("--spec-reps", type=int, default=3, help="SPEC cell reps per (kind, band), each on its own fixed document (seed 11 + rep): median tok/s + spread (the scoreboard grades the lower bound)")
    r.add_argument("--spec-prompt-prose", default="", help="instruction of the prose request of the SPEC cell (default: the printing-press essay ask)")
    r.add_argument("--chat-template-kwargs", default="", help='JSON object sent as chat_template_kwargs on every chat request (both arms), '
                   'e.g. \'{"effort_guidance": true}\' for V1 refs whose template always adds the effort guidance')
    r.add_argument("--chain-own-text", action="store_true", help="chain: carry the text the server generated into the next band's prompt (old "
                   "behaviour; prompts then differ between arms); default = fixed prompts (previous prompt + new corpus lines)")
    r.add_argument("--prompt-salt", default="s0", help="salt of the cold-gate line and the decode-rep lines: fixed (default s0) = byte-identical band "
                   "prompts on every leg and arm; 'random' = the old pid/time nonce")
    r.add_argument("--spec-cpt", type=float, default=3.5, help="chars per token used to size the SPEC cell documents (fixed, so both arms send "
                   "byte-identical requests; <= 0 = the server's own calibration, the pre-12-10 behaviour)")
    r.add_argument("--spec-prompt-code", default="", help="instruction of the code request of the SPEC cell (default: an LRU cache module)")
    r.add_argument("--spec-arm", action="store_true", help="add the arm spec_off=KYOJIN_SPEC=0 (decode with speculation off, same prompts) at the 8K band: shows the spec gain")
    r.add_argument("--arm-band", default="", help="comma list of band labels the arms re-run (default: all; 8K with --spec-arm)")
    r.add_argument("--prefill-arm", action="store_true", help="also re-run the cold 8K prefill for every arm rep")
    r.add_argument("--ref", help="earlier matrix_bench.json: greedy text match per band")
    r.add_argument("--machine", default="?")
    r.add_argument("--model-label", default=None)
    r.add_argument("--engine-tree", default="", help="old engine: the tree / script that serves it, written in the row as engine=old <tree>")
    r.add_argument("--engine", choices=("core", "old"), default="core", help="which MATRIX column the numbers fill")
    r.add_argument("--pack-info", default="")
    r.add_argument("--tag", default="")
    r.add_argument("--api-key-env", default="")
    r.add_argument("--deny-port", type=int, action="append", default=[])
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("curves", help="start the server, then users x context x device memory in one load")
    c.add_argument("pack", nargs="?", default="")
    c.add_argument("--device", default="cuda", choices=("cuda", "mlx"))
    c.add_argument("--out", default="")
    c.add_argument("--label", default="")
    c.add_argument("--users", default=CURVE_USERS)
    c.add_argument("--ctx", default=CURVE_CTX, help="context levels in tokens")
    c.add_argument("--max-ctx", type=int, default=0, help="more levels, up to this one")
    c.add_argument("--user-ctx", type=int, default=2048)
    c.add_argument("--tokens", type=int, default=256)
    c.add_argument("--parts", default="users,ctx", help="split a model that cannot do both in one load")
    c.add_argument("--serve-arg", action="append", default=[], help="one more argument of the server (repeat it)")
    c.add_argument("--budget-s", type=float, default=0.0, help="start no new cell after this many seconds")
    c.add_argument("--timeout", type=float, default=240.0, help="of one request")
    c.add_argument("--load-timeout", type=float, default=300.0)
    c.add_argument("--base-url", default="", help="a server that runs already (tests); none is started")
    c.add_argument("--report", nargs="+", help="print the table of saved curves.json files")
    c.set_defaults(fn=cmd_curves)
    f = sub.add_parser("floor", help="the published figures: three fresh servers, the worst of each cell (tools/matrix_bench_floor.py)")
    f.add_argument("pack", nargs="?", default="")
    f.add_argument("--device", default="cuda", choices=("cuda", "mlx"))
    f.add_argument("--out", default="")
    f.add_argument("--label", default="")
    f.add_argument("--cells", default="", help="only these cells (comma list of u1,u4,u10,r18,img,c64,c128); the three servers stay")
    f.add_argument("--time-budget", type=float, default=0.0, help="seconds: the first server starts no new cell past a third of it, the others run the same cells")
    f.add_argument("--dirty-ok", action="store_true", help="run on a modified tree; the report says so and nothing is publishable")
    f.add_argument("--tokens", type=int, default=256, help="longest timed reply")
    f.add_argument("--serve-arg", action="append", default=[], help="one more argument of the server: the report names it, nothing is publishable")
    f.add_argument("--timeout", type=float, default=900.0, help="of one request")
    f.add_argument("--load-timeout", type=float, default=600.0)
    f.add_argument("--base-url", default="", help="a server that runs already (tests); none is started")
    f.add_argument("--server", type=int, default=0, choices=(0, 1, 2, 3), help="one claim of the card: run only this server's cells into --out and leave")
    f.add_argument("--report", nargs="+", metavar="DIR", help="join the claims of DIR, judge them, write floor.json + floor.md")
    f.set_defaults(fn=cmd_floor)
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
