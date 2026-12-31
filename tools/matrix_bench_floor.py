# SPDX-License-Identifier: MIT
"""`matrix_bench.py floor`: the figures we publish, the LOWEST a user can get.

Three fresh servers (server defaults, vision loaded, 10 slots, 133120 context, the pack's sampling), the cells in another order on each.
One CLAIM of the card is one server: `floor PACK --server K --out DIR` (K = 1..3, `--cells` splits a server over two claims), then
`floor --report DIR` joins the claims and judges. A claim that did not end (cut by the lock) is listed and not used; run it again.
Per cell the worst of the three is kept: tokens/s of the slowest user (tokens, never messages), longest first-token time, longest pause
between two pieces of text, lowest prompt tok/s; the median is shown beside it. Every cell carries its own quality checks: one failed
check and the cell prints no speed. Client and server start are those of `curves`. The texts are frozen in matrix_bench_corpus.

A cell is void when something ELSE used the machine. A CPU clock the system lowered under our own load is what a user can get: the
cell stays in the floor, with its clock written. On a Mac the server runs as a launchd job (launchd_job), as one started from a Terminal.
"""
from __future__ import annotations

import base64
import copy
import datetime as dt
import glob
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agentic_sessions_bench as ASB          # noqa: E402  tool list, tool-call / French checks, the test image
import launchd_job                            # noqa: E402
import mac_clock                              # noqa: E402
import matrix_bench as mb                     # noqa: E402

SCHEMA = "floor/1"
SERVERS, SLOTS, SERVER_CTX = 3, 10, 133120
CELLS = ("u1", "u4", "u10", "r18", "img", "c64", "c128")          # also the priority: --time-budget drops from the end
NAMES = {"u1": "1 user, 2K prompt", "u4": "4 users at once, 2K", "u10": "10 users at once, 2K", "r18": "4 users, 18K, already writing when another long prompt arrives",
         "r18t": "4 users, 18K, turn sent while another long prompt is being read", "img": "1 image", "c64": "1 user, 64K (cold, then next turn)", "c128": "1 user, 128K (cold, then next turn)"}
TEXTS = ("code", "novel", "agent", "chat_fr")                     # one for each user, in turn
FILES = {"code": ("floor_code.txt",), "novel": ("prose.txt", "prose_more.txt"), "agent": ("floor_agent.txt",), "chat_fr": ("floor_chat_fr.txt",)}
CHECKS = 8                                     # quality checks of a cell (one per user when there are more users)
SPREAD_MAX = 0.15                              # (highest - lowest) / median over the three servers
TIME_JITTER_S = 0.2                            # two first-token times closer than this are not a spread
MIN_TOKENS = 32                                # a shorter timed reply gives no rate
TURN_TOKENS, CHECK_TOKENS = 500, 2048
READER_CTX, BESIDE_MIN_S = 32768, 2.0
CTX_MARGIN = 2048                              # a 64K / 128K prompt stays this far under its name: reply, next turn and checks fit behind it
BUSY_CPU_PCT, BUSY_GPU_PCT, CLOCK_LOW = 100.0, 10.0, 0.8
REST_MAX_S, REST_QUIET = 60.0, 2              # before a Mac cell: wait this long at most for this many quiet samples in a row
LOCK_MARKS = ("KYOJIN_FAST_AB_LOCKED",)      # set by the lock on every job it runs: not a setting of the server

SYSTEM = "You are an assistant with tools. Call a tool only when the user asks for one; otherwise answer in text."
SYSTEM_FR = "Tu es un assistant avec des outils. N'appelle un outil que si on te le demande ; sinon réponds en texte, toujours en français."
ASK = {"code": "Explain what each function above does, then rewrite them with type hints and unit tests. At least 400 words.",
       "novel": "Write a long, detailed commentary on the passage above: the people, what it argues, how it could go on. At least 400 words.",
       "agent": "Now write a detailed report on what you read: what each part does and what you would change. At least 400 words. No more tools.",
       "chat_fr": "Raconte en détail, en français, ce qui se passe dans ces extraits et ce que tu en penses. Au moins 400 mots."}
MORE = {"code": "Here is more code.\n```python\n{}\n```\nSay in detail how it relates to what came before. At least 300 words.",
        "novel": "The text goes on:\n\n{}\n\nContinue your commentary in detail. At least 300 words.",
        "agent": "One more file was read:\n\n{}\n\nAdd it to your report in detail. At least 300 words.",
        "chat_fr": "Voici la suite :\n\n{}\n\nContinue ton récit et ton avis, en français. Au moins 300 mots."}
ACKS = ("Bien noté, envoie la suite.", "C'est lu. La suite ?", "Je vois où l'on en est, continue.", "D'accord, je garde cela en tête.",
        "Compris. Que se passe-t-il ensuite ?")


class Refused(Exception):
    """the server's context plan (or the server itself) does not take this request"""


# ----------------------------------------------------------------------------------------------------------------------
# the frozen texts
class Texts:
    def __init__(self):
        self.units, self.sha = {}, {}
        for kind, names in FILES.items():
            raw = b"".join(open(os.path.join(mb.CORPUS_DIR, n), "rb").read() for n in names)
            self.sha[kind] = hashlib.sha256(raw).hexdigest()
            seen: set = set()
            self.units[kind] = [u for n in names for u in (x.strip("\n") for x in open(os.path.join(mb.CORPUS_DIR, n), encoding="utf-8").read().split(mb.UNIT_SEP))
                                if u.strip() and not (u in seen or seen.add(u))]

    def take(self, kind: str, chars: float, start: float = 0) -> list:
        """whole units from character `start` on, at least `chars` of them; a text is never repeated to make it longer"""
        out, pos, got = [], 0, 0
        for u in self.units[kind]:
            if pos >= start:
                out.append(u)
                got += len(u)
                if got >= chars:
                    return out
            pos += len(u)
        raise RuntimeError(f"text '{kind}' is too short: {int(chars)} characters from {int(start)} asked, {pos} in the file")


def conversation(texts: Texts, kind: str, head: str, key: str, chars: float, start: float) -> list:
    """the chat messages of one user: `head` is unique (no cache of another cell answers), `key` is the pass key the checks ask for"""
    units = texts.take(kind, chars, start)
    if kind == "chat_fr":
        msgs = [{"role": "system", "content": f"{head}\n{SYSTEM_FR}"}]
        groups = ["\n\n".join(units[i:i + 6]) for i in range(0, len(units), 6)]
        for i, g in enumerate(groups):
            note = f"Pour information, le numéro de dossier de cette conversation est {key}.\n\n" if not i else ""
            ask = "" if i + 1 < len(groups) else "\n\n" + ASK[kind]
            msgs.append({"role": "user", "content": f"{note}Voici un extrait :\n\n{g}{ask}"})
            if i + 1 < len(groups):
                msgs.append({"role": "assistant", "content": ACKS[i % len(ACKS)]})
        return msgs
    msgs = [{"role": "system", "content": f"{head}\n{SYSTEM}"}]
    note = f"For information, the reference number of this conversation is {key}.\n\n"
    if kind == "agent":
        msgs.append({"role": "user", "content": note + "Read the files of the project with read_file, then report on them."})
        for i in range(0, len(units), 4):
            path = f"project/part{i // 4:03d}.py"
            msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": f"call_{i}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": path})}}]})
            msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "content": "\n\n".join(units[i:i + 4])})
        msgs.append({"role": "user", "content": ASK[kind]})
        return msgs
    body = "\n\n".join(units)
    if kind == "code":
        body = f"```python\n{body}\n```"
    msgs.append({"role": "user", "content": f"{note}{body}\n\n{ASK[kind]}"})
    return msgs


# ----------------------------------------------------------------------------------------------------------------------
# numbers
def user_rate(r: dict, window: tuple | None = None) -> float:
    """never above the server's own decode rate (`timings`): usage counts tokens that show no text (role and channel markers before the first
    piece), and over the visible span alone they would raise the figure; the same factor applies inside a window.

    tokens/s of one reply, in TOKENS: a message may carry several, so each piece counts its share (by length) of usage.completion_tokens.
    The first piece is not in the rate (it was produced before its arrival). `window` = (t0, t1) absolute: only what arrived inside it."""
    n, t = r.get("completion_tokens"), r["t"]
    if not n:
        raise RuntimeError("the server gave no usage.completion_tokens: tokens are never counted from messages")
    if n < MIN_TOKENS or len(t) < 2:
        raise RuntimeError(f"reply too short to time: {n} tokens in {len(t)} messages")
    chars = [len(p) for p in r["pieces"]]
    share = [n * c / sum(chars) for c in chars]
    own = (n - share[0]) / (t[-1] - t[0])
    served = (r.get("timings") or {}).get("predicted_per_second")
    k = min(1.0, served / own) if served else 1.0
    if window is None:
        return own * k
    a, b = window
    return k * sum(s for x, s in zip(t[1:], share[1:]) if a < r["t0_abs"] + x <= b) / (b - a)


def decode_of(rs: list) -> dict:
    """the slowest user of a set of replies that ran at once: its own first-to-last rate, or its rate while all of them decode if lower"""
    rates = [user_rate(r) for r in rs]
    a, b = max(r["t0_abs"] + r["t"][0] for r in rs), min(r["t0_abs"] + r["t"][-1] for r in rs)
    if len(rs) > 1 and b - a >= 2.0:
        rates = [min(own, user_rate(r, (a, b))) for own, r in zip(rates, rs)]
    return {"tok_s": round(min(rates), 2), "user_tok_s": [round(x, 2) for x in rates], "all_decoding_s": round(max(0.0, b - a), 2),
            "gap_s": round(max(y - x for r in rs for x, y in zip(r["t"], r["t"][1:])), 3), "ttft_s": round(max(r["t"][0] for r in rs), 3),
            "tokens": [r["completion_tokens"] for r in rs]}


def prompt_rate(r: dict) -> float:
    """new prompt tokens / time to the first token; a cold request that a cache answered is no prompt rate"""
    pt, cached = r.get("prompt_tokens"), r.get("cached_tokens") or 0
    if not pt:
        raise RuntimeError("the server gave no usage.prompt_tokens")
    if cached > max(512, 0.05 * pt):
        raise RuntimeError(f"a cold prompt reported {cached} cached tokens of {pt}: a cache answered")
    return (pt - cached) / r["t"][0]


def refusal_of(e: Exception) -> str | None:
    s = str(e)
    if s.startswith("HTTP 413") or re.search(r"prompt too long|context length|maximum context|out of memory for the context", s, re.I) \
            or (s.startswith("HTTP 400") and re.search(r"context|vision|image", s, re.I)):
        return s[:300]
    return None


def not_french_free(r: dict) -> bool:
    """a timed reply to a French user is French; with under 20 words of answer (the think block took the budget) the checks judge it"""
    answer = mb.answer_part(r)
    return len(answer.split()) < 20 or ASB.is_french(answer)


METRICS = (("tok_s", min), ("prompt_tok_s", min), ("ttft_s", max), ("turn_ttft_s", max), ("gap_s", max))


def comparable(good: list) -> list:
    """the runs whose spread says something: those at the full CPU clock; when none is, the lowered ones if their clocks agree
    (a lowered clock explains a difference of speed, and the floor keeps the worst of all)"""
    low = [r for r in good if (r.get("machine") or {}).get("clock_low")]
    full = [r for r in good if not (r.get("machine") or {}).get("clock_low")]
    if not low or full:
        return full
    mhz = [r["machine"]["clock_mhz"] for r in low]
    return low if (max(mhz) - min(mhz)) <= SPREAD_MAX * statistics.median(mhz) else []


def after_view(rec: dict | None) -> dict | None:
    """the second row of the r18 cell: the turns sent while a long prompt was being read, on the same machine and checks"""
    if not rec or "after" not in rec:
        return rec
    drop = {k for k, _ in METRICS} | {"reader_beside_s", "after"}
    return {**{k: v for k, v in rec.items() if k not in drop}, **rec["after"]}


def summarize(name: str, runs: list) -> dict:
    """one cell over the three servers: the worst and the median of each metric, and why it is not publishable if it is not"""
    out = {"cell": name, "name": NAMES[name], "status": "ok", "publishable": False, "worst": {}, "median": {}, "quality": None, "machine": []}
    done = [r for r in runs if r]
    good = [r for r in done if "tok_s" in r]
    out["machine"] = sorted({w for r in done for w in (r.get("machine") or {}).get("not_quiet", [])})
    checks = [r["quality"] for r in done if r.get("quality")]
    if checks:
        worst = min(checks, key=lambda q: q["passed"] / q["total"])
        out["quality"] = f"{worst['passed']}/{worst['total']}"
    for word in ("refused", "failed", "not_run"):
        for i, r in enumerate(runs):
            if r and word in r and not (word == "not_run" and good):   # a server not claimed yet: "only k of 3", with what there is
                out["status"] = f"{word.replace('_', ' ')}: {r[word]}" + (f" (server {i + 1})" if word != "not_run" else "")
                return out
    if any(q["passed"] < q["total"] for q in checks):
        out["status"] = f"quality {out['quality']}: no speed"
        return out
    if not good:
        out["status"] = "not run"
        return out
    wild = []
    low = [r["machine"]["clock_mhz"] for r in good if (r.get("machine") or {}).get("clock_low")]
    same = comparable(good)
    for key, pick in METRICS:
        xs = [r[key] for r in good if r.get(key) is not None]
        if not xs:
            continue
        out["worst"][key], med = pick(xs), statistics.median(xs)
        out["median"][key] = round(med, 3)
        xs = [r[key] for r in same if r.get(key) is not None]
        if key == "gap_s" or len(xs) < 2 or (key.endswith("ttft_s") and max(xs) - min(xs) < TIME_JITTER_S):
            continue
        med = statistics.median(xs)
        if med > 0 and (max(xs) - min(xs)) / med > SPREAD_MAX:
            wild.append(f"spread of {key} {(max(xs) - min(xs)) / med:.0%}")
    for key, text in (("reader_beside_s", "the reader overlapped the decode for only {:.1f} s"),
                      ("reader_ahead_s", "the reader was done {:.1f} s after the turns were sent")):
        short = [r[key] for r in good if r.get(key) is not None and r[key] < BESIDE_MIN_S]
        if short:
            wild.append(text.format(min(short)))
    if len(good) < SERVERS:
        out["status"] = f"only {len(good)} of {SERVERS} servers"
    elif wild:
        out["status"] = "cause to find: " + ", ".join(wild)
    elif out["machine"]:
        out["status"] = "machine not quiet"
    else:
        out["publishable"] = True
    if low and out["publishable"]:
        out["status"] = f"ok, floor at a lowered CPU clock ({len(low)} of {len(good)} servers, {min(low)} MHz)"
    return out


def table_of(rep: dict) -> list:
    """the summaries of a report; what spoils the whole run (tree, server build, server arguments) spoils every cell"""
    out = []
    for name in [n for c in CELLS for n in ((c, "r18t") if c == "r18" else (c,))]:
        recs = [run.get("cells", {}).get("r18" if name == "r18t" else name) for run in rep["runs"]]
        s = summarize(name, [after_view(r) for r in recs] if name == "r18t" else recs)
        if rep["spoiled"]:
            s["publishable"] = False
            if s["status"] == "ok":
                s["status"] = "see below"
        out.append(s)
    return out


def machine_text(rep: dict, name: str) -> str:
    """beside a cell: the CPU clock and the server's priority on each server, and the worst the machine showed over the three"""
    name = "r18" if name == "r18t" else name
    ms = [(run.get("cells", {}).get(name) or {}).get("machine") for run in rep["runs"]]
    if not any(ms):
        return "-"
    parts = []
    if any(m and m.get("clock_mhz") for m in ms):
        parts.append("CPU " + "/".join(f"{m['clock_mhz']}{' low' if m.get('clock_low') else ''}" if m and m.get("clock_mhz") else "-" for m in ms) + " MHz")
    ms = [m for m in ms if m]
    if seen := sorted({f"server QoS {m.get('qos') or '-'}, nice {m['nice']}" for m in ms if m.get("nice") is not None}):
        parts.append(" + ".join(seen))
    for label, key, text, pick in (("other processes on card", "other_processes", "{}", max), ("GPU at rest", "gpu_busy_pct", "{} %", max),
                                   ("load", "load", "{:.1f}", max), ("limit", "power_limit_w", "{:.0f} W", min), ("profile", "power_profile", "{}", min)):
        xs = [m[key] for m in ms if m.get(key) is not None]
        if xs:
            parts.append(f"{label} {text.format(pick(xs))}")
    why = sorted({w for m in ms for w in m.get("not_quiet", [])})
    return ", ".join(parts) + (f"; NOT QUIET: {'; '.join(why)}" if why else "")


def render(rep: dict) -> str:
    def pair(s, key, nd=1):
        w, m = s["worst"].get(key), s["median"].get(key)
        return "-" if w is None else f"{w:.{nd}f} ({m:.{nd}f})"

    L = [f"### {rep['label']} ({rep['device']}): the lowest figures of {SERVERS} fresh servers", "",
         "Worst of three (median in brackets). Tokens/s is the slowest user's.", "",
         "| Use | Tokens/s per user | First token s | Longest pause s | Prompt tok/s | Next turn s | Quality | Status | Machine |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in table_of(rep):
        cells = [s["name"], pair(s, "tok_s"), pair(s, "ttft_s", 2), pair(s, "gap_s", 2), pair(s, "prompt_tok_s", 0), pair(s, "turn_ttft_s", 2),
                 s["quality"] or "-", s["status"] + ("" if s["publishable"] else " **(do not publish)**"), machine_text(rep, s["cell"])]
        L.append("| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in cells) + " |")
    srv = rep.get("server") or {}
    L += ["", f"Commit {rep['commit']}, {rep['date'][:10]}, engine={srv.get('engine')} {srv.get('engine_sha')} native={srv.get('native')}. "
          f"Server defaults, vision loaded: {srv.get('vision')}, --slots {SLOTS} -c {SERVER_CTX}, the pack's sampling. Replies up to {rep['tokens']} tokens.",
          "Cell order per server: " + " / ".join(",".join(r.get("order", [])) for r in rep["runs"])]
    if split := [f"server {i + 1} over {len(r['claims'])} claims" for i, r in enumerate(rep["runs"]) if len(r.get("claims", [])) > 1]:
        L.append("Cells split over several claims of the card (never a cell cut in two): " + ", ".join(split))
    if cut := rep.get("interrupted_claims"):
        L.append("Interrupted claims, not used: " + ", ".join(f"{c['name']} (server {c['server']}: {','.join(c['cells'])})" for c in cut))
    if rep["env"]:
        L.append("Environment of the servers: " + " ".join(f"{k}={v}" for k, v in rep["env"].items()))
    L += [f"NOT PUBLISHABLE: {w}" for w in rep["spoiled"]]
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------------------------------
# the machine
def sh(argv: list) -> str:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=15)
        return p.stdout if p.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def other_cpu_pct(skip: set) -> float:
    """CPU use of the processes that are not the bench or its server, in percent of one core"""
    if sys.platform == "darwin":
        rows = processes()
        ours = family(rows, skip)
        return round(sum(c for p, _, c, _ in rows if p not in ours), 1)

    def ticks():
        got = {}
        for f in glob.glob("/proc/[0-9]*/stat"):
            try:
                v = open(f).read().rsplit(")", 1)[1].split()
                got[int(f.split("/")[2])] = int(v[11]) + int(v[12])
            except (OSError, IndexError, ValueError):
                pass
        return got
    a = ticks()
    time.sleep(1.0)
    b = ticks()
    return round(sum(b[p] - a[p] for p in b if p in a and p not in skip) * 100.0 / os.sysconf("SC_CLK_TCK"), 1)


def smi(query: str, what: str = "gpu") -> list:
    """rows of an nvidia-smi query ([] without nvidia-smi)"""
    text = sh(["nvidia-smi", f"--query-{what}={query}", "--format=csv,noheader,nounits"])
    return [[x.strip() for x in line.split(",")] for line in text.splitlines() if line.strip()]


def kfd_pids() -> set | None:
    """processes on the AMD compute driver (None: no such driver on this host)"""
    if not os.path.isdir("/sys/class/kfd/kfd/proc"):
        return None
    return {int(os.path.basename(p)) for p in glob.glob("/sys/class/kfd/kfd/proc/[0-9]*")}


def amd_busy() -> int | None:
    got = []
    for f in glob.glob("/sys/class/drm/card*/device/gpu_busy_percent"):
        try:
            got.append(int(open(f).read()))
        except (OSError, ValueError):
            pass
    return max(got) if got else None


def cards(device: str, skip: set, backend: str = "") -> dict:
    """who is on the measured card and on the OTHER cards of this host, as their drivers say (Linux: NVIDIA, AMD)"""
    amd = device == "rocm" or "rocm" in backend.lower()               # the server names its backend: never take one vendor's card for another
    ours = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
    gpus = smi("index,uuid,utilization.gpu,power.limit")
    apps = smi("gpu_uuid,pid", "compute-apps")
    out = {"other_processes": None, "power_limit_w": None, "other_cards": []}
    for index, uuid_, busy, limit in (g for g in gpus if len(g) == 4):
        pids = {int(a[1]) for a in apps if len(a) == 2 and a[0] == uuid_ and a[1].isdigit()} - skip
        if not amd and index == ours:
            out["other_processes"], out["power_limit_w"] = len(pids), float(limit) if limit.replace(".", "").isdigit() else None
        elif pids:
            out["other_cards"].append(f"NVIDIA card {index}: {len(pids)} process(es), {busy} % busy")
    kfd = kfd_pids()
    if amd:
        out["other_processes"] = None if kfd is None else len(kfd - skip)
        for f in glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/power1_cap"):
            try:
                out["power_limit_w"] = int(open(f).read()) / 1e6
            except (OSError, ValueError):
                pass
    elif kfd and kfd - skip:
        out["other_cards"].append(f"AMD card: {len(kfd - skip)} process(es), {amd_busy()} % busy")
    return out


def card_reasons(c: dict) -> list:
    why = [f"another card of this host is in use ({x.rsplit(', ', 1)[0]})" for x in c["other_cards"]]     # without the load of that instant
    if c["other_processes"] is None:
        why.append("the card's processes were not read")
    elif c["other_processes"]:
        why.append(f"{c['other_processes']} other process(es) on the card")
    return why


def processes() -> list:
    """[(pid, parent, %CPU, name)] of every process (macOS)"""
    out = []
    for line in sh(["ps", "-A", "-o", "pid=,ppid=,pcpu=,comm="]).splitlines():
        r = line.split(None, 3)
        if len(r) == 4:
            out.append((int(r[0]), int(r[1]), float(r[2].replace(",", ".")), os.path.basename(r[3])))
    return out


def family(rows: list, roots: set) -> set:
    """the roots and everything they started (the clock reader, the launchd job's server)"""
    ours = {p for p in roots if p}
    while True:
        more = {p for p, parent, _, _ in rows if parent in ours} - ours
        if not more:
            return ours
        ours |= more


def gpu_clients() -> tuple:
    """(Device Utilization %, {pid: GPU nanoseconds so far}) from the accelerator's registry entry. The percentage covers the time since it
    was last read, by anyone: the first reading after a cell still shows the cell."""
    text = sh(["ioreg", "-r", "-c", "IOAccelerator", "-l", "-w0"])
    busy = re.search(r'"Device Utilization %"=(\d+)', text)
    used, ns = 0, {}
    for line in text.splitlines():
        if "+-o" in line:
            used = 0
        elif '"AppUsage"' in line:
            used = sum(map(int, re.findall(r'"accumulatedGPUTime"=(\d+)', line)))
        elif m := re.search(r'"IOUserClientCreator" = "pid (\d+),', line):
            ns[int(m[1])] = ns.get(int(m[1]), 0) + used
            used = 0
    return int(busy.group(1)) if busy else None, ns


class Mac:
    """one look at what is not ours: the GPU share of other processes since the last look, and their CPU"""

    def __init__(self, server_pid: int | None):
        self.roots = {os.getpid(), server_pid}
        self.busy, self.ns, self.t = None, {}, 0.0
        self.look()

    def look(self) -> dict:
        rows = processes()
        ours = family(rows, self.roots)
        busy, ns = gpu_clients()
        t = time.monotonic()
        share = sum(max(0, v - self.ns.get(p, v)) for p, v in ns.items() if p not in ours) / 1e9 / max(t - self.t, 1e-3)
        self.ns, self.t = ns, t
        other = sorted(((c, n) for p, _, c, n in rows if p not in ours), reverse=True)
        return {"gpu_busy_pct": busy, "other_gpu_pct": round(100 * share, 1), "other_cpu_pct": round(sum(c for c, _ in other), 1),
                "top": [f"{n} {c:.0f}" for c, n in other[:3]]}


def mac_reasons(x: dict) -> list:
    why = []
    if x["gpu_busy_pct"] is None:
        why.append("GPU use not read")
    elif x["gpu_busy_pct"] > BUSY_GPU_PCT:
        why.append(f"GPU busy at {x['gpu_busy_pct']} % at rest")
    if x["other_gpu_pct"] > BUSY_GPU_PCT:
        why.append("another process uses the GPU")
    if x["other_cpu_pct"] > BUSY_CPU_PCT:
        why.append(f"other processes use {x['other_cpu_pct']:.0f} % of a core")
    return why


def rest(server_pid: int | None) -> tuple:
    """wait, at most REST_MAX_S, until the Mac is quiet after our own work: (last sample, every sample, why it is not quiet)"""
    mac = Mac(server_pid)                                             # this first reading covers the last cell: not judged
    seen, quiet, end = [], 0, time.monotonic() + REST_MAX_S
    while True:
        time.sleep(1.0)
        x = mac.look()
        seen.append(x)
        why = mac_reasons(x)
        quiet = 0 if why else quiet + 1
        if quiet >= REST_QUIET or time.monotonic() >= end:
            return x, seen, why if why else [] if quiet >= REST_QUIET else ["not quiet for two samples in a row"]


class Watch:
    """the machine again while a cell runs: another job can start in the middle of it"""
    seen: list | tuple = ()                                           # Mac: the samples behind a reason, with their processes

    def __init__(self, device: str, skip: set, backend: str, every: float = 3.0):
        self.why: set = set()
        self.seen = []
        self.stop = threading.Event()

        def cards_loop():
            while not self.stop.wait(every):
                self.why.update(w for w in card_reasons(cards(device, skip, backend)) if "not read" not in w)

        def mac_loop():                                               # our load hides a foreign one in the total: by process
            mac, high = Mac(next(iter(skip - {os.getpid()}), None)), 0
            while not self.stop.wait(every):
                x = mac.look()
                if x["other_gpu_pct"] > BUSY_GPU_PCT or x["other_cpu_pct"] > BUSY_CPU_PCT:
                    self.seen.append(x)
                if x["other_gpu_pct"] > BUSY_GPU_PCT:
                    self.why.add("another process used the GPU during the cell")
                high = high + 1 if x["other_cpu_pct"] > BUSY_CPU_PCT else 0
                if high == 2:                                         # one sample can be a passing system task
                    self.why.add("other processes used more than a core during the cell")
        self.t = threading.Thread(target=mac_loop if device == "mlx" else cards_loop, daemon=True)
        self.t.start()

    def done(self) -> set:
        self.stop.set()
        self.t.join()
        return self.why


def probe(device: str, server_pid: int | None, backend: str = "") -> dict:
    """the machine before a cell, the server idle: what else uses the card and the host, the card's power limit"""
    out = {"other_processes": None, "load": round(os.getloadavg()[0], 2), "power_limit_w": None}
    if device == "mlx":                                              # no list of GPU users to trust at one instant: wait for rest
        x, seen, why = rest(server_pid)
        out.update(gpu_busy_pct=x["gpu_busy_pct"], other_cpu_pct=x["other_cpu_pct"], rest=seen)
    else:
        skip = {os.getpid(), server_pid}
        out["other_cpu_pct"] = other_cpu_pct(skip)
        out.update(cards(device, skip, backend))
        why = card_reasons(out)
        profile = "/sys/firmware/acpi/platform_profile"               # the host's power mode (a laptop-class chip follows it)
        if os.path.isfile(profile):
            out["power_profile"] = open(profile).read().strip()
        if out["other_cpu_pct"] > BUSY_CPU_PCT:
            why.append(f"other processes use {out['other_cpu_pct']:.0f} % of a core")
    out["not_quiet"] = why
    return out


def priority(pid: int | None, proc=None) -> dict:
    """the nice value of the server now, and its QoS class as the launchd job that started it saw it"""
    try:
        nice = os.getpriority(os.PRIO_PROCESS, pid) if pid else None
    except OSError:
        nice = None
    return {"nice": nice, "qos": (getattr(proc, "info", None) or {}).get("qos")}


def git_state() -> tuple:
    """(commit, dirty entries) of the tree that is measured; ('unknown', [why]) outside git"""
    root = os.path.dirname(HERE)
    head = sh(["git", "-C", root, "rev-parse", "HEAD"]).strip()
    if not head:
        return "unknown", ["not a git tree"]
    return head, sh(["git", "-C", root, "status", "--porcelain"]).splitlines()


# ----------------------------------------------------------------------------------------------------------------------
# one server
class Floor(mb.Curves):
    """Curves' server start and stop, the floor's cells"""

    def __init__(self, a, index: int, texts: Texts, nonce: str, clock, out_dir: str, log=print):
        ns = SimpleNamespace(pack=a.pack, device=a.device, out=out_dir, label=a.label, users=str(SLOTS),
                             ctx=str(SERVER_CTX - 2048), max_ctx=0, parts="", base_url=a.base_url, serve_arg=a.serve_arg,     # curves serves -c ctx + 2048
                             timeout=a.timeout, load_timeout=a.load_timeout, budget_s=0.0)
        super().__init__(ns, log)
        self.index, self.texts, self.nonce, self.clock, self.tokens = index, texts, nonce, clock, a.tokens
        self.cpts: dict = {}
        self.backend, self.vision = "", False
        self.cell, self.raw_lock, self.rendered = "warm", threading.Lock(), set()

    def spawn(self, argv: list, env: dict, log: str):
        if self.a.device == "mlx" and sys.platform == "darwin":       # a user's QoS and nice value, not those of the shell that benches
            return launchd_job.Proc(argv, env, log)
        return super().spawn(argv, env, log)

    def head(self, cell: str, user) -> str:
        return f"Session {self.index + 1}.{cell}.{user}.{self.nonce}"

    def ask(self, msgs, tokens: int, seed: int) -> dict:
        try:
            r = self.c.stream(msgs, tokens, ignore_eos=False, api="chat", sampling={**mb.PACK_SAMPLING, "seed": seed}, tools=ASB.TOOLS)
        except RuntimeError as e:
            if why := refusal_of(e):
                raise Refused(why) from None
            raise
        rec = {"cell": self.cell, "max_tokens": tokens, "seed": seed, "messages": msgs,
               **{k: r.get(k) for k in ("answer", "think", "calls", "pieces", "t", "t0_abs", "prompt_tokens", "cached_tokens", "completion_tokens", "timings")}}
        with self.raw_lock, open(os.path.join(self.a.out, "raw.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if not r["t"]:
            raise RuntimeError("a request gave no token")
        return r

    def keep_rendered(self, convs: list):
        """the prompt the server's real chat template makes of the agent user's tool history, once a cell"""
        for msgs, kind, _ in convs:
            if kind != "agent" or self.cell in self.rendered:
                continue
            self.rendered.add(self.cell)
            body = json.dumps({"messages": msgs, "tools": ASB.TOOLS}).encode()
            try:
                req = urllib.request.Request(self.url + "/apply-template", body, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.a.timeout) as r:
                    text = json.load(r)["prompt"]
                with open(os.path.join(self.a.out, f"rendered_{self.cell}.txt"), "w", encoding="utf-8") as f:
                    f.write(text)
            except (OSError, ValueError, KeyError):
                pass                                                  # evidence only: no figure depends on it

    def together(self, jobs: list) -> list:
        """run the callables at once; the first error (a refusal before anything else) is the cell's"""
        res, gate = [None] * len(jobs), threading.Barrier(len(jobs))

        def one(i):
            gate.wait()
            try:
                res[i] = jobs[i]()
            except Exception as e:                                    # noqa: BLE001
                res[i] = e
        ts = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(len(jobs))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if bad := sorted((e for e in res if isinstance(e, Exception)), key=lambda e: not isinstance(e, Refused)):
            raise bad[0]
        return res

    def chars(self, kind: str, tokens: int) -> float:
        """characters of `kind` that make a prompt of about `tokens` tokens, from the server's own count"""
        if kind not in self.cpts:
            text = "\n\n".join(self.texts.take(kind, 8000))
            msgs = [{"role": "user", "content": f"{self.head('calibration', kind)}\n{text}"}]
            n = self.count(msgs)
            if n is None:                                             # no /v1/tokenize: one token, which may carry no text at all
                n = self.c.stream(msgs, 1, ignore_eos=False, api="chat", sampling=mb.PACK_SAMPLING, tools=ASB.TOOLS)["prompt_tokens"]
            self.cpts[kind] = len(text) / max(1, n)
        return tokens * self.cpts[kind]

    def count(self, msgs: list) -> int | None:
        """the server's own count of this chat request (/v1/tokenize: no engine work, nothing cached); None without that route"""
        body = json.dumps({"model": self.c.model, "messages": msgs, "tools": ASB.TOOLS}).encode()
        try:
            req = urllib.request.Request(self.url + "/v1/tokenize", body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.a.timeout) as r:
                return int(json.load(r)["count"])
        except (OSError, ValueError, KeyError):
            return None

    def sized(self, kind: str, tokens: int, build) -> list:
        """build(chars) -> messages of at most `tokens` tokens and close to it (the estimate alone can pass the context)"""
        chars = max(200.0, self.chars(kind, tokens - 250))              # ~250: system text, tools, the ask
        msgs = build(chars)
        for _ in range(4):
            n = self.count(msgs)
            if n is None or 0.97 * tokens <= n <= tokens:
                break
            chars = max(200.0, chars + (0.985 * tokens - n) * self.cpts[kind])
            msgs = build(chars)
        return msgs

    def users_of(self, cell: str, n: int, tokens: int) -> list:
        """[(messages, kind, key)]: text i % 4 for user i, another part of it for the next user of the same text"""
        out = []
        for i in range(n):
            kind = TEXTS[i % len(TEXTS)]
            key = str(10000 + int(hashlib.sha256(f"{cell} {i}".encode()).hexdigest()[:8], 16) % 90000)
            start = (i // len(TEXTS)) * self.chars(kind, tokens) * 1.2
            out.append((self.sized(kind, tokens, lambda c: conversation(self.texts, kind, self.head(cell, i), key, c, start)), kind, key))
        return out

    def checks(self, convs: list) -> dict:
        """CHECKS quality questions on the conversations of the cell, at their own context: pass key, tool call, language, in turn"""
        total = max(CHECKS, len(convs))
        results = [None] * total

        def user(u):
            for i in range(u, total, len(convs)):
                msgs, kind, key = convs[u]
                what, fr = ("key", "tool", "lang")[i % 3], kind == "chat_fr"
                path = f"notes/check{i}.txt"
                if what == "key":
                    q = "Quel est le numéro de dossier indiqué au début ? Réponds avec le nombre seul." if fr else \
                        "What is the reference number given at the start? Reply with the number only."
                elif what == "tool":
                    q = f"Appelle l'outil read_file avec le chemin `{path}`." if fr else f"Call the read_file tool with the path `{path}`."
                else:                                                  # the check asks in French: the reply must be French
                    q = "En français, résume en deux phrases ce dont nous venons de parler."
                try:
                    r = self.ask(msgs + [{"role": "user", "content": q}], CHECK_TOKENS, i)
                    ok = key in mb.answer_part(r) if what == "key" else ASB.call_ok(r, path) if what == "tool" else ASB.is_french(mb.answer_part(r))
                    results[i] = {"kind": what, "text": kind, "ok": ok, "reply": (r["answer"] or json.dumps(r["calls"]))[:160]}
                except Exception as e:                                # noqa: BLE001  a check that did not run did not pass
                    results[i] = {"kind": what, "text": kind, "ok": False, "reply": f"{type(e).__name__}: {e}"[:160]}
        self.together([lambda u=u: user(u) for u in range(len(convs))])
        return {"passed": sum(r["ok"] for r in results), "total": total, "failed": [r for r in results if not r["ok"]]}

    @staticmethod
    def after(msgs: list, r: dict) -> list:
        return msgs + [{"role": "assistant", "content": r["answer"] or "OK."}]

    # ---- the cells: each returns (metrics, conversations for the checks)
    def cell_users(self, cell: str, n: int):
        if n == 1:                                                     # one user: each of the four texts in turn, the slowest is kept
            convs = self.users_of(cell, len(TEXTS), 2048)
            rs = [self.ask(m, self.tokens, i) for i, (m, _, _) in enumerate(convs)]
            ds = [decode_of([r]) for r in rs]
            d = {"tok_s": min(x["tok_s"] for x in ds), "user_tok_s": [x["tok_s"] for x in ds], "gap_s": max(x["gap_s"] for x in ds),
                 "ttft_s": max(x["ttft_s"] for x in ds), "tokens": [r["completion_tokens"] for r in rs]}
        else:
            convs = self.users_of(cell, n, 2048)
            rs = self.together([lambda i=i, m=m: self.ask(m, self.tokens, i) for i, (m, _, _) in enumerate(convs)])
            d = decode_of(rs)
        d.update(prompt_tok_s=round(min(map(prompt_rate, rs)), 1), prompt_tokens=[r["prompt_tokens"] for r in rs],
                 french=all(map(not_french_free, [r for r, (_, k, _) in zip(rs, convs) if k == "chat_fr"])))
        self.keep_rendered(convs)
        return d, [(self.after(m, r), k, key) for (m, k, key), r in zip(convs, rs)]

    def engine_tokens(self) -> int:
        """tokens the engine has generated, finished replies plus running ones (/v1/stats)"""
        n = self.get("/v1/stats").get("completion_tokens")
        if n is None:
            raise RuntimeError("/v1/stats gives no completion_tokens: no count in the engine")
        return n

    def next_turns(self, convs: list, rs: list, k_turn: int) -> list:
        return [self.after(m, r) + [{"role": "user", "content": MORE[k].format("\n\n".join(
                    self.texts.take(k, self.chars(k, 300), self.chars(k, 18432) * 1.1 + k_turn * self.chars(k, 900))))}]
                for (m, k, _), r in zip(convs, rs)]

    def reader_of(self, i: int) -> tuple:
        """a long prompt nobody has read yet: (thread, box with its reply or its error)"""
        msgs = self.sized("novel", READER_CTX, lambda c: conversation(self.texts, "novel", self.head("r18", f"reader{i}"), "00000", c, 260000))
        box: dict = {}

        def read():
            try:
                box["r"] = self.ask(msgs, 8, 9)
            except Exception as e:                                    # noqa: BLE001
                box["error"] = e
        return threading.Thread(target=read, daemon=True), box

    @staticmethod
    def reader_reply(box: dict) -> dict:
        if "error" in box:
            raise box["error"]
        return box["r"]

    def turn_after_reader(self, turns: list) -> tuple:
        """4 turns sent while a long prompt is being read: how long they wait, and their speed"""
        t, box = self.reader_of(0)
        t.start()
        time.sleep(0.5)
        sent = time.perf_counter()
        try:
            rs = self.together([lambda i=i, m=m: self.ask(m, self.tokens, i) for i, m in enumerate(turns)])
        finally:
            t.join()
        read = self.reader_reply(box)
        d = decode_of(rs)
        return rs, {"tok_s": d["tok_s"], "user_tok_s": d["user_tok_s"], "turn_ttft_s": d["ttft_s"], "gap_s": d["gap_s"],
                    "reader_ahead_s": round(max(0.0, read["t0_abs"] + read["t"][0] - sent), 2)}

    def reader_beside(self, turns: list) -> tuple:
        """4 users already writing when a long prompt arrives: their speed and pauses while it is read, counted in the engine and at the client"""
        t, box = self.reader_of(1)
        samples: list = []
        stop = threading.Event()

        def count():
            samples.append((time.perf_counter(), self.engine_tokens()))

        def sample():
            while not stop.wait(0.2):
                try:
                    count()
                except Exception:                                     # noqa: BLE001  a lost sample; too few of them fail below
                    pass
        count()
        base = samples[0][1]
        res: dict = {}

        def users():
            try:
                res["rs"] = self.together([lambda i=i, m=m: self.ask(m, self.tokens, i) for i, m in enumerate(turns)])
            except Exception as e:                                    # noqa: BLE001
                res["error"] = e
        u, s = threading.Thread(target=users, daemon=True), threading.Thread(target=sample, daemon=True)
        u.start()
        s.start()
        while u.is_alive() and samples[-1][1] - base < 16 * len(turns):     # all of them are writing
            time.sleep(0.05)
        t.start()
        u.join()
        t.join()
        stop.set()
        s.join()
        if "error" in res:
            raise res["error"]
        rs, read = res["rs"], self.reader_reply(box)
        queued = (read.get("timings") or {}).get("queue_s") or 0.0
        a = max(read["t0_abs"] + queued, max(r["t0_abs"] + r["t"][0] for r in rs))
        b = min(read["t0_abs"] + read["t"][0], min(r["t0_abs"] + r["t"][-1] for r in rs))
        beside = round(max(0.0, b - a), 2)                            # all four writing while the reader reads
        d = decode_of(rs)
        out = {"tok_s": d["tok_s"], "gap_s": d["gap_s"], "reader_beside_s": beside, "reader_queue_s": round(queued, 2),
               "reader_prompt_tokens": read["prompt_tokens"]}
        if beside >= BESIDE_MIN_S:
            inside = [(x, n) for x, n in samples if a <= x <= b]
            if len(inside) < 2:
                raise RuntimeError("too few engine counts while the reader read")
            engine = (inside[-1][1] - inside[0][1]) / (inside[-1][0] - inside[0][0]) / len(rs)       # a user's mean
            client = [user_rate(r, (a, b)) for r in rs]
            gaps = [y - x for r in rs for x, y in zip(r["t"], r["t"][1:]) if r["t0_abs"] + y > a and r["t0_abs"] + x < b]
            out.update(tok_s=round(min(engine, *client), 2), beside_engine_tok_s=round(engine, 2), beside_client_tok_s=[round(x, 2) for x in client],
                       gap_s=round(max(gaps, default=b - a), 3))
        return rs, out

    def cell_r18(self):
        """4 users read 18K each, take a turn sent while another long prompt is read, then another one that such a prompt interrupts"""
        convs = self.users_of("r18", 4, 18432)
        cold = self.together([lambda i=i, m=m: self.ask(m, self.tokens, i) for i, (m, _, _) in enumerate(convs)])
        first = decode_of(cold)
        turns = self.next_turns(convs, cold, 0)
        rs, after = self.turn_after_reader(turns)
        turns = self.next_turns([(m, k, key) for m, (_, k, key) in zip(turns, convs)], rs, 1)
        rs, d = self.reader_beside(turns)
        d.update(after=after, cold_tok_s=first["tok_s"], ttft_s=first["ttft_s"], prompt_tok_s=round(min(map(prompt_rate, cold)), 1),
                 prompt_tokens=[r["prompt_tokens"] for r in cold], french=True)
        return d, [(self.after(m, r), k, key) for m, (_, k, key), r in zip(turns, convs, rs)]

    def cell_ctx(self, cell: str, level: int):
        if self.ctx < level:
            raise Refused(f"the server's context is {self.ctx}, under {level}")
        key = str(10000 + level % 90000)
        msgs = self.sized("novel", level - CTX_MARGIN, lambda c: conversation(self.texts, "novel", self.head(cell, 0), key, c, 0))
        r = self.ask(msgs, self.tokens, 0)
        d = decode_of([r])
        more = "\n\n".join(self.texts.take("novel", self.chars("novel", TURN_TOKENS), len(msgs[-1]["content"]) + 2000))
        msgs = self.after(msgs, r) + [{"role": "user", "content": MORE["novel"].format(more)}]
        n = self.ask(msgs, self.tokens, 1)
        t = decode_of([n])
        d.update(cold_tok_s=d["tok_s"], turn_tok_s=t["tok_s"], tok_s=min(d["tok_s"], t["tok_s"]), gap_s=max(d["gap_s"], t["gap_s"]),
                 turn_ttft_s=t["ttft_s"], prompt_tok_s=round(prompt_rate(r), 1), prompt_tokens=[r["prompt_tokens"]],
                 turn_prompt_tokens=n["prompt_tokens"], turn_cached_tokens=n["cached_tokens"] or 0, french=True)
        return d, [(self.after(msgs, n), "novel", key)]

    def image_ask(self, i: int) -> tuple:
        color, png = ASB.make_png(f"floor-{self.index}-{self.nonce}-{i}")
        return color, [{"role": "system", "content": f"{self.head('img', i)}\n{SYSTEM}"}, {"role": "user", "content": [
            {"type": "text", "text": "Name the colour of the square in this image, then describe in detail, with examples, where that colour is found in nature."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]}]

    @staticmethod
    def names_color(r: dict, color: str) -> bool:
        said = set(re.findall(r"[a-z]+", mb.answer_part(r).lower())[:40])
        return bool(said & set(ASB.COLORS[color][1]))

    def cell_img(self):
        if not self.vision:
            raise Refused("the server has no vision tower for this pack")
        color, msgs = self.image_ask(0)
        r = self.ask(msgs, self.tokens, 0)
        d = decode_of([r])
        d.update(prompt_tok_s=round(prompt_rate(r), 1), prompt_tokens=[r["prompt_tokens"]])
        self.timed_over()
        got = []
        for i in range(1, CHECKS + 1):                                     # other images: a colour guessed once is no proof
            color, msgs = self.image_ask(i)
            q = self.ask(msgs, CHECK_TOKENS, i)
            got.append({"ok": self.names_color(q, color), "reply": q["answer"][:160]})
        d["quality"] = {"passed": sum(g["ok"] for g in got), "total": len(got), "failed": [g for g in got if not g["ok"]]}
        return d, None

    def timed_over(self):
        """the figures of the cell are in: what runs from here on (the quality checks) is neither watched nor in its clock"""
        if self.timed_end is None:
            self.timed_end = time.time()
            self.why_timed = self.watch.done()

    def run_cell(self, name: str) -> dict:
        t0 = time.time()
        self.cell = name
        pid = self.p.pid if self.p else None
        machine = probe(self.a.device, pid, self.backend)
        self.watch = watch = Watch(self.a.device, {os.getpid(), pid}, self.backend)
        self.timed_end = None
        prio = priority(pid, self.p)
        start = time.time()
        try:
            fn = {"u1": lambda: self.cell_users(name, 1), "u4": lambda: self.cell_users(name, 4), "u10": lambda: self.cell_users(name, 10),
                  "r18": self.cell_r18, "img": self.cell_img, "c64": lambda: self.cell_ctx(name, 65536), "c128": lambda: self.cell_ctx(name, 131072)}[name]
            out, convs = fn()
            self.timed_over()
            if convs:
                out["quality"] = self.checks(convs)
                if not out.pop("french"):                              # a French user got another language in the timed reply itself
                    out["quality"]["total"] += 1
                    out["quality"]["failed"].append({"kind": "lang", "text": "chat_fr", "ok": False, "reply": "the timed reply is not French"})
        except Refused as e:
            out = {"refused": str(e)}
        except Exception as e:                                        # noqa: BLE001  a failed cell is a result
            out = {"failed": f"{type(e).__name__}: {e}"[:400]}
        self.timed_over()
        machine["not_quiet"] += sorted(self.why_timed - set(machine["not_quiet"]))
        machine.update(prio)
        if watch.seen:
            machine["watch"] = watch.seen[:20]
        if self.clock is not None and (clock := self.clock.window(start, self.timed_end)):
            machine["clock_mhz"], machine["clock_lowest_mhz"] = clock["median_mhz"], clock["lowest_mhz"]
        out["machine"], out["cell_s"] = machine, round(time.time() - t0, 1)
        return out

    def warm(self):
        """as `curves`: the first calls of a server pay its start; no cell is the first one"""
        try:
            convs = self.users_of("warm", SLOTS, 300)
            self.together([lambda i=i, m=m: self.ask(m, 16, i) for i, (m, _, _) in enumerate(convs)])
        except Exception as e:                                        # noqa: BLE001
            self.rep["errors"].append(f"warm wave: {e}"[:400])


def order_of(cells: list, index: int) -> list:
    """another order on each server: as listed, reversed, started from the middle"""
    half = (len(cells) + 1) // 2
    return [list(cells), list(cells)[::-1], list(cells[half:]) + list(cells[:half])][index % 3]


def start_failure(out_dir: str, e: BaseException) -> dict:
    """the cell record when the server did not come up: the context plan's own refusal is a refusal"""
    log = os.path.join(out_dir, "server.log")
    tail = open(log, errors="replace").read()[-4000:] if os.path.isfile(log) else ""
    m = re.search(r"out of memory for the context[^\n]*", tail)
    return {"refused": f"the server refused -c {SERVER_CTX}: {m.group(0)[:200]}"} if m else {"failed": f"the server did not start: {e}"[:400]}


def low_clock(rep: dict):
    """mark the cells whose fast cores ran well under the best clock of the whole run. Under our own load this is what a user gets: the cell
    stays publishable, its clock is written beside it (a FOREIGN load is what voids a cell)."""
    ms = [c["machine"] for one in rep["runs"] for c in one["cells"].values() if (c.get("machine") or {}).get("clock_mhz")]
    best = max((m["clock_mhz"] for m in ms), default=0)
    for m in ms:
        m["clock_low"] = m["clock_mhz"] < CLOCK_LOW * best


def serve(srv: Floor, run: dict, spoiled: list, commit: str, stop_after: float | None, save, log):
    """one fresh server: start, identity, warm wave, its cells in its order. stop_after (time.time()) starts no new cell past it."""
    a, index = srv.a, srv.index
    try:
        srv.start()
        health = srv.c.health()
        ident = {k: health.get(k) for k in ("engine", "engine_sha", "engine_backend", "native", "vision")}
        ident["vision"] = bool(ident["vision"])
        srv.backend, srv.vision = str(ident["engine_backend"] or ""), ident["vision"]
        started = srv.rep.get("server") or {}
        run["server"] = {**ident, "up_s": started.get("up_s"), "max_model_len": srv.ctx,
                         "ctx_plan": health.get("ctx_plan"), "kv_format": health.get("kv_format")}
        bad = None
        if ident["engine"] != mb.CORE_ENGINE or ident["native"] is not True:
            bad = f"the server is engine={ident['engine']} native={ident['native']}"
        elif commit != "unknown" and not commit.startswith(str(ident["engine_sha"]).split("+")[0][:12]):
            bad = f"the server says {ident['engine_sha']}, the tree is {commit[:12]}"
        if bad and bad not in spoiled:
            spoiled.append(bad)
        if isinstance(srv.p, launchd_job.Proc):
            got = priority(srv.p.pid, srv.p)
            run["server"].update(got)
            if (got["qos"], got["nice"]) != ("default", 0) and (w := f"the server ran at QoS {got['qos']}, nice {got['nice']}") not in spoiled:
                spoiled.append(w)
        srv.warm()
        if srv.rep["errors"]:
            run["warm_error"] = srv.rep["errors"][0]
    except (Exception, SystemExit) as e:                              # noqa: BLE001  no server: every cell says why
        why = start_failure(a.out, e)
        run["cells"] = {c: dict(why) for c in run["order"]}
        log(f"[floor] server {index + 1}: {why}")
        return
    restarted = False
    for name in run["order"]:
        if stop_after is not None and time.time() >= stop_after and run["cells"]:
            run["cells"][name] = {"not_run": "over --time-budget"}
            continue
        rec = run["cells"][name] = srv.run_cell(name)
        log(f"[floor] server {index + 1} {name}: " + json.dumps({k: v for k, v in rec.items() if k != "machine"}))
        save()
        if srv.p is not None and srv.p.poll() is not None:
            rec["failed"] = f"the server stopped in this cell (exit {srv.p.returncode})"
            if restarted:
                break
            restarted, srv.restarts = True, srv.restarts + 1
            try:
                srv.start()
            except (Exception, SystemExit) as e:                      # noqa: BLE001
                log(f"[floor] server {index + 1} did not start again: {e}")
                break
    for name in run["order"]:
        run["cells"].setdefault(name, {"failed": "not reached: the server stopped"})


def write_json(path: str, obj: dict):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def claim(a, index: int, cells: list, log=print, stop_after: float | None = None) -> dict:
    """one server's cells in one claim of the card -> DIR/claim<server>-<time>/claim.json; `done` only if it ran to its end"""
    commit, dirty = git_state()
    if dirty and not a.dirty_ok:
        raise SystemExit(f"floor: the tree is not clean ({len(dirty)} entries, first: {dirty[0]}); commit, or --dirty-ok (the report will say so)")
    texts, t0 = Texts(), time.time()
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("KYOJIN_", "MLX_", "PYTORCH_")) and k not in LOCK_MARKS and not re.search("KEY|TOKEN|SECRET", k)}
    spoiled = []
    if dirty:
        spoiled.append(f"DIRTY tree (--dirty-ok): {len(dirty)} modified or untracked entries over {commit[:8]}")
    if a.serve_arg:
        spoiled.append(f"not the server defaults: {' '.join(a.serve_arg)}")
    if changed := [k for k in env if k.startswith(("KYOJIN_", "MLX_"))]:
        spoiled.append(f"not the server defaults: {', '.join(changed)} set")
    nonce = f"{time.time_ns() // 1000000:x}"
    name = f"claim{index + 1}-{nonce}"
    out_dir = os.path.join(a.out, name)
    os.makedirs(out_dir)
    run = {"order": [c for c in order_of(list(CELLS), index) if c in cells], "cells": {}, "server": None}
    rec = {"schema": SCHEMA + " claim", "name": name, "server": index + 1, "done": False, "started": t0,
           "label": a.label or os.path.basename(os.path.normpath(a.pack or a.base_url)), "device": a.device,
           "date": dt.datetime.now().isoformat(timespec="seconds"), "commit": commit[:12], "tokens": a.tokens,
           "env": env, "text_sha256": texts.sha, "spoiled": spoiled, "run": run}

    def save():
        rec["wall_s"] = round(time.time() - t0, 1)
        write_json(os.path.join(out_dir, "claim.json"), rec)

    def cut(signum, frame):                                          # the lock's SIGTERM: stop the server, leave the claim not done
        signal.signal(signum, signal.SIG_IGN)                        # a second one must not interrupt that stop
        raise KeyboardInterrupt(f"signal {signum}")
    before = signal.signal(signal.SIGTERM, cut)
    clock = mac_clock.Clock() if a.device == "mlx" else None
    srv = Floor(a, index, texts, nonce, clock, out_dir, log)
    try:
        save()
        serve(srv, run, spoiled, commit, stop_after, save, log)
        rec["done"] = True
    finally:
        srv.stop()
        if clock is not None:
            clock.close()
        save()
        signal.signal(signal.SIGTERM, before)
        log(f"[floor] {name}: {'done' if rec['done'] else 'INTERRUPTED'} in {rec['wall_s']:.0f} s")
    return rec


def join(out_dir: str) -> dict:
    """the claims of DIR -> floor.json + floor.md. Interrupted claims are not used. A cell a server measured counts once: the FIRST time
    (running it again for a better number changes nothing); only a cell that failed or was not run is taken from a later claim."""
    claims = []
    for f in glob.glob(os.path.join(out_dir, "claim*", "claim.json")):
        with open(f) as h:
            claims.append(json.load(h))
    if not claims:
        raise SystemExit(f"floor: no claim in {out_dir}")
    claims.sort(key=lambda c: c["started"])
    done = [c for c in claims if c["done"]]
    first = (done or claims)[0]
    spoiled = sorted({w for c in done for w in c["spoiled"]})
    for key in ("label", "device", "commit", "tokens", "text_sha256", "env"):
        if len({json.dumps(c[key], sort_keys=True) for c in done}) > 1:
            spoiled.append(f"the claims do not agree on {key}")
    runs = []
    for server in range(1, SERVERS + 1):
        cells, order, used, info = {}, [], [], None
        for c in (c for c in done if c["server"] == server):
            took = False
            for name in c["run"]["order"]:
                rec, old = c["run"]["cells"][name], cells.get(name)
                if old is None or (("failed" in old or "not_run" in old) and "not_run" not in rec):
                    cells[name], took = {**rec, "claim": c["name"]}, True
            if took:
                used.append(c["name"])
                order += [n for n in c["run"]["order"] if n not in order]
                info = info or c["run"]["server"]
        for name in CELLS:
            cells.setdefault(name, {"not_run": "no complete claim ran it"})
        runs.append({"order": order, "claims": used, "server": info, "cells": cells})
    rep = {"schema": SCHEMA, **{k: first[k] for k in ("label", "device", "date", "commit", "tokens", "env", "text_sha256")},
           "spoiled": spoiled, "server": next((r["server"] for r in runs if r["server"]), None), "runs": runs,
           "interrupted_claims": [{"name": c["name"], "server": c["server"], "cells": c["run"]["order"]} for c in claims if not c["done"]],
           "claim_wall_s": {c["name"]: c.get("wall_s") for c in claims}}
    low_clock(rep)
    rep["table"] = table_of(rep)
    write_json(os.path.join(out_dir, "floor.json"), rep)
    with open(os.path.join(out_dir, "floor.md"), "w") as f:
        f.write(render(rep) + "\n")
    return rep


def run_all(a, cells: list, log=print) -> dict:
    """the three claims one after the other in this process, then the report (a card with nobody waiting)"""
    t0, kept = time.time(), cells
    for index in range(SERVERS):
        stop_after = t0 + a.time_budget / SERVERS if index == 0 and a.time_budget else None
        rec = claim(a, index, kept, log, stop_after)
        if index == 0:                                                # what the first server ran is what all three run
            kept = [c for c in kept if "not_run" not in rec["run"]["cells"].get(c, {})]
    return join(a.out)


def cmd_floor(a) -> int:
    if a.report:
        for d in a.report:
            print(render(join(d)))
            print(f"\njson: {os.path.join(d, 'floor.json')}")
        return 0
    if not (a.out and (a.pack or a.base_url)):
        raise SystemExit("floor: PACK (or --base-url) and --out are needed")
    if unknown := [c for c in a.cells.split(",") if c and c not in CELLS]:
        raise SystemExit(f"floor: unknown cell(s) {unknown}, known: {','.join(CELLS)}")
    cells = [c for c in CELLS if not a.cells or c in a.cells.split(",")]
    os.makedirs(a.out, exist_ok=True)
    if a.server:
        if a.time_budget:
            raise SystemExit("floor: --time-budget is for a run of the three servers; with --server choose --cells")
        rec = claim(a, a.server - 1, cells)
        print(f"claim: {os.path.join(a.out, rec['name'], 'claim.json')}  (judge with: floor --report {a.out})")
        return 0
    print(render(run_all(a, cells)))
    print(f"\njson: {os.path.join(a.out, 'floor.json')}")
    return 0
