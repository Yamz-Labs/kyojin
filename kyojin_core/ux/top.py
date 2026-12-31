# SPDX-License-Identifier: MIT
"""`kyojin top`: compact ANSI live monitor for /health and /v1/stats (stdlib only)."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .connect import endpoints, server_url

CLEAR = "\033[2J\033[H"
HIDE_CURSOR = "\033[?25l"
SHOW_CURSOR = "\033[?25h"
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"


@dataclass
class TopState:
    prev_tokens: float | None = None
    prev_ts: float | None = None
    peak_decode: float = 0.0


def http_json(url: str, timeout: float = 2.0) -> dict:
    # Sec-Fetch-Site: no script of a web page can set it, so the server answers under any host name, a tunnel too (server/web_origin.py)
    req = urllib.request.Request(url, headers={"Accept": "application/json", "Sec-Fetch-Site": "none"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _num(mapping: dict, *keys):
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _fmt_num(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    if abs(value) >= 1000:
        return f"{value / 1000:.1f}K"
    return f"{value:.{digits}f}"


def _fmt_int(value: float | None) -> str:
    if value is None:
        return "—"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1000:
        return f"{value / 1000:.1f}K"
    return str(int(round(value)))


def _fmt_uptime(value: float | None) -> str:
    if value is None:
        return "—"
    total = max(0, int(value))
    h, rem = divmod(total, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {sec}s"
    return f"{sec}s"


def _paint(text: str, code: str, color: bool) -> str:
    return f"{code}{text}{RESET}" if color else text


def _fit(line: str, width: int) -> str:
    if width <= 0:
        return line
    plain = line
    while len(plain) > width:
        plain = plain[:-1]
    return plain


def sample_decode(stats: dict, state: TopState, now: float) -> float:
    tokens = _num(stats, "completion_tokens", "generated_tokens")
    explicit = _num(stats, "decode_tok_s", "live_decode_tok_s")
    rate = explicit if explicit else None
    if rate is None and tokens is not None and state.prev_tokens is not None and state.prev_ts is not None and now > state.prev_ts:
        rate = max(0.0, (tokens - state.prev_tokens) / (now - state.prev_ts))
    if rate is None:
        rate = 0.0
    if rate > state.peak_decode:
        state.peak_decode = rate
    if tokens is not None:
        state.prev_tokens = tokens
    state.prev_ts = now
    return rate


def format_frame(health: dict | None, stats: dict | None, state: TopState, *,
                 width: int = 100, color: bool = True, now: float | None = None,
                 error: str | None = None) -> str:
    """Render one monitor frame. Pure and deterministic (useful for tests and --once)."""
    h = health or {}
    s = stats or {}
    now = time.time() if now is None else now
    width = max(48, width)
    lines: list[str] = []

    dot = _paint("●", GREEN if not error else RED, color)
    model = str(h.get("model") or "offline")
    engine = str(h.get("engine") or "kyojin_core")
    backend = str(h.get("device") or h.get("backend") or ("native" if h.get("native") else "—"))
    lines.append(_fit(f"{dot} {_paint('KYOJIN', BOLD, color)}  {model}  {_paint(engine, CYAN, color)}  {backend}", width))
    lines.append(_fit(
        f"  family {h.get('family', '—')}  ctx {_fmt_int(_num(h, 'ctx'))}  "
        f"spec {'ON' if h.get('spec_enabled', True) and not h.get('drafter_error') else 'OFF'}  "
        f"uptime {_fmt_uptime(_num(s, 'uptime_s') or _num(h, 'uptime_s'))}",
        width,
    ))

    if error:
        lines.append("")
        lines.append(_paint(_fit(f"  offline: {error}", width), RED, color))
        lines.append(_paint("  waiting for /health and /v1/stats ...", DIM, color))
        return "\n".join(lines) + "\n"

    decode = sample_decode(s, state, now)
    active = _num(s, "active_requests") or _num(h, "active_requests")
    requests = _num(s, "requests") or _num(s, "requests_total")
    lines.append("")
    lines.append(_fit(
        f"  decode {_paint(f'{decode:6.1f} tok/s', BOLD, color)}  peak {state.peak_decode:.1f}  "
        f"active {_fmt_int(active)}  requests {_fmt_int(requests)}  out {_fmt_int(_num(s, 'completion_tokens', 'generated_tokens'))}",
        width,
    ))

    prompt = _num(s, "prompt_tokens") or 0.0
    cached = _num(s, "cached_tokens", "prefix_cache_hits_tokens") or 0.0
    reuse = (cached / prompt * 100.0) if prompt > 0 else None
    prefill = _num(s, "prefill_tok_s")
    if prefill is None and prompt > 0:
        prefill_ms = _num(s, "prefill_ms")
        if prefill_ms:
            prefill = prompt / (prefill_ms / 1000.0)
    lines.append(_fit(
        f"  prefill {_fmt_num(prefill, 0)} tok/s  prompt {_fmt_int(prompt)}  cached {_fmt_int(cached)}"
        f"  reuse {_fmt_num(reuse, 0) + '%' if reuse is not None else '—'}",
        width,
    ))

    rounds = _num(s, "spec_rounds") or 0.0
    accepted = _num(s, "spec_accepted") or 0.0
    drafted = _num(s, "spec_drafted") or 0.0
    tau = ((accepted + rounds) / rounds) if rounds > 0 else None
    acc = (accepted / drafted * 100.0) if drafted > 0 else None
    lines.append(_fit(
        f"  spec tau {_fmt_num(tau, 2)} tok/round  accept {_fmt_num(acc, 1) + '%' if acc is not None else '—'}"
        f"  rounds {_fmt_int(rounds)}  accepted {_fmt_int(accepted)}",
        width,
    ))

    mem = _num(h, "active_gb", "memory_gb") or _num(s, "memory_gb")
    total = _num(h, "total_memory_gb", "vram_gb")
    if mem is not None:
        mem_line = f"  memory {mem:.1f} GB"
        if total:
            pct = max(0.0, min(100.0, mem / total * 100.0))
            bar_w = max(8, min(30, width - 42))
            filled = int(round(bar_w * pct / 100.0))
            bar = "█" * filled + "░" * (bar_w - filled)
            mem_line += f" / {total:.1f} GB [{bar}] {pct:.0f}%"
        lines.append(_fit(mem_line, width))
    if h.get("drafter_error"):
        lines.append(_paint(_fit(f"  drafter error: {h['drafter_error']}", width), YELLOW, color))
    return "\n".join(lines) + "\n"


def fetch_sample(url: str, client=http_json, timeout: float = 2.0) -> tuple[dict, dict]:
    base = endpoints(url).base_url
    h = client(base + "/health", timeout)
    s = client(base + "/v1/stats", timeout)
    return h, s


def explain(url: str, exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"{url} answered HTTP {exc.code}: is it a Kyojin server?"
    if isinstance(exc, OSError):
        return f"no server answers at {url} (start one with `kyojin launch`, or pass --url)"
    return str(exc)


def run_top(url: str, *, interval: float = 0.5, once: bool = False, color: bool = True,
            width: int | None = None, client=http_json, out=None, sleep=time.sleep) -> int:
    out = out or sys.stdout
    width = width or shutil.get_terminal_size((100, 30)).columns
    state = TopState()
    tty = bool(getattr(out, "isatty", lambda: False)())
    if not once and tty:
        out.write(HIDE_CURSOR)
        out.flush()
    code = 0
    try:
        while True:
            err = None
            h = s = None
            try:
                h, s = fetch_sample(url, client=client)
            except Exception as exc:  # connection refused, timeout, bad JSON
                err = explain(url, exc)
                code = 1
            frame = format_frame(h, s, state, width=width, color=color and tty, error=err)
            if not once and tty:
                out.write(CLEAR)
            out.write(frame)
            out.flush()
            if once:
                return 0 if err is None else code
            code = 0
            sleep(interval)
    except KeyboardInterrupt:
        return 0
    finally:
        if not once and tty:
            out.write(SHOW_CURSOR)
            out.flush()


def top_main(args, *, client=http_json, out=None, sleep=time.sleep) -> int:
    args.url = server_url(args.url, command="top")
    if getattr(args, "json", False) and getattr(args, "once", False):
        try:
            h, s = fetch_sample(args.url, client=client)
        except Exception as exc:
            print(f"kyojin top: {explain(args.url, exc)}", file=sys.stderr)
            return 1
        print(json.dumps({"health": h, "stats": s}, indent=2))
        return 0
    color = not getattr(args, "no_color", False)
    return run_top(args.url, interval=args.interval, once=args.once, color=color,
                   width=getattr(args, "width", None), client=client, out=out, sleep=sleep)


def add_parser(sub) -> argparse.ArgumentParser:
    p = sub.add_parser("top", help="live ANSI monitor for a running Kyojin server (stdlib only)")
    p.add_argument("--url", help="server base URL (default: the local server `kyojin launch` started, else port 8080)")
    p.add_argument("--interval", type=float, default=0.5, help="poll interval in seconds")
    p.add_argument("--once", action="store_true", help="render a single frame and exit")
    p.add_argument("--json", action="store_true", help="with --once, print raw health+stats JSON")
    p.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    p.add_argument("--width", type=int, help="frame width (default: terminal width)")
    return p
