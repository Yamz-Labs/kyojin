#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Multi-agent concurrent benchmark against an OpenAI-compatible /v1/chat/completions SSE server.

Measures aggregate throughput, per-user decode speed (median / p10), pass time,
Turn-1 vs Turn-2 TTFT (KV prefix-cache reuse), and exact multi-turn task accuracy
using stdlib only (no third-party dependencies).

Example:
    python3 tools/agent_bench.py --base-url http://127.0.0.1:8080 --concurrency 1,8,32 --turns 2 --json-out bench.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any


_PREFIX_WORDS = (
    "anchor", "beacon", "cipher", "delta", "epoch", "fabric", "granite", "harbor",
    "index", "kernel", "ledger", "matrix", "nexus", "orbit", "packet", "quorum",
    "router", "sector", "tensor", "uplink", "vector", "window", "xenon", "zephyr",
)

_NODE_PREFIXES = ("ALPHA", "BRAVO", "CEDAR", "DELTA", "EMBER", "FJORD", "GRAIN", "HAVEN", "IVORY", "KILO")

_ANSWER_TAG_RE = re.compile(r"ANSWER\s*:\s*[*`]*\s*(-?\d[\d,]*)\s*[*`]*", re.IGNORECASE)
_INT_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d[\d,]*)(?![A-Za-z0-9_])")


@dataclasses.dataclass(frozen=True)
class TurnSpec:
    turn: int
    user_prompt: str
    expected_answer: int


@dataclasses.dataclass(frozen=True)
class AgentTask:
    agent_id: int
    system_prompt: str
    turns: tuple[TurnSpec, ...]


@dataclasses.dataclass
class TurnResult:
    agent_id: int
    turn: int
    expected_answer: int
    extracted_answer: int | None
    correct: bool
    ttft_s: float | None
    gen_s: float | None
    total_s: float
    pass_time_ms: float | None
    decode_tok_s: float | None
    prompt_tokens: int | None
    completion_tokens: int
    cached_tokens: int | None
    finish_reason: str | None
    content: str
    error: str | None = None


def build_shared_prefix(target_tokens: int, seed: int = 0) -> str:
    """Build a deterministic shared system context of approximately `target_tokens` tokens."""
    if target_tokens <= 0:
        return ""
    rng = random.Random(seed ^ 0x5A5A5A5A)
    # ~1.3 tokens per word+number pair in typical BPE tokenizers.
    n_words = max(1, int(round(target_tokens / 1.3)))
    lines: list[str] = ["Reference operational handbook (shared across all agents):"]
    words_emitted = 8
    section = 1
    while words_emitted < n_words:
        chunk_len = min(14, n_words - words_emitted)
        body = " ".join(f"{rng.choice(_PREFIX_WORDS)}{rng.randrange(10, 99)}" for _ in range(chunk_len))
        lines.append(f"SEC-{section:03d}: {body}.")
        words_emitted += chunk_len + 2
        section += 1
    return "\n".join(lines)


def generate_agent_tasks(
    concurrency: int,
    turns: int = 2,
    seed: int = 42,
    shared_prefix_tokens: int = 0,
) -> list[AgentTask]:
    """Generate deterministic, unique, exact-answer multi-turn tasks for `concurrency` agents."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if turns < 1:
        raise ValueError("turns must be >= 1")

    shared_block = build_shared_prefix(shared_prefix_tokens, seed=seed)
    base_sys = (
        "You are a precise numerical assistant. Follow instructions carefully and end every "
        "response with the exact line `ANSWER: <integer>` containing only the final integer."
    )
    system_prompt = f"{shared_block}\n\n{base_sys}" if shared_block else base_sys

    tasks: list[AgentTask] = []
    n_entries = max(6, turns + 4)
    for agent_id in range(concurrency):
        rng = random.Random((seed + 1) * 1_000_003 + agent_id * 97_531)
        keys: list[str] = []
        values: dict[str, int] = {}
        for idx in range(n_entries):
            key = f"{_NODE_PREFIXES[idx % len(_NODE_PREFIXES)]}_{agent_id:03d}_{idx}"
            val = rng.randint(12, 489)
            keys.append(key)
            values[key] = val

        ledger_lines = "\n".join(f"  {k} = {values[k]}" for k in keys)

        # Turn 1: key-value lookup + arithmetic (a + b)
        k1, k2 = keys[0], keys[1]
        v1, v2 = values[k1], values[k2]
        op1 = rng.choice(("+", "-"))
        ans1 = v1 + v2 if op1 == "+" else v1 - v2
        op1_word = "plus" if op1 == "+" else "minus"
        u1 = (
            f"Agent #{agent_id} task (Turn 1).\n"
            f"Ledger:\n{ledger_lines}\n\n"
            f"Compute {k1} {op1_word} {k2} ({k1} {op1} {k2}). "
            f"Reply concisely and finish with `ANSWER: <integer>`."
        )
        turn_specs: list[TurnSpec] = [TurnSpec(turn=1, user_prompt=u1, expected_answer=ans1)]

        prev_ans = ans1
        for t in range(2, turns + 1):
            kt = keys[(t) % len(keys)]
            vt = values[kt]
            opt = "+" if (t % 2 == 0) else "-"
            next_ans = prev_ans + vt if opt == "+" else prev_ans - vt
            opt_word = "add" if opt == "+" else "subtract"
            prep = "to" if opt == "+" else "from"
            ut = (
                f"Follow-up (Turn {t}): take your exact integer answer from Turn {t - 1} and "
                f"{opt_word} {kt} {prep} it (previous_answer {opt} {kt}). "
                f"Reply concisely and finish with `ANSWER: <integer>`."
            )
            turn_specs.append(TurnSpec(turn=t, user_prompt=ut, expected_answer=next_ans))
            prev_ans = next_ans

        tasks.append(AgentTask(agent_id=agent_id, system_prompt=system_prompt, turns=tuple(turn_specs)))
    return tasks


def extract_answer(text: str) -> int | None:
    """Extract the final integer answer from an assistant reply."""
    if not text:
        return None
    tagged = _ANSWER_TAG_RE.findall(text)
    if tagged:
        raw = tagged[-1].replace(",", "")
        try:
            return int(raw)
        except ValueError:
            return None
    nums = _INT_RE.findall(text)
    if nums:
        raw = nums[-1].replace(",", "")
        try:
            return int(raw)
        except ValueError:
            return None
    return None


def verify_answer(text: str, expected: int) -> tuple[bool, int | None]:
    """Check whether `text` contains the exact `expected` integer answer."""
    got = extract_answer(text)
    return (got == expected), got


def percentile(values: list[float], pct: float) -> float | None:
    """Linear-interpolated percentile in [0, 100], or None if empty."""
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def discover_model(base_url: str, timeout: float = 15.0, api_key: str | None = None) -> str:
    """Query GET /v1/models and return the first model id, or 'default' on failure."""
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/models", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
        data = payload.get("data") or []
        if data and isinstance(data[0], dict) and data[0].get("id"):
            return str(data[0]["id"])
    except Exception:
        pass
    return "default"


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    timeout: float,
    api_key: str | None = None,
    extra: dict[str, Any] | None = None,
    live: list[float] | None = None,
) -> dict[str, Any]:
    """Execute one streaming /v1/chat/completions SSE request and collect timing/usage metrics. `extra` joins the body (tools, ...);
    streamed tool calls come back as `tool_calls` (OpenAI message form)."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        **(extra or {}),
    }
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t0 = time.perf_counter()
    t_first: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    n_chunks = 0
    chunk_t: list[float] = [] if live is None else live    # `live`: the caller's list, to watch the stream from another thread
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    err: str | None = None

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except ValueError:
                    continue
                if obj.get("error"):
                    err = f"server error: {str(obj['error'])[:160]}"
                    continue
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning_content")
                tc = delta.get("tool_calls") or []
                for piece in tc:
                    call = calls.setdefault(int(piece.get("index") or 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    call["id"] = piece.get("id") or call["id"]
                    fn = piece.get("function") or {}
                    call["function"]["name"] += fn.get("name") or ""
                    call["function"]["arguments"] += fn.get("arguments") or ""
                if c or rc or tc:
                    if t_first is None:
                        t_first = time.perf_counter()
                    n_chunks += 1
                    chunk_t.append(time.perf_counter())
                    if c:
                        content_parts.append(str(c))
                    if rc:
                        reasoning_parts.append(str(rc))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:160]
        except Exception:
            pass
        err = f"HTTP {e.code}: {detail or e.reason}"
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:160]}"

    t_end = time.perf_counter()
    total_s = max(t_end - t0, 1e-9)

    usage_comp = usage.get("completion_tokens")
    completion_tokens = int(usage_comp) if usage_comp is not None else n_chunks
    prompt_tokens = int(usage["prompt_tokens"]) if usage.get("prompt_tokens") is not None else None
    details = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(details["cached_tokens"]) if isinstance(details, dict) and details.get("cached_tokens") is not None else None

    if err is None and finish_reason == "error":
        err = "finish_reason=error"
    if err is None and completion_tokens == 0:
        err = "empty completion (0 tokens)"

    ttft_s: float | None = None
    gen_s: float | None = None
    pass_time_ms: float | None = None
    decode_tok_s: float | None = None

    if t_first is not None and err is None:
        ttft_s = max(t_first - t0, 0.0)
        gen_s = max(t_end - t_first, 0.0)
        if completion_tokens > 0:
            pass_time_ms = (gen_s / max(1, completion_tokens)) * 1000.0
            if completion_tokens > 1 and gen_s > 0.0:
                decode_tok_s = (completion_tokens - 1) / gen_s
            elif total_s > 0.0:
                decode_tok_s = completion_tokens / total_s

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    reply_text = content if content.strip() else reasoning

    return {
        "ttft_s": ttft_s,
        "gen_s": gen_s,
        "total_s": total_s,
        "pass_time_ms": pass_time_ms,
        "decode_tok_s": decode_tok_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "finish_reason": finish_reason,
        "content": reply_text,
        "tool_calls": [calls[i] for i in sorted(calls)],
        "chunk_t": chunk_t,          # perf_counter of every streamed delta: inter-token pauses
        "error": err,
    }


def run_agent(
    task: AgentTask,
    *,
    base_url: str,
    model: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    api_key: str | None = None,
) -> list[TurnResult]:
    """Run all turns of a single agent sequentially, carrying full conversation history."""
    messages: list[dict[str, str]] = [{"role": "system", "content": task.system_prompt}]
    results: list[TurnResult] = []

    for spec in task.turns:
        if results and results[-1].error is not None:
            results.append(
                TurnResult(
                    agent_id=task.agent_id,
                    turn=spec.turn,
                    expected_answer=spec.expected_answer,
                    extracted_answer=None,
                    correct=False,
                    ttft_s=None,
                    gen_s=None,
                    total_s=0.0,
                    pass_time_ms=None,
                    decode_tok_s=None,
                    prompt_tokens=None,
                    completion_tokens=0,
                    cached_tokens=None,
                    finish_reason=None,
                    content="",
                    error=f"skipped: turn {spec.turn - 1} failed",
                )
            )
            continue

        messages.append({"role": "user", "content": spec.user_prompt})
        resp = stream_chat_completion(
            base_url,
            model,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            api_key=api_key,
        )
        ok, got = (False, None) if resp["error"] is not None else verify_answer(resp["content"], spec.expected_answer)
        results.append(
            TurnResult(
                agent_id=task.agent_id,
                turn=spec.turn,
                expected_answer=spec.expected_answer,
                extracted_answer=got,
                correct=ok,
                ttft_s=resp["ttft_s"],
                gen_s=resp["gen_s"],
                total_s=resp["total_s"],
                pass_time_ms=resp["pass_time_ms"],
                decode_tok_s=resp["decode_tok_s"],
                prompt_tokens=resp["prompt_tokens"],
                completion_tokens=resp["completion_tokens"],
                cached_tokens=resp["cached_tokens"],
                finish_reason=resp["finish_reason"],
                content=resp["content"],
                error=resp["error"],
            )
        )
        if resp["error"] is None:
            messages.append({"role": "assistant", "content": resp["content"]})

    return results


def aggregate_wave(concurrency: int, turns: int, results: list[TurnResult], wall_s: float) -> dict[str, Any]:
    """Aggregate per-turn results from one concurrency wave into summary metrics."""
    wall_s = max(wall_s, 1e-9)
    total_completion_tokens = sum(r.completion_tokens for r in results)
    agg_tok_s = total_completion_tokens / wall_s

    per_user_tps = [r.decode_tok_s for r in results if r.decode_tok_s is not None and r.error is None]
    pass_times = [r.pass_time_ms for r in results if r.pass_time_ms is not None and r.error is None]

    t1_res = [r for r in results if r.turn == 1]
    t2_res = [r for r in results if r.turn == 2]

    t1_ttft_ms = [r.ttft_s * 1000.0 for r in t1_res if r.ttft_s is not None and r.error is None]
    t2_ttft_ms = [r.ttft_s * 1000.0 for r in t2_res if r.ttft_s is not None and r.error is None]

    t1_cached = [r.cached_tokens for r in t1_res if r.cached_tokens is not None and r.error is None]
    t2_cached = [r.cached_tokens for r in t2_res if r.cached_tokens is not None and r.error is None]

    errors = [r for r in results if r.error is not None]

    def _r2(v: float | None) -> float | None:
        return round(v, 2) if v is not None else None

    return {
        "concurrency": concurrency,
        "turns": turns,
        "wall_s": round(wall_s, 3),
        "total_completion_tokens": total_completion_tokens,
        "agg_tok_s": round(agg_tok_s, 2),
        "per_user_tok_s_p50": _r2(percentile(per_user_tps, 50.0)),
        "per_user_tok_s_p10": _r2(percentile(per_user_tps, 10.0)),
        "pass_time_ms_p50": _r2(percentile(pass_times, 50.0)),
        "ttft_t1_p50_ms": _r2(percentile(t1_ttft_ms, 50.0)),
        "ttft_t1_p95_ms": _r2(percentile(t1_ttft_ms, 95.0)),
        "ttft_t2_p50_ms": _r2(percentile(t2_ttft_ms, 50.0)),
        "ttft_t2_p95_ms": _r2(percentile(t2_ttft_ms, 95.0)),
        "correct_t1": sum(1 for r in t1_res if r.correct),
        "total_t1": len(t1_res),
        "correct_t2": sum(1 for r in t2_res if r.correct),
        "total_t2": len(t2_res),
        "cached_t1_avg": _r2(sum(t1_cached) / len(t1_cached)) if t1_cached else None,
        "cached_t2_avg": _r2(sum(t2_cached) / len(t2_cached)) if t2_cached else None,
        # a reply cut by max_tokens has no answer yet: a low score with truncated > 0 says nothing about the engine
        "truncated": sum(1 for r in results if r.finish_reason == "length"),
        "errors": len(errors),
        "error_samples": [r.error for r in errors[:5]],
    }


def run_wave(
    concurrency: int,
    *,
    base_url: str,
    model: str,
    max_tokens: int,
    temperature: float,
    turns: int,
    seed: int,
    timeout: float,
    shared_prefix_tokens: int = 0,
    api_key: str | None = None,
) -> tuple[dict[str, Any], list[TurnResult]]:
    """Run one wave of `concurrency` simultaneous multi-turn agents."""
    tasks = generate_agent_tasks(
        concurrency=concurrency,
        turns=turns,
        seed=seed,
        shared_prefix_tokens=shared_prefix_tokens,
    )
    all_results: list[TurnResult] = []
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                run_agent,
                task,
                base_url=base_url,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
                api_key=api_key,
            )
            for task in tasks
        ]
        for fut in concurrent.futures.as_completed(futs):
            all_results.extend(fut.result())
    wall_s = time.perf_counter() - t0
    all_results.sort(key=lambda r: (r.agent_id, r.turn))
    summary = aggregate_wave(concurrency, turns, all_results, wall_s)
    return summary, all_results


def _fmt_pair(a: float | None, b: float | None) -> str:
    if a is None and b is None:
        return "-"
    sa = f"{a:.1f}" if a is not None else "-"
    sb = f"{b:.1f}" if b is not None else "-"
    return f"{sa}/{sb}"


def _fmt_num(v: float | None) -> str:
    return f"{v:.1f}" if v is not None else "-"


def format_table(rows: list[dict[str, Any]]) -> str:
    """Format wave summaries as an aligned ASCII table."""
    headers = [
        "N",
        "agg_tok/s",
        "user_tok/s (p50/p10)",
        "pass_ms",
        "ttft_t1 ms (p50/p95)",
        "ttft_t2 ms (p50/p95)",
        "t1_ok",
        "t2_ok",
        "errs",
        "cut",
    ]
    data: list[list[str]] = []
    for r in rows:
        t1_ok = f"{r['correct_t1']}/{r['total_t1']}"
        t2_ok = f"{r['correct_t2']}/{r['total_t2']}" if r["total_t2"] > 0 else "-"
        data.append(
            [
                str(r["concurrency"]),
                _fmt_num(r["agg_tok_s"]),
                _fmt_pair(r["per_user_tok_s_p50"], r["per_user_tok_s_p10"]),
                _fmt_num(r["pass_time_ms_p50"]),
                _fmt_pair(r["ttft_t1_p50_ms"], r["ttft_t1_p95_ms"]),
                _fmt_pair(r["ttft_t2_p50_ms"], r["ttft_t2_p95_ms"]),
                t1_ok,
                t2_ok,
                str(r["errors"]),
                str(r.get("truncated", 0)),
            ]
        )
    widths = [max(len(headers[i]), *(len(row[i]) for row in data)) for i in range(len(headers))] if data else [len(h) for h in headers]
    sep = "-+-".join("-" * w for w in widths)
    lines = [
        " | ".join(headers[i].rjust(widths[i]) for i in range(len(headers))),
        sep,
    ]
    for row in data:
        lines.append(" | ".join(row[i].rjust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines)


def parse_concurrency_list(raw: str) -> list[int]:
    """Parse a comma-separated list of positive concurrency integers."""
    out: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        val = int(s)
        if val < 1:
            raise ValueError(f"concurrency value must be >= 1, got {val}")
        out.append(val)
    if not out:
        raise ValueError("concurrency list must not be empty")
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Multi-agent concurrent benchmark against an OpenAI-compatible /v1/chat/completions SSE server."
    )
    ap.add_argument(
        "-n",
        "--concurrency",
        default="1,8,32",
        help="Comma-separated concurrency levels (default: 1,8,32)",
    )
    ap.add_argument("--base-url", default="http://127.0.0.1:8080", help="Server base URL (default: http://127.0.0.1:8080)")
    ap.add_argument("--model", default=None, help="Model id (default: auto-discover from /v1/models)")
    ap.add_argument("--max-tokens", type=int, default=128, help="Max completion tokens per turn (default: 128)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    ap.add_argument("--turns", type=int, default=2, help="Number of turns per agent (default: 2)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic task seed (default: 42)")
    ap.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds (default: 300)")
    ap.add_argument(
        "--shared-prefix-tokens",
        type=int,
        default=0,
        help="Approximate shared system prefix size in tokens to exercise KV prefix cache sharing (default: 0)",
    )
    ap.add_argument("--api-key", default=None, help="Optional Bearer API key")
    ap.add_argument("--json-out", default=None, help="Optional path to write full JSON results")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    levels = parse_concurrency_list(args.concurrency)
    base_url = args.base_url.rstrip("/")
    model = args.model or discover_model(base_url, timeout=min(args.timeout, 30.0), api_key=args.api_key)

    summaries: list[dict[str, Any]] = []
    total_errors = 0

    for n in levels:
        summary, _ = run_wave(
            n,
            base_url=base_url,
            model=model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            turns=args.turns,
            seed=args.seed,
            timeout=args.timeout,
            shared_prefix_tokens=args.shared_prefix_tokens,
            api_key=args.api_key,
        )
        summaries.append(summary)
        total_errors += summary["errors"]

    print(f"agent_bench: base_url={base_url} model={model} turns={args.turns} max_tokens={args.max_tokens} shared_prefix_tokens={args.shared_prefix_tokens}")
    print(format_table(summaries))

    if args.json_out:
        payload = {
            "config": {
                "base_url": base_url,
                "model": model,
                "concurrency": levels,
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "turns": args.turns,
                "seed": args.seed,
                "timeout": args.timeout,
                "shared_prefix_tokens": args.shared_prefix_tokens,
            },
            "waves": summaries,
            "total_errors": total_errors,
        }
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    return 1 if total_errors > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
