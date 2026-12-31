#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Reproducible served HTTP benchmark for Kyojin V2.
# Usage: bash benchmarks/repro.sh --base http://localhost:8080/v1 --reps 3
set -euo pipefail

BASE="http://127.0.0.1:8080/v1"
REPS=3
MAX_TOKENS=256

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) BASE="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--base http://127.0.0.1:8080/v1] [--reps 3] [--max-tokens 256]"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HEALTH_URL="${BASE%/v1}/health"

echo "## Kyojin V2 Reproducible Benchmark"
echo
python3 - "$HEALTH_URL" "$BASE" "$REPS" "$MAX_TOKENS" <<'PY'
import json, statistics, sys, time, urllib.request

health_url, base, reps, max_tok = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])

with urllib.request.urlopen(urllib.request.Request(health_url, headers={"Sec-Fetch-Site": "none"}), timeout=10) as r:   # served under any host name
    h = json.loads(r.read().decode())

model = h.get("model", "unknown")
print(f"- **Model**: `{model}` (`family={h.get('family')}`, `device={h.get('device')}`, `ctx={h.get('ctx')}`, `native={h.get('native')}`)")
print(f"- **Engine**: `{h.get('engine', 'kyojin_core')}` | **Max tokens**: `{max_tok}` | **Reps**: `{reps}`")
print()

prompts = {
    "prose": "Write a clear, detailed technical explanation of how speculative decoding preserves the exact output distribution of the target model.",
    "code": "Write a complete, self-contained Python implementation of an LRU cache with O(1) get and put operations using a doubly linked list and hash map, including unit tests.",
}

print("| Prompt | Median Decode (tok/s) | Median TTFT (ms) | Samples (tok/s) |")
print("|---|---:|---:|---|")

for name, text in prompts.items():
    speeds, ttfts = [], []
    # 1 warmup pass
    for i in range(reps + 1):
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": max_tok,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode()
        req = urllib.request.Request(
            f"{base.rstrip('/')}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        t_first = None
        n_tok = 0                                        # the server's own count: an event may carry no text or several tokens
        t_last = t0
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except json.JSONDecodeError:
                    continue
                n_tok = (ev.get("usage") or {}).get("completion_tokens") or n_tok
                ch = (ev.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    t_last = time.perf_counter()
                    if t_first is None:
                        t_first = t_last
        if i == 0:
            continue  # skip warmup
        if t_first is not None and n_tok > 1 and t_last > t_first:
            speeds.append((n_tok - 1) / (t_last - t_first))
            ttfts.append((t_first - t0) * 1000.0)
    med_s = statistics.median(speeds) if speeds else 0.0
    med_t = statistics.median(ttfts) if ttfts else 0.0
    raw_s = ", ".join(f"{x:.1f}" for x in speeds)
    print(f"| {name} | **{med_s:.1f}** | {med_t:.0f} | {raw_s} |")
PY
