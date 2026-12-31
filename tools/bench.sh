#!/usr/bin/env bash
# One-command benchmark against a running server: tools/bench.sh [--base URL] [--model ID] [--reps N] [--json]
# Prints one Markdown block for a benchmark report (tools/bench.py on tools/matrix_bench.py).
exec python3 "$(cd "$(dirname "$0")" && pwd)/bench.py" "$@"
