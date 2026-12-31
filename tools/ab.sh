#!/usr/bin/env bash
# Mandatory interleaved A/B harness:
# Takes the gpulock per arm run (each rep), runs A/B/A/B/A/B interleaved, computes median + half-range spread,
# and REFUSES (exit 2) if base-vs-base spread > --max-spread (default 0.02 = 2%).
#
# Usage:
#   tools/ab.sh --machine mac|rtx|strix2|strix1 [--reps 3] [--max-spread 0.02] \
#     [--higher-is-better|--lower-is-better] [--env-a "K=V ..."] [--env-b "K=V ..."] \
#     [--no-lock] -- <cmd returning a single numeric metric on its last line>
#
# Example:
#   tools/ab.sh --machine strix2 --env-a "FOO=0" --env-b "FOO=1 BAR=2" -- bash my_bench.sh
set -euo pipefail

# Ports 8900-8949 are reserved exclusively for gates (tools/smoke_matrix.sh).
if [[ -n "${KYOJIN_PORT:-}" ]] && (( KYOJIN_PORT >= 8900 && KYOJIN_PORT <= 8949 )); then
  echo "ERROR: KYOJIN_PORT=$KYOJIN_PORT is in the reserved gate range 8900-8949" >&2
  exit 2
fi

_AB_CHILD=""
_ab_cleanup() {
  local rc=$?
  if [[ -n "${_AB_CHILD:-}" ]] && kill -0 "$_AB_CHILD" 2>/dev/null; then
    kill -TERM -- "-$_AB_CHILD" 2>/dev/null || kill -TERM "$_AB_CHILD" 2>/dev/null || true
    sleep 1
    kill -KILL -- "-$_AB_CHILD" 2>/dev/null || kill -KILL "$_AB_CHILD" 2>/dev/null || true
  fi
  # Reap any direct child jobs (e.g. a server spawned by the arm command) so no orphan survives EXIT/INT/TERM.
  local p
  for p in $(jobs -p 2>/dev/null || true); do
    kill -TERM "$p" 2>/dev/null || true
  done
  exit "$rc"
}
trap _ab_cleanup EXIT INT TERM

MACHINE=""
REPS=3
MAX_SPREAD=0.02
HIGHER=1
ENV_A=""
ENV_B=""
USE_LOCK=1
PRIO="${GPULOCK_PRIO:-normal}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --machine) MACHINE="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --max-spread) MAX_SPREAD="$2"; shift 2 ;;
    --higher-is-better) HIGHER=1; shift ;;
    --lower-is-better) HIGHER=0; shift ;;
    --env-a) ENV_A="$2"; shift 2 ;;
    --env-b) ENV_B="$2"; shift 2 ;;
    --prio) PRIO="$2"; shift 2 ;;
    --no-lock) USE_LOCK=0; shift ;;
    --) shift; break ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$MACHINE" ]] || { echo "ERROR: --machine mac|rtx|strix2|strix1 required" >&2; exit 2; }
[[ $# -gt 0 ]] || { echo "ERROR: command after -- required" >&2; exit 2; }

# The gpulock is taken PER ARM RUN (each A / B rep), not around the whole script: other lanes' micro / normal jobs get the GPU between two reps
# instead of waiting for the whole A/B (a 6-rep run used to hold the box for an hour). Interleaving is kept; the price is that a waiter may run
# between two reps, so base-vs-base spread (REFUSED above --max-spread) is the guard against a disturbed rep. A caller that already holds the lock
# (gpulock ... tools/ab.sh) sets _AB_LOCKED=1 or passes --no-lock.
LOCK=()
if [[ "$USE_LOCK" -eq 1 && -z "${_AB_LOCKED:-}" ]]; then
  LOCK_BIN="${GPULOCK_BIN:-$HOME/work/locks/gpulock}"
  [[ -x "$LOCK_BIN" ]] || { echo "ERROR: gpulock not found at $LOCK_BIN" >&2; exit 2; }
  export GPULOCK_PRIO="$PRIO"
  LOCK=("$LOCK_BIN" "$MACHINE")
fi

run_one() {
  local env_str="$1"; shift
  local out val
  if [[ -n "$env_str" ]]; then
    # shellcheck disable=SC2086
    out="$(${LOCK[@]+"${LOCK[@]}"} env $env_str "$@" 2>&1)"
  else
    out="$(${LOCK[@]+"${LOCK[@]}"} "$@" 2>&1)"
  fi
  val="$(printf '%s\n' "$out" | awk 'NF{last=$NF} END{print last}')"
  if ! [[ "$val" =~ ^-?[0-9]+([.][0-9]+)?$ ]]; then
    echo "ERROR: non-numeric last token '$val' from command output:" >&2
    printf '%s\n' "$out" | tail -n 10 >&2
    exit 1
  fi
  printf '%s\n' "$val"
}

A_VALS=()
B_VALS=()
for ((r = 1; r <= REPS; r++)); do
  va="$(run_one "$ENV_A" "$@")"
  A_VALS+=("$va")
  printf '[ab rep %d/%d] A=%s\n' "$r" "$REPS" "$va" >&2
  vb="$(run_one "$ENV_B" "$@")"
  B_VALS+=("$vb")
  printf '[ab rep %d/%d] B=%s\n' "$r" "$REPS" "$vb" >&2
done

python3 - "$MAX_SPREAD" "$HIGHER" "${A_VALS[*]}" "${B_VALS[*]}" <<'PY'
import statistics, sys

max_spread = float(sys.argv[1])
higher = int(sys.argv[2]) == 1
a = [float(x) for x in sys.argv[3].split()]
b = [float(x) for x in sys.argv[4].split()]

def stats(xs):
    med = statistics.median(xs)
    sp = (max(xs) - min(xs)) / (2.0 * abs(med)) if len(xs) >= 2 and med != 0 else 0.0
    return med, sp

am, asp = stats(a)
bm, bsp = stats(b)
delta = ((bm - am) / am * 100.0) if am != 0 else 0.0
good = (bm > am) if higher else (bm < am)
verdict = "WIN" if (good and abs(delta) > max(asp, bsp) * 100.0) else "FLAT/LOSS"

print(f"A: med={am:.4f} spread={asp*100:.2f}% samples={a}")
print(f"B: med={bm:.4f} spread={bsp*100:.2f}% samples={b}")
print(f"DELTA: {delta:+.2f}% ({'higher' if higher else 'lower'} is better) | base_spread={asp*100:.2f}% (limit {max_spread*100:.2f}%)")
if asp > max_spread:
    print(f"VERDICT: REFUSED (base-vs-base spread {asp*100:.2f}% > {max_spread*100:.2f}% limit; noisy run, rerun clean!)")
    sys.exit(2)
print(f"VERDICT: {verdict}")
PY
