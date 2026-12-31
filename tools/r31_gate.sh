#!/usr/bin/env bash
# R31 paired quality check of ANY op with a gain whose outputs are not bit-equal (generalises tools/w8_gate.sh, same verdict path):
# tools/approx_eval.py n>=100, same seed, arms OFF / OFF2 (noise floor, same state) / ON, one server per arm (restarted, reaped on exit).
#   tools/r31_gate.sh PACK DEVICE OUT  ON_ENV  [OFF_ENV]  e.g.  tools/r31_gate.sh ~/packs/q35 cuda out/win "KYOJIN_PF_SDPA_LR=1" "KYOJIN_PF_SDPA_LR=0"
# Arms may differ by concurrency instead of env (lone vs in-company): CONC_OFF=1 CONC_ON=4 with ON_ENV=X=Y OFF_ENV=X=Y (same value).
# Run it under the lane lock: gpulock <lane> tools/r31_gate.sh ...   Env: PYTHON, PORT (8800-8899), N (100), SEED (7), MAX_TOKENS (256),
#   MAX_DROP (0.0), CONC_OFF/CONC_ON (default 4), EXTRA_SERVER_ARGS. Exit 0 PASS (ON accuracy >= OFF beyond the OFF-vs-OFF2 noise), 2 FAIL, 1 tooling.
set -u
PACK="${1:?pack dir}"; DEV="${2:?device}"; OUT="${3:?out dir}"; ONE="${4:?ON env, e.g. KYOJIN_X=1}"; OFFE="${5:-}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
PY="${PYTHON:-python3}"; PORT="${PORT:-8851}"; N="${N:-100}"; SEED="${SEED:-7}"; MT="${MAX_TOKENS:-256}"; MD="${MAX_DROP:-0.0}"
CO="${CONC_OFF:-4}"; CN="${CONC_ON:-4}"
mkdir -p "$OUT"; SRV=""
stop() { [ -n "$SRV" ] && kill "$SRV" 2>/dev/null && wait "$SRV" 2>/dev/null; SRV=""; }
trap stop EXIT INT TERM
log() { printf '[r31_gate %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
arm() {  # arm TAG ENV CONC
  tag="$1"; e="$2"; c="$3"
  env ${e:+"$e"} "$PY" -u -m kyojin_core.server --model "$PACK" --device "$DEV" --port "$PORT" ${EXTRA_SERVER_ARGS:-} >"$OUT/$tag.srv.log" 2>&1 &
  SRV=$!
  for _ in $(seq 1 450); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; kill -0 "$SRV" 2>/dev/null || { log "$tag: server died"; tail -5 "$OUT/$tag.srv.log"; return 1; }; sleep 2; done
  log "$tag up (${e:-default}, concurrency $c)"
  "$PY" tools/approx_eval.py run --base-url "http://127.0.0.1:$PORT" --n "$N" --seed "$SEED" --max-tokens "$MT" --concurrency "$c" --label "$tag" --out "$OUT/$tag.json" >"$OUT/$tag.log" 2>&1 || { log "$tag: eval failed"; stop; return 1; }
  stop
}
arm off "$OFFE" "$CO" && arm off2 "$OFFE" "$CO" && arm on "$ONE" "$CN" || exit 1
"$PY" tools/approx_eval.py compare "$OUT/off.json" "$OUT/on.json" --off2 "$OUT/off2.json" --max-drop "$MD" --json-out "$OUT/verdict.json"
rc=$?; log "verdict rc=$rc (0 PASS, 2 FAIL) -> $OUT/verdict.json"; exit $rc
