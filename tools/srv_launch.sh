#!/usr/bin/env bash
# Trap-safe server launch helper for worker scripts & A/B runs (source or exec):
#   . tools/srv_launch.sh
#   srv_launch PORT LOGFILE -- python -u -m kyojin_core.server ... --port PORT
# Guarantees the server is reaped on EXIT/INT/TERM (zero orphan servers left behind!)
# and refuses the reserved gate port range 8900-8949 unless SRV_ALLOW_GATE_PORT=1.
#
# Standalone mode:
#   tools/srv_launch.sh PORT LOGFILE -- <server cmd...>  (runs until killed, traps EXIT/INT/TERM)

_SRV_LAUNCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=tools/srv_guard.sh
. "$_SRV_LAUNCH_DIR/srv_guard.sh"

_SRV_LAUNCH_PID=""
_SRV_LAUNCH_PORT=""
_SRV_LAUNCH_PIDFILE=""
_SRV_LAUNCH_LOG=""

srv_launch_cleanup() {
  if [[ -n "${_SRV_LAUNCH_PID:-}" || -n "${_SRV_LAUNCH_PORT:-}" ]]; then
    local sp="$_SRV_LAUNCH_PID" pt="$_SRV_LAUNCH_PORT" pf="$_SRV_LAUNCH_PIDFILE"
    _SRV_LAUNCH_PID="" _SRV_LAUNCH_PORT="" _SRV_LAUNCH_PIDFILE="" _SRV_LAUNCH_LOG=""
    srv_reap "$sp" "$pt" "$pf" >/dev/null 2>&1 || true
  fi
}

srv_launch() {
  local port="$1" logf="$2"; shift 2
  [[ "${1:-}" == "--" ]] && shift
  if [[ "${SRV_ALLOW_GATE_PORT:-0}" != "1" ]] && (( port >= 8900 && port <= 8949 )); then
    echo "[srv_launch] ERROR: port $port is in the reserved gate range 8900-8949 (use 8800-8899)" >&2
    return 2
  fi
  local pidf="${logf}.pid"
  srv_pre_launch "$port" "$pidf"
  "$@" > "$logf" 2>&1 &
  _SRV_LAUNCH_PID=$!
  _SRV_LAUNCH_PORT="$port"
  _SRV_LAUNCH_PIDFILE="$pidf"
  _SRV_LAUNCH_LOG="$logf"
  echo "$_SRV_LAUNCH_PID" > "$pidf"
  trap srv_launch_cleanup EXIT INT TERM
  SRV_PID="$_SRV_LAUNCH_PID"
}

srv_launch_wait() {  # [TIMEOUT_S=600] [OUT_FILE]
  srv_wait_health "$_SRV_LAUNCH_PORT" "$_SRV_LAUNCH_PID" "${1:-600}" "$_SRV_LAUNCH_LOG" "${2:-}"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  set -euo pipefail
  [[ $# -ge 4 ]] || { echo "Usage: $0 PORT LOGFILE -- <server cmd...>" >&2; exit 2; }
  srv_launch "$@"
  wait "$SRV_PID"
fi
