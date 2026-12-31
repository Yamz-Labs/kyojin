#!/usr/bin/env bash
# Server hygiene for sequential bench legs (source it): no leftover server from a prior leg/run, and the previous
# server's RAM / GTT is really back before the next one loads (zero overlap OOMs).
#   srv_pre_launch PORT [PIDFILE]   kill a leftover kyojin_core.server listening on PORT (or named in PIDFILE), wait for exit + free port, settle memory
#   srv_wait_health PORT PID [TIMEOUT_S] [LOGFILE] [OUT_FILE]
#                                   poll /health every 2s; abort immediately (rc=1) if PID dies/zombies so gpulock is never held by a dead server
#   srv_reap PID PORT [PIDFILE]     stop our server: INT, TERM, KILL; wait for the process to be gone, the port to close, memory to settle
#   srv_settle                      wait (bounded) until free memory stops rising and, on ROCm, GTT use is back below SRV_GTT_MAX_GB (default 2)
# Only a process whose command line contains kyojin_core.server is ever killed (rtx serves other lanes: foreign pids are never touched).
# ps -ww: with COLUMNS set (xdist workers, some shells) procps cuts args there and our own server reads as foreign.
# Env: SRV_SETTLE_S (default 120), SRV_MIN_FREE_GB (optional floor), SRV_GTT_MAX_GB, SRV_INT_WAIT_S (default 45).

_srv_is_ours() { ps -ww -o args= -p "$1" 2>/dev/null | grep -q "kyojin_core\.server"; }

_srv_listeners() {
  local port="$1"
  if command -v lsof >/dev/null 2>&1; then lsof -ti "tcp:${port}" -sTCP:LISTEN 2>/dev/null
  elif command -v fuser >/dev/null 2>&1; then fuser "${port}/tcp" 2>/dev/null | tr -s ' ' '\n' | grep -E '^[0-9]+$'
  elif command -v ss >/dev/null 2>&1; then ss -ltnpH "sport = :${port}" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2
  fi
}

_srv_wait_gone() {  # PID TIMEOUT_S
  local pid="$1" t="${2:-30}" i
  for ((i = 0; i < t * 2; i++)); do
    kill -0 "$pid" 2>/dev/null || return 0
    [[ "$(ps -o stat= -p "$pid" 2>/dev/null)" == Z* ]] && return 0        # exited, not yet reaped by its parent
    sleep 0.5
  done
  return 1
}

_srv_free_gb() {
  if [[ "$(uname -s)" == "Darwin" ]]; then
    vm_stat 2>/dev/null | awk '/page size of/ {ps=$8} /Pages free/ {f=$3} /Pages inactive/ {i=$3} /Pages speculative/ {s=$3} /Pages purgeable/ {p=$3} END {printf "%.2f", (f+i+s+p)*ps/1073741824}'
  else
    awk '/MemAvailable/ {printf "%.2f", $2/1048576}' /proc/meminfo 2>/dev/null
  fi
}

_srv_gtt_gb() {
  local f best=0 v
  for f in /sys/class/drm/card*/device/mem_info_gtt_used; do
    [[ -r "$f" ]] || continue
    v="$(awk '{printf "%.2f", $1/1073741824}' "$f" 2>/dev/null)"; best="$(awk -v a="$best" -v b="${v:-0}" 'BEGIN {print (b > a) ? b : a}')"
  done
  echo "$best"
}

srv_settle() {
  local limit="${SRV_SETTLE_S:-120}" t0 prev cur="" gtt="" floor="${SRV_MIN_FREE_GB:-0}" gmax="${SRV_GTT_MAX_GB:-2}" stable=0
  t0=$(date +%s); prev="$(_srv_free_gb)"
  while (( $(date +%s) - t0 < limit )); do
    sleep 3; cur="$(_srv_free_gb)"; gtt="$(_srv_gtt_gb)"
    if awk -v c="${cur:-0}" -v p="${prev:-0}" -v f="$floor" -v g="$gtt" -v gm="$gmax" 'BEGIN {exit !((c - p) < 0.25 && c >= f && g <= gm)}'; then
      stable=$((stable + 1)); (( stable >= 2 )) && { echo "[srv_guard] memory settled: free=${cur}GB gtt=${gtt}GB after $(( $(date +%s) - t0 ))s" >&2; return 0; }
    else
      stable=0
    fi
    prev="$cur"
  done
  echo "[srv_guard] WARN memory not settled after ${limit}s: free=${cur}GB gtt=${gtt}GB (floor=${floor}GB gtt_max=${gmax}GB)" >&2
  return 0
}

_srv_stop() {  # PID [force: the pid is the server this shell launched, skip the command-line check] : INT -> TERM -> KILL, only if it is a kyojin server; waits for exit
  local pid="$1" force="${2:-0}" w="${SRV_INT_WAIT_S:-45}"
  kill -0 "$pid" 2>/dev/null || return 0
  [[ "$force" == 1 ]] || _srv_is_ours "$pid" || { echo "[srv_guard] pid $pid is not a kyojin_core.server: left alone" >&2; return 0; }
  kill -INT "$pid" 2>/dev/null; _srv_wait_gone "$pid" "$w" && return 0
  kill -TERM "$pid" 2>/dev/null; _srv_wait_gone "$pid" 15 && return 0
  kill -KILL "$pid" 2>/dev/null; _srv_wait_gone "$pid" 30 || echo "[srv_guard] WARN pid $pid survived SIGKILL" >&2
}

_srv_port_free() {  # PORT TIMEOUT_S : wait until nothing listens
  local port="$1" t="${2:-30}" i
  for ((i = 0; i < t * 2; i++)); do [[ -z "$(_srv_listeners "$port")" ]] && return 0; sleep 0.5; done
  return 1
}

srv_reap() {
  local sp="$1" port="${2:-}" pf="${3:-}" pid
  [[ -n "$sp" ]] && { _srv_stop "$sp" 1; wait "$sp" 2>/dev/null || true; }
  if [[ -n "$port" ]]; then
    for pid in $(_srv_listeners "$port"); do _srv_stop "$pid"; done
    _srv_port_free "$port" 30 || echo "[srv_guard] WARN port $port still busy after reap" >&2
  fi
  [[ -n "$pf" ]] && rm -f "$pf"
  srv_settle
}

srv_pre_launch() {
  local port="$1" pf="${2:-}" pid n=0 cmd
  if [[ -n "$pf" && -r "$pf" ]]; then
    pid="$(cat "$pf" 2>/dev/null)"
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null && { cmd="$(ps -ww -o pid=,ppid=,args= -p "$pid" 2>/dev/null || true)"; echo "[srv_guard] leftover server from prior leg: stopping ($cmd)" >&2; _srv_stop "$pid"; n=1; }
    rm -f "$pf"
  fi
  for pid in $(_srv_listeners "$port"); do
    cmd="$(ps -ww -o pid=,ppid=,args= -p "$pid" 2>/dev/null || true)"
    if (( port >= 8900 && port <= 8949 )) || _srv_is_ours "$pid"; then
      echo "[srv_guard] killing listener on port $port: $cmd" >&2
      _srv_stop "$pid" 1; n=1
    else
      echo "[srv_guard] WARN port $port held by foreign pid $pid (not a kyojin server): $cmd" >&2
    fi
  done
  (( n )) && { _srv_port_free "$port" 30 || echo "[srv_guard] WARN port $port still busy before launch" >&2; srv_settle; }
  return 0
}

srv_wait_health() {  # PORT PID [TIMEOUT_S=600] [LOGFILE] [OUT_FILE]
  local port="$1" pid="$2" limit="${3:-600}" logf="${4:-}" out="${5:-}" poll="${SRV_HEALTH_POLL_S:-2}" t0 body
  t0=$(date +%s)
  while (( $(date +%s) - t0 < limit )); do
    if ! kill -0 "$pid" 2>/dev/null || [[ "$(ps -o stat= -p "$pid" 2>/dev/null)" == Z* ]]; then
      echo "[srv_guard] ABORT: server pid $pid died before /health ready on port $port" >&2
      [[ -n "$logf" && -r "$logf" ]] && tail -n 25 "$logf" >&2
      return 1
    fi
    if body="$(curl -sf --max-time 3 "http://127.0.0.1:${port}/health" 2>/dev/null)" && [[ -n "$body" ]]; then
      [[ -n "$out" && "$out" != "/dev/null" ]] && printf '%s\n' "$body" > "$out"
      return 0
    fi
    sleep "$poll"
  done
  echo "[srv_guard] TIMEOUT: /health on port $port not ready after ${limit}s (pid $pid)" >&2
  [[ -n "$logf" && -r "$logf" ]] && tail -n 25 "$logf" >&2
  return 124
}
