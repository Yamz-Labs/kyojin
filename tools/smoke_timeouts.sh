# Timeout helpers of tools/smoke_matrix.sh (sourced inside run_one_model, which runs in its own bash -c).
# The weight load of a 150+ GB pack from a cold SSD is paid by the FIRST request (lazy pages), not before /health: that time must neither kill the
# warmup nor eat the hard timeout of the bench. The bench --budget-s (the measurement) is untouched.

smoke_warm_max_s() { echo "${SMOKE_WARM_MAX_S:-900}"; }            # the warmup request may take this long (cold weights)

# smoke_hard_s FAST WARM_S -> hard timeout of the matrix_bench run: the base (360 fast / 900 full) plus the seconds the warmup took beyond a warm model (30 s)
smoke_hard_s() {
  local fast="$1" warm="${2:-0}" base extra
  base="${SMOKE_HARD_BASE_S:-$([[ "$fast" -eq 1 ]] && echo 360 || echo 900)}"
  extra=$(( warm > 30 ? warm - 30 : 0 ))
  echo $(( base + extra ))
}
