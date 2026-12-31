#!/bin/bash
# ext_cached_build.sh <cuda|rocm> <python> [build args...]
# Build kyojin_ext in the current checkout, or reuse an identical build from the per-host cache.
# Key = git tree of kyojin_core/ext/csrc + blob of kyojin_core/ext/build.py + backend + toolchain tag:
# same key = same sources and build script, so the cached .so is the one the build would produce.
# Saves the 15-20 min exl3_dec.cu compile whenever another worktree / gate already built these sources
# (gates alternate baseline and candidate in one worktree: without the cache each switch rebuilds).
# Env: KYOJIN_EXT_CACHE (default ~/work/ext-cache), KYOJIN_EXT_CACHE_KEEP (default 12 per backend),
#      KYOJIN_EXT_CACHE_TAG (extra key part, e.g. a toolchain version; default empty), KYOJIN_EXT_CACHE=off disables.
# Writes .built_<backend>_ext = csrc tree hash (the marker tools/gate_queue.sh prepare() checks).
set -euo pipefail
tag="$1"; py="$2"; shift 2
case "$tag" in cuda|rocm) ;; *) echo "ext_cached_build: backend must be cuda|rocm" >&2; exit 2 ;; esac
out="kyojin_core/ext/_build/$tag/kyojin_ext.so"
ext_h="$(git rev-parse HEAD:kyojin_core/ext/csrc)"
bp_h="$(git rev-parse HEAD:kyojin_core/ext/build.py 2>/dev/null || echo none)"
dirty="$(git status --porcelain -- kyojin_core/ext/csrc kyojin_core/ext/build.py)"
# the toolchain is part of the key: interpreter path + torch version/compiled-against CUDA/HIP (ABI of the .so)
tc="$("$py" -c 'import sys, torch; print(sys.executable, torch.__version__, torch.version.cuda, getattr(torch.version, "hip", None))' 2>/dev/null || echo unknown) ${CUDA_HOME:-} ${ROCM_PATH:-} ${TORCH_CUDA_ARCH_LIST:-} ${PYTORCH_ROCM_ARCH:-}"
tc_h="$(printf '%s' "$tc" | cksum | cut -d' ' -f1)"
key="${tag}_${ext_h:0:16}_${bp_h:0:12}_tc${tc_h}${KYOJIN_EXT_CACHE_TAG:+_$KYOJIN_EXT_CACHE_TAG}"
cdir="${KYOJIN_EXT_CACHE:-$HOME/work/ext-cache}/$tag"
[[ "${KYOJIN_EXT_CACHE_PRINT_KEY:-0}" == 1 ]] && { echo "$cdir/$key.so"; exit 0; }
use_cache=1
[[ "${KYOJIN_EXT_CACHE:-}" == off || -n "$dirty" ]] && use_cache=0   # uncommitted ext edits: never read or write the cache

if [[ $use_cache -eq 1 && -f "$cdir/$key.so" ]]; then
  mkdir -p "$(dirname "$out")"
  cp "$cdir/$key.so" "$out.tmp.$$" && mv -f "$out.tmp.$$" "$out"
  echo "$ext_h" > ".built_${tag}_ext"
  touch "$cdir/$key.so"   # LRU
  echo "[ext_cache] hit $key"
  exit 0
fi

PYTHONPATH=. "$py" -m kyojin_core.ext.build "$@"
echo "$ext_h" > ".built_${tag}_ext"
if [[ $use_cache -eq 1 ]]; then
  mkdir -p "$cdir"
  cp "$out" "$cdir/$key.so.tmp.$$" && mv -f "$cdir/$key.so.tmp.$$" "$cdir/$key.so"
  ls -t "$cdir"/*.so 2>/dev/null | tail -n +$(( ${KYOJIN_EXT_CACHE_KEEP:-12} + 1 )) | xargs -r rm -f
  echo "[ext_cache] stored $key"
fi
