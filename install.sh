#!/bin/sh
# SPDX-License-Identifier: MIT
# One-command installer for Kyojin V2:
#   curl -fsSL https://raw.githubusercontent.com/Yamz-Labs/kyojin/main/install.sh | sh
#
# Overrides: KYOJIN_HOME, KYOJIN_BIN_DIR, KYOJIN_PYTHON, KYOJIN_EXTRAS,
#            KYOJIN_REPO_URL, KYOJIN_INSTALL_REQ, KYOJIN_DRY_RUN=1
#            KYOJIN_PREBUILT_URL (where the ready-made engine is), KYOJIN_BUILD_FROM_SOURCE=1 (compile instead),
#            KYOJIN_NO_UV=1 (install the packages with pip)
set -eu

OS="$(uname -s 2>/dev/null || printf unknown)"
REPO_URL="${KYOJIN_REPO_URL:-git+https://github.com/Yamz-Labs/kyojin}"
TARBALL_URL="https://github.com/Yamz-Labs/kyojin/archive/refs/heads/main.tar.gz"   # the same code, for a machine without git
HOME_DIR="${KYOJIN_HOME:-$HOME/.kyojin}"
VENV="$HOME_DIR/venv"
BIN_DIR="${KYOJIN_BIN_DIR:-$HOME/.local/bin}"

fail() {
  echo "kyojin install: $1" >&2
  exit 1
}

# On a Mac without Apple's command line tools, /usr/bin/git and /usr/bin/python3 only open a dialog that asks to install them.
real_command() {
  found="$(command -v "$1" 2>/dev/null)" || return 1
  case "$OS:$found" in
    Darwin:/usr/bin/*) xcode-select -p >/dev/null 2>&1 ;;
  esac
}

# AMD cards: the engine needs AMD's own torch, and the SDK that compiles its kernels. The versions we test (docker/Dockerfile has the same).
ROCM_TORCH="2.12.0a0+rocm7.13.0a20260411"
ROCM_SDK="7.14.0a20260612"

# The ready-made engine (kyojin_core/ext/prebuilt.py) is tied to Python and torch: ABI key py{XY}-torch{version}-{cu|rocm}-{CPU}.
# NVIDIA: the torch of docker/Dockerfile.cuda. AMD: ROCM_TORCH above.
PREBUILT_PYTHON="3.12"
TORCH_VERSION="2.11.0"
PREBUILT_CUDA="cu128"
KYOJIN_RELEASE="v2.0.0"
PREBUILT_URL="${KYOJIN_PREBUILT_URL:-https://github.com/Yamz-Labs/kyojin/releases/download/$KYOJIN_RELEASE}"

# The card's target from the Linux driver, no ROCm tool needed: gfx_target_version 110501 is gfx1151. KYOJIN_ROCM_ARCH wins.
amd_arch() {
  if [ -n "${KYOJIN_ROCM_ARCH:-}" ]; then
    printf '%s\n' "$KYOJIN_ROCM_ARCH"
    return 0
  fi
  best=0
  for f in "${KYOJIN_KFD:-/sys/class/kfd/kfd/topology/nodes}"/*/properties; do
    [ -r "$f" ] || continue
    v="$(sed -n 's/^gfx_target_version //p' "$f")"
    [ "${v:-0}" -gt "$best" ] && best="$v"
  done
  [ "$best" -gt 0 ] || return 1
  printf 'gfx%d%x%x\n' $((best / 10000)) $((best / 100 % 100)) $((best % 100))
}

# 3.11+, and native on Apple Silicon (MLX has no build for an Intel Python under Rosetta).
python_ok() {
  real_command "$1" && "$1" -c 'import platform, sys
raise SystemExit(0 if sys.version_info >= (3, 11) and (sys.platform != "darwin" or platform.machine() == "arm64") else 1)' >/dev/null 2>&1
}

find_python() {
  if [ -n "${KYOJIN_PYTHON:-}" ]; then
    if command -v "$KYOJIN_PYTHON" >/dev/null 2>&1 && \
       python_ok "$KYOJIN_PYTHON"; then
      printf '%s\n' "$KYOJIN_PYTHON"
      return 0
    fi
    return 1
  fi
  for candidate in ${PYTHONS:-python3.13 python3.12 python3.11 python3.14 python3}; do
    if command -v "$candidate" >/dev/null 2>&1 && \
       python_ok "$candidate"; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

# uv: the one on the PATH, else fetched into HOME_DIR with its download cache.
get_uv() {
  [ -z "${UV_BIN:-}" ] || return 0
  if command -v uv >/dev/null 2>&1; then
    UV_BIN=uv
    return 0
  fi
  if [ ! -x "$HOME_DIR/uv/uv" ]; then
    command -v curl >/dev/null 2>&1 || return 1
    echo "kyojin install: fetching uv (https://astral.sh/uv) into $HOME_DIR/uv"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME_DIR/uv" UV_NO_MODIFY_PATH=1 sh || true
    [ -x "$HOME_DIR/uv/uv" ] || return 1
  fi
  UV_BIN="$HOME_DIR/uv/uv"
  export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME_DIR/uv/cache}"
}

# No usable Python (stock macOS ships 3.9) or no venv module (Debian and Ubuntu split it out): uv brings its own Python, inside HOME_DIR.
uv_venv() {
  get_uv || fail "no Python 3.11+ with venv found, and uv (which brings one) could not be downloaded. Check the internet connection and curl, or install Python 3.11+ from https://www.python.org/downloads/, then run this again."
  rm -rf "$VENV"
  UV_PYTHON_INSTALL_DIR="$HOME_DIR/python" "$UV_BIN" venv --seed --python-preference only-managed --python "${UV_PY:-3.13}" "$VENV" ||
    fail "uv could not install Python ${UV_PY:-3.13} (see the error above). Check the internet connection and the free disk space, then run this again."
}

# `pip install` through uv (several times faster), pip when uv is not there or fails. A configured pip index is pip's business.
pkg_install() {
  if [ "${KYOJIN_NO_UV:-0}" != 1 ] && [ -z "${PIP_INDEX_URL:-}${PIP_EXTRA_INDEX_URL:-}" ] && get_uv; then
    "$UV_BIN" pip install --python "$VENV/bin/python" "$@" && return 0
    echo "kyojin install: uv could not install that, trying pip" >&2
  fi
  "$VENV/bin/python" -m pip install "$@"
}

nvcc_path() {
  root="${CUDA_HOME:-${CUDA_PATH:-}}"
  if [ -n "$root" ] && [ -x "$root/bin/nvcc" ]; then
    echo "$root/bin/nvcc"
  elif command -v nvcc >/dev/null 2>&1; then
    command -v nvcc
  elif [ -z "$root" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
    echo /usr/local/cuda/bin/nvcc
  else
    return 1
  fi
}

# The torch build of the toolkit's major version, which is what compiles with it; nothing when there is no toolkit or no such build.
toolkit_cuda() {
  nvcc="$(nvcc_path)" || return 0
  case "$("$nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p')" in
    12) echo cu128 ;;
    13) echo cu130 ;;
  esac
}

# $1 = cu128 or cu130. Without it (mirror, no network to that index) the requirement below takes the current torch, as before.
pinned_torch() {
  pkg_install "torch==$TORCH_VERSION+$1" --index-url "https://download.pytorch.org/whl/$1" ||
    echo "kyojin install: torch $TORCH_VERSION ($1) is not available here, taking the current torch" >&2
}

# What compiling needs. Not asked for when the ready-made engine is used.
need_toolkit() {
  case ",$EXTRAS," in
    *,cuda,*)
      nvcc_path >/dev/null ||
        fail "the CUDA toolkit (nvcc) is needed to compile the engine for your card. Install it from https://developer.nvidia.com/cuda-downloads, then run this again."
      command -v c++ >/dev/null 2>&1 || command -v g++ >/dev/null 2>&1 ||
        fail "a C++ compiler is needed to compile the engine for your card. Install it (Debian, Ubuntu: sudo apt install build-essential), then run this again."
      ;;
  esac
}

py_version() {
  "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true
}

# libckmla.so, the Strix Halo prefill attention library. The ready-made engine holds it; a compiled one builds it here. Without it
# the Triton kernels serve, slower: nothing here stops the install.
build_ckmla() {
  ckmla="${EXL3_CKMLA_SO:-${XDG_CACHE_HOME:-$HOME/.cache}/kyojin/ck-fmha/libckmla.so}"
  [ ! -s "$ckmla" ] || return 0
  echo "kyojin install: compiling the attention library (libckmla.so)"
  if ck_sh="$("$VENV/bin/python" -P -c 'from kyojin_core.ext import prebuilt; print(prebuilt.PKG / "ext" / "ck_fmha" / "build_mla.sh")')" &&
    sdk="$("$VENV/bin/rocm-sdk" path --root)" &&
    PATH="$VENV/bin:$PATH" EXL3_ROCM_SDK="$sdk" EXL3_CKMLA_OUT="$ckmla" bash "$ck_sh"; then
    :
  else
    echo "kyojin install: warning: libckmla.so was not built (see above). Kyojin works, long prompts are read more slowly." >&2
  fi
}

# True when the release lists an engine for this card, this torch and Python $1, on this system. The download is checked for real later.
prebuilt_listed() {
  [ -n "${MANIFEST:-}" ] || return 1
  case ",$EXTRAS," in
    *,cuda,*) gpu="sm_$(printf '%s' "${CAP:-}" | tr -d '. ')"; torch="$TORCH_VERSION-$PREBUILT_CUDA" ;;
    *) gpu="${GFX:-}"; torch="$(printf '%s' "$ROCM_TORCH" | tr + -)" ;;
  esac
  line="$(printf '%s\n' "$MANIFEST" | grep -F "\"key\": \"py$(printf '%s' "$1" | tr -d .)-torch$torch-$(uname -m)\"")" || return 1
  case "$line" in *"\"$gpu\""*) ;; *) return 1 ;; esac
  need="$(printf '%s\n' "$line" | sed -n 's/.*"glibc": "\([0-9]*\.[0-9]*\)".*/\1/p')"
  [ -n "$need" ] || return 0
  have="$(getconf GNU_LIBC_VERSION 2>/dev/null | sed 's/^glibc //')"
  [ -n "$have" ] || return 1
  [ "${have%%.*}" -gt "${need%%.*}" ] || { [ "${have%%.*}" -eq "${need%%.*}" ] && [ "${have#*.}" -ge "${need#*.}" ]; }
}

if [ -n "${KYOJIN_EXTRAS:-}" ]; then
  EXTRAS="$KYOJIN_EXTRAS"
else
  case "$OS" in
    Darwin)
      if [ "$(uname -m)" != arm64 ]; then
        [ "$(sysctl -n sysctl.proc_translated 2>/dev/null)" = 1 ] &&
          fail "this terminal runs under Rosetta. Open a terminal without Rosetta (Finder, Get Info on the app), then run this again."
        fail "on a Mac, Kyojin needs Apple Silicon (M1 or later); this one has an Intel processor."
      fi
      EXTRAS="mlx,chat,add"
      ;;
    *)
      # a leftover nvidia-smi without a card must not hide a Strix Halo
      if command -v nvidia-smi >/dev/null 2>&1 && { nvidia-smi -L >/dev/null 2>&1 || [ "$(amd_arch)" != gfx1151 ]; }; then
        EXTRAS="cuda,chat,add"
      elif [ "$(amd_arch)" = gfx1151 ] || command -v rocm-smi >/dev/null 2>&1 || command -v rocminfo >/dev/null 2>&1; then
        EXTRAS="rocm,chat,add"
      else
        EXTRAS="torch,chat,add"
      fi
      ;;
  esac
fi

case ",$EXTRAS," in
  *,rocm,*)
    GFX="$(amd_arch)" || GFX=""
    [ "$GFX" = gfx1151 ] ||
      fail "AMD support is for Strix Halo (gfx1151) today, and this card is ${GFX:-not visible to the driver}. docker/Dockerfile shows how to build for another card."
    PYTHONS="python3.12 python3.11 python3.14"   # AMD's torch has no build for 3.13
    UV_PY=3.12
    ;;
esac

if ! PYTHON="$(find_python)"; then
  if [ -n "${KYOJIN_PYTHON:-}" ]; then
    fail "KYOJIN_PYTHON=$KYOJIN_PYTHON is not a Python 3.11+ interpreter for this machine. Unset it to let the installer find or fetch one."
  fi
  PYTHON=""
fi

case "$REPO_URL" in
  git+*)
    if ! real_command git; then
      [ -z "${KYOJIN_REPO_URL:-}" ] || fail "KYOJIN_REPO_URL=$KYOJIN_REPO_URL needs git, which is not installed."
      REPO_URL="$TARBALL_URL"
    fi
    ;;
esac
if [ -n "${KYOJIN_INSTALL_REQ:-}" ]; then
  REQUIREMENT="$KYOJIN_INSTALL_REQ"
else
  REQUIREMENT="kyojin-core[$EXTRAS] @ $REPO_URL"
fi

if [ "${KYOJIN_DRY_RUN:-0}" = "1" ]; then
  if [ -n "$PYTHON" ]; then
    echo "[dry-run] python: $PYTHON ($("$PYTHON" --version 2>&1))"
  else
    echo "[dry-run] python: none found, uv installs ${UV_PY:-3.13}"
  fi
  echo "[dry-run] venv: $VENV"
  [ -z "${GFX:-}" ] || echo "[dry-run] AMD $GFX: torch $ROCM_TORCH, rocm-sdk-devel $ROCM_SDK"
  case ",$EXTRAS," in
    *,cuda,*|*,rocm,*)
      if [ "${KYOJIN_BUILD_FROM_SOURCE:-0}" = 1 ]; then
        echo "[dry-run] engine: compiled here"
      else
        echo "[dry-run] engine: ready-made from $PREBUILT_URL when one fits, else compiled here"
      fi
      ;;
  esac
  echo "[dry-run] pip install \"$REQUIREMENT\""
  echo "[dry-run] link: $BIN_DIR/kyojin -> $VENV/bin/kyojin"
  exit 0
fi

case ",$EXTRAS," in
  *,cuda,*)                                      # before several GB are downloaded
    CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -n | tail -n 1)" || CAP=""
    case "${CAP%%.*}" in
      [1-7]) fail "this NVIDIA card is too old for the engine (compute capability $CAP, 8.0 or later is needed: RTX 30 series and newer)." ;;
    esac
    ;;
esac

VENV_OK=""
if python_ok "$VENV/bin/python" && "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  VENV_OK=1
fi

# A ready-made engine needs no toolkit. Without one, ask for the toolkit now, not after the downloads.
PREBUILT=""
case ",$EXTRAS," in
  *,cuda,*|*,rocm,*)
    if [ "$OS" = Linux ] && [ "${KYOJIN_BUILD_FROM_SOURCE:-0}" != 1 ] && command -v curl >/dev/null 2>&1; then
      MANIFEST="$(curl -fsSL --connect-timeout 10 --max-time 30 "$PREBUILT_URL/kyojin-prebuilt.json" 2>/dev/null)" || MANIFEST=""
      wanted="$PREBUILT_PYTHON"                  # a new environment gets this Python; an existing one keeps its own
      [ -z "$VENV_OK" ] || wanted="$(py_version "$VENV/bin/python")"
      if prebuilt_listed "$wanted"; then
        PREBUILT=1
      fi
    fi
    [ -n "$PREBUILT" ] || need_toolkit
    [ -z "$PREBUILT" ] || UV_PY="$PREBUILT_PYTHON"      # whenever uv makes the environment
    ;;
esac

mkdir -p "$HOME_DIR" || fail "cannot write in $HOME_DIR. Set KYOJIN_HOME to a directory you own."
if [ -n "$VENV_OK" ]; then
  echo "kyojin install: updating the environment in $VENV"
else
  echo "kyojin install: creating isolated environment in $VENV"
  create=1
fi
if [ -n "${create:-}" ] && [ -n "$PREBUILT" ] && { [ -z "$PYTHON" ] || [ "$(py_version "$PYTHON")" != "$PREBUILT_PYTHON" ]; }; then
  if get_uv && (uv_venv); then
    create=""                                    # made, with the Python the ready-made engine was compiled for
    made=1
  else
    echo "kyojin install: no Python $PREBUILT_PYTHON for the ready-made engine, it will be compiled" >&2
    PREBUILT=""
    need_toolkit
  fi
fi
if [ -z "${create:-}" ]; then
  :
elif [ -z "$PYTHON" ]; then
  uv_venv
elif ! "$PYTHON" -m venv "$VENV" >/dev/null 2>&1; then
  echo "kyojin install: $PYTHON cannot create a virtual environment, using uv instead"
  uv_venv
fi
pip_failed="pip could not install Kyojin (see the error above). Check the internet connection and that 3 GB are free on the disk, then run this again."
pkg_install --upgrade pip wheel || fail "$pip_failed"
if [ -n "${GFX:-}" ]; then
  echo "kyojin install: installing AMD's torch and ROCm SDK for $GFX (several GB)"
  pkg_install --pre "torch==$ROCM_TORCH" "rocm-sdk-devel==$ROCM_SDK" --index-url "https://rocm.nightlies.amd.com/v2/$GFX/" || fail "$pip_failed"
  "$VENV/bin/rocm-sdk" init || fail "the ROCm SDK could not unpack itself (see the error above). Check the free disk space, then run this again."
fi
case ",$EXTRAS," in
  *,cuda,*)
    if [ -n "$PREBUILT" ]; then CU="$PREBUILT_CUDA"; else CU="$(toolkit_cuda)"; fi
    [ -z "$CU" ] || pinned_torch "$CU"
    ;;
esac
echo "kyojin install: installing $REQUIREMENT (about 1 GB on a Mac, more with CUDA or ROCm)"
pkg_install "$REQUIREMENT" || fail "$pip_failed"
if [ -z "${create:-}" ] && [ -z "${made:-}" ]; then   # an update: pip keeps the installed code when the version number did not change
  pkg_install --force-reinstall --no-deps "$REQUIREMENT" || fail "$pip_failed"
fi

case ",$EXTRAS," in
  *,cuda,*|*,rocm,*)
    if [ -n "$PREBUILT" ] && "$VENV/bin/python" -P -m kyojin_core.ext.prebuilt "$PREBUILT_URL"; then
      command -v gcc >/dev/null 2>&1 || command -v cc >/dev/null 2>&1 ||
        echo "kyojin install: no C compiler found. The first launch may ask for one (Debian, Ubuntu: sudo apt install gcc)." >&2
      case ",$EXTRAS," in
        *,cuda,*) nvcc_path >/dev/null ||
          echo "kyojin install: no CUDA toolkit found. It is only needed if a model asks for a kernel the ready-made engine does not hold." ;;
      esac
    else
      need_toolkit
      case ",$EXTRAS," in
        *,cuda,*)                                # the ready-made engine did not fit after all: torch must match the toolkit to compile
          CU="$(toolkit_cuda)"
          [ -z "$PREBUILT" ] || [ -z "$CU" ] || [ "$CU" = "$PREBUILT_CUDA" ] || pinned_torch "$CU"
          ;;
      esac
      echo "kyojin install: compiling the GPU engine for this card (once; 10 to 30 minutes on 8 cores or more, longer on fewer)"
      JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
      if ! "$VENV/bin/python" -P -m kyojin_core.ext.build --jobs "$JOBS"; then
        echo "kyojin install: the GPU engine did not compile, Kyojin cannot serve yet. Fix the error above, then run:" >&2
        echo "  $VENV/bin/python -P -m kyojin_core.ext.build" >&2
        echo "Kyojin is tested on the RTX 3090 and on Strix Halo. Another card may not be supported yet:" >&2
        echo "tell us at https://github.com/Yamz-Labs/kyojin/issues with the error above." >&2
        exit 1
      fi
      case ",$EXTRAS," in *,rocm,*) build_ckmla ;; esac
    fi
    ;;
esac

if mkdir -p "$BIN_DIR" 2>/dev/null && ln -sf "$VENV/bin/kyojin" "$BIN_DIR/kyojin" 2>/dev/null; then
  echo "kyojin install: linked $BIN_DIR/kyojin"
else
  echo "kyojin install: could not write in $BIN_DIR, the command stays in $VENV/bin" >&2
  BIN_DIR="$VENV/bin"
fi

echo ""
echo "Kyojin installed."
echo "  kyojin launch                 detect hardware and start a model"
echo "  kyojin connect claude         print a client config (add --write to save)"
echo "  kyojin top                    live terminal monitor"
case ":${PATH:-}:" in
  *":$BIN_DIR:"*) ;;
  *)
    case "${SHELL:-}:$OS" in
      */zsh:*) RC="$HOME/.zshrc" ;;
      */bash:Darwin) RC="$HOME/.bash_profile" ;;
      */bash:*) RC="$HOME/.bashrc" ;;
      *) RC="$HOME/.profile" ;;
    esac
    echo ""
    echo "One more step: your terminal does not find \`kyojin\` yet. Run this line, then open a new terminal:"
    case "${SHELL:-}" in
      */fish) echo "  fish_add_path \"$BIN_DIR\"" ;;
      *) echo "  echo 'export PATH=\"$BIN_DIR:\$PATH\"' >> \"$RC\"" ;;
    esac
    ;;
esac
