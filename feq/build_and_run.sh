#!/usr/bin/env bash
set -euo pipefail

# One-command setup & launcher for Qwen4-35b-a3b-Anywhere by TheAiCollective.art
# Usage:
#   ./build_and_run.sh            # Downloads core ~29.6 GiB multimodal weights, builds engine, launches chat
#   ./build_and_run.sh --full     # Also downloads optional 15.2 GiB exact Q4_256 experts (--exact-q4)
#   ./build_and_run.sh --nvq2f68  # Also downloads optional 8.0 GiB FEQ-NVQ2F-68 vpshufb experts (10.70 dB, 2.0-2.6x faster MoE!)
#   ./build_and_run.sh --rvq92    # Also downloads optional 10.8 GiB RVQ92_sym10 experts (13.72 dB, great for 16 GiB RAM!)
#   ./build_and_run.sh --no-chat  # Build + download only
#   ./build_and_run.sh --chat ... # Forward extra flags to chat_qwen4.py

REPO_ID="${HF_REPO_ID:-TheAiCollectiveART/Qwen4-35b-a3b-Anywhere}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WEIGHTS_DIR="${QWEN4_ANYWHERE_DIR:-${ROOT_DIR}/weights}"

FULL_MODE=0
RVQ92_MODE=0
NVQ2F68_MODE=0
NO_CHAT=0
CHAT_ARGS=()

UNAME_S="$(uname -s)"
ARCH="$(uname -m)"
if [[ "${UNAME_S}" == MINGW* || "${UNAME_S}" == MSYS* || "${UNAME_S}" == CYGWIN* ]]; then
  echo "==> Detected Windows (${UNAME_S}). For native Windows builds, run: powershell -ExecutionPolicy Bypass -File engine\\build_windows.ps1"
fi
# Forward BEFORE shifting args so --no-chat / --weights-dir / --full are preserved on Termux!
if [[ -n "${TERMUX_VERSION:-}" || -n "${ANDROID_ROOT:-}" ]]; then
  echo "==> Detected Android/Termux (${ARCH}). Delegating to engine/build_android.sh..."
  exec "${SCRIPT_DIR}/build_android.sh" "$@"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --full) FULL_MODE=1; shift ;;
    --rvq92) RVQ92_MODE=1; shift ;;
    --nvq2f68) NVQ2F68_MODE=1; shift ;;
    --no-chat) NO_CHAT=1; shift ;;
    --weights-dir) WEIGHTS_DIR="$2"; shift 2 ;;
    --chat) shift; CHAT_ARGS+=("$@"); break ;;
    *) CHAT_ARGS+=("$1"); shift ;;
  esac
done
echo "==> Detected platform: ${UNAME_S} / ${ARCH} (auto-selects AVX2, ARM64 NEON+AMX, or C11 scalar + Metal/CUDA/ROCm)"

# 1. Pick compiler
if [[ -z "${CC:-}" ]]; then
  if command -v clang >/dev/null 2>&1; then
    CC=clang
  elif command -v gcc >/dev/null 2>&1; then
    CC=gcc
  else
    echo "ERROR: No C compiler found. Install Xcode CLT (macOS) or build-essential/clang (Linux)." >&2
    exit 1
  fi
fi

# 2. Build engine binary (skip Metal on non-Apple automatically inside Makefile)
echo "==> Building qmxy_qwen4_256 + qmxy_tune with ${CC}..."
make -C "${SCRIPT_DIR}" CC="${CC}"

# 3. Check Python + huggingface_hub
PYTHON="${PYTHON:-python3}"
if ! command -v "${PYTHON}" >/dev/null 2>&1; then
  echo "ERROR: python3 not found." >&2
  exit 1
fi

# 4. Download weights (resumable; download_weights.py also auto-installs huggingface_hub w/ PEP 668 fallback)
DL_ARGS=("--repo-id" "${REPO_ID}" "--weights-dir" "${WEIGHTS_DIR}")
if [[ "${FULL_MODE}" -eq 1 ]]; then
  DL_ARGS+=("--full")
fi
if [[ "${RVQ92_MODE}" -eq 1 ]]; then
  DL_ARGS+=("--rvq92")
fi
if [[ "${NVQ2F68_MODE}" -eq 1 ]]; then
  DL_ARGS+=("--nvq2f68")
fi
"${PYTHON}" "${SCRIPT_DIR}/download_weights.py" "${DL_ARGS[@]}"

# 5. Run cached startup microbenchmark sweep (threads, NVMe QD, CPU vs GPU)
"${PYTHON}" "${SCRIPT_DIR}/autotune.py" --weights-dir "${WEIGHTS_DIR}" --retune

if [[ "${NO_CHAT}" -eq 1 ]]; then
  echo "==> Setup complete. Launch anytime with:"
  echo "    ${PYTHON} ${SCRIPT_DIR}/chat_qwen4.py --weights-dir ${WEIGHTS_DIR}"
  exit 0
fi

# 6. Launch interactive chat (auto-configured for this device!)
echo "==> Launching Qwen4-35b-a3b-Anywhere..."
exec "${PYTHON}" "${SCRIPT_DIR}/chat_qwen4.py" --weights-dir "${WEIGHTS_DIR}" "${CHAT_ARGS[@]}"
