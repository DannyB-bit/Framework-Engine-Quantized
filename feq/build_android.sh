#!/usr/bin/env bash
set -euo pipefail

# One-command Android build & launcher (Termux native ARM64 NEON, OR Android NDK cross-compile!)
# Termux usage (on an Android phone/tablet with 8-16+ GiB RAM & ~32 GiB free storage):
#   pkg install clang make python
#   ./engine/build_android.sh
#
# Android NDK cross-compile usage (from macOS/Linux host):
#   ANDROID_NDK_HOME=/path/to/ndk ./engine/build_android.sh --cross-arm64

REPO_ID="${HF_REPO_ID:-TheAiCollectiveART/Qwen4-35b-a3b-Anywhere}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WEIGHTS_DIR="${QWEN4_ANYWHERE_DIR:-${ROOT_DIR}/weights}"
CROSS_ARM64=0
NO_CHAT=0
FULL_MODE=0
RVQ92_MODE=0
NVQ2F68_MODE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cross-arm64) CROSS_ARM64=1; shift ;;
    --no-chat) NO_CHAT=1; shift ;;
    --full) FULL_MODE=1; shift ;;
    --rvq92) RVQ92_MODE=1; shift ;;
    --nvq2f68) NVQ2F68_MODE=1; shift ;;
    --weights-dir) WEIGHTS_DIR="$2"; shift 2 ;;
    *) shift ;;
  esac
done

if [[ "${CROSS_ARM64}" -eq 1 ]]; then
  if [[ -z "${ANDROID_NDK_HOME:-}" ]]; then
    echo "ERROR: Set ANDROID_NDK_HOME to your Android NDK path." >&2
    exit 1
  fi
  HOST_TAG="$(ls "${ANDROID_NDK_HOME}/toolchains/llvm/prebuilt" | head -n1)"
  CC="${ANDROID_NDK_HOME}/toolchains/llvm/prebuilt/${HOST_TAG}/bin/aarch64-linux-android28-clang"
  echo "==> Cross-compiling Android ARM64 NEON binaries with ${CC}"
  make -C "${SCRIPT_DIR}" clean all CC="${CC}" ARCH=aarch64 USE_METAL=0
  exit 0
fi

# Native Termux build on Android
if ! command -v clang >/dev/null 2>&1; then
  echo "ERROR: clang not found. On Termux run: pkg install clang make python" >&2
  exit 1
fi

echo "==> Building native Android ($(uname -m)) NEON engine..."
make -C "${SCRIPT_DIR}" clean all CC=clang ARCH="$(uname -m)" USE_METAL=0

PYTHON="${PYTHON:-python3}"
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

"${PYTHON}" "${SCRIPT_DIR}/autotune.py" --weights-dir "${WEIGHTS_DIR}" --retune
if [[ "${NO_CHAT}" -eq 0 ]]; then
  exec "${PYTHON}" "${SCRIPT_DIR}/chat_qwen4.py" --weights-dir "${WEIGHTS_DIR}"
fi
