#!/usr/bin/env bash
# Build ggml-org/llama.cpp at the pinned tag (b12905) with ROCm/HIP targeting AMD RX 6800 XT (gfx1030)
# on native Linux. Often improves long-context prefill throughput over generic builds.
#
# Prerequisites: ROCm / hipcc installed (/opt/rocm), cmake, ninja or make, git.
# Usage:
#   ./build-llamacpp-rocm-gfx1030.sh
#   python3 run-station.py --backend rocm --llama-bin ./bin/rocm-gfx1030/llama-server
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=engine.env
. "$ROOT/engine.env"

TAG="${1:-$LLAMA_CPP_TAG}"
SRC="$ROOT/.build/llama.cpp-$TAG"
BUILD="$SRC/build-rocm-gfx1030"
OUT="$ROOT/bin/rocm-gfx1030"

export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="$ROCM_PATH/bin:$PATH"
export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-10.3.0}"

command -v hipcc >/dev/null || { echo "ERROR: hipcc not found (ROCM_PATH=$ROCM_PATH)." >&2; exit 2; }
command -v cmake >/dev/null || { echo "ERROR: cmake not found." >&2; exit 2; }

mkdir -p "$ROOT/.build" "$OUT"
if [ ! -d "$SRC/.git" ]; then
  echo "=== Cloning ggml-org/llama.cpp ($TAG)"
  git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp.git "$SRC"
else
  echo "=== Using existing checkout: $SRC"
fi

echo "=== Configuring CMake for gfx1030 (HIP + FlashAttention)"
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
cmake -S "$SRC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1030 \
  -DGPU_TARGETS=gfx1030 \
  -DGGML_HIP_ROCWMMA_FATTN=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF

JOBS="${MAX_JOBS:-$(nproc 2>/dev/null || echo 4)}"
echo "=== Building llama-server & llama-bench with $JOBS jobs"
cmake --build "$BUILD" --config Release -j "$JOBS" --target llama-server llama-bench

cp -a "$BUILD/bin/llama-server" "$OUT/"
[ -f "$BUILD/bin/llama-bench" ] && cp -a "$BUILD/bin/llama-bench" "$OUT/"
cp -a "$BUILD/bin/"lib*.so* "$OUT/" 2>/dev/null || true

echo "=== Done: $OUT/llama-server"
echo "Start: python3 run-station.py --backend rocm --llama-bin $OUT/llama-server"
