#!/usr/bin/env bash
# Baut ggml-org/llama.cpp am gepinnten Stand (b12905) mit ROCm/HIP gezielt fuer AMD RX 6800 XT (gfx1030)
# unter nativem Linux. Bringt bei langem Prefill oft spuerbar mehr Durchsatz als generische Pakete.
#
# Voraussetzung: ROCm / hipcc installiert (/opt/rocm), cmake, ninja oder make, git.
# Nutzung:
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

command -v hipcc >/dev/null || { echo "FEHLER: hipcc nicht gefunden (ROCM_PATH=$ROCM_PATH)." >&2; exit 2; }
command -v cmake >/dev/null || { echo "FEHLER: cmake nicht gefunden." >&2; exit 2; }

mkdir -p "$ROOT/.build" "$OUT"
if [ ! -d "$SRC/.git" ]; then
  echo "=== Klone ggml-org/llama.cpp ($TAG)"
  git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp.git "$SRC"
else
  echo "=== Nutze vorhandenen Checkout: $SRC"
fi

echo "=== Konfiguriere CMake fuer gfx1030 (HIP + FlashAttention)"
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
echo "=== Baue llama-server & llama-bench mit $JOBS Jobs"
cmake --build "$BUILD" --config Release -j "$JOBS" --target llama-server llama-bench

cp -a "$BUILD/bin/llama-server" "$OUT/"
[ -f "$BUILD/bin/llama-bench" ] && cp -a "$BUILD/bin/llama-bench" "$OUT/"
cp -a "$BUILD/bin/"lib*.so* "$OUT/" 2>/dev/null || true

echo "=== Fertig: $OUT/llama-server"
echo "Start: python3 run-station.py --backend rocm --llama-bin $OUT/llama-server"
