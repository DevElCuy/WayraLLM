#!/bin/bash
# Builds libwayra_bonsai.so (WayraLLM Level 3 native Ternary Bonsai 2.5 27B engine)
# against a pinned PrismML llama.cpp checkout (headers + libggml + vocab-only libllama).
#
# Usage:
#   LLAMA_CPP=/path/to/llama.cpp-prism [PRISM_BIN=/path/to/bin] ./build_bonsai.sh [output.so] [--cpu-only]
set -euo pipefail

cd "$(dirname "$0")"

OUT="libwayra_bonsai.so"
CPU_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --cpu-only) CPU_ONLY=1 ;;
        *) OUT="$arg" ;;
    esac
done

L="${LLAMA_CPP:-/sandbox/llama.cpp-prism}"
if [[ -n "${PRISM_BIN:-}" ]]; then
    BIN_DIR="$PRISM_BIN"
elif [[ -d "$L/build-cuda/bin" ]]; then
    BIN_DIR="$L/build-cuda/bin"
elif [[ -d "$L/build-hip/bin" ]]; then
    BIN_DIR="$L/build-hip/bin"
elif [[ -d "$L/build/bin" ]]; then
    BIN_DIR="$L/build/bin"
else
    BIN_DIR="$L"
fi

SRCS=(
    bonsai_ptq1_simd.cpp
    bonsai_cpu_layers.cpp
    wayra_bonsai.cpp
)
EXTRA_FLAGS=()
if [[ "$CPU_ONLY" -eq 1 ]]; then
    EXTRA_FLAGS+=(-DWAYRA_BONSAI_CPU_ONLY=1)
else
    SRCS+=(bonsai_gpu_backend.cpp)
fi

g++ -O3 -march=native -std=c++17 -shared -fPIC -Wall -Wextra \
    "${EXTRA_FLAGS[@]}" \
    "${SRCS[@]}" \
    -I"$L/include" -I"$L/ggml/include" \
    -L"$BIN_DIR" \
    -lllama -lggml -lggml-base -lpthread -ldl -Wl,-z,defs \
    -Wl,-rpath,"$BIN_DIR" \
    -o "$OUT"
