#!/bin/bash
# Builds libwayra_qwen4.so against a llama.cpp checkout with a HIP build in build-hip/.
set -euo pipefail
L=${LLAMA_CPP:-/sandbox/llama.cpp}
cd "$(dirname "$0")"
g++ -O3 -march=native -std=c++17 -shared -fPIC -Wall wayra_qwen4.cpp \
    -I"$L/include" -I"$L/ggml/include" -L"$L/build-hip/bin" \
    -lllama -lggml -lggml-base -lggml-cpu -lpthread -Wl,-rpath,"$L/build-hip/bin" -o "${1:-libwayra_qwen4.so}"
