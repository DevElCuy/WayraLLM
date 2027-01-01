#!/bin/bash
# Builds libwayra_muse.so against a llama.cpp checkout with a HIP build in build-hip/.
# For fast chats beyond 32,000 tokens, first apply ggml_attention_fp32_sums.patch to that checkout and rebuild it.
set -euo pipefail
L=${LLAMA_CPP:-/sandbox/llama.cpp}
cd "$(dirname "$0")"
g++ -O3 -march=native -std=c++17 -shared -fPIC -Wall wayra_muse.cpp -I"$L/include" -I"$L/ggml/include" -L"$L/build-hip/bin" \
    -lllama -lggml -lggml-base -lggml-cpu -lpthread -Wl,-rpath,"$L/build-hip/bin" -o "${1:-libwayra_muse.so}"
