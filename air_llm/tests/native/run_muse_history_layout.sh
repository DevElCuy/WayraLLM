#!/usr/bin/env bash
# Uses the existing GGML base and CPU libraries; does not load a model or a GPU plugin.
set -euo pipefail
cd "$(dirname "$0")"
L=${LLAMA_CPP:-/sandbox/llama.cpp}
lib=${GGML_LIB_DIR:-$L/build-hip/bin}
out=$(mktemp -d "${TMPDIR:-/tmp}/muse-history-layout.XXXXXXXX")
trap 'rm -rf -- "$out"' EXIT
extra=()
if [[ ${MUSE_LAYOUT_SANITIZE:-0} == 1 ]]; then
    extra=(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
fi
timeout 60s "${CXX:-g++}" -std=c++17 -O2 -march=native -Wall -ffunction-sections -fdata-sections \
    "${extra[@]}" -Wl,--gc-sections -I../../airllm/csrc -I"$L/include" -I"$L/ggml/include" -I"$L/ggml/src" \
    muse_history_layout.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml-base -lggml-cpu -pthread -o "$out/test"
timeout 10s "$out/test"
