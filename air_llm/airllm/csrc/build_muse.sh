#!/bin/bash
# Builds libwayra_muse.so against a llama.cpp checkout (CUDA, HIP, or generic CMake build).
# Optional and experimental: ggml_attention_fp32_sums.patch changes how llama.cpp adds up attention in long chats.
set -euo pipefail
L=${LLAMA_CPP:-/sandbox/llama.cpp}
OUT=${1:-libwayra_muse.so}
cd "$(dirname "$0")"

resolve_bin() {
    if [[ -n "${LLAMA_BUILD_BIN:-}" ]]; then
        [[ -f "$LLAMA_BUILD_BIN/libllama.so" ]] || {
            echo "error: LLAMA_BUILD_BIN=$LLAMA_BUILD_BIN does not contain libllama.so" >&2
            exit 1
        }
        echo "$LLAMA_BUILD_BIN"
        return
    fi
    if [[ -n "${LLAMA_BUILD_DIR:-}" ]]; then
        local cand="$L/$LLAMA_BUILD_DIR/bin"
        [[ -f "$cand/libllama.so" ]] || {
            echo "error: $cand does not contain libllama.so" >&2
            exit 1
        }
        echo "$cand"
        return
    fi
    local candidates=("$L/build-cuda/bin" "$L/build-hip/bin" "$L/build/bin" "$L")
    for cand in "${candidates[@]}"; do
        if [[ -f "$cand/libllama.so" ]]; then
            echo "$cand"
            return
        fi
    done
    echo "error: could not find libllama.so; checked: ${candidates[*]}" >&2
    echo "hint: set LLAMA_CPP, LLAMA_BUILD_DIR, or LLAMA_BUILD_BIN" >&2
    exit 1
}

pick_cpu_link_flag() {
    local bin=$1
    if [[ -f "$bin/libggml-cpu.so" ]]; then
        echo "-lggml-cpu"
        return
    fi
    local best=""
    if command -v python3 >/dev/null 2>&1; then
        best=$(LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" python3 - "$bin" <<'PY' 2>/dev/null || true
import ctypes, pathlib, sys
b = pathlib.Path(sys.argv[1])
base = b / "libggml-base.so"
if base.is_file():
    ctypes.CDLL(str(base), mode=ctypes.RTLD_GLOBAL)
best = (-1, "")
for p in sorted(b.glob("libggml-cpu-*.so")):
    try:
        lib = ctypes.CDLL(str(p))
        fn = getattr(lib, "ggml_backend_score", None)
        if fn is not None:
            fn.restype = ctypes.c_int
            sc = int(fn())
            if sc > best[0]:
                best = (sc, p.name)
    except OSError:
        pass
if best[1]:
    print(best[1])
PY
)
    fi
    if [[ -n "$best" && -f "$bin/$best" ]]; then
        echo "-l:$best"
    elif [[ -f "$bin/libggml-cpu-x64.so" ]]; then
        echo "-l:libggml-cpu-x64.so"
    else
        echo "error: could not find libggml-cpu.so or libggml-cpu-*.so in $bin" >&2
        exit 1
    fi
}

BIN=$(resolve_bin)
CPU_FLAG=$(pick_cpu_link_flag "$BIN")
RPATH_FLAGS=("-Wl,-rpath,$BIN")
CUDA_LIB_DIR=${CUDA_LIB_DIR:-/usr/local/cuda/lib64}
ROCM_LIB_DIR=${ROCM_LIB_DIR:-/opt/rocm/lib}
if [[ -f "$BIN/libggml-cuda.so" && -d "$CUDA_LIB_DIR" ]]; then
    RPATH_FLAGS+=("-Wl,-rpath,$CUDA_LIB_DIR")
fi
if [[ -f "$BIN/libggml-hip.so" && -d "$ROCM_LIB_DIR" ]]; then
    RPATH_FLAGS+=("-Wl,-rpath,$ROCM_LIB_DIR")
fi

echo "Building $OUT against $BIN (cpu=$CPU_FLAG)"
g++ -O3 -march=native -std=c++17 -shared -fPIC -Wall wayra_muse.cpp \
    -I"$L/include" -I"$L/ggml/include" -L"$BIN" \
    -lllama -lggml -lggml-base "$CPU_FLAG" -lpthread "${RPATH_FLAGS[@]}" -o "$OUT"
