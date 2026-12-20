"""High-performance Python wrapper for libwayra_engines native C++ compute."""
import ctypes as C
import os
from pathlib import Path
import torch

_LIB_DIR = Path(__file__).resolve().parent / "csrc"
_LIB_FILE = _LIB_DIR / "libwayra_engines.so"
_PLUGINS = b"/sandbox/llama.cpp/build-hip/bin"

_lib = None


def get_native_lib():
    global _lib
    if _lib is None:
        if not _LIB_FILE.exists():
            raise RuntimeError(f"Wayra native engine shared library not found at {_LIB_FILE}")
        _lib = C.CDLL(str(_LIB_FILE))
        _setup_symbols(_lib)
    return _lib


def _setup_symbols(lib):
    # OLMoE Pipeline
    lib.wayra_olmoe_pipeline_init.argtypes = [C.c_char_p, C.c_bool]
    lib.wayra_olmoe_pipeline_init.restype = C.c_void_p

    lib.wayra_olmoe_pipeline_add_layer.argtypes = [C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.POINTER(C.c_int)]
    lib.wayra_olmoe_pipeline_add_layer.restype = C.c_int

    lib.wayra_olmoe_pipeline_build.argtypes = [C.c_void_p]
    lib.wayra_olmoe_pipeline_build.restype = C.c_int

    lib.wayra_olmoe_pipeline_forward.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]
    lib.wayra_olmoe_pipeline_forward.restype = C.c_int

    lib.wayra_olmoe_pipeline_free.argtypes = [C.c_void_p]
    lib.wayra_olmoe_pipeline_free.restype = None

    # Muse Glimmer Block
    lib.wayra_muse_cpu_block.argtypes = [
        C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.c_void_p,
        C.c_int, C.c_int, C.c_bool, C.c_void_p, C.c_void_p,
        C.c_void_p, C.c_void_p, C.c_void_p
    ]
    lib.wayra_muse_cpu_block.restype = C.c_int

    # Qwen4 Slot Engine
    lib.wayra_qwen4_slot_init.argtypes = [
        C.c_char_p, C.c_bool,
        C.c_void_p, C.c_size_t, C.c_int,
        C.c_void_p, C.c_size_t, C.c_int,
        C.c_void_p, C.c_size_t, C.c_int
    ]
    lib.wayra_qwen4_slot_init.restype = C.c_void_p

    lib.wayra_qwen4_slot_forward.argtypes = [
        C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p
    ]
    lib.wayra_qwen4_slot_forward.restype = C.c_int

    lib.wayra_qwen4_slot_free.argtypes = [C.c_void_p]
    lib.wayra_qwen4_slot_free.restype = None


class WayraOlmoePipeline:
    """Pre-allocated VRAM fused GPU pipeline for OLMoE layers."""

    def __init__(self, use_gpu=True, plugins_path=_PLUGINS):
        self.lib = get_native_lib()
        self.handle = self.lib.wayra_olmoe_pipeline_init(plugins_path, use_gpu)
        if not self.handle:
            raise RuntimeError("Failed to initialize OLMoE native pipeline session")
        self._built = False

    def add_layer(self, layer_weights_packed, layer_weights_bytes, layer_weights_types):
        p = (C.c_void_p * len(layer_weights_packed))(*layer_weights_packed)
        s = (C.c_size_t * len(layer_weights_bytes))(*layer_weights_bytes)
        t = (C.c_int * len(layer_weights_types))(*layer_weights_types)
        rc = self.lib.wayra_olmoe_pipeline_add_layer(self.handle, p, s, t)
        if rc != 0:
            raise RuntimeError(f"Failed to add layer to OLMoE pipeline, error code {rc}")

    def build(self):
        rc = self.lib.wayra_olmoe_pipeline_build(self.handle)
        if rc != 0:
            raise RuntimeError(f"Failed to build OLMoE fused pipeline graph, error code {rc}")
        self._built = True

    def forward(self, input_tensor: torch.Tensor, pos: int) -> torch.Tensor:
        if not self._built:
            raise RuntimeError("Pipeline must be built before calling forward")
        out = torch.empty_like(input_tensor)
        rc = self.lib.wayra_olmoe_pipeline_forward(
            self.handle, input_tensor.data_ptr(), int(pos), out.data_ptr()
        )
        if rc != 0:
            raise RuntimeError(f"Pipeline forward execution failed with code {rc}")
        return out

    def close(self):
        if self.handle:
            self.lib.wayra_olmoe_pipeline_free(self.handle)
            self.handle = None

    def __del__(self):
        self.close()


class WayraQwen4SlotEngine:
    """Native active top-8 expert slot dispatcher for Qwen4-35B-A3B."""

    def __init__(self, gate_tensor, up_tensor, down_tensor, use_gpu=True, plugins_path=_PLUGINS):
        self.lib = get_native_lib()
        self.handle = self.lib.wayra_qwen4_slot_init(
            plugins_path, use_gpu,
            gate_tensor.data.ctypes.data, gate_tensor.n_bytes, gate_tensor.tensor_type.value,
            up_tensor.data.ctypes.data, up_tensor.n_bytes, up_tensor.tensor_type.value,
            down_tensor.data.ctypes.data, down_tensor.n_bytes, down_tensor.tensor_type.value
        )
        if not self.handle:
            raise RuntimeError("Failed to initialize Qwen4 native slot session")

    def forward(self, input_tensor: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(input_tensor)
        rc = self.lib.wayra_qwen4_slot_forward(
            self.handle,
            input_tensor.data_ptr(),
            indices.data_ptr(),
            weights.data_ptr(),
            out.data_ptr()
        )
        if rc != 0:
            raise RuntimeError(f"Qwen4 slot forward execution failed with code {rc}")
        return out

    def close(self):
        if hasattr(self, 'handle') and self.handle:
            self.lib.wayra_qwen4_slot_free(self.handle)
            self.handle = None

    def __del__(self):
        self.close()
