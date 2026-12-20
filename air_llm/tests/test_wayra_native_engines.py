import ctypes as C
import os
from pathlib import Path
import pytest
import numpy as np

CSRC = Path(__file__).resolve().parent.parent / "airllm" / "csrc"
LIB_PATH = CSRC / "libwayra_engines.so"
PLUGINS = b"/sandbox/llama.cpp/build-hip/bin"


@pytest.mark.skipif(not LIB_PATH.exists(), reason="libwayra_engines.so not compiled")
def test_wayra_engines_symbols_exist():
    lib = C.CDLL(str(LIB_PATH))
    assert hasattr(lib, "wayra_olmoe_pipeline_init")
    assert hasattr(lib, "wayra_olmoe_pipeline_add_layer")
    assert hasattr(lib, "wayra_olmoe_pipeline_build")
    assert hasattr(lib, "wayra_olmoe_pipeline_forward")
    assert hasattr(lib, "wayra_olmoe_pipeline_free")
    assert hasattr(lib, "wayra_muse_cpu_block")


@pytest.mark.skipif(not LIB_PATH.exists(), reason="libwayra_engines.so not compiled")
def test_wayra_olmoe_pipeline_lifecycle():
    lib = C.CDLL(str(LIB_PATH))
    pipe = lib.wayra_olmoe_pipeline_init(PLUGINS, False)
    assert pipe is not None
    # Empty pipeline build returns error code 2
    assert lib.wayra_olmoe_pipeline_build(pipe) == 2
    lib.wayra_olmoe_pipeline_free(pipe)
