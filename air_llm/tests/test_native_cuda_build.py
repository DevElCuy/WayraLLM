"""Unit tests for CUDA / generic llama.cpp build discovery in native engines."""
from pathlib import Path
import subprocess

import pytest

from airllm import _native_runtime, bonsai_native, llama_native, muse_native, qwen4_native

CSRC = Path(__file__).resolve().parents[1] / "airllm" / "csrc"


def test_default_plugins_resolution_order(tmp_path, monkeypatch):
    for var in ("WAYRA_GGML_PLUGINS", "LLAMA_BUILD_BIN", "LLAMA_BUILD_DIR", "LLAMA_CPP"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("LLAMA_CPP", str(tmp_path))
    # Fallback when no candidate build directory exists
    assert _native_runtime.default_plugins() == str(tmp_path / "build-hip/bin")

    # Generic build/bin is discovered when CUDA/HIP dirs are absent
    generic = tmp_path / "build" / "bin"
    generic.mkdir(parents=True)
    assert _native_runtime.default_plugins() == str(generic)

    # build-hip/bin takes precedence over build/bin
    hip = tmp_path / "build-hip" / "bin"
    hip.mkdir(parents=True)
    assert _native_runtime.default_plugins() == str(hip)

    # build-cuda/bin takes precedence over build-hip/bin and build/bin
    cuda = tmp_path / "build-cuda" / "bin"
    cuda.mkdir(parents=True)
    assert _native_runtime.default_plugins() == str(cuda)

    # LLAMA_BUILD_DIR overrides auto-detection
    monkeypatch.setenv("LLAMA_BUILD_DIR", "build")
    assert _native_runtime.default_plugins() == str(generic)

    # LLAMA_BUILD_BIN overrides LLAMA_BUILD_DIR
    custom_bin = tmp_path / "custom-bin"
    monkeypatch.setenv("LLAMA_BUILD_BIN", str(custom_bin))
    assert _native_runtime.default_plugins() == str(custom_bin)

    # WAYRA_GGML_PLUGINS has highest priority
    explicit = tmp_path / "explicit-plugins"
    monkeypatch.setenv("WAYRA_GGML_PLUGINS", str(explicit))
    assert _native_runtime.default_plugins() == str(explicit)


def test_native_adapters_share_default_plugins():
    assert qwen4_native._default_plugins is _native_runtime.default_plugins
    assert muse_native.default_plugins is _native_runtime.default_plugins
    assert llama_native._default_plugins is _native_runtime.default_plugins
    assert bonsai_native.default_plugins is _native_runtime.default_plugins


@pytest.mark.parametrize("script_name", ["build_qwen4.sh", "build_muse.sh"])
def test_build_script_fails_cleanly_when_libllama_missing(script_name, tmp_path):
    res = subprocess.run(
        ["bash", str(CSRC / script_name)],
        env={"PATH": "/usr/bin:/bin", "LLAMA_CPP": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "could not find libllama.so" in res.stderr
