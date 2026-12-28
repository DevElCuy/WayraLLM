"""Resolve WayraLLM native sessions consistently across model adapters."""
import os
from pathlib import Path


def shim_path(default: Path) -> Path:
    """Select the launch-private build when the Colab launcher provides one."""
    directory = os.environ.get("WAYRA_NATIVE_ENGINE_DIR")
    return Path(directory) / default.name if directory else default


def default_plugins() -> str:
    if explicit := os.environ.get("WAYRA_GGML_PLUGINS"):
        return explicit
    return str(Path(os.environ.get("LLAMA_CPP", "/sandbox/llama.cpp")) / "build-hip/bin")
