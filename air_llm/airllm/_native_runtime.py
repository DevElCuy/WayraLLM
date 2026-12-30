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
    if explicit_bin := os.environ.get("LLAMA_BUILD_BIN"):
        return explicit_bin
    base = Path(os.environ.get("LLAMA_CPP", "/sandbox/llama.cpp"))
    if build_dir := os.environ.get("LLAMA_BUILD_DIR"):
        return str(base / build_dir / "bin")
    for rel in ("build-cuda/bin", "build-hip/bin", "build/bin"):
        cand = base / rel
        if cand.is_dir():
            return str(cand)
    return str(base / "build-hip/bin")
