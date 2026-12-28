#!/usr/bin/env python3
"""Serve Muse Glimmer 1.5 30B, Qwen4-35B-A3B, or Ternary Bonsai 2.5 27B with WayraLLM on a Colab T4 runtime."""
import argparse
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
import os
import platform
import secrets
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Dict, Optional, Tuple
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODEL_ID = "muse-glimmer-1.5-30b"
MODEL_FILE = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
HF_REPO = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
HF_REVISION = "916bf4e6737f6e99751310a7d4c569f21da516aa"
LLAMA_TAG = "b13040"
LLAMA_URL = "https://github.com/ggml-org/llama.cpp"
# Pinned llama.cpp runtime releases: (bin_url, bin_sha256, bin_root, src_url, src_sha256, src_root)
LLAMA_RELEASES: Dict[str, Tuple[str, str, str, str, str, str]] = {
    "b13040": (
        f"{LLAMA_URL}/releases/download/b13040/llama-b13040-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "21086122ce6b4be76d865ca3f2065ba072afefcbe285d27dd669b1a5b825dbca",
        "llama-b13040",
        f"{LLAMA_URL}/archive/refs/tags/b13040.tar.gz",
        "a7bb2c0a661b1ff031252f5f0ffa190ab78cc60740eb4126214fc28be6a8974a",
        "llama.cpp-b13040",
    ),
    "b13729": (
        f"{LLAMA_URL}/releases/download/b13729/llama-b13729-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "9051915e45dde7258272131c896548670a91446954d74317fa64336bec9398f5",
        "llama-b13729",
        f"{LLAMA_URL}/archive/refs/tags/b13729.tar.gz",
        "2d3a11b872437100111b2fbd6c7e95aa121bd903a0a91c85dd62c7b2dd62051d",
        "llama.cpp-b13729",
    ),
    "prism-b12397-30256a2": (
        "https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b12397-30256a2/llama-prism-b12397-30256a2-bin-linux-cuda-12.8-x64.tar.gz",
        "e93cd5df3da6f78ef2d00015a38fe781baf3156424a3d34032ee3e5612412da5",
        "llama-prism-b12397-30256a2",
        "https://github.com/PrismML-Eng/llama.cpp/archive/refs/tags/prism-b12397-30256a2.tar.gz",
        "f6931b755fa70a0510266bcf0b3c714636b40ab2f12254d992c93bc1f0b9ac65",
        "llama.cpp-prism-b12397-30256a2",
    ),
}
CLOUDFLARED_TAG = "2026.12.2"
CLOUDFLARED_SHA256 = "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"
MAX_GGUF_HEADER_BYTES = 32 << 20
MIN_FREE_DISK_HEADROOM_BYTES = 2 << 30

# Standard GGML quantization (block_size, type_size) byte table for exact EOF extent checks.
GGML_TYPE_SIZES: Dict[int, Tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),   # MXFP4
    40: (64, 36),   # NVFP4
    41: (128, 18),  # Q1_0
    42: (64, 18),   # Q2_0
    43: (1, 1),     # F8_E4M3
    143: (128, 28), # PTQ1_0
}


@dataclass(frozen=True)
class ArtifactSpec:
    filename: str
    size: int
    sha256: str
    arch: Optional[str]
    template_sha256: Optional[str]


@dataclass(frozen=True)
class PresetSpec:
    model_id: str
    hf_repo: str
    hf_revision: str
    c_source: str
    so_name: str
    default_n_ctx: int
    max_n_ctx: int
    default_n_draft: int
    max_n_draft: int
    default_max_vram_mib: Optional[int]
    artifacts: Tuple[ArtifactSpec, ...]
    extra_c_sources: Tuple[str, ...] = ()
    default_cpu_layers: int = 0
    default_gpu_layers: int = -1
    default_moe_cache_mib: int = 0
    default_cpu_moe: bool = True
    default_ubatch: int = 128
    default_kv_q8: bool = True
    default_copy_spans: bool = True
    llama_tag: str = LLAMA_TAG


PRESETS: Dict[str, PresetSpec] = {
    "muse-glimmer-1.5-30b": PresetSpec(
        model_id=MODEL_ID,
        hf_repo=HF_REPO,
        hf_revision=HF_REVISION,
        c_source="wayra_muse.cpp",
        so_name="libwayra_muse.so",
        default_n_ctx=16640,
        max_n_ctx=131072,
        default_n_draft=0,
        max_n_draft=15,
        default_max_vram_mib=None,
        artifacts=(
            ArtifactSpec(
                filename=MODEL_FILE,
                size=15686273440,
                sha256="ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
                arch="muse-glimmer",
                template_sha256="ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
            ),
        ),
    ),
    "qwen4-35b-a3b": PresetSpec(
        model_id="qwen4-35b-a3b",
        hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
        hf_revision="3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        c_source="wayra_qwen4.cpp",
        so_name="libwayra_qwen4.so",
        default_n_ctx=2048,
        max_n_ctx=2048,
        default_n_draft=1,
        max_n_draft=3,
        default_max_vram_mib=3900,
        artifacts=(
            ArtifactSpec(
                filename="UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
                size=11876524128,
                sha256="a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b",
                arch="qwen4exp",
                template_sha256="50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78",
            ),
            ArtifactSpec(
                filename="UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
                size=11520258240,
                sha256="419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                arch=None,
                template_sha256=None,
            ),
        ),
    ),
    "ternary-bonsai-2.5-27b": PresetSpec(
        model_id="ternary-bonsai-2.5-27b",
        hf_repo="prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        hf_revision="28a7093cc25bc151cc2b284c5570f12ce343fdcf",
        c_source="wayra_bonsai.cpp",
        extra_c_sources=("bonsai_ptq1_simd.cpp", "bonsai_cpu_layers.cpp", "bonsai_gpu_backend.cpp"),
        so_name="libwayra_bonsai.so",
        default_n_ctx=2048,
        max_n_ctx=32768,
        default_n_draft=5,
        max_n_draft=9,
        default_max_vram_mib=3900,
        artifacts=(
            ArtifactSpec(
                filename="Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",
                size=6232818944,
                sha256="e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431",
                arch="qwen35",
                template_sha256="c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
            ),
        ),
        default_cpu_layers=33,
        default_copy_spans=True,
        llama_tag="prism-b12397-30256a2",
    ),
}

_SCALAR_FMTS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d",
}


def verify_gguf_file(
    path: Path,
    *,
    expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    expected_arch: Optional[str] = None,
    expected_template_sha256: Optional[str] = None,
    forbid_template: bool = False,
    drop_page_cache: bool = False,
    max_header_bytes: int = MAX_GGUF_HEADER_BYTES,
) -> None:
    """Validate GGUF header, chat template, contiguous tensor extents to EOF, and SHA-256 on one FD."""
    with path.open("rb") as file:
        fd = file.fileno()
        stat0 = os.fstat(fd)
        file_size = stat0.st_size
        if expected_size is not None and file_size != expected_size:
            raise RuntimeError(f"{path.name}: expected {expected_size} bytes, got {file_size}")
        header_limit = min(file_size, max_header_bytes)
        header = file.read(header_limit)
        pos = 0

        def take(n: int) -> bytes:
            nonlocal pos
            if n < 0 or pos + n > len(header):
                raise RuntimeError(f"{path.name}: GGUF header truncated or exceeds {max_header_bytes} bytes")
            chunk = header[pos : pos + n]
            pos += n
            return chunk

        def unpack(fmt: str):
            return struct.unpack(fmt, take(struct.calcsize(fmt)))

        def read_str() -> str:
            (length,) = unpack("<Q")
            return take(length).decode("utf-8", errors="surrogateescape")

        def read_val(vtype: int):
            if vtype in _SCALAR_FMTS:
                (val,) = unpack(_SCALAR_FMTS[vtype])
                return bool(val) if vtype == 7 else val
            if vtype == 8:
                return read_str()
            if vtype == 9:
                elem_type, count = unpack("<IQ")
                if count > 1_000_000:
                    raise RuntimeError(f"{path.name}: GGUF metadata array count {count} exceeds safety cap")
                if elem_type in _SCALAR_FMTS:
                    efmt = _SCALAR_FMTS[elem_type]
                    raw = take(struct.calcsize(efmt) * count)
                    vals = list(struct.unpack(f"<{count}{efmt[1:]}", raw))
                    return [bool(x) for x in vals] if elem_type == 7 else vals
                if elem_type == 8:
                    return [read_str() for _ in range(count)]
                raise RuntimeError(f"{path.name}: unsupported GGUF array element type {elem_type}")
            raise RuntimeError(f"{path.name}: unsupported GGUF metadata value type {vtype}")

        magic, version, tensor_count, kv_count = unpack("<4sIQQ")
        if magic != b"GGUF" or version not in (2, 3):
            raise RuntimeError(f"{path.name}: invalid GGUF magic/version ({magic!r}, v{version})")
        if tensor_count < 1 or tensor_count > 65536 or kv_count > 65536:
            raise RuntimeError(f"{path.name}: unreasonable GGUF tensor/KV count ({tensor_count}, {kv_count})")

        meta = {}
        for _ in range(kv_count):
            key = read_str()
            (vtype,) = unpack("<I")
            meta[key] = read_val(vtype)

        alignment = meta.get("general.alignment", 32)
        if type(alignment) is not int or alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise RuntimeError(f"{path.name}: invalid GGUF alignment {alignment!r}")

        arch = meta.get("general.architecture")
        if expected_arch is not None and arch != expected_arch:
            raise RuntimeError(f"{path.name}: expected GGUF architecture {expected_arch!r}, got {arch!r}")

        tmpl = meta.get("tokenizer.chat_template")
        if forbid_template and tmpl is not None:
            raise RuntimeError(f"{path.name}: unexpected chat_template in secondary shard")
        if expected_template_sha256 is not None:
            if not isinstance(tmpl, str):
                raise RuntimeError(f"{path.name}: missing tokenizer.chat_template")
            try:
                tmpl_bytes = tmpl.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise RuntimeError(f"{path.name}: tokenizer.chat_template is not valid UTF-8") from exc
            actual_tmpl_sha = hashlib.sha256(tmpl_bytes).hexdigest()
            if actual_tmpl_sha != expected_template_sha256:
                raise RuntimeError(
                    f"{path.name}: tokenizer.chat_template SHA-256 mismatch "
                    f"({actual_tmpl_sha} != {expected_template_sha256})"
                )

        tensors = []
        for _ in range(tensor_count):
            tname = read_str()
            (n_dims,) = unpack("<I")
            if not 1 <= n_dims <= 4:
                raise RuntimeError(f"{path.name}: invalid rank {n_dims} on tensor {tname!r}")
            dims = unpack(f"<{n_dims}Q")
            ttype, offset = unpack("<IQ")
            tensors.append((offset, tname, dims, ttype))

        data_offset = (pos + alignment - 1) // alignment * alignment
        cursor = data_offset
        for offset, tname, dims, ttype in sorted(tensors, key=lambda item: item[0]):
            if any(d <= 0 for d in dims):
                raise RuntimeError(f"{path.name}: non-positive dimension on tensor {tname!r}")
            if ttype not in GGML_TYPE_SIZES:
                raise RuntimeError(f"{path.name}: unsupported GGML tensor type {ttype} on {tname!r}")
            block_size, type_size = GGML_TYPE_SIZES[ttype]
            if dims[0] % block_size != 0:
                raise RuntimeError(f"{path.name}: tensor {tname!r} dim0={dims[0]} not divisible by {block_size}")
            if data_offset + offset != cursor:
                raise RuntimeError(f"{path.name}: tensor {tname!r} gap, overlap, or misalignment at {offset}")
            nbytes = (dims[0] // block_size) * type_size * math.prod(dims[1:])
            cursor += (nbytes + alignment - 1) // alignment * alignment

        if cursor != file_size:
            raise RuntimeError(
                f"{path.name}: byte boundary mismatch (tensors end at {cursor}, file size is {file_size})"
            )

        if expected_sha256 is not None:
            file.seek(0)
            if drop_page_cache and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                hasher = hashlib.sha256()
                chunk_bytes = 32 << 20
                offset = 0
                while buf := file.read(chunk_bytes):
                    hasher.update(buf)
                    os.posix_fadvise(fd, offset, len(buf), os.POSIX_FADV_DONTNEED)
                    offset += len(buf)
                digest = hasher.hexdigest()
            else:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if digest != expected_sha256:
                raise RuntimeError(f"{path.name}: SHA-256 digest mismatch ({digest} != {expected_sha256})")
        if drop_page_cache and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)

        stat1 = os.fstat(fd)
        if (stat1.st_dev, stat1.st_ino, stat1.st_size, stat1.st_mtime_ns) != (
            stat0.st_dev, stat0.st_ino, stat0.st_size, stat0.st_mtime_ns
        ):
            raise RuntimeError(f"{path.name}: file changed during verification")


def download(url, digest, path):
    print(f"Downloading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as source, path.open("wb") as output:
        shutil.copyfileobj(source, output)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise RuntimeError(f"Unexpected checksum for {url}")


def unpack_release(url, digest, root, destination):
    # Only called under a private per-launch runtime. A digest marker beside
    # executable files cannot authenticate a previously extracted directory.
    if destination.exists() or destination.is_symlink():
        raise RuntimeError(f"Archive destination is not fresh: {destination}")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        path = Path(temp) / "archive.tar.gz"
        download(url, digest, path)
        with tarfile.open(path) as archive:
            archive.extractall(temp, filter="data")
        extracted = Path(temp) / root
        if extracted.is_symlink() or not extracted.is_dir():
            raise RuntimeError(f"Archive did not contain expected directory {root}")
        extracted.rename(destination)


def select_cpu_backend_lib(bindir: Path) -> str:
    """Select the highest-scoring CPU SIMD backend plugin supported by the current host."""
    probe = (
        "import ctypes, pathlib, sys\n"
        "b = pathlib.Path(sys.argv[1])\n"
        "ctypes.CDLL(str(b / 'libggml-base.so'), mode=ctypes.RTLD_GLOBAL)\n"
        "best = (0, 'libggml-cpu-x64.so')\n"
        "for p in sorted(b.glob('libggml-cpu-*.so')):\n"
        "    try:\n"
        "        lib = ctypes.CDLL(str(p))\n"
        "        fn = getattr(lib, 'ggml_backend_score', None)\n"
        "        if fn is not None:\n"
        "            fn.restype = ctypes.c_int\n"
        "            sc = int(fn())\n"
        "            if sc > best[0]:\n"
        "                best = (sc, p.name)\n"
        "    except OSError:\n"
        "        pass\n"
        "print(f'{best[0]} {best[1]}')\n"
    )
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(bindir), env.get("LD_LIBRARY_PATH"))))
    res = subprocess.run([sys.executable, "-c", probe, str(bindir)], env=env, capture_output=True, text=True)
    if res.returncode == 0:
        parts = res.stdout.strip().split()
        if len(parts) == 2 and parts[1].startswith("libggml-cpu-") and parts[1].endswith(".so"):
            if (bindir / parts[1]).is_file():
                print(f"Selected ggml CPU SIMD backend: {parts[1]} (score={parts[0]})", flush=True)
                return parts[1]
    return "libggml-cpu-x64.so"


def build_engine(cache, preset_name="muse-glimmer-1.5-30b", *, engine_dir=None):
    preset = PRESETS[preset_name]
    tag = preset.llama_tag
    bin_url, bin_sha256, bin_root, src_url, src_sha256, src_root = LLAMA_RELEASES[tag]
    llama = cache / tag
    bindir = llama / "build-hip" / "bin"  # LLAMA_CPP plugin lookup in muse_native.py, qwen4_native.py & llama_native.py
    bindir.parent.mkdir(parents=True, exist_ok=True)
    source = llama / "src"
    unpack_release(bin_url, bin_sha256, bin_root, bindir)
    unpack_release(src_url, src_sha256, src_root, source)
    csrc = REPO / "air_llm" / "airllm" / "csrc"
    engine_dir = csrc if engine_dir is None else engine_dir
    sources = [str(csrc / src) for src in (preset.c_source, *preset.extra_c_sources)]
    link_libs = ["-lllama", "-lggml", "-lggml-base"]
    if preset.so_name != "libwayra_bonsai.so":
        cpu_lib = select_cpu_backend_lib(bindir)
        link_libs.append(f"-l:{cpu_lib}")
    with tempfile.TemporaryDirectory(dir=engine_dir) as temp:
        output = Path(temp) / preset.so_name
        subprocess.run([
            "g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-Wall",
            *sources, f"-I{source / 'include'}", f"-I{source / 'ggml/include'}",
            f"-L{bindir}", *link_libs,
            "-lpthread", "-ldl", "-Wl,-z,defs", f"-Wl,-rpath,{bindir}", "-o", str(output),
        ], check=True)
        output.replace(engine_dir / output.name)
    return llama, bindir


def server_env(llama, bindir, cache, key, *, preset_name=None, engine_dir=None):
    env = dict(os.environ, LLAMA_CPP=str(llama), WAYRA_API_KEY=key, WAYRA_GGML_PLUGINS=str(bindir))
    if engine_dir is not None:
        env["WAYRA_NATIVE_ENGINE_DIR"] = str(engine_dir)
    preset = PRESETS.get(preset_name) if preset_name else None
    if preset is not None and preset.so_name == "libwayra_llama.so":
        # ggml_backend_sched reads this lazily; keep it scoped to libwayra_llama.so presets only.
        env.setdefault("GGML_OP_OFFLOAD_MIN_BATCH", "1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO / "air_llm"), env.get("PYTHONPATH"))))
    paths = [str(bindir), *filter(None, env.get("LD_LIBRARY_PATH", "").split(os.pathsep))]
    cuda_plugin = bindir / "libggml-cuda.so"

    def check_cuda():
        env["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
        return subprocess.run([sys.executable, "-c", "import ctypes, sys; ctypes.CDLL(sys.argv[1])",
                               str(cuda_plugin)], env=env, capture_output=True, text=True)

    check = check_cuda()
    if check.returncode and any(name in check.stderr for name in ("libcudart.so.12", "libcublas")):
        # Keep CUDA runtime wheels isolated from Colab's pre-installed Python environment.
        runtime = cache / "cuda-12.8"
        libs = [runtime / "nvidia" / component / "lib" for component in ("cuda_runtime", "cublas")]
        if not all(path.is_dir() for path in libs):
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", temp,
                                "nvidia-cuda-runtime-cu12==12.8.90", "nvidia-cublas-cu12==12.8.4.1"], check=True)
                Path(temp).rename(runtime)
        paths.extend(map(str, libs))
        check = check_cuda()
    if check.returncode:
        raise RuntimeError(f"Cannot load llama.cpp CUDA backend:\n{check.stderr.strip()}")
    return env


def cloudflared(cache):
    target = cache / f"cloudflared-{CLOUDFLARED_TAG}"
    if target.exists() or target.is_symlink():
        raise RuntimeError(f"Cloudflare binary destination is not fresh: {target}")
    url = f"https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_TAG}/cloudflared-linux-amd64"
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        binary = Path(temp) / "cloudflared"
        download(url, CLOUDFLARED_SHA256, binary)
        binary.chmod(0o755)
        binary.rename(target)
    return target


def server_command(args, model, ple=None):
    preset_name = getattr(args, "preset", "muse-glimmer-1.5-30b")
    n_draft = getattr(args, "n_draft", None)
    if n_draft is None:
        n_draft = PRESETS[preset_name].default_n_draft
    cmd = [
        sys.executable, "-u", "-m", "airllm.server",
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    if preset_name == "muse-glimmer-1.5-30b":
        cpu_layers = 6 if getattr(args, "cpu_layers", None) is None else args.cpu_layers
        return cmd + [
            "--muse-model", str(model),
            "--muse-cpu-layers", str(cpu_layers),
            "--n-ctx", str(args.n_ctx),
            "--threads", str(args.threads),
            "--muse-prefill-batch", "224",
            "--n-draft", str(n_draft),
        ]
    if preset_name == "qwen4-35b-a3b":
        hot_mib = 1450 if getattr(args, "hot_mib", None) is None else args.hot_mib
        hot_adapt = 32 if getattr(args, "hot_adapt_interval", None) is None else args.hot_adapt_interval
        qcmd = cmd + [
            "--qwen4-trunk", str(model),
            "--model-name", PRESETS[preset_name].model_id,
            "--n-ctx", str(args.n_ctx),
            "--threads", str(args.threads),
            "--hot-mib", str(hot_mib),
            "--hot-adapt-interval", str(hot_adapt),
            "--n-draft", str(n_draft),
        ]
        if ple is not None:
            qcmd.extend(["--qwen4-ple", str(ple)])
        if getattr(args, "hot_counts", None) is not None:
            qcmd.extend(["--hot-counts", str(args.hot_counts.resolve())])
        return qcmd
    preset = PRESETS.get(preset_name)
    if preset is not None and preset.so_name == "libwayra_bonsai.so":
        cpu_layers = preset.default_cpu_layers if getattr(args, "cpu_layers", None) is None else args.cpu_layers
        max_vram_mib = preset.default_max_vram_mib if getattr(args, "max_vram_mib", None) is None else args.max_vram_mib
        copy_spans = preset.default_copy_spans if getattr(args, "copy_spans", None) is None else args.copy_spans
        reuse = True if getattr(args, "reuse_cache", None) is None else args.reuse_cache
        use_mtp = (n_draft > 0)
        bcmd = cmd + [
            "--bonsai-model", str(model),
            "--model-name", preset.model_id,
            "--n-ctx", str(args.n_ctx),
            "--threads", str(args.threads),
            "--n-draft", str(n_draft),
            "--bonsai-cpu-layers", str(cpu_layers),
            "--bonsai-mtp" if use_mtp else "--no-bonsai-mtp",
            "--bonsai-copy-spans" if copy_spans else "--no-bonsai-copy-spans",
            "--bonsai-reuse-cache" if reuse else "--no-bonsai-reuse-cache",
        ]
        if max_vram_mib is not None:
            bcmd.extend(["--bonsai-max-vram-mib", str(max_vram_mib)])
        thinking = getattr(args, "thinking", None)
        if thinking is not None:
            bcmd.append("--bonsai-thinking" if thinking else "--no-bonsai-thinking")
        return bcmd
    if preset is not None and preset.so_name == "libwayra_llama.so":
        moe_cache_mib = preset.default_moe_cache_mib if getattr(args, "moe_cache_mib", None) is None else args.moe_cache_mib
        moe_share = 0.0 if getattr(args, "moe_cache_cpu_share", None) is None else args.moe_cache_cpu_share
        gpu_layers = preset.default_gpu_layers if getattr(args, "gpu_layers", None) is None else args.gpu_layers
        ubatch = preset.default_ubatch if getattr(args, "ubatch", None) is None else args.ubatch
        kv_q8 = preset.default_kv_q8 if getattr(args, "kv_q8", None) is None else args.kv_q8
        copy_spans = preset.default_copy_spans if getattr(args, "copy_spans", None) is None else args.copy_spans
        reuse = True if getattr(args, "reuse_cache", None) is None else args.reuse_cache
        lcmd = cmd + [
            "--llama-model", str(model),
            "--model-name", preset.model_id,
            "--n-ctx", str(args.n_ctx),
            "--threads", str(args.threads),
            "--n-draft", str(n_draft),
            "--llama-ubatch", str(ubatch),
            "--llama-gpu-layers", str(gpu_layers),
            "--llama-cpu-moe" if preset.default_cpu_moe else "--no-llama-cpu-moe",
            "--llama-moe-cache-mib", str(moe_cache_mib),
            "--llama-moe-cache-cpu-share", str(moe_share),
            "--llama-kv-q8" if kv_q8 else "--no-llama-kv-q8",
            "--llama-copy-spans" if copy_spans else "--no-llama-copy-spans",
            "--llama-reuse-cache" if reuse else "--no-llama-reuse-cache",
        ]
        thinking = getattr(args, "thinking", None)
        if thinking is not None:
            lcmd.append("--llama-thinking" if thinking else "--no-llama-thinking")
        return lcmd
    raise ValueError(f"Unsupported preset: {preset_name!r}")


def check_vram_budget(max_vram_mib: Optional[int]) -> int:
    """Query device-wide GPU memory used (MiB) via nvidia-smi and enforce optional ceiling."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=1.0,
    )
    values = [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    if not values or any(value < 0 for value in values):
        raise RuntimeError("nvidia-smi returned missing or invalid GPU memory readings")
    used_mib = max(values)
    if max_vram_mib is not None and used_mib > max_vram_mib:
        raise RuntimeError(
            f"Device GPU memory {used_mib} MiB exceeds configured --max-vram-mib {max_vram_mib} MiB"
        )
    return used_mib


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def wait_for_server(base_url, key, check_running, timeout, expected_model_id=MODEL_ID):
    url = f"{base_url}/v1/models"
    opener = urllib.request.build_opener(NoRedirect())
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        check_running()
        try:
            with opener.open(url, timeout=2):
                raise RuntimeError("Refusing to use an inference endpoint without Bearer authentication")
        except urllib.error.HTTPError as exc:
            with exc:
                if exc.code != 401:
                    time.sleep(1)
                    continue
        except (OSError, TimeoutError):
            time.sleep(1)
            continue
        try:
            request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
            with opener.open(request, timeout=2) as response:
                models = json.load(response).get("data", [])
                if any(model.get("id") == expected_model_id for model in models):
                    return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise TimeoutError(f"Authenticated {expected_model_id} model did not become ready at {base_url}")


def resolve_artifacts(args, preset: PresetSpec, cache: Path) -> Tuple[Path, Optional[Path]]:
    models_dir = cache / "models" / preset.model_id
    if args.model is not None:
        trunk = args.model.resolve()
        if not trunk.is_file():
            raise FileNotFoundError(f"Model not found: {trunk}")
        unpinned = bool(getattr(args, "allow_unpinned_local", False))
        art0 = preset.artifacts[0]
        if unpinned:
            print(
                f"Warning: --allow-unpinned-local set; skipping pinned SHA-256/template check for {trunk.name}",
                file=sys.stderr, flush=True,
            )
            verify_gguf_file(trunk, expected_arch=art0.arch)
        else:
            verify_gguf_file(
                trunk,
                expected_size=art0.size,
                expected_sha256=art0.sha256,
                expected_arch=art0.arch,
                expected_template_sha256=art0.template_sha256,
            )
        ple = None
        if len(preset.artifacts) > 1:
            if args.ple is None and "-00001-of-" not in str(trunk):
                raise ValueError(
                    "Cannot infer companion shard from --model filename without '-00001-of-'; pass --ple explicitly"
                )
            ple_path = (args.ple if args.ple is not None else Path(str(trunk).replace("-00001-of-", "-00002-of-"))).resolve()
            if ple_path == trunk or not ple_path.is_file():
                raise FileNotFoundError(f"Companion shard not found: {ple_path}")
            art1 = preset.artifacts[1]
            verify_gguf_file(
                ple_path,
                expected_size=None if unpinned else art1.size,
                expected_sha256=None if unpinned else art1.sha256,
                expected_arch=art1.arch,
                forbid_template=(art1.template_sha256 is None),
                drop_page_cache=(art1.template_sha256 is None),
            )
            ple = ple_path
        return trunk, ple

    if args.ple is not None:
        raise ValueError("--ple requires --model")

    legacy_dir = cache / "models"

    def find_cached(art: ArtifactSpec) -> Optional[Path]:
        for base_dir in (models_dir, legacy_dir):
            cand = base_dir / art.filename
            if cand.is_file():
                return cand
        return None

    models_dir.mkdir(parents=True, exist_ok=True)
    missing_bytes = sum(art.size for art in preset.artifacts if find_cached(art) is None)
    if missing_bytes > 0:
        free_bytes = shutil.disk_usage(models_dir).free
        needed = missing_bytes + MIN_FREE_DISK_HEADROOM_BYTES
        if free_bytes < needed:
            raise RuntimeError(
                f"Insufficient disk space in {models_dir}: {free_bytes / (1 << 30):.2f} GiB free, "
                f"need at least {needed / (1 << 30):.2f} GiB"
            )

    resolved = []
    for art in preset.artifacts:
        existing = find_cached(art)
        if existing is not None and existing.parent == legacy_dir:
            path = existing.resolve()
            print(f"Reusing existing cached GGUF {path}; verifying layout and SHA-256...", flush=True)
            verify_gguf_file(
                path,
                expected_size=art.size,
                expected_sha256=art.sha256,
                expected_arch=art.arch,
                expected_template_sha256=art.template_sha256,
                forbid_template=(art.template_sha256 is None),
                drop_page_cache=(art.template_sha256 is None),
            )
            resolved.append(path)
            continue

        from huggingface_hub import hf_hub_download

        local_target = models_dir / art.filename
        raw_path = Path(
            hf_hub_download(
                repo_id=preset.hf_repo,
                revision=preset.hf_revision,
                filename=art.filename,
                local_dir=models_dir,
            )
        )
        path = raw_path.resolve()
        print(f"Verifying GGUF layout and SHA-256 for {path.name}...", flush=True)
        try:
            verify_gguf_file(
                path,
                expected_size=art.size,
                expected_sha256=art.sha256,
                expected_arch=art.arch,
                expected_template_sha256=art.template_sha256,
                forbid_template=(art.template_sha256 is None),
                drop_page_cache=(art.template_sha256 is None),
            )
        except Exception:
            local_target.unlink(missing_ok=True)
            if path != local_target:
                path.unlink(missing_ok=True)
            raise
        resolved.append(path)
    return resolved[0], (resolved[1] if len(resolved) > 1 else None)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=tuple(PRESETS), default="muse-glimmer-1.5-30b")
    parser.add_argument("--cache", type=Path, default=Path("/content/wayra-colab"))
    parser.add_argument("--model", type=Path, help="Use an existing local primary GGUF (verified against preset SHA-256 pins)")
    parser.add_argument("--ple", type=Path, help="Use an existing local Qwen4 PLE companion GGUF (verified against preset SHA-256 pins)")
    parser.add_argument("--allow-unpinned-local", action="store_true",
                        help="Allow custom local --model/--ple files without preset SHA-256 pins (requires --local-only; GGUF EOF/arch checks still run)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--n-ctx", type=int, default=None)
    parser.add_argument("--cpu-layers", type=int, default=None,
                        help="CPU/host-streamed trunk layers for Muse (default: 6) or Ternary Bonsai 2.5 (default: 33; 64 for pure CPU)")
    parser.add_argument("--hot-mib", type=int, default=None,
                        help="Qwen4 hot-expert VRAM budget in MiB (default: 1450)")
    parser.add_argument("--hot-adapt-interval", type=int, default=None,
                        help="Qwen4 hot-bank refresh interval (default: auto; 0=static, needs --hot-counts for a nonzero bank)")
    parser.add_argument("--hot-counts", type=Path, help="Optional local Qwen4 [41, 256] .npy expert-count table")
    parser.add_argument("--moe-cache-mib", type=int, default=None,
                        help="GPU MoE LRU expert cache budget in MiB for libllama MoE presets")
    parser.add_argument("--moe-cache-cpu-share", type=float, default=None,
                        help="Share [0.0..1.0] of MoE cache misses computed on CPU for libllama presets (default: 0.0)")
    parser.add_argument("--gpu-layers", type=int, default=None,
                        help="GPU layers to offload for libllama presets (-1=all non-overridden layers)")
    parser.add_argument("--reuse-cache", action=argparse.BooleanOptionalAction, default=None,
                        help="Reuse shared prompt prefix KV cache across requests (bypassed while libllama MTP is active)")
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable/disable <think> block framing on thinking ChatML libllama presets (default: auto)")
    parser.add_argument("--ubatch", type=int, default=None,
                        help="Physical micro-batch size for libllama presets (default: 128)")
    parser.add_argument("--kv-q8", action=argparse.BooleanOptionalAction, default=None,
                        help="Quantize K/V cache to Q8_0 for libllama presets to maximize GPU layers (default: on)")
    parser.add_argument("--copy-spans", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable zero-VRAM copy-span speculative drafting for libllama presets (default: on)")
    parser.add_argument("--n-draft", type=int, default=None, help="Speculative draft tokens per step")
    parser.add_argument("--max-vram-mib", type=int, default=None,
                        help="Sampled device VRAM budget in MiB: stop on the first over-budget or failed reading (default: 3900 for 4 GB presets)")
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU worker threads (default: 0/auto for Bonsai pure-CPU --cpu-layers 64, else 2)")
    parser.add_argument("--local-only", action="store_true", help="Skip public inference sharing")
    parser.add_argument("--skip-install", action="store_true", help="Reuse installed Python dependencies")
    args = parser.parse_args(argv)
    preset = PRESETS[args.preset]
    if args.n_ctx is None:
        args.n_ctx = preset.default_n_ctx
    if args.n_draft is None:
        if preset.so_name == "libwayra_bonsai.so" and args.cpu_layers == 64:
            args.n_draft = 2
        else:
            args.n_draft = preset.default_n_draft
    if args.threads is None:
        if preset.so_name == "libwayra_bonsai.so" and args.cpu_layers == 64:
            args.threads = 0
        else:
            args.threads = 2
    if args.max_vram_mib is None:
        args.max_vram_mib = preset.default_max_vram_mib
    min_threads = 0 if preset.so_name == "libwayra_bonsai.so" else 1
    if not (1 <= args.port <= 65535 and 1 <= args.n_ctx <= preset.max_n_ctx and
            min_threads <= args.threads <= 64 and 0 <= args.n_draft <= preset.max_n_draft):
        parser.error("port, context, draft tokens or thread count out of range for selected preset")
    has_llama_preset_opts = any(
        x is not None for x in (
            args.moe_cache_mib, args.moe_cache_cpu_share, args.gpu_layers,
            args.reuse_cache, args.thinking, args.ubatch, args.kv_q8, args.copy_spans,
        )
    )
    if args.preset == "muse-glimmer-1.5-30b":
        if any(x is not None for x in (args.hot_mib, args.hot_adapt_interval, args.hot_counts, args.ple)) or has_llama_preset_opts:
            parser.error("Qwen4 and libllama options cannot be used with --preset muse-glimmer-1.5-30b")
        if args.cpu_layers is None:
            args.cpu_layers = 6
        if not (1 <= args.cpu_layers <= 52):
            parser.error("Muse --cpu-layers must be 1..52")
    elif args.preset == "qwen4-35b-a3b":
        if args.cpu_layers is not None or has_llama_preset_opts:
            parser.error("Muse and libllama options cannot be used with --preset qwen4-35b-a3b")
        if args.hot_mib is None:
            args.hot_mib = 1450
        if args.hot_counts is not None and not args.hot_counts.is_file():
            parser.error("Qwen4 --hot-counts must point to a local file")
        if args.hot_adapt_interval is None:
            args.hot_adapt_interval = 32 if args.hot_counts is None else 0
        if args.hot_mib < 0 or args.hot_adapt_interval < 0:
            parser.error("Qwen4 --hot-mib and --hot-adapt-interval must be >= 0")
        if args.hot_mib > 0 and args.hot_counts is None and args.hot_adapt_interval == 0:
            parser.error("A nonzero static Qwen4 hot bank requires --hot-counts; use --hot-mib 0 to disable it")
    elif preset.so_name == "libwayra_bonsai.so":
        has_non_bonsai_opts = any(
            x is not None for x in (
                args.hot_mib, args.hot_adapt_interval, args.hot_counts, args.ple,
                args.moe_cache_mib, args.moe_cache_cpu_share, args.gpu_layers, args.ubatch, args.kv_q8,
            )
        )
        if has_non_bonsai_opts:
            parser.error(f"Qwen4 and libllama-only options cannot be used with --preset {args.preset}")
        if args.cpu_layers is None:
            args.cpu_layers = preset.default_cpu_layers
        if not (0 <= args.cpu_layers <= 64):
            parser.error("Bonsai --cpu-layers must be 0..64")
        if args.reuse_cache is None:
            args.reuse_cache = True
        if args.copy_spans is None:
            args.copy_spans = preset.default_copy_spans
    elif preset.so_name == "libwayra_llama.so":
        if args.cpu_layers is not None or any(x is not None for x in (args.hot_mib, args.hot_adapt_interval, args.hot_counts, args.ple)):
            parser.error(f"Muse and Qwen4 options cannot be used with --preset {args.preset}")
        if not preset.default_cpu_moe and (args.moe_cache_mib is not None or args.moe_cache_cpu_share is not None):
            parser.error(f"--moe-cache-* options require a MoE preset (not {args.preset})")
        if args.moe_cache_mib is None:
            args.moe_cache_mib = preset.default_moe_cache_mib
        if args.moe_cache_cpu_share is None:
            args.moe_cache_cpu_share = 0.0
        if args.gpu_layers is None:
            args.gpu_layers = preset.default_gpu_layers
        if args.reuse_cache is None:
            args.reuse_cache = True
        if args.ubatch is None:
            args.ubatch = min(preset.default_ubatch, args.n_ctx)
        if args.kv_q8 is None:
            args.kv_q8 = preset.default_kv_q8
        if args.copy_spans is None:
            args.copy_spans = preset.default_copy_spans
        if args.moe_cache_mib < 0 or args.gpu_layers < -1 or not (1 <= args.ubatch <= min(512, args.n_ctx)):
            parser.error("--moe-cache-mib must be >= 0, --gpu-layers >= -1, and --ubatch in 1..min(512, n_ctx)")
        if not math.isfinite(args.moe_cache_cpu_share) or not (0.0 <= args.moe_cache_cpu_share <= 1.0):
            parser.error("--moe-cache-cpu-share must be in 0.0..1.0")
    if args.max_vram_mib is not None and args.max_vram_mib < 512:
        parser.error("--max-vram-mib must be >= 512")
    if args.ple is not None and args.model is None:
        parser.error("--ple requires --model")
    if args.allow_unpinned_local:
        if args.model is None:
            parser.error("--allow-unpinned-local requires --model")
        if not args.local_only:
            parser.error("--allow-unpinned-local requires --local-only (public Quick Tunnel requires pinned SHA-256 artifacts)")
    return args


def log_repo_revision() -> None:
    if (REPO / ".git").exists():
        res = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True, text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            print(f"WayraLLM checkout: {res.stdout.strip()}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    preset = PRESETS[args.preset]
    if args.preset == "ternary-bonsai-2.5-27b":
        pin_request = os.environ.get("WAYRA_PIN_HOST_LAYERS", "0")
        if pin_request not in ("", "0"):
            raise RuntimeError("WAYRA_PIN_HOST_LAYERS is no longer supported; unset it to use pageable mmap")
    if platform.system() != "Linux" or platform.machine() != "x86_64" or not shutil.which("nvidia-smi"):
        raise SystemExit("error: This launcher requires a Linux x86-64 NVIDIA GPU runtime (Colab T4)")
    log_repo_revision()
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True, timeout=1.0)
    if args.max_vram_mib is not None:
        check_vram_budget(args.max_vram_mib)
    if not args.skip_install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(REPO / "air_llm"), "jinja2"], check=True)
        _ensure_airllm_importable()
    args.cache.mkdir(parents=True, exist_ok=True)
    cache = args.cache.resolve()
    # Keep executable inputs and outputs out of recycled --cache (which may be Drive).
    # tempfile makes a fresh owner-only runtime, removed after both children exit.
    with tempfile.TemporaryDirectory(prefix="wayra-colab-runtime-") as temp:
        runtime = Path(temp)
        key = os.environ.get("WAYRA_API_KEY") or secrets.token_urlsafe(32)
        llama, bindir = build_engine(runtime, args.preset, engine_dir=runtime)
        env = server_env(llama, bindir, runtime, key, preset_name=args.preset, engine_dir=runtime)
        model, ple = resolve_artifacts(args, preset, cache)
        tunnel_binary = None if args.local_only else cloudflared(runtime)
        if args.max_vram_mib is not None:
            check_vram_budget(args.max_vram_mib)
        return serve(args, preset, model, ple, env, key, tunnel_binary)


def serve(args, preset, model, ple, env, key, tunnel_binary):
    def interrupt(*_):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        return _run_monitored_server(args, preset, model, ple, env, key, tunnel_binary)
    finally:
        signal.signal(signal.SIGTERM, previous)


def _ensure_airllm_importable():
    air_llm_dir = str(REPO / "air_llm")
    if air_llm_dir not in sys.path:
        sys.path.insert(0, air_llm_dir)
    importlib.invalidate_caches()


def _run_monitored_server(args, preset, model, ple, env, key, tunnel_binary):
    _ensure_airllm_importable()
    from airllm.colab_watchdog import VramWatchdog
    from airllm.tunnel import CloudflareTunnel, stop_process

    tunnel = None
    with subprocess.Popen(server_command(args, model, ple), env=env) as server:
        try:
            with VramWatchdog(server, args.max_vram_mib, check_vram_budget) as watchdog:
                def check_server():
                    watchdog.check()
                    if (code := server.poll()) is not None:
                        watchdog.check()
                        raise RuntimeError(f"WayraLLM inference server exited with status {code}")
                    if tunnel is not None:
                        tunnel.check_running()

                base = f"http://127.0.0.1:{args.port}"
                wait_for_server(base, key, check_server, timeout=600, expected_model_id=preset.model_id)
                check_server()
                if tunnel_binary is not None:
                    tunnel = CloudflareTunnel(tunnel_binary, args.port)
                    base = tunnel.start()
                    wait_for_server(base, key, check_server, timeout=60, expected_model_id=preset.model_id)
                    check_server()
                print(f"WayraLLM inference ({preset.model_id}): {base}/v1", flush=True)
                if not os.environ.get("WAYRA_API_KEY"):
                    print(f"Private Bearer key (do not share this output): {key}", flush=True)
                while True:
                    check_server()
                    time.sleep(0.25)
        except KeyboardInterrupt:
            return 0
        finally:
            try:
                if tunnel:
                    tunnel.stop()
            finally:
                stop_process(server)


if __name__ == "__main__":
    raise SystemExit(main())
