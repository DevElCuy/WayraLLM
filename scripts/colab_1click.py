#!/usr/bin/env python3
"""Serve Muse Glimmer 1.5 30B with WayraLLM on a Colab T4 runtime."""
import argparse
import hashlib
import json
import os
import platform
import secrets
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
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
CLOUDFLARED_TAG = "2026.12.2"
CLOUDFLARED_SHA256 = "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"


def download(url, digest, path):
    print(f"Downloading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as source, path.open("wb") as output:
        shutil.copyfileobj(source, output)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise RuntimeError(f"Unexpected checksum for {url}")


def unpack_release(url, digest, root, destination):
    if destination.is_dir():
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        path = Path(temp) / "archive.tar.gz"
        download(url, digest, path)
        with tarfile.open(path) as archive:
            archive.extractall(temp, filter="data")
        (Path(temp) / root).rename(destination)


def build_engine(cache):
    llama = cache / LLAMA_TAG
    bindir = llama / "build-hip" / "bin"  # Existing LLAMA_CPP plugin lookup in muse_native.py
    bindir.parent.mkdir(parents=True, exist_ok=True)
    source = llama / "src"
    unpack_release(
        f"{LLAMA_URL}/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "21086122ce6b4be76d865ca3f2065ba072afefcbe285d27dd669b1a5b825dbca",
        f"llama-{LLAMA_TAG}", bindir,
    )
    unpack_release(
        f"{LLAMA_URL}/archive/refs/tags/{LLAMA_TAG}.tar.gz",
        "a7bb2c0a661b1ff031252f5f0ffa190ab78cc60740eb4126214fc28be6a8974a",
        f"llama.cpp-{LLAMA_TAG}", source,
    )
    csrc = REPO / "air_llm" / "airllm" / "csrc"
    with tempfile.TemporaryDirectory(dir=csrc) as temp:
        output = Path(temp) / "libwayra_muse.so"
        subprocess.run([
            "g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-Wall",
            str(csrc / "wayra_muse.cpp"), f"-I{source / 'include'}", f"-I{source / 'ggml/include'}",
            f"-L{bindir}", "-lllama", "-lggml", "-lggml-base", "-l:libggml-cpu-x64.so",
            "-lpthread", "-Wl,-z,defs", f"-Wl,-rpath,{bindir}", "-o", str(output),
        ], check=True)
        output.replace(csrc / output.name)
    return llama, bindir


def server_env(llama, bindir, cache, key):
    env = dict(os.environ, LLAMA_CPP=str(llama), WAYRA_API_KEY=key)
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
    if found := shutil.which("cloudflared"):
        return Path(found)
    target = cache / f"cloudflared-{CLOUDFLARED_TAG}"
    if not target.is_file():
        url = f"https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_TAG}/cloudflared-linux-amd64"
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            binary = Path(temp) / "cloudflared"
            download(url, CLOUDFLARED_SHA256, binary)
            binary.chmod(0o755)
            binary.rename(target)
    return target


def server_command(args, model):
    return [sys.executable, "-u", "-m", "airllm.server", "--host", "127.0.0.1", "--port", str(args.port),
            "--muse-model", str(model), "--muse-cpu-layers", str(args.cpu_layers), "--n-ctx", str(args.n_ctx),
            "--threads", str(args.threads), "--muse-prefill-batch", "224", "--n-draft", "0"]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def wait_for_server(base_url, key, check_running, timeout):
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
                if any(model.get("id") == MODEL_ID for model in models):
                    return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise TimeoutError(f"Authenticated Muse model did not become ready at {base_url}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/content/wayra-colab"))
    parser.add_argument("--model", type=Path, help="Use an existing publisher Q4_K GGUF")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--n-ctx", type=int, default=16640)
    parser.add_argument("--cpu-layers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--local-only", action="store_true", help="Skip public inference sharing")
    parser.add_argument("--skip-install", action="store_true", help="Reuse installed Python dependencies")
    args = parser.parse_args(argv)
    if not (1 <= args.port <= 65535 and 1 <= args.n_ctx <= 131072 and
            1 <= args.cpu_layers <= 52 and 1 <= args.threads <= 64):
        parser.error("port, context, CPU layers or thread count out of range")
    if platform.system() != "Linux" or platform.machine() != "x86_64" or not shutil.which("nvidia-smi"):
        parser.error("This launcher requires a Linux x86-64 NVIDIA GPU runtime (Colab T4)")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)
    if not args.skip_install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(REPO / "air_llm"), "jinja2"], check=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    cache = args.cache.resolve()
    key = os.environ.get("WAYRA_API_KEY") or secrets.token_urlsafe(32)
    llama, bindir = build_engine(cache)
    env = server_env(llama, bindir, cache, key)
    model = args.model
    if model is None:
        from huggingface_hub import hf_hub_download
        model = Path(hf_hub_download(repo_id=HF_REPO, revision=HF_REVISION, filename=MODEL_FILE,
                                     local_dir=cache / "models"))
    if not model.is_file():
        parser.error(f"Model not found: {model}")
    from airllm.tunnel import CloudflareTunnel, stop_process

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    tunnel = None
    with subprocess.Popen(server_command(args, model.resolve()), env=env) as server:
        def check_server():
            if (code := server.poll()) is not None:
                raise RuntimeError(f"WayraLLM inference server exited with status {code}")

        try:
            base = f"http://127.0.0.1:{args.port}"
            wait_for_server(base, key, check_server, timeout=600)
            if not args.local_only:
                tunnel = CloudflareTunnel(cloudflared(cache), args.port)
                base = tunnel.start()
                wait_for_server(base, key, tunnel.check_running, timeout=60)
            print(f"WayraLLM inference: {base}/v1", flush=True)
            if not os.environ.get("WAYRA_API_KEY"):
                print(f"Private Bearer key (do not share this output): {key}", flush=True)
            while True:
                check_server()
                if tunnel:
                    tunnel.check_running()
                time.sleep(1)
        except KeyboardInterrupt:
            return 0
        finally:
            if tunnel:
                tunnel.stop()
            stop_process(server)


if __name__ == "__main__":
    raise SystemExit(main())
