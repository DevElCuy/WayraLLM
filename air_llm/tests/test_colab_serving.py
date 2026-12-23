"""CPU-only checks for the Colab launcher; no weights or public network."""
import contextlib
import hashlib
import importlib.util
import shlex
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from airllm.server import create_server
from airllm.tunnel import CloudflareTunnel

_spec = importlib.util.spec_from_file_location(
    'colab_1click', Path(__file__).resolve().parents[2] / 'scripts' / 'colab_1click.py',
)
launcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launcher)


def test_launcher_uses_real_server():
    args = SimpleNamespace(port=8000, cpu_layers=6, n_ctx=16640, threads=2)
    command = launcher.server_command(args, '/models/muse.gguf')
    assert command[:4] == [sys.executable, '-u', '-m', 'airllm.server']
    flags = dict(zip(command[4::2], command[5::2]))
    assert flags == {'--host': '127.0.0.1', '--port': '8000', '--muse-model': '/models/muse.gguf',
                     '--muse-cpu-layers': '6', '--n-ctx': '16640', '--threads': '2',
                     '--muse-prefill-batch': '224', '--n-draft': '0'}


@contextlib.contextmanager
def local_server(api_key, model_instance):
    with create_server(port=0, model_instance=model_instance, model_name=launcher.MODEL_ID,
                       api_key=api_key) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}'
        finally:
            server.shutdown()
            thread.join()


def test_readiness_requires_bearer_protection_and_loaded_model(monkeypatch):
    # This fixture tests the existing HTTP handler, not native inference.
    with local_server('test-key', object()) as base:
        launcher.wait_for_server(base, 'test-key', lambda: None, timeout=2)
        monkeypatch.setattr(launcher.time, 'sleep', lambda _: None)
        with pytest.raises(TimeoutError, match='did not become ready'):
            launcher.wait_for_server(base, 'wrong-key', lambda: None, timeout=0.1)
    with local_server('test-key', None) as base:
        with pytest.raises(TimeoutError, match='did not become ready'):
            launcher.wait_for_server(base, 'test-key', lambda: None, timeout=0.1)
    with local_server('', object()) as base:
        with pytest.raises(RuntimeError, match='without Bearer authentication'):
            launcher.wait_for_server(base, 'test-key', lambda: None, timeout=2)


def test_quick_tunnel_start_and_cleanup(tmp_path):
    binary = tmp_path / 'cloudflared'
    binary.write_text(f'''#!/bin/sh
[ "$4" = 'http://127.0.0.1:8000' ] || exit 2
exec {shlex.quote(sys.executable)} -u -c 'import time; print("https://fixture.trycloudflare.com"); time.sleep(10)'
''')
    binary.chmod(0o755)
    tunnel = CloudflareTunnel(binary, 8000)
    try:
        assert tunnel.start(timeout=2) == 'https://fixture.trycloudflare.com'
        process = tunnel.process
        tunnel.check_running()
    finally:
        tunnel.stop()
    assert process.poll() is not None


def test_quick_tunnel_timeout_cleans_up(tmp_path):
    binary = tmp_path / 'cloudflared'
    binary.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -c 'import time; time.sleep(10)'\n")
    binary.chmod(0o755)
    tunnel = CloudflareTunnel(binary, 8000)
    with pytest.raises(TimeoutError, match='did not report'):
        tunnel.start(timeout=0.1)
    assert tunnel.process is None


def test_cloudflared_is_kept_only_with_the_right_checksum(tmp_path, monkeypatch):
    released = tmp_path / 'released'
    released.write_bytes(b'tunnel program')
    cache = tmp_path / 'cache'
    cache.mkdir()
    opened = []

    def urlopen(url, timeout):
        opened.append(url)
        return released.open('rb')

    monkeypatch.setattr(launcher.shutil, 'which', lambda name: None)
    monkeypatch.setattr(launcher.urllib.request, 'urlopen', urlopen)
    with pytest.raises(RuntimeError, match='Unexpected checksum'):
        launcher.cloudflared(cache)
    assert not list(cache.iterdir())

    monkeypatch.setattr(launcher, 'CLOUDFLARED_SHA256', hashlib.sha256(released.read_bytes()).hexdigest())
    binary = launcher.cloudflared(cache)
    assert binary.read_bytes() == b'tunnel program' and binary.stat().st_mode & 0o100
    assert launcher.cloudflared(cache) == binary and len(opened) == 2
    assert all(f'/download/{launcher.CLOUDFLARED_TAG}/' in url for url in opened)
