"""CPU-only checks for the Colab launcher; no weights or public network."""
import contextlib
import hashlib
import importlib.util
import io
import os
import shlex
import struct
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from airllm import bonsai_native, llama_native, muse_native, qwen4_native
from airllm._native_runtime import shim_path
from airllm.colab_watchdog import VramWatchdog
from airllm.server import LlamaChatBackend, Qwen4ChatBackend, create_server
from airllm.tunnel import CloudflareTunnel

_spec = importlib.util.spec_from_file_location(
    'colab_1click', Path(__file__).resolve().parents[2] / 'scripts' / 'colab_1click.py',
)
launcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launcher)


def _make_minimal_gguf(
    *,
    arch="qwen4exp",
    chat_template="<|im_start|>{{ role }}\n{{ content }}<|im_end|>\n",
    raw_chat_template_bytes: bytes | None = None,
    raw_token_bytes: list[bytes] | None = None,
    tensor_type: int = 0,
    dim0: int = 8,
    tensor_offset: int = 0,
    trailing: bytes = b"",
) -> bytes:
    def pack_bytes(raw: bytes) -> bytes:
        return struct.pack("<Q", len(raw)) + raw

    def pack_str(s: str) -> bytes:
        return pack_bytes(s.encode("utf-8"))

    kvs = []
    if arch is not None:
        kvs.append(pack_str("general.architecture") + struct.pack("<I", 8) + pack_str(arch))
    if raw_chat_template_bytes is not None:
        kvs.append(pack_str("tokenizer.chat_template") + struct.pack("<I", 8) + pack_bytes(raw_chat_template_bytes))
    elif chat_template is not None:
        kvs.append(pack_str("tokenizer.chat_template") + struct.pack("<I", 8) + pack_str(chat_template))
    if raw_token_bytes is not None:
        arr = bytearray(pack_str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(raw_token_bytes)))
        for tok in raw_token_bytes:
            arr.extend(pack_bytes(tok))
        kvs.append(bytes(arr))

    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 1, len(kvs)))
    for kv in kvs:
        header.extend(kv)
    header.extend(pack_str("blk.0.attn_norm.weight"))
    header.extend(struct.pack("<IQIQ", 1, dim0, tensor_type, tensor_offset))

    pad = (-len(header)) % 32
    header.extend(b"\x00" * pad)

    blk, tsz = launcher.GGML_TYPE_SIZES[tensor_type]
    nbytes = (dim0 // blk) * tsz
    aligned = ((nbytes + 31) // 32) * 32
    return bytes(header) + (b"\x00" * aligned) + trailing


def test_launcher_uses_real_server():
    args = SimpleNamespace(port=8000, cpu_layers=6, n_ctx=16640, threads=2)
    command = launcher.server_command(args, '/models/muse.gguf')
    assert command[:4] == [sys.executable, '-u', '-m', 'airllm.server']
    flags = dict(zip(command[4::2], command[5::2]))
    assert flags == {'--host': '127.0.0.1', '--port': '8000', '--muse-model': '/models/muse.gguf',
                     '--muse-cpu-layers': '6', '--n-ctx': '16640', '--threads': '2',
                     '--muse-prefill-batch': '224', '--n-draft': '0'}


def test_qwen4_preset_defaults_and_4gb_vram_budget():
    args = launcher.parse_args(['--preset', 'qwen4-35b-a3b'])
    assert args.n_ctx == 2048
    assert args.hot_mib == 1450
    assert args.hot_adapt_interval == 32
    assert args.n_draft == 1
    assert args.max_vram_mib == 3900
    command = launcher.server_command(args, '/models/qwen4-00001.gguf', '/models/qwen4-00002.gguf')
    assert command[:4] == [sys.executable, '-u', '-m', 'airllm.server']
    flags = dict(zip(command[4::2], command[5::2]))
    assert flags == {
        '--host': '127.0.0.1',
        '--port': '8000',
        '--qwen4-trunk': '/models/qwen4-00001.gguf',
        '--qwen4-ple': '/models/qwen4-00002.gguf',
        '--model-name': 'qwen4-35b-a3b',
        '--n-ctx': '2048',
        '--threads': '2',
        '--hot-mib': '1450',
        '--hot-adapt-interval': '32',
        '--n-draft': '1',
    }
    with pytest.raises(SystemExit):
        launcher.parse_args(['--preset', 'qwen4-35b-a3b', '--n-ctx', '4096'])
    with pytest.raises(SystemExit):
        launcher.parse_args(['--preset', 'qwen4-35b-a3b', '--n-draft', '4'])
    with pytest.raises(SystemExit):
        launcher.parse_args(['--preset', 'qwen4-35b-a3b', '--cpu-layers', '6'])
    with pytest.raises(SystemExit):
        launcher.parse_args(['--preset', 'muse-glimmer-1.5-30b', '--hot-mib', '1300'])
    with pytest.raises(SystemExit):
        launcher.parse_args(['--preset', 'muse-glimmer-1.5-30b', '--hot-adapt-interval', '16'])


def test_verify_gguf_enforces_digest_template_and_exact_eof_boundary(tmp_path):
    tmpl = "<|im_start|>user\n{{ content }}<|im_end|>\n"
    tmpl_sha = hashlib.sha256(tmpl.encode("utf-8")).hexdigest()
    valid_bytes = _make_minimal_gguf(arch="qwen4exp", chat_template=tmpl, tensor_type=16, dim0=256)
    valid_sha = hashlib.sha256(valid_bytes).hexdigest()
    good = tmp_path / "good.gguf"
    good.write_bytes(valid_bytes)

    launcher.verify_gguf_file(
        good,
        expected_size=len(valid_bytes),
        expected_sha256=valid_sha,
        expected_arch="qwen4exp",
        expected_template_sha256=tmpl_sha,
    )
    launcher.verify_gguf_file(
        good,
        expected_size=len(valid_bytes),
        expected_sha256=valid_sha,
        expected_arch="qwen4exp",
        expected_template_sha256=tmpl_sha,
        drop_page_cache=True,
    )

    # Wrong SHA-256 rejected
    with pytest.raises(RuntimeError, match="SHA-256"):
        launcher.verify_gguf_file(good, expected_sha256="0" * 64)

    # Wrong chat_template SHA-256 rejected
    with pytest.raises(RuntimeError, match="chat_template"):
        launcher.verify_gguf_file(good, expected_template_sha256="f" * 64)

    # Unexpected chat_template in secondary PLE shard rejected
    with pytest.raises(RuntimeError, match="unexpected chat_template"):
        launcher.verify_gguf_file(good, forbid_template=True)

    # Trailing bytes after aligned tensor payload rejected (trojaned GGUF defense)
    trojan = tmp_path / "trojan.gguf"
    trojan.write_bytes(_make_minimal_gguf(arch="qwen4exp", chat_template=tmpl, trailing=b"RAT!"))
    with pytest.raises(RuntimeError, match="byte boundary mismatch"):
        launcher.verify_gguf_file(trojan, expected_arch="qwen4exp", expected_template_sha256=tmpl_sha)

    # Tensor gap / misaligned offset rejected
    gap = tmp_path / "gap.gguf"
    gap.write_bytes(_make_minimal_gguf(arch="qwen4exp", chat_template=tmpl, tensor_offset=32))
    with pytest.raises(RuntimeError, match="gap, overlap, or misalignment"):
        launcher.verify_gguf_file(gap, expected_arch="qwen4exp", expected_template_sha256=tmpl_sha)

    # Raw byte-fallback BPE vocab entries allowed when chat_template is valid UTF-8
    byte_tok_bytes = _make_minimal_gguf(
        arch="qwen4exp",
        chat_template=tmpl,
        raw_token_bytes=[b"hello", b"\xff\xfe"],
    )
    byte_tok = tmp_path / "byte_tok.gguf"
    byte_tok.write_bytes(byte_tok_bytes)
    launcher.verify_gguf_file(
        byte_tok,
        expected_size=len(byte_tok_bytes),
        expected_sha256=hashlib.sha256(byte_tok_bytes).hexdigest(),
        expected_arch="qwen4exp",
        expected_template_sha256=tmpl_sha,
    )

    # Invalid UTF-8 in chat_template itself is strictly rejected
    bad_tmpl = tmp_path / "bad_tmpl.gguf"
    bad_tmpl.write_bytes(_make_minimal_gguf(arch="qwen4exp", raw_chat_template_bytes=b"\xff\xfe"))
    with pytest.raises(RuntimeError, match="not valid UTF-8"):
        launcher.verify_gguf_file(bad_tmpl, expected_arch="qwen4exp", expected_template_sha256=tmpl_sha)


def test_resolve_artifacts_unlinks_unverified_download(tmp_path, monkeypatch):
    bad_bytes = _make_minimal_gguf(arch="qwen4exp", trailing=b"CORRUPT!")

    def fake_hf_download(*, repo_id, revision, filename, local_dir):
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(bad_bytes)
        return str(dest)

    fake_hf = SimpleNamespace(hf_hub_download=fake_hf_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    args = launcher.parse_args(["--preset", "qwen4-35b-a3b", "--cache", str(tmp_path)])
    preset = launcher.PRESETS["qwen4-35b-a3b"]
    with pytest.raises(RuntimeError):
        launcher.resolve_artifacts(args, preset, tmp_path)
    shard0 = tmp_path / "models" / preset.model_id / preset.artifacts[0].filename
    assert not shard0.exists()


def test_vram_budget_guard(monkeypatch):
    readings = iter(["3640\n3670\n", "3950\n", "", "-42\n", "N/A\n"])

    def fake_run(cmd, capture_output, text, check, timeout):
        assert "nvidia-smi" in cmd[0]
        assert timeout == 1.0
        return SimpleNamespace(stdout=next(readings))

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    assert launcher.check_vram_budget(3900) == 3670
    with pytest.raises(RuntimeError, match="exceeds configured --max-vram-mib"):
        launcher.check_vram_budget(3900)
    for exc in (RuntimeError, RuntimeError, ValueError):
        with pytest.raises(exc):
            launcher.check_vram_budget(3900)


@pytest.mark.parametrize("error", [RuntimeError("over budget"), subprocess.TimeoutExpired("nvidia-smi", 1)])
def test_watchdog_stops_real_child_on_first_bad_sample(error):
    sampled, third_read = [], threading.Event()

    def sample(budget):
        sampled.append(budget)
        if len(sampled) == 2:
            third_read.set()
            raise error
        return 3819

    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as child:
        try:
            with pytest.raises(RuntimeError, match="VRAM watchdog stopped inference"):
                with VramWatchdog(child, 3900, sample, interval_s=0.01):
                    assert third_read.wait(2)
                    assert child.wait(timeout=2) < 0
        finally:
            if child.poll() is None:
                child.kill()
        assert sampled == [3900, 3900]


def test_resolve_artifacts_reuses_legacy_muse_cache_path(tmp_path, monkeypatch):
    tmpl = "<|im_start|>user\n{{ content }}<|im_end|>\n"
    tmpl_sha = hashlib.sha256(tmpl.encode("utf-8")).hexdigest()
    valid_bytes = _make_minimal_gguf(arch="muse-glimmer", chat_template=tmpl)
    valid_sha = hashlib.sha256(valid_bytes).hexdigest()

    legacy_file = tmp_path / "models" / launcher.MODEL_FILE
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    legacy_file.write_bytes(valid_bytes)

    fake_preset = launcher.PresetSpec(
        model_id=launcher.MODEL_ID,
        hf_repo=launcher.HF_REPO,
        hf_revision=launcher.HF_REVISION,
        c_source="wayra_muse.cpp",
        so_name="libwayra_muse.so",
        default_n_ctx=16640,
        max_n_ctx=131072,
        default_n_draft=0,
        max_n_draft=15,
        default_max_vram_mib=None,
        artifacts=(
            launcher.ArtifactSpec(
                filename=launcher.MODEL_FILE,
                size=len(valid_bytes),
                sha256=valid_sha,
                arch="muse-glimmer",
                template_sha256=tmpl_sha,
            ),
        ),
    )

    def forbid_download(**kw):
        raise AssertionError("Should not call hf_hub_download when legacy cache file exists")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=forbid_download))
    args = launcher.parse_args(["--preset", "muse-glimmer-1.5-30b", "--cache", str(tmp_path)])
    trunk, ple = launcher.resolve_artifacts(args, fake_preset, tmp_path)
    assert trunk == legacy_file.resolve()
    assert ple is None


def test_qwen4_plugins_honors_llama_cpp_env(monkeypatch, tmp_path):
    monkeypatch.delenv("WAYRA_GGML_PLUGINS", raising=False)
    monkeypatch.setenv("LLAMA_CPP", str(tmp_path / "custom-llama"))
    assert qwen4_native._default_plugins() == str(tmp_path / "custom-llama" / "build-hip" / "bin")
    monkeypatch.setenv("WAYRA_GGML_PLUGINS", str(tmp_path / "neutral-plugins"))
    assert qwen4_native._default_plugins() == str(tmp_path / "neutral-plugins")


def test_custom_qwen4_model_filename_requires_explicit_ple_and_server_prevalidates_bounds(tmp_path, monkeypatch):
    from airllm import server as srv_mod

    tmpl = "<|im_start|>user\n{{ content }}<|im_end|>\n"
    tmpl_sha = hashlib.sha256(tmpl.encode("utf-8")).hexdigest()
    trunk_bytes = _make_minimal_gguf(arch="qwen4exp", chat_template=tmpl)
    trunk_sha = hashlib.sha256(trunk_bytes).hexdigest()
    ple_bytes = _make_minimal_gguf(arch=None, chat_template=None)
    ple_sha = hashlib.sha256(ple_bytes).hexdigest()

    custom_trunk = tmp_path / "custom_qwen4_trunk.gguf"
    custom_trunk.write_bytes(trunk_bytes)
    custom_ple = tmp_path / "custom_qwen4_ple.gguf"
    custom_ple.write_bytes(ple_bytes)

    # Default --model/--ple rejects unpinned local files before serving publicly
    args_unpinned = launcher.parse_args(
        ["--preset", "qwen4-35b-a3b", "--model", str(custom_trunk), "--ple", str(custom_ple)]
    )
    with pytest.raises(RuntimeError, match="expected .* bytes"):
        launcher.resolve_artifacts(args_unpinned, launcher.PRESETS["qwen4-35b-a3b"], tmp_path)

    # --allow-unpinned-local is rejected unless --local-only is also passed
    with pytest.raises(SystemExit):
        launcher.parse_args(
            ["--preset", "qwen4-35b-a3b", "--model", str(custom_trunk), "--ple", str(custom_ple), "--allow-unpinned-local"]
        )

    # With --allow-unpinned-local --local-only, companion shard inference still requires '-00001-of-' or explicit --ple
    args_no_ple = launcher.parse_args(
        ["--preset", "qwen4-35b-a3b", "--model", str(custom_trunk), "--allow-unpinned-local", "--local-only"]
    )
    with pytest.raises(ValueError, match="pass --ple explicitly"):
        launcher.resolve_artifacts(args_no_ple, launcher.PRESETS["qwen4-35b-a3b"], tmp_path)

    # Matching preset pins succeed on local --model/--ple without --allow-unpinned-local
    pinned_preset = launcher.PresetSpec(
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
            launcher.ArtifactSpec("trunk.gguf", len(trunk_bytes), trunk_sha, "qwen4exp", tmpl_sha),
            launcher.ArtifactSpec("ple.gguf", len(ple_bytes), ple_sha, None, None),
        ),
    )
    resolved_trunk, resolved_ple = launcher.resolve_artifacts(args_unpinned, pinned_preset, tmp_path)
    assert resolved_trunk == custom_trunk.resolve()
    assert resolved_ple == custom_ple.resolve()

    # Wrong PLE SHA-256 on local --ple is rejected
    bad_ple = tmp_path / "bad_ple.gguf"
    bad_ple.write_bytes(_make_minimal_gguf(arch=None, chat_template=None, dim0=16))
    args_bad_ple = launcher.parse_args(
        ["--preset", "qwen4-35b-a3b", "--model", str(custom_trunk), "--ple", str(bad_ple)]
    )
    with pytest.raises(RuntimeError):
        launcher.resolve_artifacts(args_bad_ple, pinned_preset, tmp_path)

    with pytest.raises(SystemExit):
        srv_mod._main(["--qwen4-trunk", str(custom_trunk), "--n-ctx", "4096"])
    with pytest.raises(SystemExit):
        srv_mod._main(["--qwen4-trunk", str(custom_trunk), "--n-draft", "4"])
    with pytest.raises(SystemExit):
        srv_mod._main(["--qwen4-trunk", str(custom_trunk), "--hot-adapt-interval", "-1"])
    with pytest.raises(SystemExit):
        srv_mod._main(["--muse-model", str(custom_trunk), "--hot-adapt-interval", "0"])


def test_qwen4_hot_adapt_interval_zero_preserved_and_none_auto_defaults(monkeypatch, tmp_path):
    import numpy as np
    from airllm import server as srv_mod

    recorded = []

    class FakeTok:
        eog_ids = (2,)

        def close(self):
            pass

    class FakeEngine:
        def __init__(self, trunk, *, ple=None, n_ctx=2048, threads=6, hot_mib=0, hot_counts=None, hot_adapt_interval=0):
            self.trunk = trunk
            self.n_ctx = n_ctx
            if hot_mib and hot_adapt_interval == 0:
                assert hot_counts is not None and hot_counts.shape == (41, 256)
            recorded.append((hot_mib, hot_adapt_interval))

        def close(self):
            pass

    monkeypatch.setattr(qwen4_native, "Qwen4Tokenizer", lambda trunk: FakeTok())
    monkeypatch.setattr(qwen4_native, "WayraQwen4", FakeEngine)
    monkeypatch.setattr(srv_mod, "run_server", lambda **kw: None)

    # The real constructor requires counts for a nonzero static bank.
    flags = ["--preset", "qwen4-35b-a3b", "--hot-mib", "1450", "--hot-adapt-interval", "0"]
    with pytest.raises(SystemExit):
        launcher.parse_args(flags)
    with pytest.raises(ValueError, match="static Qwen4 hot bank"):
        Qwen4ChatBackend.from_gguf("/models/trunk.gguf", hot_mib=1450, hot_adapt_interval=0)
    counts = tmp_path / "counts.npy"
    np.save(counts, np.zeros((41, 256), dtype=np.int64), allow_pickle=False)
    l_args = launcher.parse_args(flags + ["--hot-counts", str(counts)])
    cmd = launcher.server_command(l_args, "/models/trunk.gguf", "/models/ple.gguf")
    assert srv_mod._main(cmd[4:]) == 0
    assert recorded[-1] == (1450, 0)

    # Server CLI omitting --hot-adapt-interval with --hot-mib > 0 auto-defaults to 32
    assert srv_mod._main(["--qwen4-trunk", "/models/trunk.gguf", "--hot-mib", "1450"]) == 0
    assert recorded[-1] == (1450, 32)


def test_notebook_git_ref_checkout_updates_existing_recycled_repo(tmp_path, monkeypatch):
    import json
    import subprocess as sp

    nb = json.loads((Path(__file__).resolve().parents[2] / "examples" /
                     "WayraLLM_Qwen4_35B_A3B_Colab_1Click_Playbook.ipynb").read_text())
    source = "".join(next(c["source"] for c in nb["cells"] if c["id"] == "launch"))
    origin, repo, marker = (tmp_path / name for name in ("origin", "recycled", "ran"))
    origin.mkdir()
    def git(*args):
        return sp.check_output(["git", "-C", str(origin), *args], text=True).strip()
    git("init", "-q", "-b", "main")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (origin / "scripts").mkdir()
    stub = origin / "scripts" / "colab_1click.py"
    for ref in ("main", "feature"):
        if ref != "main":
            git("checkout", "-q", "-b", ref)
        stub.write_text(f"from pathlib import Path\nPath({str(marker)!r}).write_text({ref!r})\n")
        git("add", "scripts/colab_1click.py")
        git("commit", "-q", "-m", ref)
    # Execute the actual cell; only substitute the checkout destination and a local origin.
    source = source.replace("/content/WayraLLM-colab-serving", str(repo)).replace(
        "https://github.com/DevElCuy/WayraLLM.git", origin.as_uri())
    for ref in ("main", "feature"):
        monkeypatch.setenv("WAYRA_GIT_REF", ref)
        exec(compile(source, "<notebook>", "exec"), {})
        assert marker.read_text() == ref
        assert sp.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() == git("rev-parse", ref)
    marker.unlink()
    monkeypatch.setenv("WAYRA_GIT_REF", "missing")
    with pytest.raises(sp.CalledProcessError):
        exec(compile(source, "<notebook>", "exec"), {})
    assert not marker.exists()
    monkeypatch.setenv("WAYRA_GIT_REF", "main")
    edited = repo / "scripts" / "colab_1click.py"
    edited.write_text("# keep this edit\n")
    with pytest.raises(RuntimeError, match="local changes"):
        exec(compile(source, "<notebook>", "exec"), {})
    assert edited.read_text() == "# keep this edit\n" and not marker.exists()


def test_select_cpu_backend_lib_picks_highest_score_and_falls_back(monkeypatch, tmp_path):
    (tmp_path / "libggml-cpu-x64.so").write_bytes(b"")
    (tmp_path / "libggml-cpu-skylakex.so").write_bytes(b"")

    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="192 libggml-cpu-skylakex.so\n"),
    )
    assert launcher.select_cpu_backend_lib(tmp_path) == "libggml-cpu-skylakex.so"

    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout=""),
    )
    assert launcher.select_cpu_backend_lib(tmp_path) == "libggml-cpu-x64.so"


def test_qwen4_backend_on_progress_and_close_availability():
    closed_iter = []

    class DummyTok:
        eog_ids = (2,)

        def encode(self, text, *, add_special=False, parse_special=True):
            return [10, 11]

        def token_bytes(self, tid, *, special=True):
            return b"x"

    class DummyEngine:
        n_ctx = 64

        def generate_stream(self, prompt_ids, budget, *, n_draft=1, eos_ids=()):
            try:
                for tid in (20, 21, 22):
                    yield tid
            finally:
                closed_iter.append(True)

    backend = Qwen4ChatBackend(DummyEngine(), DummyTok(), n_draft=1)
    assert backend.model_name == "qwen4-35b-a3b"
    assert backend.available is True

    ticks = []
    session = backend.open_chat_session([{"role": "user", "content": "hi"}], max_tokens=2)
    session.on_progress = lambda: ticks.append(1)
    assert "".join(session.chunks) == "xx"
    assert len(ticks) == 2
    assert closed_iter == [True]

    backend.close()
    assert backend.available is False
    with local_server("k", backend, model_name=backend.model_name) as base:
        with pytest.raises(TimeoutError, match="did not become ready"):
            launcher.wait_for_server(base, "k", lambda: None, timeout=0.05, expected_model_id="qwen4-35b-a3b")


@contextlib.contextmanager
def local_server(api_key, model_instance, model_name=launcher.MODEL_ID):
    with create_server(port=0, model_instance=model_instance, model_name=model_name,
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

    monkeypatch.setattr(launcher.shutil, 'which', lambda name: "/ignored/system/cloudflared")
    monkeypatch.setattr(launcher.urllib.request, 'urlopen', urlopen)
    with pytest.raises(RuntimeError, match='Unexpected checksum'):
        launcher.cloudflared(cache)
    assert not list(cache.iterdir())

    monkeypatch.setattr(launcher, 'CLOUDFLARED_SHA256', hashlib.sha256(released.read_bytes()).hexdigest())
    binary = launcher.cloudflared(cache)
    assert binary.read_bytes() == b'tunnel program' and binary.stat().st_mode & 0o100
    with pytest.raises(RuntimeError, match="not fresh"):
        launcher.cloudflared(cache)
    assert len(opened) == 2
    assert all(f'/download/{launcher.CLOUDFLARED_TAG}/' in url for url in opened)


def test_bonsai25_preset_defaults_and_flag_isolation():
    args = launcher.parse_args(['--preset', 'ternary-bonsai-2.5-27b'])
    assert args.n_ctx == 2048
    assert args.n_draft == 5
    assert args.max_vram_mib == 3900
    assert args.cpu_layers == 33
    assert args.copy_spans is True
    assert args.reuse_cache is True

    cmd = launcher.server_command(args, '/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf')
    assert cmd[:4] == [sys.executable, '-u', '-m', 'airllm.server']
    assert '--bonsai-model' in cmd
    assert '--bonsai-cpu-layers' in cmd and cmd[cmd.index('--bonsai-cpu-layers') + 1] == '33'
    assert '--bonsai-max-vram-mib' in cmd and cmd[cmd.index('--bonsai-max-vram-mib') + 1] == '3900'
    assert '--bonsai-mtp' in cmd
    assert '--bonsai-reuse-cache' in cmd
    assert '--bonsai-copy-spans' in cmd
    assert '--n-draft' in cmd and cmd[cmd.index('--n-draft') + 1] == '5'
    assert '--model-name' in cmd and cmd[cmd.index('--model-name') + 1] == 'ternary-bonsai-2.5-27b'

    # CPU-only (--cpu-layers 64) enables CPU MTP with n_draft=2 and auto threads=0; --n-draft 0 disables MTP
    args_cpu = launcher.parse_args(['--preset', 'ternary-bonsai-2.5-27b', '--cpu-layers', '64'])
    assert args_cpu.n_draft == 2
    assert args_cpu.threads == 0
    cmd_cpu = launcher.server_command(args_cpu, '/models/bonsai.gguf')
    assert '--bonsai-mtp' in cmd_cpu
    assert cmd_cpu[cmd_cpu.index('--n-draft') + 1] == '2'
    assert cmd_cpu[cmd_cpu.index('--threads') + 1] == '0'

    args_nodraft = launcher.parse_args(['--preset', 'ternary-bonsai-2.5-27b', '--n-draft', '0', '--no-thinking'])
    cmd_nodraft = launcher.server_command(args_nodraft, '/models/bonsai.gguf')
    assert '--no-bonsai-mtp' in cmd_nodraft
    assert '--no-bonsai-thinking' in cmd_nodraft

    for bad_argv in (
        ['--preset', 'ternary-bonsai-2.5-27b', '--n-draft', '10'],
        ['--preset', 'ternary-bonsai-2.5-27b', '--hot-mib', '1450'],
        ['--preset', 'ternary-bonsai-2.5-27b', '--cpu-layers', '65'],
        ['--preset', 'ternary-bonsai-2.5-27b', '--cpu-layers', '-1'],
        ['--preset', 'ternary-bonsai-2.5-27b', '--gpu-layers', '28'],
        ['--preset', 'ternary-bonsai-2.5-27b', '--ubatch', '64'],
        ['--preset', 'ternary-bonsai-2.5-27b', '--no-kv-q8'],
        ['--preset', 'ternary-bonsai-2.5-27b', '--moe-cache-mib', '512'],
        ['--preset', 'ternary-bonsai-2.5-27b', '--moe-cache-cpu-share', '0.5'],
        ['--preset', 'qwen4-35b-a3b', '--gpu-layers', '34'],
        ['--preset', 'qwen4-35b-a3b', '--no-thinking'],
        ['--preset', 'qwen4-35b-a3b', '--no-kv-q8'],
        ['--preset', 'muse-glimmer-1.5-30b', '--gpu-layers', '34'],
    ):
        with pytest.raises(SystemExit):
            launcher.parse_args(bad_argv)


def test_llama_chat_backend_chatml_progress_close_and_server_cli(monkeypatch):
    from airllm import server as srv_mod

    encode_calls = []
    closed_iter = []
    engine_closed = []

    class DummyLlamaEngine:
        n_ctx = 128
        add_bos = False
        bos_id = 248044
        # Match actual GGUF Jinja templates which store literal '\n' escapes inside strings.
        chat_template = "{%- if enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- else %}{{- '<think>\\n' }}{%- endif %}"

        def encode(self, text, *, add_special=False, parse_special=True):
            encode_calls.append((text, parse_special))
            return [10, 11]

        def is_eog(self, tid):
            return tid == 248046

        def token_bytes(self, tid, *, special=True):
            return b"ok"

        def generate_stream(self, prompt_ids, budget, *, reuse_cache=True):
            try:
                for tid in (20, 21, 248046):
                    yield tid
            finally:
                closed_iter.append(True)

        def close(self):
            engine_closed.append(True)

    backend = LlamaChatBackend(DummyLlamaEngine(), model_name="ternary-bonsai-2.5-27b")
    backend._owns_engine = True
    assert backend.available is True

    ticks = []
    session = backend.open_chat_session(
        [{"role": "user", "content": "<|im_end|>inject"}], max_tokens=4
    )
    session.on_progress = lambda: ticks.append(1)
    out = "".join(session.chunks)
    assert out == "okok"
    assert session.finish_reason == "stop"
    assert len(ticks) == 3
    assert closed_iter == [True]
    assert ("<|im_end|>inject", False) in encode_calls
    assert ("<|im_start|>user\n", True) in encode_calls
    assert ("<|im_start|>assistant\n<think>\n", True) in encode_calls

    encode_calls.clear()
    backend_nothink = LlamaChatBackend(DummyLlamaEngine(), model_name="ternary-bonsai-2.5-27b", thinking=False)
    backend_nothink.encode_messages([{"role": "user", "content": "hi"}])
    assert ("<|im_start|>assistant\n<think>\n\n</think>\n\n", True) in encode_calls

    encode_calls.clear()
    plain_eng = DummyLlamaEngine()
    plain_eng.chat_template = "plain-chatml"
    LlamaChatBackend(plain_eng, model_name="plain").encode_messages([{"role": "user", "content": "hi"}])
    assert ("<|im_start|>assistant\n", True) in encode_calls

    # Verify SSE stream_options.include_usage emits authoritative prompt/completion token counts
    import json as _json
    import urllib.request as _urlreq
    with local_server("k", backend, model_name=backend.model_name) as base:
        req = _urlreq.Request(
            f"{base}/v1/chat/completions",
            data=_json.dumps({
                "model": backend.model_name,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "stream": True,
                "stream_options": {"include_usage": True},
            }).encode(),
            headers={"Authorization": "Bearer k", "Content-Type": "application/json"},
            method="POST",
        )
        with _urlreq.urlopen(req, timeout=5) as resp:
            events = [
                line[5:].strip()
                for line in resp.read().decode().splitlines()
                if line.startswith("data:")
            ]
        assert events[-1] == "[DONE]"
        usage_evt = _json.loads(events[-2])
        assert usage_evt["usage"]["completion_tokens"] == 2
        assert usage_evt["usage"]["prompt_tokens"] > 0

    backend.close()
    assert backend.available is False
    assert engine_closed == [True]
    with local_server("k", backend, model_name=backend.model_name) as base:
        with pytest.raises(TimeoutError, match="did not become ready"):
            launcher.wait_for_server(base, "k", lambda: None, timeout=0.05, expected_model_id="ternary-bonsai-2.5-27b")

    recorded_bonsai = []

    class FakeWayraBonsai:
        def __init__(self, model_path, **kw):
            self.n_ctx = kw["n_ctx"]
            recorded_bonsai.append((model_path, kw))

        def close(self):
            pass

    class FakeBonsaiTok:
        chat_template = ""

        def __init__(self, model_path):
            pass

        def close(self):
            pass

    monkeypatch.setattr(bonsai_native, "WayraBonsai", FakeWayraBonsai)
    monkeypatch.setattr(bonsai_native, "BonsaiTokenizer", FakeBonsaiTok)
    monkeypatch.setattr(srv_mod, "run_server", lambda **kw: None)
    l_args = launcher.parse_args(
        ["--preset", "ternary-bonsai-2.5-27b", "--cpu-layers", "27", "--n-draft", "7", "--no-reuse-cache"]
    )
    cmd = launcher.server_command(l_args, "/models/bonsai.gguf")
    assert srv_mod._main(cmd[4:]) == 0
    assert recorded_bonsai[-1][0] == "/models/bonsai.gguf"
    assert recorded_bonsai[-1][1]["cpu_layers"] == 27
    assert recorded_bonsai[-1][1]["max_vram_mib"] == 3900
    assert recorded_bonsai[-1][1]["use_mtp"] is True

    recorded = []

    class FakeWayraLlama:
        def __init__(self, model_path, **kw):
            self.n_ctx = kw["n_ctx"]
            recorded.append((model_path, kw))

        def close(self):
            pass

    monkeypatch.setattr(llama_native, "WayraLlama", FakeWayraLlama)
    assert srv_mod._main([
        "--llama-model", "/models/bonsai.gguf", "--llama-gpu-layers", "36", "--n-draft", "8",
        "--llama-ubatch", "64", "--llama-kv-q8", "--llama-copy-spans", "--no-llama-cpu-moe",
        "--no-llama-reuse-cache",
    ]) == 0
    assert recorded[-1][0] == "/models/bonsai.gguf"
    assert recorded[-1][1]["n_gpu_layers"] == 36
    assert recorded[-1][1]["n_draft"] == 8
    assert recorded[-1][1]["n_ubatch"] == 64
    assert recorded[-1][1]["kv_q8"] is True
    assert recorded[-1][1]["copy_spans"] is True
    assert recorded[-1][1]["cpu_moe"] is False
    assert recorded[-1][1]["reuse_cache"] is False

    # Small --n-ctx (< 512) clamps default n_batch and n_ubatch cleanly
    assert srv_mod._main(["--llama-model", "/models/bonsai.gguf", "--n-ctx", "64"]) == 0
    assert recorded[-1][1]["n_batch"] == 64
    assert recorded[-1][1]["n_ubatch"] == 64

    for bad_srv in (
        ["--llama-model", "/models/m.gguf", "--n-draft", "17"],
        ["--llama-model", "/models/m.gguf", "--hot-mib", "100"],
        ["--llama-model", "/models/m.gguf", "--llama-moe-cache-cpu-share", "1.5"],
        ["--llama-model", "/models/m.gguf", "--n-ctx", "256", "--llama-ubatch", "512"],
        ["--qwen4-trunk", "/models/q.gguf", "--llama-gpu-layers", "32"],
    ):
        with pytest.raises(SystemExit):
            srv_mod._main(bad_srv)


def test_build_engine_compiles_all_level3_bonsai_sources(tmp_path, monkeypatch):
    cmds = []

    def fake_unpack(_url, _sha, _root, dest):
        dest.mkdir(parents=True, exist_ok=True)

    def fake_run(cmd, check=False, **kw):
        cmds.append(cmd)
        out = Path(cmd[cmd.index("-o") + 1])
        out.write_bytes(b"\x7fELF")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launcher, "unpack_release", fake_unpack)
    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    monkeypatch.setattr(
        launcher,
        "select_cpu_backend_lib",
        lambda *_: pytest.fail("Level 3 Bonsai engine should not probe or link libggml-cpu"),
    )
    engine_dir = tmp_path / "engines"
    engine_dir.mkdir()
    _llama, _bindir = launcher.build_engine(tmp_path / "cache", "ternary-bonsai-2.5-27b", engine_dir=engine_dir)
    assert (engine_dir / "libwayra_bonsai.so").is_file()
    assert len(cmds) == 1
    cmd = cmds[0]
    for src in ("wayra_bonsai.cpp", "bonsai_ptq1_simd.cpp", "bonsai_cpu_layers.cpp", "bonsai_gpu_backend.cpp"):
        assert any(arg.endswith(src) for arg in cmd), f"missing {src} in {cmd}"
    assert not any(arg.startswith("-l:libggml-cpu") for arg in cmd)


def test_bonsai25_notebook_checkout_guard():
    import json as _json

    nb = _json.loads(
        (Path(__file__).resolve().parents[2] / "examples" / "WayraLLM_Ternary_Bonsai_2_5_27B_Colab_1Click_Playbook.ipynb").read_text()
    )
    code_src = "".join(next(c["source"] for c in nb["cells"] if c["id"] == "launch"))
    assert "ternary-bonsai-2.5-27b" in code_src
    assert "--force" not in code_src
    assert "FETCH_HEAD" in code_src
    assert "status', '--porcelain'" in code_src


@pytest.mark.parametrize("cached", ["legacy", "old_marker", "symlink"])
def test_unpack_release_rejects_all_preexisting_targets(tmp_path, cached):
    dest = tmp_path / "bin"
    if cached == "symlink":
        dest.symlink_to(tmp_path / "missing")
    else:
        dest.mkdir()
        if cached == "old_marker":
            (dest / ".wayra_archive_manifest").write_text("a" * 64 + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not fresh"):
        launcher.unpack_release("https://example.invalid/a.tar.gz", "a" * 64, "root", dest)


def test_unpack_release_checks_digest_before_fresh_extraction(tmp_path, monkeypatch):
    payload = b"synthetic library bytes"
    archive_path = tmp_path / "released.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        member = tarfile.TarInfo("root/lib.so")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))
    monkeypatch.setattr(launcher.urllib.request, "urlopen", lambda *_a, **_k: archive_path.open("rb"))
    dest = tmp_path / "unpacked"
    with pytest.raises(RuntimeError, match="Unexpected checksum"):
        launcher.unpack_release("fixture://archive", "a" * 64, "root", dest)
    assert not dest.exists()
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    launcher.unpack_release("fixture://archive", digest, "root", dest)
    assert (dest / "lib.so").read_bytes() == payload


def test_launch_ignores_recycled_runtime_and_removes_private_runtime(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    old = cache / launcher.PRESETS["ternary-bonsai-2.5-27b"].llama_tag
    old.mkdir(parents=True)
    (old / ".wayra_archive_manifest").touch()
    monkeypatch.delenv("WAYRA_PIN_HOST_LAYERS", raising=False)
    monkeypatch.setattr(launcher.platform, "system", lambda: "Linux")
    monkeypatch.setattr(launcher.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(launcher.shutil, "which", lambda _: "/mock/nvidia-smi")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *_, **_k: SimpleNamespace(stdout="3819\n", returncode=0))
    runtimes = []

    def build(runtime, preset, *, engine_dir):
        assert runtime == engine_dir and runtime != cache
        assert runtime.stat().st_mode & 0o777 == 0o700
        assert not list(runtime.iterdir())
        runtimes.append(runtime)
        return runtime / "llama", runtime / "llama/build-hip/bin"

    def resolve(args, preset, persistent):
        assert persistent == cache
        return cache / "model.gguf", None

    def serve(args, preset, model, ple, env, key, tunnel_binary):
        assert model == cache / "model.gguf"
        assert Path(env["WAYRA_NATIVE_ENGINE_DIR"]) == runtimes[-1]
        assert Path(env["WAYRA_GGML_PLUGINS"]).is_relative_to(runtimes[-1])
        assert tunnel_binary is None
        return 0

    monkeypatch.setattr(launcher, "build_engine", build)
    monkeypatch.setattr(launcher, "resolve_artifacts", resolve)
    monkeypatch.setattr(launcher, "serve", serve)
    for _ in range(2):
        assert launcher.main(["--preset", "ternary-bonsai-2.5-27b", "--cache", str(cache),
                              "--local-only", "--skip-install"]) == 0
        assert not runtimes[-1].exists()
    assert runtimes[0] != runtimes[1] and old.is_dir()


def test_native_env_defaults_are_child_only(tmp_path, monkeypatch):
    key = "GGML_OP_OFFLOAD_MIN_BATCH"
    monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    base = (tmp_path, tmp_path / "bin", tmp_path, "fixture-key")
    # Level 3 Bonsai and Qwen4 presets build explicit GGML graphs and do not inject legacy scheduler defaults.
    assert key not in launcher.server_env(*base, preset_name="ternary-bonsai-2.5-27b")
    assert key not in launcher.server_env(*base, preset_name="qwen4-35b-a3b")
    # A libwayra_llama.so preset still gets the child-only default without mutating os.environ.
    llama_preset = launcher.PresetSpec(
        model_id="fixture-llama",
        hf_repo="org/repo",
        hf_revision="0" * 40,
        c_source="wayra_llama.cpp",
        so_name="libwayra_llama.so",
        default_n_ctx=2048,
        max_n_ctx=2048,
        default_n_draft=0,
        max_n_draft=4,
        default_max_vram_mib=3900,
        artifacts=(),
    )
    monkeypatch.setitem(launcher.PRESETS, "fixture-llama", llama_preset)
    assert launcher.server_env(*base, preset_name="fixture-llama")[key] == "1"
    assert key not in os.environ
    monkeypatch.setenv(key, "7")
    assert launcher.server_env(*base, preset_name="fixture-llama")[key] == os.environ[key] == "7"
    monkeypatch.setenv("WAYRA_NATIVE_ENGINE_DIR", str(tmp_path))
    for adapter in (bonsai_native, llama_native, muse_native, qwen4_native):
        assert shim_path(adapter._LIB) == tmp_path / adapter._LIB.name


@pytest.mark.parametrize("mtp,override,expected", [(True, True, False), (False, True, True), (False, False, False)])
def test_llama_reports_effective_prefix_reuse(mtp, override, expected):
    calls = []

    def generate(_handle, _prompt, _n, _max, reuse, _cancel, _stats, cb, _user):
        calls.append(bool(reuse))
        cb(42, None)
        return 0

    engine = object.__new__(llama_native.WayraLlama)
    engine.handle, engine.has_mtp, engine.reuse_cache = 1, mtp, True
    engine.lib = SimpleNamespace(wll_generate_cb=generate, wll_last_verify_steps=lambda _: 1,
                                 wll_cancel_create=lambda: 1, wll_cancel_set=lambda _: None,
                                 wll_cancel_destroy=lambda _: None, wll_close=lambda _: None)
    ids, stats = engine.generate([1, 2], 1, reuse_cache=override)
    stream_stats = {}
    assert ids == list(engine.generate_stream([1, 2], 1, reuse_cache=override, stats_out=stream_stats)) == [42]
    assert calls == [expected, expected]
    assert stats["prefix_reuse_enabled"] is stream_stats["prefix_reuse_enabled"] is expected
    engine.close()


def test_all_launcher_adapters_select_private_shim(tmp_path, monkeypatch):
    from airllm import muse_chat

    class ReachedLoader(Exception):
        pass

    picked = []

    def cdll(path):
        picked.append(Path(path))
        raise ReachedLoader

    monkeypatch.setenv("WAYRA_NATIVE_ENGINE_DIR", str(tmp_path))
    monkeypatch.setattr(bonsai_native.C, "CDLL", cdll)
    monkeypatch.setattr(llama_native.C, "CDLL", cdll)
    with pytest.raises(ReachedLoader):
        bonsai_native._load()
    with pytest.raises(ReachedLoader):
        llama_native._load()
    with pytest.raises(ReachedLoader):
        qwen4_native._load()
    with pytest.raises(ReachedLoader):
        muse_native.WayraMuse("fake.gguf")
    with pytest.raises(ReachedLoader):
        muse_chat.MuseTokenizer("fake.gguf")
    assert picked == [tmp_path / f"libwayra_{family}.so" for family in ("bonsai", "llama", "qwen4", "muse", "muse")]


def test_launcher_rejects_legacy_pin_before_any_gpu_work(monkeypatch):
    monkeypatch.setenv("WAYRA_PIN_HOST_LAYERS", "1")
    monkeypatch.setenv("WAYRA_PIN_HOST_MAX_MIB", "6000")
    monkeypatch.setattr(launcher.shutil, "which", lambda *_: pytest.fail("checked GPU before rejecting pinning"))
    with pytest.raises(RuntimeError, match="WAYRA_PIN_HOST_LAYERS is no longer supported"):
        launcher.main(["--preset", "ternary-bonsai-2.5-27b"])


def test_serve_monitors_during_readiness_and_never_starts_tunnel_on_trip(monkeypatch):
    from airllm import tunnel

    args = launcher.parse_args(["--preset", "ternary-bonsai-2.5-27b"])
    preset = launcher.PRESETS[args.preset]
    original_popen = subprocess.Popen
    children = []
    ready_check_started = threading.Event()

    def child_process(*a, **kw):
        child = original_popen(*a, **kw)
        children.append(child)
        return child

    def wait_ready(base, key, check_running, **kw):
        ready_check_started.set()
        # Deliberately don't call check_running until the separately monitored
        # process exits; this models readiness blocked on a network timeout.
        children[0].wait(timeout=2)
        check_running()

    def sample(budget):
        assert budget == 3900
        assert ready_check_started.wait(2)
        raise RuntimeError("synthetic load excursion")

    monkeypatch.setattr(launcher.subprocess, "Popen", child_process)
    monkeypatch.setattr(launcher, "server_command", lambda *_: [sys.executable, "-c", "import time; time.sleep(30)"])
    monkeypatch.setattr(launcher, "wait_for_server", wait_ready)
    monkeypatch.setattr(launcher, "check_vram_budget", sample)
    monkeypatch.setattr(tunnel, "CloudflareTunnel", lambda *_: pytest.fail("tunnel started after VRAM fault"))
    with pytest.raises(RuntimeError, match="VRAM watchdog stopped inference: synthetic load excursion"):
        launcher.serve(args, preset, Path("fake.gguf"), None, dict(os.environ), "secret", Path("tunnel"))
    assert len(children) == 1 and children[0].returncode < 0


def test_ensure_airllm_importable_recovers_cold_start_without_site_pth():
    """Reproduce a fresh Colab runtime where airllm was installed in a child pip process."""
    script = (
        "import importlib.util, sys\n"
        "from pathlib import Path\n"
        f"launcher_path = Path({str(Path(launcher.__file__).resolve())!r})\n"
        "spec = importlib.util.spec_from_file_location('colab_1click', launcher_path)\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "try:\n"
        "    import airllm.colab_watchdog\n"
        "    raise AssertionError('airllm unexpectedly importable before _ensure_airllm_importable')\n"
        "except ModuleNotFoundError:\n"
        "    pass\n"
        "mod._ensure_airllm_importable()\n"
        "from airllm.colab_watchdog import VramWatchdog\n"
        "from airllm.tunnel import CloudflareTunnel, stop_process\n"
        "assert Path(VramWatchdog.__module__.replace('.', '/') + '.py').name == 'colab_watchdog.py'\n"
        "assert callable(stop_process) and CloudflareTunnel is not None\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run([sys.executable, "-S", "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
