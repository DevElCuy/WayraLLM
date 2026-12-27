"""CPU-only checks for the Colab launcher; no weights or public network."""
import contextlib
import hashlib
import importlib.util
import shlex
import struct
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from airllm import qwen4_native
from airllm.server import Qwen4ChatBackend, create_server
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
    readings = iter(["3640\n", "3500\n", "3950\n", "3960\n", "3700\n", "3980\n", "3990\n", "4000\n"])

    def fake_run(cmd, capture_output, text, check):
        assert "nvidia-smi" in cmd[0]
        val = next(readings)
        if val == "ERR":
            raise OSError("transient")
        return SimpleNamespace(stdout=val)

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    assert launcher.check_vram_budget(3900) == 3640
    with pytest.raises(RuntimeError, match="exceeds configured --max-vram-mib"):
        launcher.check_vram_budget(3400)

    # Supervisor loop tolerates transient spikes (<3 consecutive) and enforces sustained breaches (>=3)
    s = launcher.poll_vram_budget(3900, 0)
    assert s == 1
    s = launcher.poll_vram_budget(3900, s)
    assert s == 2
    s = launcher.poll_vram_budget(3900, s)
    assert s == 0  # dropped back to 3700 MiB -> resets counter
    s = launcher.poll_vram_budget(3900, s)
    s = launcher.poll_vram_budget(3900, s)
    with pytest.raises(RuntimeError, match="3 consecutive checks"):
        launcher.poll_vram_budget(3900, s)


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
