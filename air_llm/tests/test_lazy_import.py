"""The package loads its classes on first use."""
import subprocess
import sys

import pytest

import airllm


def run(code):
    return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)


def test_muse_server_does_not_load_torch():
    r = run("import sys, airllm.server, airllm.muse_native, airllm.muse_chat; "
            "print([m for m in ('torch', 'transformers') if m in sys.modules])")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == '[]'


@pytest.mark.parametrize('name', [*airllm._CORE, *airllm._FAMILIES])
def test_every_class_is_still_available(name):
    try:
        value = getattr(airllm, name)
    except AttributeError as e:         # only a missing optional dependency is acceptable
        assert isinstance(e.__cause__, ImportError), e
        pytest.skip(str(e))
    assert value.__name__ == name and name in dir(airllm)


def test_star_import_skips_only_what_is_missing():
    r = run("import sys; sys.modules['airllm.airllm_baichuan'] = None\n"
            "from airllm import *\n"
            "print(AutoModel.__name__, AirLLMLlama2.__name__, AirLLMMuseGlimmer.__name__, 'AirLLMBaichuan' in globals())")
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[-1].split() == ['AutoModel', 'AirLLMLlama2', 'AirLLMMuseGlimmer', 'False']
    assert 'optional model class AirLLMBaichuan is unavailable' in r.stderr


def test_submodule_after_plain_import():
    r = run("import airllm; print(airllm.utils.__name__)")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == 'airllm.utils'


def test_submodule_with_a_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, 'airllm.utils', None)      # makes its import fail
    monkeypatch.delattr(airllm, 'utils', raising=False)
    assert not hasattr(airllm, 'utils')


def test_unknown_name():
    with pytest.raises(AttributeError, match='no attribute'):
        airllm.NoSuchModel
    with pytest.raises(ImportError):
        from airllm import NoSuchModel  # noqa: F401
