"""load_config expands ~ and environment variables in config string values."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from hivla import load_config


def _write(tmp_path, data):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return str(path)


def test_expands_var_with_default_when_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("HIVLA_MODELS", raising=False)
    cfg = _write(tmp_path, {"model": {"checkpoint": "${HIVLA_MODELS:-cache/models}/m"}})
    assert load_config(cfg)["model"]["checkpoint"] == "cache/models/m"


def test_env_overrides_default(tmp_path, monkeypatch):
    monkeypatch.setenv("HIVLA_MODELS", "/data/models")
    cfg = _write(tmp_path, {"model": {"checkpoint": "${HIVLA_MODELS:-cache/models}/m"}})
    assert load_config(cfg)["model"]["checkpoint"] == "/data/models/m"


def test_bare_var_forms(tmp_path, monkeypatch):
    monkeypatch.setenv("CKPT", "/w")
    cfg = _write(tmp_path, {"a": "$CKPT/x", "b": "${CKPT}/y"})
    out = load_config(cfg)
    assert out["a"] == "/w/x"
    assert out["b"] == "/w/y"


def test_unset_var_without_default_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("MISSING", raising=False)
    cfg = _write(tmp_path, {"model": {"checkpoint": "${MISSING}/x"}})
    with pytest.raises(KeyError, match="MISSING"):
        load_config(cfg)


def test_unset_bare_var_without_default_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("MISSING", raising=False)
    cfg = _write(tmp_path, {"a": "$MISSING/x"})
    with pytest.raises(KeyError, match="MISSING"):
        load_config(cfg)


def test_expands_user_home(tmp_path):
    cfg = _write(tmp_path, {"a": "~/models"})
    assert load_config(cfg)["a"] == os.path.join(os.path.expanduser("~"), "models")


def test_expands_nested_dicts_and_lists(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOT", "/r")
    cfg = _write(tmp_path, {
        "native_kwargs": {"base_vlm": "${ROOT}/vlm", "cameras": ["$ROOT/cam"]},
        "port": 8000,
    })
    out = load_config(cfg)
    assert out["native_kwargs"]["base_vlm"] == "/r/vlm"
    assert out["native_kwargs"]["cameras"] == ["/r/cam"]
    assert out["port"] == 8000  # non-strings untouched


def test_a_config_is_a_path(tmp_path, monkeypatch):
    from hivla.core.config import resolve_config

    monkeypatch.chdir(tmp_path)
    (tmp_path / "echo.yaml").write_text("model: {backend: torch}\n")
    assert resolve_config("echo.yaml") == Path("echo.yaml")
    assert load_config("echo.yaml")["model"]["backend"] == "torch"


def test_a_bare_name_is_not_looked_up():
    # The old built-in names (hiVLA used to ship configs) are just missing files now.
    with pytest.raises(FileNotFoundError, match="'echo_example'.*path to a YAML file"):
        load_config("echo_example")


def test_there_is_no_configs_command(capsys):
    from hivla import cli

    with pytest.raises(SystemExit):
        cli.main(["configs"])


def test_no_yaml_ships_in_the_package():
    import hivla

    pkg = Path(hivla.__file__).parent
    assert not list(pkg.rglob("*.yaml")), "configs belong in examples/, not the package"
