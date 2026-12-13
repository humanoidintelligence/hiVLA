"""examples/: every config loads, names its type with `type:`, and `hivla inspect` takes it."""

from __future__ import annotations

import json

import pytest

from conftest import EXAMPLE_CONFIGS, EXAMPLES, example
from hivla import cli, load_config
from hivla.core.spec import ModelSpec
from hivla.models import available_models

SERVING = [c for c in EXAMPLE_CONFIGS if c != "router.yaml"]
#: Variables some examples read; inspect never opens the paths.
ROOTS = ("HIVLA_MODELS", "OPENPI_DATA_HOME", "RLINF_CKPT")


def test_one_example_dir_per_model_type():
    # benchmark/ holds the hiBench glue and its scripts, not configs.
    dirs = {p.name for p in EXAMPLES.iterdir() if p.is_dir()} - {"benchmark"}
    assert dirs == set(available_models()) - {"generic"}
    assert {"echo.yaml", "generic.yaml", "router.yaml"} <= set(EXAMPLE_CONFIGS)


@pytest.mark.parametrize("name", SERVING)
def test_example_config_inspects(monkeypatch, capsys, name):
    for var in ROOTS:
        monkeypatch.setenv(var, "/nonexistent")
    raw = load_config(example(name))
    assert "family" not in (raw.get("model") or {})
    spec = ModelSpec.from_config(raw)
    if "/" in name:  # examples/<type>/<checkpoint>.yaml
        assert spec.type == name.split("/")[0]
    assert cli.main(["inspect", "--config", example(name)]) == 0
    assert json.loads(capsys.readouterr().out)["model_type"] == spec.type


def test_router_example_has_backends():
    assert load_config(example("router.yaml"))["router"]["backends"]
