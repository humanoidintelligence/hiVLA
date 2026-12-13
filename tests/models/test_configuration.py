"""configuration_<type>.py: the native_kwargs each model type accepts, checked before loading."""

from __future__ import annotations

import dataclasses
import importlib
import pkgutil
import re
from pathlib import Path

import pytest
import yaml

import hivla.models
from hivla import cli
from hivla.core.spec import ModelSpec
from hivla.models import available_models, get_adapter
from hivla.models.base import ModelConfig
from hivla.models.openpi.configuration_openpi import OpenpiConfig

ROOT = Path(__file__).resolve().parents[2]
MODELS = Path(hivla.models.__file__).parent


def _typed():
    return [t for t in available_models() if t != "generic"]


def test_every_type_but_generic_has_a_configuration_module():
    for t in _typed():
        mod = importlib.import_module(f"hivla.models.{t}.configuration_{t}")
        adapter = get_adapter(t)
        cls = adapter.config_class
        assert cls is not None and issubclass(cls, ModelConfig), t
        assert cls.__module__ == mod.__name__ and cls.model_type == t, t
        assert dataclasses.is_dataclass(cls) and cls.__dataclass_params__.frozen, t
    assert get_adapter("generic").config_class is None
    on_disk = {m.name for m in pkgutil.iter_modules([str(MODELS)]) if m.ispkg}
    with_config = {p.parent.name for p in MODELS.glob("*/configuration_*.py")}
    assert with_config == set(_typed()) and on_disk == set(available_models())


@pytest.mark.parametrize("t", _typed())
def test_fields_match_the_keys_the_backend_documents(t):
    """No backend reads native_kwargs except through its config (no dict.get left)."""
    src = (MODELS / t / f"modeling_{t}.py").read_text()
    assert not re.search(r"_kwargs\.get\(|\bkw\.get\(", src), t
    cls = get_adapter(t).config_class
    for f in dataclasses.fields(cls):
        assert f.name in cls.__doc__, (t, f.name)  # each key is described


def test_unknown_key_gets_a_suggestion():
    problems = OpenpiConfig.problems({"config": "c", "cameras": {"a": "b"}, "imge_size": [1, 2]})
    assert problems == ["model type 'openpi' has no native_kwargs key 'imge_size'; "
                        "did you mean 'image_size'?"]
    assert "known: [" in OpenpiConfig.problems({"config": "c", "cameras": {"a": "b"}, "zz": 1})[0]


def test_missing_and_ill_typed_keys():
    problems = OpenpiConfig.problems({"cameras": {}, "seed": "x", "image_size": [1, 2, 3]})
    assert problems == [
        "model type 'openpi' requires native_kwargs.config (e.g. pi05_libero)",
        "model type 'openpi' requires native_kwargs.cameras {robot: openpi key}",
        "model type 'openpi': native_kwargs.image_size should be [int, int], got [1, 2, 3]",
        "model type 'openpi': native_kwargs.seed should be int, got 'x'",
    ]


def test_values_from_yaml_and_env_expansion_are_converted():
    cfg = OpenpiConfig.from_kwargs({"config": "c", "cameras": {"a": "b"}, "seed": "7",
                                    "image_size": [256, 192], "task": None})
    assert cfg.seed == 7 and cfg.image_size == (256, 192) and cfg.task is None
    assert cfg.state_key == "observation/state"  # default kept
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 1  # type: ignore[misc]
    rlinf = get_adapter("rlinf").config_class
    assert rlinf.from_kwargs({"config": "c", "pi05": "false", "num_steps": 3.0}).pi05 is False
    for bad in ({"pi05": 1}, {"num_steps": 2.5}, {"num_steps": True}):
        assert rlinf.problems({"config": "c", **bad}), bad


def test_native_kwargs_must_be_a_mapping():
    spec = ModelSpec(type="openpi", native_kwargs=["config"])
    assert get_adapter("openpi").check_config(spec) == ["native_kwargs must be a mapping, got list"]
    with pytest.raises(ValueError, match="mapping"):
        get_adapter("openpi").build_backend(spec)


def test_backend_refuses_an_unknown_key_before_loading():
    spec = ModelSpec(type="gr00t", checkpoint="ckpt",
                     native_kwargs={"embodiment_tag": "gr1", "embodyment": "x"})
    with pytest.raises(ValueError, match="no native_kwargs key 'embodyment'"):
        get_adapter("gr00t").build_backend(spec)


@pytest.mark.parametrize("path", sorted(ROOT.glob("examples/**/*.yaml")), ids=lambda p: p.stem)
def test_examples_have_no_config_problems(path):
    raw = yaml.safe_load(path.read_text())
    if "router" in raw:
        pytest.skip("router config")
    spec = ModelSpec.from_config(raw)
    assert get_adapter(spec.type).check_config(spec) == []


def test_inspect_reports_problems_and_exits_1(tmp_path, capsys):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("model: {type: pokebot}\nnative_kwargs: {ee: eef, camra: wrist}\n")
    assert cli.main(["inspect", "--config", str(cfg)]) == 1
    out = capsys.readouterr()
    report = yaml.safe_load(out.out)
    assert report["problems"] == [
        "model type 'pokebot' has no native_kwargs key 'camra'; did you mean 'camera'?",
        "model type 'pokebot' requires native_kwargs.camera (robot camera name)",
    ]
    assert "error: model type 'pokebot' has no native_kwargs key 'camra'" in out.err
