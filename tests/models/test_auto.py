"""models/auto.py: the built-in table, lazy imports, entry points and pkg.mod:Class types."""

from __future__ import annotations

import importlib
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import hivla.models
from hivla import ModelSpec, build_engine_from_spec
from hivla.models import auto
from hivla.models.base import ModelAdapter

MODELS_DIR = Path(hivla.models.__file__).parent

FAKE_PKG = '''
import numpy as np
from hivla.models.base import ModelAdapter, rename_transforms
from hivla.runtimes.base import ModelBackend


class _Backend(ModelBackend):
    def __init__(self, spec):
        self._spec = spec

    def load(self):
        pass

    def predict(self, obs):
        return {"joint_targets": np.full((self._spec.action_horizon, self._spec.action_dim),
                                         7.0, np.float32)}


class FakeAdapter(ModelAdapter):
    name = "fakepolicy"

    def build_backend(self, spec):
        return _Backend(spec)

    def build_transforms(self, spec):
        return rename_transforms(spec)


not_an_adapter = object()
'''


@pytest.fixture
def fake_pkg(tmp_path, monkeypatch):
    """An installed package ``hivla_fake_pkg`` with a ``hivla.models`` entry point."""
    pkg = tmp_path / "hivla_fake_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "hivla_model.py").write_text(FAKE_PKG)
    dist = tmp_path / "hivla_fake_pkg-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: hivla-fake-pkg\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text(textwrap.dedent("""\
        [hivla.models]
        fakepolicy = hivla_fake_pkg.hivla_model:FakeAdapter
        brokenpolicy = hivla_fake_pkg.missing:Nope
        notadapter = hivla_fake_pkg.hivla_model:not_an_adapter
        """))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(auto, "_LOADED", {})
    importlib.invalidate_caches()
    yield
    for name in [m for m in sys.modules if m.startswith("hivla_fake_pkg")]:
        del sys.modules[name]


def _serve_once(model_type):
    engine = build_engine_from_spec(ModelSpec(type=model_type, action_horizon=3, action_dim=2,
                                              warmup=False))
    engine.start()
    return engine.infer({"joint_pos": np.zeros(2, np.float32)})["joint_targets"]


def test_the_table_matches_the_model_directories_and_each_entry_imports():
    dirs = {p.name for p in MODELS_DIR.iterdir() if (p / "__init__.py").exists()}
    assert set(auto.MODELS) == dirs
    for name, path in auto.MODELS.items():
        module = path.partition(":")[0]
        assert module == f"hivla.models.{name}.modeling_{name}"
        adapter = auto._instance(auto._import_path(path), name)
        assert isinstance(adapter, ModelAdapter) and adapter.name == name


def test_importing_hivla_models_imports_no_model_type():
    code = ("import sys, hivla.models as m; "
            "assert not [k for k in sys.modules if k.startswith('hivla.models.') and "
            "k.count('.') > 2], sorted(sys.modules); "
            "m.get_adapter('openpi'); "
            "assert 'hivla.models.openpi.modeling_openpi' in sys.modules; "
            "assert 'hivla.models.gr00t.modeling_gr00t' not in sys.modules; "
            "from hivla.models import Gr00tAdapter, NativeAdapter; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def test_same_adapter_every_time():
    assert hivla.models.get_adapter("openpi") is hivla.models.get_adapter("openpi")


def test_entry_point(fake_pkg):
    assert "fakepolicy" in hivla.models.available_models()
    assert "hivla_fake_pkg.hivla_model" not in sys.modules  # listing imports nothing
    assert hivla.models.get_adapter("fakepolicy").name == "fakepolicy"
    assert (_serve_once("fakepolicy") == 7.0).all()


def test_entry_point_errors_name_the_entry_point(fake_pkg):
    with pytest.raises(ImportError, match="entry point brokenpolicy = 'hivla_fake_pkg.missing:Nope'"):
        hivla.models.get_adapter("brokenpolicy")
    with pytest.raises(TypeError, match="not a ModelAdapter"):
        hivla.models.get_adapter("notadapter")


def test_path_type(fake_pkg):
    path = "hivla_fake_pkg.hivla_model:FakeAdapter"
    assert isinstance(hivla.models.get_adapter(path), ModelAdapter)
    assert (_serve_once(path) == 7.0).all()
    with pytest.raises(ImportError, match="cannot load model type 'hivla_fake_pkg.hivla_model:Nope'"):
        hivla.models.get_adapter("hivla_fake_pkg.hivla_model:Nope")
    with pytest.raises(TypeError, match="not a ModelAdapter"):
        hivla.models.get_adapter("hivla_fake_pkg.hivla_model:not_an_adapter")


def test_unknown_type_says_how_to_add_one(monkeypatch):
    monkeypatch.setattr(auto, "_entry_points", lambda: [])
    with pytest.raises(ValueError, match=r"unknown model type 'nope'; available: \['generic'.*"
                                         r"'hivla.models' entry point.*package.module:AdapterClass"):
        hivla.models.get_adapter("nope")
    with pytest.raises(ValueError, match="unknown model type"):
        hivla.models.get_adapter("not a path:")


def test_register_model_wins(monkeypatch):
    class Mine(ModelAdapter):
        name = "openpi"

        def build_backend(self, spec):
            raise NotImplementedError

        def build_transforms(self, spec):
            return [], []

    mine = Mine()
    monkeypatch.setitem(auto._REGISTRY, "openpi", mine)
    assert hivla.models.get_adapter("openpi") is mine
    monkeypatch.delitem(auto._REGISTRY, "openpi")
    assert hivla.models.get_adapter("openpi") is not mine
    register = hivla.models.register_model
    monkeypatch.setattr(auto, "_REGISTRY", {})
    Mine.name = "mine_only"
    assert register(mine) is mine and "mine_only" in hivla.models.available_models()
