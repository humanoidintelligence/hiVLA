"""Find the adapter for a model type: built-in table, entry points, or a ``pkg.mod:Class`` path.

``get_adapter(type)`` looks in this order:

1. adapters added with :func:`register_model` in this process;
2. :data:`MODELS`, the built-in types (the module is imported on first use);
3. the ``hivla.models`` entry points of installed packages, e.g. in the
   package's ``pyproject.toml``::

       [project.entry-points."hivla.models"]
       mypolicy = "my_pkg.hivla_model:MyAdapter"

   and then ``type: mypolicy`` in the config;
4. a ``pkg.module:Class`` path written as the type itself
   (``type: my_pkg.hivla_model:MyAdapter``).

The value is a :class:`ModelAdapter` subclass (instantiated without arguments)
or an instance. Only importable modules are loaded; code inside a checkpoint
directory is never run.
"""

from __future__ import annotations

import importlib
import re
import sys
import threading
from typing import Any, Dict, List

from hivla.models.base import ModelAdapter

#: Built-in model types, in the order ``available_models`` lists them.
MODELS: Dict[str, str] = {
    "generic": "hivla.models.generic.modeling_generic:GenericAdapter",
    "lerobot": "hivla.models.lerobot.modeling_lerobot:LerobotAdapter",
    "openpi": "hivla.models.openpi.modeling_openpi:OpenpiAdapter",
    "gr00t": "hivla.models.gr00t.modeling_gr00t:Gr00tAdapter",
    "starvla": "hivla.models.starvla.modeling_starvla:StarvlaAdapter",
    "xpolicylab": "hivla.models.xpolicylab.modeling_xpolicylab:XPolicyLabAdapter",
    "rlinf": "hivla.models.rlinf.modeling_rlinf:RlinfAdapter",
    "pokebot": "hivla.models.pokebot.modeling_pokebot:PokebotAdapter",
    "showharness": "hivla.models.showharness.modeling_showharness:ShowHarnessAdapter",
    "pear": "hivla.models.pear.modeling_pear:PearAdapter",
}

#: Entry-point group external packages register model types under.
ENTRY_POINT_GROUP = "hivla.models"

_PATH = re.compile(r"[A-Za-z_][\w]*(\.[A-Za-z_][\w]*)*:[A-Za-z_][\w]*(\.[A-Za-z_][\w]*)*")

#: Adapters from register_model; checked before everything else.
_REGISTRY: Dict[str, ModelAdapter] = {}
#: Adapters already loaded from MODELS, entry points or paths.
_LOADED: Dict[str, ModelAdapter] = {}
_LOCK = threading.Lock()


def register_model(adapter: ModelAdapter) -> ModelAdapter:
    """Serve ``adapter`` as model type ``adapter.name`` in this process (overrides any other)."""
    _REGISTRY[adapter.name] = adapter
    return adapter


def _entry_points() -> List[Any]:
    from importlib import metadata

    if sys.version_info >= (3, 10):
        return list(metadata.entry_points(group=ENTRY_POINT_GROUP))
    return list(metadata.entry_points().get(ENTRY_POINT_GROUP, []))  # pragma: no cover - 3.9


def _instance(obj: Any, where: str) -> ModelAdapter:
    if isinstance(obj, type) and issubclass(obj, ModelAdapter):
        obj = obj()
    if not isinstance(obj, ModelAdapter):
        raise TypeError(f"{where} is {obj!r}, not a ModelAdapter subclass or instance")
    return obj


def _import_path(path: str) -> Any:
    module, _, attr = path.partition(":")
    obj: Any = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def _load(model_type: str) -> ModelAdapter:
    if model_type in MODELS:
        return _instance(_import_path(MODELS[model_type]), f"built-in model type {model_type!r}")
    for ep in _entry_points():
        if ep.name == model_type:
            where = f"entry point {ep.name} = {ep.value!r} (group {ENTRY_POINT_GROUP!r})"
            try:
                obj = ep.load()
            except Exception as exc:
                raise ImportError(f"cannot load {where}: {exc}") from exc
            return _instance(obj, where)
    if _PATH.fullmatch(model_type):
        try:
            obj = _import_path(model_type)
        except (ImportError, AttributeError) as exc:
            raise ImportError(f"cannot load model type {model_type!r}: {exc}") from exc
        return _instance(obj, f"model type {model_type!r}")
    raise ValueError(
        f"unknown model type {model_type!r}; available: {available_models()}. An installed "
        f"package can add one under the {ENTRY_POINT_GROUP!r} entry point, or set the type to "
        "a 'package.module:AdapterClass' path"
    )


def get_adapter(model_type: str) -> ModelAdapter:
    """The adapter serving ``model_type`` (see the module docstring for the lookup order)."""
    if model_type in _REGISTRY:
        return _REGISTRY[model_type]
    with _LOCK:
        if model_type not in _LOADED:
            _LOADED[model_type] = _load(model_type)
        return _LOADED[model_type]


def available_models() -> List[str]:
    """Built-in types, then registered ones, then entry points (none of them imported)."""
    names = list(MODELS)
    for name in [*_REGISTRY, *(ep.name for ep in _entry_points())]:
        if name not in names:
            names.append(name)
    return names
