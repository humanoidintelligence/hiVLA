"""Model types: one directory per type, each holding its adapter and backend.

A :class:`ModelAdapter` (``models/base.py``) builds what is specific to one
model type: the backend that loads and runs its checkpoint, and the transforms
that map hiRobot's fields to the model's and back. hiVLA owns only the
type-agnostic machinery (wire codec, batching, caching, transport).

* ``generic``: hiVLA loads a raw checkpoint through a :mod:`hivla.runtimes`
  runtime (torch / ONNX / TensorRT / echo / remote) and normalizes itself.
* ``lerobot``, ``openpi``, ``gr00t``, ``starvla``, ``xpolicylab``, ``rlinf``:
  the model's own package runs the whole pipeline; ``models/<type>/modeling_<type>.py``
  maps the fields.
* ``pokebot``: Pokebot's cloud RoboAPI model, called over HTTP (no local weights).
* ``showharness``, ``pear``: clients of a vLLM server running a model that answers in
  text (no local weights); the answer is parsed into a chunk.
* :class:`NativeAdapter` (``models/native.py``): an adapter for any package
  whose factory returns an ``obs -> action`` policy.

``get_adapter`` imports a type's module the first time the type is used
(:mod:`hivla.models.auto` has the table, entry points and path lookup), and
model packages only when a backend loads, so importing this module needs
numpy and pydantic, none of the model stacks.
"""

from __future__ import annotations

from typing import Any

from hivla.models.auto import (_REGISTRY, ENTRY_POINT_GROUP, MODELS, available_models,  # noqa: F401
                               get_adapter, register_model)
from hivla.models.base import ModelAdapter, ModelConfig, rename_transforms

#: Classes importable from here, loaded on first access.
_LAZY = {
    "NativeAdapter": "hivla.models.native:NativeAdapter",
    **{path.rpartition(":")[2]: path for path in MODELS.values()},
}

__all__ = [
    "ModelAdapter", "ModelConfig", "rename_transforms", *_LAZY,
    "register_model", "get_adapter", "available_models", "MODELS", "ENTRY_POINT_GROUP",
]


def __getattr__(name: str) -> Any:
    path = _LAZY.get(name)
    if path is None:
        raise AttributeError(f"module 'hivla.models' has no attribute {name!r}")
    from hivla.models.auto import _import_path

    value = _import_path(path)
    globals()[name] = value
    return value


def __dir__() -> list:
    return sorted(__all__)
