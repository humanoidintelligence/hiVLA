"""The :class:`ModelAdapter` contract every model type implements."""

from __future__ import annotations

import dataclasses
import difflib
import typing
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple, Type

from hivla.core.spec import ModelSpec
from hivla.core.transforms import DataTransformFn, RenameKeys
from hivla.runtimes.base import ModelBackend


@dataclass(frozen=True)
class Requirement:
    """A package a model type imports, checked (and maybe installed) by ``hivla setup``.

    Args:
        module: Top-level import name probed with ``importlib.util.find_spec``.
        install: How to get it: a pip requirement when ``pip`` is true, else
            the instruction shown to the user.
        pip: ``hivla setup`` may ``pip install`` ``install`` itself. Leave it
            false for packages that need a checkout, a build or a matching CUDA.
        dist: Distribution name to read the version of (default ``module``).
        version: Version specifier the installed one must satisfy, e.g. ``>=0.4``.
    """

    module: str
    install: str
    pip: bool = False
    dist: Optional[str] = None
    version: Optional[str] = None


@dataclass(frozen=True)
class Step:
    """One command of a model type's install, for ``hivla setup --install-env``.

    Args:
        name: Short label shown in the report.
        args: The argv after the tool. ``{src}`` (the checkout), ``{env}`` (the
            new environment's prefix) and ``{python}`` (its interpreter) are
            replaced with the real paths.
        tool: ``uv-pip`` (``uv pip install --python {python}`` + args), ``uv``
            (``uv`` + args) or ``run`` (args is the whole command).
        env: Extra environment variables for the command.
    """

    name: str
    args: Tuple[str, ...]
    tool: str = "uv-pip"
    env: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Checkout:
    """How ``hivla setup --install-env`` builds a model type's environment.

    A pinned checkout of ``url`` in a new uv environment, never the current one.

    Args:
        url: Git URL to clone.
        ref: Pinned commit or tag; empty when no verified one is known (then
            ``no_pin`` says why and the user passes ``--ref``).
        pin_source: Where the pin comes from (shown in the report).
        python: Python version for the new environment.
        sync: Build the environment with ``uv sync --frozen`` from the
            checkout's ``uv.lock`` instead of ``uv venv``.
        sync_env: Extra environment variables for ``uv sync``.
        steps: Install commands after the environment exists.
        hivla_extras: hiVLA extras to install into the environment.
        hivla_with: Extra pip requirements installed with hiVLA (pins that keep
            hiVLA's dependencies from upgrading the model type's).
        manual: Steps setup prints and does not run (builds, CUDA matching).
        no_pin: Why there is no verified pin.
    """

    url: str
    ref: str = ""
    pin_source: str = ""
    python: str = ""
    sync: bool = False
    sync_env: Tuple[Tuple[str, str], ...] = ()
    steps: Tuple[Step, ...] = ()
    hivla_extras: Tuple[str, ...] = ("server", "client")
    hivla_with: Tuple[str, ...] = ()
    manual: Tuple[str, ...] = ()
    no_pin: str = ""

    @property
    def dirname(self) -> str:
        """The checkout's directory name (the repository's)."""
        name = self.url.rstrip("/").rsplit("/", 1)[-1]
        return name[:-4] if name.endswith(".git") else name


@dataclass(frozen=True)
class ModelSetup:
    """What a model type needs in the serving environment, for ``hivla setup``.

    Args:
        extras: hiVLA extras the server needs (``server`` and, e.g., ``vision``).
        requires: Packages the backend imports.
        torch: The backend runs on torch (setup checks its version and CUDA).
        gpu: The backend uses the GPU when ``runtime.device`` is ``cuda*``; false
            for backends that never do (echo, remote), so no GPU is checked.
        python: Python versions (``"3.11"``) the model type was verified with;
            another one is a warning, not an error.
        tested: The verified stack, shown with a version warning.
        docs: Guide with the install steps.
        checkout: How ``--install-env`` builds a new environment for the
            model type; ``None`` when it needs no checkout.
    """

    extras: Tuple[str, ...] = ("server",)
    requires: Tuple[Requirement, ...] = ()
    torch: bool = False
    gpu: bool = True
    python: Tuple[str, ...] = ()
    tested: str = ""
    docs: str = ""
    checkout: Optional[Checkout] = None


def native_kwargs(spec: ModelSpec) -> Dict[str, Any]:
    """The config's ``native_kwargs`` section (``{}`` when absent or null)."""
    value = (spec.model_extra or {}).get("native_kwargs")
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"native_kwargs must be a mapping, got {type(value).__name__}")
    return dict(value)


def required(hint: str = "") -> Any:
    """A field the config must set; ``hint`` ends the error, e.g. ``(e.g. gr1)``."""
    return dataclasses.field(metadata={"required": True, "hint": hint})


@dataclass(frozen=True)
class ModelConfig:
    """The ``native_kwargs`` a model type accepts: one field per key.

    A subclass in ``models/<type>/configuration_<type>.py`` lists the keys with
    their types and defaults; fields made with :func:`required` come first and
    have no default. :meth:`from_spec` refuses unknown keys and missing required
    ones, and converts what YAML and ``${VAR}`` expansion produce (a string
    ``"5"`` for an ``int``, a list for a ``Tuple``). A null value means the key is
    unset. Checks on what a value means (one of a set, a range) stay in the
    backend.
    """

    model_type: ClassVar[str] = ""

    @classmethod
    def problems(cls, kwargs: Mapping[str, Any]) -> List[str]:
        """Every unknown, missing or ill-typed key, as messages (``[]`` if none)."""
        return cls._parse(kwargs)[1]

    @classmethod
    def from_kwargs(cls, kwargs: Mapping[str, Any]) -> "ModelConfig":
        values, errors = cls._parse(kwargs)
        if errors:
            raise ValueError("; ".join(errors))
        return cls(**values)

    @classmethod
    def from_spec(cls, spec: ModelSpec) -> "ModelConfig":
        return cls.from_kwargs(native_kwargs(spec))

    @classmethod
    def _parse(cls, kwargs: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
        fields = {f.name: f for f in dataclasses.fields(cls)}
        hints = typing.get_type_hints(cls)
        where = f"model type {cls.model_type!r}"
        values: Dict[str, Any] = {}
        errors: List[str] = []
        for key in kwargs:
            if key not in fields:
                close = difflib.get_close_matches(str(key), list(fields), n=1)
                tip = f"; did you mean {close[0]!r}?" if close else f"; known: {sorted(fields)}"
                errors.append(f"{where} has no native_kwargs key {key!r}{tip}")
        for name, f in fields.items():
            value = kwargs.get(name)
            if f.metadata.get("required") and value in (None, "", {}, []):
                hint = f.metadata.get("hint")
                errors.append(f"{where} requires native_kwargs.{name}" + (f" {hint}" if hint else ""))
                continue
            if value is None:
                continue
            try:
                values[name] = _coerce(hints[name], value)
            except (TypeError, ValueError):
                errors.append(f"{where}: native_kwargs.{name} should be "
                              f"{_type_name(hints[name])}, got {value!r}")
        return values, errors


def _type_name(tp: Any) -> str:
    """``int``, ``[int, int]``, ``{str: str}``, ... as a YAML user reads them."""
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin is typing.Union:
        return _type_name(next(a for a in args if a is not type(None)))
    if origin in (list, tuple):
        if not args:
            return "a list"
        if origin is tuple and not (len(args) == 2 and args[1] is Ellipsis):
            return "[" + ", ".join(_type_name(a) for a in args) + "]"
        return f"a list of {_type_name(args[0])}"
    if origin is dict:
        return "a mapping"
    return {str: "a string", bool: "true or false", Any: "any value"}.get(tp, getattr(tp, "__name__", str(tp)))


def _coerce(tp: Any, value: Any) -> Any:
    """``value`` as ``tp``; raises ``TypeError`` / ``ValueError`` if it is not one."""
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if tp is Any:
        return value
    if origin is typing.Union:  # Optional[X]: None was handled by the caller
        return _coerce(next(a for a in args if a is not type(None)), value)
    if tp is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        raise TypeError
    if tp in (int, float):
        if isinstance(value, bool):
            raise TypeError
        if tp is int and isinstance(value, float) and not value.is_integer():
            raise ValueError
        return tp(value)
    if tp is str:
        if not isinstance(value, str):
            raise TypeError
        return value
    if origin in (dict, Dict) or tp is dict:
        if not isinstance(value, Mapping):
            raise TypeError
        return dict(value)
    if origin in (list, tuple):
        if isinstance(value, (str, bytes, Mapping)) or not hasattr(value, "__iter__"):
            raise TypeError
        items = list(value)
        if origin is tuple:
            if len(args) == 2 and args[1] is Ellipsis:
                return tuple(_coerce(args[0], v) for v in items)
            if args and len(items) != len(args):
                raise ValueError
            return tuple(_coerce(a, v) for a, v in zip(args, items)) if args else tuple(items)
        return [_coerce(args[0], v) for v in items] if args else items
    raise TypeError(f"unsupported config field type {tp!r}")


class ModelAdapter(ABC):
    """Builds the backend and I/O transforms for one model type from a spec."""

    name: ClassVar[str] = "generic"
    #: What ``hivla setup`` checks for this model type (see :class:`ModelSetup`).
    setup: ClassVar[ModelSetup] = ModelSetup()
    #: The ``native_kwargs`` this type accepts; ``None`` when it takes none to check.
    config_class: ClassVar[Optional[Type[ModelConfig]]] = None

    def check_config(self, spec: ModelSpec) -> List[str]:
        """Problems with ``spec``'s ``native_kwargs``, without loading anything."""
        if self.config_class is None:
            return []
        try:
            return self.config_class.problems(native_kwargs(spec))
        except ValueError as exc:
            return [str(exc)]

    def setup_requirements(self, spec: ModelSpec) -> ModelSetup:
        """What serving ``spec`` needs; the class's ``setup`` unless it depends on the spec."""
        return self.setup

    @abstractmethod
    def build_backend(self, spec: ModelSpec) -> ModelBackend:
        """Return a loaded-ready backend for ``spec``."""

    @abstractmethod
    def build_transforms(
        self, spec: ModelSpec
    ) -> Tuple[List[DataTransformFn], List[DataTransformFn]]:
        """Return ``(input_transforms, output_transforms)`` wrapping the backend."""


def rename_transforms(spec: ModelSpec) -> Tuple[List[DataTransformFn], List[DataTransformFn]]:
    """Only ``rename_inputs`` / ``rename_outputs``: for model types whose model
    normalizes and decodes by itself."""
    inputs: List[DataTransformFn] = [RenameKeys(spec.rename_inputs)] if spec.rename_inputs else []
    outputs: List[DataTransformFn] = (
        [RenameKeys(spec.rename_outputs)] if spec.rename_outputs else [])
    return inputs, outputs
