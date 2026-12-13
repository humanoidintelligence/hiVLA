"""Reading hiVLA serving configs (YAML with environment expansion).

A config is a YAML file named by its path. hiVLA ships no configs in the
package; the repository's ``examples/`` holds one per model type to copy.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable, List, Optional, Union


def resolve_config(ref: Union[str, "os.PathLike[str]"]) -> Path:
    """The config file at path ``ref`` (``~`` expanded).

    Raises:
        FileNotFoundError: No file there.
    """
    ref = os.fspath(ref)
    path = Path(os.path.expanduser(ref))
    if path.is_file():
        return path
    raise FileNotFoundError(
        f"no config file {ref!r}; a config is a path to a YAML file "
        f"(the repository's examples/ has one per model type)"
    )


def load_config(config_path: Union[str, "os.PathLike[str]"],
                missing: Optional[Callable[[str], str]] = None) -> dict:
    """Load a hiVLA serving config from a YAML file.

    String values are expanded against the environment so configs stay free of
    machine-specific absolute paths: ``~`` becomes the home directory, ``$VAR`` /
    ``${VAR}`` the environment variable, and ``${VAR:-default}`` the variable or
    ``default`` when it is unset. A reference to an unset variable with no default
    raises :class:`KeyError`, so a required path must be supplied explicitly
    rather than resolving to something unintended. Relative paths resolve against
    the process working directory as before.

    ``missing``, if given, is called with the name of each unset variable that
    has no default, and its return value is used instead of raising (``hivla
    setup`` uses it to report every missing variable at once).
    """
    import yaml

    with open(resolve_config(config_path), "r") as f:
        return _expand(yaml.safe_load(f) or {}, missing)


_VAR_RE = re.compile(
    r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)"
)


def _expand(value, missing: Optional[Callable[[str], str]] = None):
    """Recursively expand ``~`` and environment variables in config strings."""
    if isinstance(value, str):
        def sub(match):
            name = match.group(1) or match.group(3)
            default = match.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            if missing is not None:
                return missing(name)
            raise KeyError(
                f"config references unset environment variable ${{{name}}} "
                f"(no default); set it, or write ${{{name}:-<default>}}"
            )

        return os.path.expanduser(_VAR_RE.sub(sub, value))
    if isinstance(value, dict):
        return {k: _expand(v, missing) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, missing) for v in value]
    return value


def config_env_vars(config_path: Union[str, "os.PathLike[str]"]) -> List[str]:
    """Names of the environment variables a config's values reference, in order.

    Variables that have a default (``${VAR:-default}``) are included too.
    """
    import yaml

    with open(resolve_config(config_path), "r") as f:
        raw = yaml.safe_load(f) or {}
    names: List[str] = []

    def walk(value):
        if isinstance(value, str):
            for match in _VAR_RE.finditer(value):
                name = match.group(1) or match.group(3)
                if name not in names:
                    names.append(name)
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    walk(raw)
    return names
