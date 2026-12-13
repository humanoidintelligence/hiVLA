"""The ``hivla`` package does not depend on hiBench.

The hiBench policy is glue in ``examples/benchmark/hibench_policy.py``, outside the
package. These tests keep it that way: importing ``hivla`` and every submodule
never tries to import ``hibench`` (checked with an import hook, so a guarded
``try: import hibench`` is caught too, with or without hiBench installed), and
``pyproject.toml`` registers no ``hibench.policies`` entry point.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import importlib, json, pkgutil, sys

attempts = []

class _Watch:
    def find_spec(self, name, path=None, target=None):
        if name == "hibench" or name.startswith("hibench."):
            attempts.append(name)
        return None

sys.meta_path.insert(0, _Watch())

import hivla

imported, skipped = [], {}
for info in pkgutil.walk_packages(hivla.__path__, "hivla."):
    try:
        importlib.import_module(info.name)
        imported.append(info.name)
    except Exception as exc:  # optional heavy dependency (torch, fastapi, ...) missing
        skipped[info.name] = type(exc).__name__
print(json.dumps({"attempts": attempts, "loaded": [m for m in sys.modules if m.split(".")[0] == "hibench"],
                  "imported": imported, "skipped": skipped}))
"""


def test_hivla_and_its_submodules_never_import_hibench():
    out = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True,
                         check=True)
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report["attempts"] == [], report["attempts"]
    assert report["loaded"] == []
    # The walk really covered the package, not just the top level.
    assert {"hivla.client", "hivla.robot", "hivla.protocol"} <= set(report["imported"])
    assert not any(name.startswith("hivla.bench") for name in report["imported"])


def test_pyproject_has_no_hibench_entry_point_or_extra():
    tomllib = pytest.importorskip("tomllib") if sys.version_info >= (3, 11) else \
        pytest.importorskip("tomli")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert "hibench.policies" not in project.get("entry-points", {})
    deps = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        deps.extend(extra)
    assert not [d for d in deps if d.lower().replace("_", "-").startswith("hibench")], deps
