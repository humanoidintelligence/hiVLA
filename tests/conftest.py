"""Shared test helpers: where the repository's examples/ are."""

from __future__ import annotations

from pathlib import Path

#: The repository's examples/ (configs are loaded by path; none ship in the package).
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def example(rel: str) -> str:
    """Absolute path of ``examples/<rel>`` as a string (what ``--config`` takes)."""
    path = EXAMPLES / rel
    assert path.is_file(), path
    return str(path)


#: Every serving / router config in examples/, relative to it, sorted.
EXAMPLE_CONFIGS = sorted(str(p.relative_to(EXAMPLES)) for p in EXAMPLES.rglob("*.yaml"))
