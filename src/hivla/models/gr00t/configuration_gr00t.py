"""The ``native_kwargs`` of the ``gr00t`` model type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Dict, Optional

from hivla.models.base import ModelConfig, required


@dataclass(frozen=True)
class Gr00tConfig(ModelConfig):
    """Keys of a ``gr00t`` config's ``native_kwargs``.

    Args:
        embodiment_tag: GR00T embodiment, e.g. ``gr1``.
        cameras: ``{robot camera: GR00T video key}``; optional when the model
            has one video key and the robot sends one image.
        task: Default instruction, used when the observation has none.
        strict: GR00T's own input/output validation.
        compile: A ``torch.compile`` mode for the DiT action head (e.g.
            ``max-autotune``); off if unset.
    """

    model_type: ClassVar[str] = "gr00t"

    embodiment_tag: str = required("(e.g. gr1)")
    cameras: Optional[Dict[str, str]] = None
    task: Optional[str] = None
    strict: bool = True
    compile: Optional[str] = None
