"""The ``native_kwargs`` of the ``lerobot`` model type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Optional

from hivla.models.base import ModelConfig


@dataclass(frozen=True)
class LerobotConfig(ModelConfig):
    """Keys of a ``lerobot`` config's ``native_kwargs`` (all optional).

    Args:
        task: Default language instruction.
        robot_type: Passed to LeRobot's ``prepare_observation_for_inference``.
        revision: Hugging Face Hub revision of the checkpoint.
    """

    model_type: ClassVar[str] = "lerobot"

    task: Optional[str] = None
    robot_type: Optional[str] = None
    revision: Optional[str] = None
