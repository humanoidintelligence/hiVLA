"""The ``native_kwargs`` of the ``openpi`` model type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Optional, Tuple

from hivla.models.base import ModelConfig, required


@dataclass(frozen=True)
class OpenpiConfig(ModelConfig):
    """Keys of an ``openpi`` config's ``native_kwargs``.

    Args:
        config: openpi train-config name, e.g. ``pi05_libero``.
        cameras: ``{robot camera: openpi image key}``.
        state_key: Where ``joint_pos`` goes in openpi's observation.
        image_size: ``[h, w]`` for openpi's ``resize_with_pad``.
        action_layout: ``[[field, name, size], ...]`` slices of the action
            vector (see ``modeling_openpi``); all of it is ``joint_targets`` if unset.
        task: Default prompt, used when the observation has no instruction.
        sample_kwargs: Passed to openpi's ``sample_actions`` (e.g. ``num_steps``).
        seed: JAX sampling seed (openpi's own default is 0).
    """

    model_type: ClassVar[str] = "openpi"

    config: str = required("(e.g. pi05_libero)")
    cameras: Dict[str, str] = required("{robot: openpi key}")
    state_key: str = "observation/state"
    image_size: Tuple[int, int] = (224, 224)
    action_layout: Optional[List[Any]] = None
    task: Optional[str] = None
    sample_kwargs: Optional[Dict[str, Any]] = None
    seed: Optional[int] = None

