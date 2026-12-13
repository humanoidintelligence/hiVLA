"""The ``native_kwargs`` of the ``starvla`` model type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Optional, Tuple

from hivla.models.base import ModelConfig


@dataclass(frozen=True)
class StarvlaConfig(ModelConfig):
    """Keys of a ``starvla`` config's ``native_kwargs`` (all optional).

    Args:
        base_vlm: Overrides ``framework.qwenvl.base_vlm`` (checkpoints store a
            path relative to the training cwd).
        unnorm_key: Dataset-statistics key; optional if the checkpoint has one.
        state_groups: Group sizes ``joint_pos`` is split into.
        state_encoding: ``sincos`` (StarVLA GR1) or ``none``.
        image_size: ``[w, h]`` resize target.
        bf16: Cast the weights to bfloat16, as StarVLA's eval server does.
        compile: A ``torch.compile`` mode for the DiT action head; off if unset.
        task: Default instruction, used when the observation has none.
    """

    model_type: ClassVar[str] = "starvla"

    base_vlm: Optional[str] = None
    unnorm_key: Optional[str] = None
    state_groups: Tuple[int, ...] = ()
    state_encoding: str = "none"
    image_size: Tuple[int, int] = (224, 224)
    bf16: bool = True
    compile: Optional[str] = None
    task: Optional[str] = None
