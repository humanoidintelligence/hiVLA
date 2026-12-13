"""The ``native_kwargs`` of the ``rlinf`` model type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Optional

from hivla.models.base import ModelConfig, required


@dataclass(frozen=True)
class RlinfConfig(ModelConfig):
    """Keys of an ``rlinf`` config's ``native_kwargs``.

    Args:
        config: openpi train-config name, e.g. ``pi05_libero``.
        cameras: ``{robot camera: RLinf env_obs key}``.
        action_layout: ``[[field, name, size], ...]``, as for ``openpi``.
        pi05: π0.5 (true) or π0.
        num_steps: Flow-matching denoise steps (RLinf's LIBERO evals use 3-5).
        precision: Parameter dtype (``bf16``, ...); the checkpoint's if unset.
        seed: Seed of the CUDA generator for the initial noise.
        openpi: Extra ``cfg.openpi`` fields (e.g. ``torch_compile: false``).
    """

    model_type: ClassVar[str] = "rlinf"

    config: str = required("(e.g. pi05_libero)")
    cameras: Optional[Dict[str, str]] = None
    action_layout: Optional[List[Any]] = None
    pi05: bool = True
    num_steps: int = 5
    precision: Optional[str] = None
    seed: Optional[int] = None
    openpi: Optional[Dict[str, Any]] = None
