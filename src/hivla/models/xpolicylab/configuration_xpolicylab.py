"""The ``native_kwargs`` of the ``xpolicylab`` model type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Optional

from hivla.models.base import ModelConfig, required


@dataclass(frozen=True)
class XPolicyLabConfig(ModelConfig):
    """Keys of an ``xpolicylab`` config's ``native_kwargs``.

    Args:
        policy_name: Directory under ``XPolicyLab/policy``.
        arms: One or two ``{joints: [start, stop], ee, gripper, ee_dim}`` in the
            model's arm order (left first).
        action_type: ``joint`` or ``ee``.
        cameras: ``{model camera: robot camera}``; the same names if unset.
        env_cfg_type: Name of the generated ``env_cfg`` entry
            (``hivla_<model name>`` if unset).
        deploy: Extra ``deploy_cfg`` keys (``ckpt_name``, ...), merged over the
            policy's own ``deploy.yml``.
    """

    model_type: ClassVar[str] = "xpolicylab"

    policy_name: str = required("(a directory under XPolicyLab/policy)")
    arms: List[Dict[str, Any]] = required("(one or two arms)")
    action_type: str = "joint"
    cameras: Optional[Dict[str, str]] = None
    env_cfg_type: Optional[str] = None
    deploy: Optional[Dict[str, Any]] = None
