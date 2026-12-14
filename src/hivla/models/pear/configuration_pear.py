"""The ``native_kwargs`` of the ``pear`` model type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, List, Optional

from hivla.models.base import ModelConfig, required

#: PEAR's LIBERO ENVIRONMENT facts (``pear/envs/libero/environment_prompt.md``).
LIBERO_ENVIRONMENT = (
    "- agentview: a fixed camera; the robot's base is at the top of its image, +x points toward the "
    "bottom of the image and +y toward its left.\n"
    "- wrist: a camera on the gripper; with the gripper pointing straight down at yaw 0, +x points "
    "toward the top of its image and +y toward its right.\n"
    "- the episode ends by itself as soon as the task is done: while observations keep coming, the "
    "task is not done yet."
)


@dataclass(frozen=True)
class PearConfig(ModelConfig):
    """Keys of a ``pear`` config's ``native_kwargs``.

    Args:
        model: The served model name (``--served-model-name``), e.g.
            ``mit-han-lab/Qwen3.8-27B-PEAR``.
        ee: hiRobot end-effector name for the pose in and ``ee_targets`` out.
        cameras: Cameras sent each turn, in order, each after a ``[name]`` label.
        base_url: The vLLM server's OpenAI API.
        api_key_env: Environment variable holding a key for the server; unset
            or empty sends none.
        gripper: Gripper name; ``ee`` if unset.
        base_pose: The robot base's pose ``[x, y, z, qx, qy, qz, qw]`` in the
            frame of ``ee_poses``. PEAR reads the pose in the base frame; unset
            means ``ee_poses`` is already in it. An observation's
            ``extra.robot_base_pose`` overrides it.
        gripper_span_cm: The finger gap at opening 1, in cm (Panda: 8).
        environment: The system prompt's ENVIRONMENT facts; unset: PEAR's
            LIBERO facts. ``""`` leaves the section out.
        instruction: Used when the observation has none.
        mirror_sides: Swap "left" and "right" in the instruction, as PEAR does on
            LIBERO, whose images are rotated 180 degrees (hiBench's LIBERO
            driver rotates them the same way).
        hold_steps: Rows of the chunk: the target repeated, so a robot running
            one row per tick keeps converging on it. Must equal ``action_horizon``.
        keep_images: Keep the images of only the newest this many turns in the
            conversation (older ones become a text notice); unset keeps all,
            as PEAR does.
        temperature, top_p, top_k: Sampling (PEAR: 1, 0.95, -1).
        reasoning_effort: Passed to the chat template (PEAR: ``xhigh``).
        max_tokens: Completion budget; unset: the server's limit.
        jpeg_quality: Images are sent as JPEG at this quality (PEAR's station: 90).
        timeout: Seconds per request (thinking takes a while).
    """

    model_type: ClassVar[str] = "pear"

    model: str = required("(served model name, e.g. mit-han-lab/Qwen3.8-27B-PEAR)")
    ee: str = required("(end-effector name)")
    cameras: List[str] = required("(e.g. [agentview, wrist])")
    base_url: str = "http://127.0.0.1:8002/v1"
    api_key_env: str = "PEAR_API_KEY"
    gripper: Optional[str] = None
    base_pose: Optional[List[float]] = None
    gripper_span_cm: float = 8.0
    environment: Optional[str] = None
    instruction: Optional[str] = None
    mirror_sides: bool = False
    hold_steps: int = 20
    keep_images: Optional[int] = None
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = -1
    reasoning_effort: str = "xhigh"
    max_tokens: Optional[int] = None
    jpeg_quality: int = 90
    timeout: float = 600.0
