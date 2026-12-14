"""The ``native_kwargs`` of the ``showharness`` model type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Dict, Optional

from hivla.models.base import ModelConfig, required


@dataclass(frozen=True)
class ShowHarnessConfig(ModelConfig):
    """Keys of a ``showharness`` config's ``native_kwargs``.

    Args:
        model: The served model name the vLLM server registered for the LoRA
            adapter (``--lora-modules <name>=<path>``), e.g.
            ``qwen3_5_2b_showharness_ft``.
        ee: hiRobot end-effector name for the pose in and ``ee_targets`` out.
        agentview: The overhead camera (first image).
        wrist: The wrist camera (second image).
        base_url: The vLLM server's OpenAI API, e.g. ``http://127.0.0.1:8001/v1``.
        api_key_env: Environment variable holding a key for the server; unset
            or empty sends none.
        gripper: Gripper name; ``ee`` if unset.
        step_m: How far one ``MV_*`` token moves, in metres (Show-Harness: 0.02;
            its Franka config uses 0.021).
        up_step_m: How far ``MV_UP`` moves; ``step_m`` if unset (Franka: 0.04).
        axes: Which base-frame axis each move goes along: a map from
            ``MV_FWD`` / ``MV_BACK`` / ``MV_LEFT`` / ``MV_RIGHT`` / ``MV_UP`` /
            ``MV_DOWN`` to ``+x`` / ``-x`` / ``+y`` / ``-y`` / ``+z`` / ``-z``.
            Unset: Show-Harness's Franka map (LEFT is ``-y``).
        hold_steps: Rows of the chunk: the target repeated, so a robot that runs
            one row per control tick keeps converging on it (Show-Harness's
            Franka controller re-sends each setpoint 4 times). Must equal
            ``action_horizon``.
        agentview_rotate, wrist_rotate: Degrees (0 or 180) to rotate that
            image before letterboxing. Show-Harness's LIBERO frames rotate the
            raw agentview render 180 and keep the wrist render as is; hiBench's
            LIBERO driver sends both rotated 180, so there ``wrist_rotate: 180``
            restores the raw wrist view.
        image_size: Images are letterboxed (scaled, black padding) to this
            square size, as Show-Harness sends them.
        instruction: Used when the observation has none.
        max_tokens: Completion budget (the answer is one token).
        timeout: Seconds per request.
    """

    model_type: ClassVar[str] = "showharness"

    model: str = required("(served LoRA name, e.g. qwen3_5_2b_showharness_ft)")
    ee: str = required("(end-effector name)")
    agentview: str = "agentview"
    wrist: str = "wrist"
    base_url: str = "http://127.0.0.1:8001/v1"
    api_key_env: str = "SHOWHARNESS_API_KEY"
    gripper: Optional[str] = None
    step_m: float = 0.02
    up_step_m: Optional[float] = None
    axes: Optional[Dict[str, str]] = None
    hold_steps: int = 1
    agentview_rotate: int = 0
    wrist_rotate: int = 0
    image_size: int = 256
    instruction: Optional[str] = None
    max_tokens: int = 24
    timeout: float = 30.0
