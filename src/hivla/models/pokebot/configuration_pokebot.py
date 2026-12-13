"""The ``native_kwargs`` of the ``pokebot`` model type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Optional

from hivla.models.base import ModelConfig, required

DEFAULT_BASE_URL = "https://api.pokebot.com/v1"
DEFAULT_MODEL = "poke-aurora-preview"


@dataclass(frozen=True)
class PokebotConfig(ModelConfig):
    """Keys of a ``pokebot`` config's ``native_kwargs``.

    Args:
        ee: hiRobot end-effector name for the pose in and ``ee_targets`` out.
        camera: The robot camera sent as the image.
        base_url: RoboAPI base URL.
        model: An ``id`` from RoboAPI's ``GET /models``.
        api_key_env: Environment variable holding the API key.
        gripper: Gripper name; ``ee`` if unset.
        image_format: ``jpeg`` or ``png``.
        jpeg_quality: JPEG quality, 1-100.
        max_pixels: Larger images are scaled down to this many pixels, keeping
            the aspect ratio (640 x 360, as RoboAPI's own runtime sends).
        instruction: Used when the observation has none.
        timeout: Seconds per request.
    """

    model_type: ClassVar[str] = "pokebot"

    ee: str = required("(end-effector name)")
    camera: str = required("(robot camera name)")
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key_env: str = "POKEBOT_API_KEY"
    gripper: Optional[str] = None
    image_format: str = "jpeg"
    jpeg_quality: int = 90
    max_pixels: int = 640 * 360
    instruction: Optional[str] = None
    timeout: float = 60.0
