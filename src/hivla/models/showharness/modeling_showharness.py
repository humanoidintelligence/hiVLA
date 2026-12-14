"""Show-Harness backend: a fine-tuned VLM that picks one motion token per step.

Show-Harness (https://github.com/showlab/Show-Harness, Apache-2.0) fine-tunes
small VLMs (LoRA on Qwen3.5-0.8B/2B/4B/9B and Gemma4-E4B, released as
``showlab/Show-Harness-VLMs``) to answer one token per step:
``MV_FWD``, ``MV_BACK``, ``MV_LEFT``, ``MV_RIGHT``, ``MV_UP``, ``MV_DOWN``,
``GRASP``, ``RELEASE`` or ``DONE``. The adapter is served by vLLM
(``--enable-lora --lora-modules <name>=<path>``) behind its OpenAI API; this
backend is the client side, ported from Show-Harness's v3 interface (every
released checkpoint is v3):

* Request: one user message, no system prompt: the agentview image, the wrist
  image (each letterboxed to ``image_size`` square, PNG), then the
  ``mvtoken_generator_lite`` prompt with the task and the last 5 moves, newest
  first (``none`` when empty; ``GRASP`` / ``RELEASE`` are not listed).
  Temperature 0, thinking off.
* Answer: parsed as Show-Harness does: the bare token, a JSON ``token`` /
  ``answer`` key, or the one token the text ends with. Anything else raises;
  Show-Harness's own runner falls back to ``MV_DOWN``, this backend does not
  move the robot on an answer it cannot read.
* Chunk: ``mode: cartesian``, the target repeated ``hold_steps`` rows (default 1). ``MV_*`` is the measured pose
  ``ee_poses[ee]`` moved ``step_m`` along a base-frame axis (``axes``), the
  orientation unchanged. ``GRASP`` / ``RELEASE`` keep the pose and set the
  gripper to 0 / 1. ``DONE`` keeps the pose and sets ``extra.done``. A move
  keeps the gripper as commanded last (open at the start, as Show-Harness's
  rollout begins with a ``RELEASE``).

The move history is the only state, so the backend is ``stateful``:
:meth:`reset` clears it.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import threading
from typing import Any, Dict, List

import numpy as np

from hivla.core.spec import ModelSpec
from hivla.models.base import ModelAdapter, ModelSetup, rename_transforms
from hivla.models.showharness.configuration_showharness import ShowHarnessConfig
from hivla.runtimes.base import ModelBackend

log = logging.getLogger(__name__)

MOVES = ("MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT", "MV_UP", "MV_DOWN")
TOKENS = (*MOVES, "GRASP", "RELEASE", "DONE")
#: Show-Harness's Franka map (``configs/primitives_franka.yaml``), robot base frame.
FRANKA_AXES = {"MV_FWD": "+x", "MV_BACK": "-x", "MV_LEFT": "-y", "MV_RIGHT": "+y",
               "MV_UP": "+z", "MV_DOWN": "-z"}
RECENT_MOVES_MAX = 5

#: ``prompts/v3/mvtoken_generator_lite.txt``, byte for byte (no trailing newline).
PROMPT = """You are controlling a robot arm with two cameras:
- Agentview: overhead view of the robot and workspace
- Wristview: close-up view from the gripper

Task: {task}
Recent moves, newest first: {recent_moves}

Output exactly one action token:
MV_FWD, MV_BACK, MV_LEFT, MV_RIGHT, MV_UP, MV_DOWN, GRASP, RELEASE, DONE

Check both camera views and choose the next action:
- Use AgentView to locate the target when it is not in wrist view
- Use wrist view to fine-align when target is visible up close
- GRASP when gripper fingers are aligned around the object
- RELEASE when object is above the destination
- DONE when the task is complete: the object is at its destination and the gripper is clear
- Avoid repeating a direction that conflicts with the most recent move

Return the single token only, no punctuation, no explanation:"""

_AXIS = re.compile(r"^([+-])([xyz])$")
_THINK = re.compile(r"<think>.*?</think>|<reasoning>.*?</reasoning>", re.DOTALL | re.IGNORECASE)
_TRAILING = re.compile(r"(?:^|[^A-Z_])(" + "|".join(TOKENS) + r")\s*[.。]*\s*$")


class ShowHarnessError(RuntimeError):
    """The server failed or answered something that is not one token."""


def parse_token(text: str) -> str:
    """The token in a Show-Harness answer (Show-Harness's ``_parse_single_token``, without
    its free-text recovery heuristics)."""
    stripped = _THINK.sub("", str(text)).strip()
    if stripped in TOKENS:
        return stripped
    try:
        parsed = json.loads(stripped)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        for key in ("token", "answer", "direction", "status", "decision"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip() in TOKENS:
                return value.strip()
    m = _TRAILING.search(stripped)
    if m:
        return m.group(1)
    raise ShowHarnessError(f"model answered {text!r}, not one of {list(TOKENS)}")


def letterbox(img: np.ndarray, size: int) -> np.ndarray:
    """Scale to fit ``size`` x ``size`` keeping the aspect, centre on black (Show-Harness's
    ``resize_with_pad``)."""
    from PIL import Image

    h, w = img.shape[:2]
    if (h, w) == (size, size):
        return img
    scale = min(size / w, size / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    out = np.zeros((size, size, 3), np.uint8)
    y, x = (size - nh) // 2, (size - nw) // 2
    out[y:y + nh, x:x + nw] = resized
    return out


def png_data_url(img: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class ShowHarnessBackend(ModelBackend):
    """Ask a vLLM-served Show-Harness adapter for one token per call.

    Args:
        spec: The :class:`~hivla.core.spec.ModelSpec`; ``action_horizon`` must
            equal ``hold_steps`` (one token is one target). ``native_kwargs`` is a
            :class:`ShowHarnessConfig`.
        transport: An ``httpx`` transport, for tests.
    """

    stateful = True
    observe_mode = "chunk"

    def __init__(self, spec: ModelSpec, transport: Any = None) -> None:
        cfg = ShowHarnessConfig.from_spec(spec)
        if cfg.hold_steps < 1:
            raise ValueError("showharness hold_steps must be >= 1")
        if spec.action_horizon not in (None, cfg.hold_steps):
            raise ValueError(f"showharness returns hold_steps ({cfg.hold_steps}) rows per call; "
                             f"set action_horizon: {cfg.hold_steps}, got {spec.action_horizon}")
        self._cfg = cfg
        self._gripper = cfg.gripper or cfg.ee
        if cfg.step_m <= 0 or (cfg.up_step_m is not None and cfg.up_step_m <= 0):
            raise ValueError("showharness step_m and up_step_m must be > 0")
        if cfg.image_size < 1:
            raise ValueError("showharness image_size must be >= 1")
        if cfg.agentview_rotate not in (0, 180) or cfg.wrist_rotate not in (0, 180):
            raise ValueError("showharness agentview_rotate and wrist_rotate must be 0 or 180")
        self._rotate = {cfg.agentview: cfg.agentview_rotate, cfg.wrist: cfg.wrist_rotate}
        self._steps = self._move_steps(cfg)
        self._transport = transport
        self._client: Any = None
        self._lock = threading.Lock()
        self._recent: List[str] = []   # newest first
        self._opening = 1.0            # last commanded gripper opening

    @staticmethod
    def _move_steps(cfg: ShowHarnessConfig) -> Dict[str, np.ndarray]:
        axes = dict(FRANKA_AXES)
        if cfg.axes:
            unknown = sorted(set(cfg.axes) - set(MOVES))
            if unknown:
                raise ValueError(f"showharness axes has unknown moves {unknown}; moves: {list(MOVES)}")
            axes.update(cfg.axes)
        steps = {}
        for move, axis in axes.items():
            m = _AXIS.match(str(axis).strip())
            if not m:
                raise ValueError(f"showharness axes[{move}] must be one of +x -x +y -y +z -z, "
                                 f"got {axis!r}")
            dist = cfg.up_step_m if move == "MV_UP" and cfg.up_step_m is not None else cfg.step_m
            vec = np.zeros(3)
            vec["xyz".index(m.group(2))] = dist if m.group(1) == "+" else -dist
            steps[move] = vec
        return steps

    # --- lifecycle ----------------------------------------------------------

    def load(self) -> None:
        import httpx

        key = os.environ.get(self._cfg.api_key_env)
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._client = httpx.Client(base_url=self._cfg.base_url.rstrip("/"),
                                    timeout=self._cfg.timeout, transport=self._transport,
                                    headers=headers)

    def warmup(self) -> None:
        pass

    def reset(self) -> None:
        with self._lock:
            self._recent = []
            self._opening = 1.0

    def unload(self) -> None:
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    def metadata(self) -> Dict[str, Any]:
        c = self._cfg
        return {"showharness": {"model": c.model, "base_url": c.base_url, "ee": c.ee,
                                "gripper": self._gripper, "cameras": [c.agentview, c.wrist],
                                "step_m": c.step_m, "hold_steps": c.hold_steps,
                                "up_step_m": c.up_step_m if c.up_step_m is not None else c.step_m}}

    # --- inference ----------------------------------------------------------

    def predict(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        pose = self._pose(inputs)
        images = [self._image(inputs, cam) for cam in (self._cfg.agentview, self._cfg.wrist)]
        instruction = inputs.get("instruction") or self._cfg.instruction
        if not instruction or not str(instruction).strip():
            raise ValueError("showharness needs a non-empty instruction (observation "
                             "'instruction' or native_kwargs.instruction)")
        with self._lock:
            if self._client is None:
                raise RuntimeError("ShowHarnessBackend.load() must be called first")
            prompt = PROMPT.format(task=str(instruction),
                                   recent_moves=", ".join(self._recent) or "none")
            content = [{"type": "image_url", "image_url": {"url": png_data_url(img)}}
                       for img in images]
            content.append({"type": "text", "text": prompt})
            token = parse_token(self._chat(content))
            chunk = self._to_chunk(token, pose)
            if token in MOVES:
                self._recent = [token, *self._recent][:RECENT_MOVES_MAX]
        return chunk

    def _chat(self, content: List[Dict[str, Any]]) -> str:
        body = {"model": self._cfg.model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0, "max_tokens": self._cfg.max_tokens,
                "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
        r = self._client.post("/chat/completions", json=body)
        if r.status_code != 200:
            raise ShowHarnessError(f"POST /chat/completions -> HTTP {r.status_code}: {r.text[:200]}")
        try:
            return r.json()["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ShowHarnessError("response has no choices[0].message.content") from exc

    def _to_chunk(self, token: str, pose: np.ndarray) -> Dict[str, Any]:
        target = pose.copy()
        extra: Dict[str, Any] = {"token": token}
        if token in MOVES:
            target[:3] += self._steps[token]
        elif token == "GRASP":
            self._opening = 0.0
        elif token == "RELEASE":
            self._opening = 1.0
        else:  # DONE
            extra["done"] = True
        rows = self._cfg.hold_steps
        return {"mode": "cartesian",
                "ee_targets": {self._cfg.ee: np.repeat(target[None], rows, 0).astype(np.float32)},
                "gripper": {self._gripper: np.full(rows, self._opening, np.float32)},
                "extra": extra}

    # --- observation --------------------------------------------------------

    def _pose(self, obs: Dict[str, Any]) -> np.ndarray:
        ee = self._cfg.ee
        poses = obs.get("ee_poses") or {}
        if ee not in poses:
            raise ValueError(f"showharness needs ee_poses[{ee!r}] (got {sorted(poses)})")
        pose = np.asarray(poses[ee], dtype=np.float64).reshape(-1)
        if pose.shape[0] != 7 or not np.all(np.isfinite(pose)):
            raise ValueError(f"ee_poses[{ee!r}] must be 7 finite numbers [x, y, z, qx, qy, qz, qw]")
        return pose

    def _image(self, obs: Dict[str, Any], cam: str) -> np.ndarray:
        images = obs.get("images") or {}
        if cam not in images:
            raise ValueError(f"showharness needs images[{cam!r}] (got {sorted(images)})")
        img = np.asarray(images[cam])
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"images[{cam!r}] has shape {img.shape}, expected HxWx3 RGB")
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        if self._rotate.get(cam) == 180:
            img = np.ascontiguousarray(img[::-1, ::-1])
        return letterbox(img, self._cfg.image_size)


class ShowHarnessAdapter(ModelAdapter):
    """Serve a Show-Harness LoRA adapter (via its vLLM server) as a hiVLA backend.

    The model reads an overhead and a wrist image plus the task and answers one
    motion token; see :class:`ShowHarnessBackend`.
    """

    name = "showharness"
    config_class = ShowHarnessConfig
    setup = ModelSetup(
        extras=("server", "client", "vision"),
        gpu=False,
        docs="docs/models/showharness.md",
    )

    def build_backend(self, spec: ModelSpec) -> ModelBackend:
        return ShowHarnessBackend(spec)

    def build_transforms(self, spec: ModelSpec):
        return rename_transforms(spec)
