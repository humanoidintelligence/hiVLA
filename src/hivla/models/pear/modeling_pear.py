"""PEAR backend: a VLM that answers one end-effector pose change per turn.

PEAR (https://github.com/mit-han-lab/pear, Apache-2.0) trains Qwen3.8-27B to
drive a robot in one long chat: each user turn carries the robot's state as
JSON and its camera images, and each answer ends with one fenced ``json``
block that changes every quantity. Checkpoints: ``mit-han-lab/Qwen3.8-27B-PEAR``
(also ``-LIBERO_only``, ``-NVFP4``), served by vLLM with the ``qwen3`` reasoning
parser. This backend is the client side, ported from PEAR's LIBERO family
(``pear/envs/libero``) and its station's vLLM client:

* System prompt: PEAR's ``system_prompt.md`` with the ENVIRONMENT facts and the
  task. One conversation per episode; :meth:`reset` starts a new one.
* User turn: ``json.dumps(state)``, a blank line and PEAR's reminder, then
  ``[camera]`` and the image per camera. ``state`` is
  ``{"arm": {x, y, z, roll, pitch, yaw}, "gripper": {"width"}}``: the tool
  point in the robot base frame in cm (1 decimal) and fixed-axis roll / pitch /
  yaw in radians (2 decimals), the finger gap in cm (1 decimal).
* Answer: the last fenced ``json`` block after ``</think>``, with exactly those
  parts and quantities as finite numbers: the change of each.
* Chunk: ``mode: cartesian``, ``hold_steps`` rows of one target. The target is
  the measured pose plus the changes (orientation: the changed roll / pitch /
  yaw), back in the frame of ``ee_poses``. The gripper goes all the way the
  width change points: open (1) for a positive change, closed (0) for a
  negative one, unchanged for 0.

PEAR's own controller runs each action closed loop until the target is reached
at rest (3 mm / 0.02 rad, at most 100 ticks). Here the robot runs the chunk's
``hold_steps`` ticks and the next turn reports where the arm got to.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from hivla.core.spec import ModelSpec
from hivla.models.base import ModelAdapter, ModelSetup, rename_transforms
from hivla.models.pear.configuration_pear import LIBERO_ENVIRONMENT, PearConfig
from hivla.runtimes.base import ModelBackend

log = logging.getLogger(__name__)

#: ``pear/envs/system_prompt.md``, byte for byte.
SYSTEM_PROMPT = """You are controlling a robot. Each turn you see the robot's current state and its camera images, and you respond with the next action.

## OBSERVATION

The robot is made of named parts, and each part has named quantities you can set. Every turn begins with the current value of every such quantity, grouped by part, followed by the camera images:

{"<part>": {"<quantity>": <value>, ...}, ...}

Lengths are in centimeters and angles in radians; any other quantity is a plain number. Nothing beyond these names is given about what each quantity corresponds to.

## ACTION

The action changes the listed quantities by these amounts:

{"<part>": {"<quantity>": <change>, ...}, ...}

Write the change of every quantity; 0 leaves a quantity as it is.

## EXECUTION

The action ends once every target is reached and the robot is at rest. If something keeps a target from being reached, the robot stops there and the action ends. Either way, you then receive the next observation.

## RESPONSE FORMAT

End your response with exactly one fenced json block containing the action, and nothing after it:

```json
<action>
```

{environment}## TASK

{instruction}
"""

#: Repeated every turn (PEAR: "without it the model drops the json block").
REMINDER = ("The current camera frames follow. End your response with one json block containing "
            "the next action.")
SCHEMA: Dict[str, Tuple[str, ...]] = {"arm": ("x", "y", "z", "roll", "pitch", "yaw"),
                                      "gripper": ("width",)}
DECIMALS = {"x": 1, "y": 1, "z": 1, "roll": 2, "pitch": 2, "yaw": 2, "width": 1}
JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
THINK_END = "</think>"
IMAGE_OMITTED = "[image omitted: older turn]"
_GIMBAL_TOL = 1e-9


class PearError(RuntimeError):
    """The server failed or the answer has no valid action."""


# --- rotations (quaternions are [x, y, z, w], as hiRobot's ee_poses) --------------

def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion ``[x, y, z, w]`` with ``w >= 0``."""
    m = np.asarray(m, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def rpy_to_matrix(rpy) -> np.ndarray:
    """Fixed-axis roll, pitch, yaw about x, y, z: Rz(yaw) Ry(pitch) Rx(roll) (PEAR's convention)."""
    cr, sr = math.cos(rpy[0]), math.sin(rpy[0])
    cp, sp = math.cos(rpy[1]), math.sin(rpy[1])
    cy, sy = math.cos(rpy[2]), math.sin(rpy[2])
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_to_rpy(m: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rpy_to_matrix`; at pitch +-90 degrees yaw takes all of the turn (as PEAR)."""
    sp = min(1.0, max(-1.0, -float(m[2, 0])))
    if abs(sp) < 1.0 - _GIMBAL_TOL:
        return np.array([math.atan2(m[2, 1], m[2, 2]), math.asin(sp), math.atan2(m[1, 0], m[0, 0])])
    return np.array([0.0, math.asin(sp), math.atan2(-m[0, 1], m[1, 1])])


# --- the answer ----------------------------------------------------------------------

def parse_action(text: str) -> Dict[str, Dict[str, float]]:
    """The action in an answer: PEAR's tool parser plus its schema check."""
    answer = str(text).rpartition(THINK_END)[2]
    blocks = JSON_BLOCK.findall(answer)
    if not blocks:
        raise PearError("the answer has no ```json block")
    try:
        action = json.loads(blocks[-1])
    except ValueError as exc:
        raise PearError(f"the ```json block is not valid JSON ({exc})") from None
    if not isinstance(action, dict) or set(action) != set(SCHEMA):
        raise PearError(f"the json block must map exactly the parts {', '.join(SCHEMA)}")
    for part, quantities in action.items():
        if not isinstance(quantities, dict) or set(quantities) != set(SCHEMA[part]):
            raise PearError(f"{part!r} must give exactly its quantities {', '.join(SCHEMA[part])}")
        for name, value in quantities.items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise PearError(f"{part}.{name} must be a finite number")
    return action


class PearBackend(ModelBackend):
    """Hold one PEAR conversation per episode on a vLLM server.

    Args:
        spec: The :class:`~hivla.core.spec.ModelSpec`; ``action_horizon`` must
            equal ``hold_steps``. ``native_kwargs`` is a :class:`PearConfig`.
        transport: An ``httpx`` transport, for tests.
    """

    stateful = True
    observe_mode = "chunk"

    def __init__(self, spec: ModelSpec, transport: Any = None) -> None:
        cfg = PearConfig.from_spec(spec)
        if cfg.hold_steps < 1:
            raise ValueError("pear hold_steps must be >= 1")
        if spec.action_horizon not in (None, cfg.hold_steps):
            raise ValueError(f"pear returns hold_steps ({cfg.hold_steps}) rows per call; "
                             f"set action_horizon: {cfg.hold_steps}, got {spec.action_horizon}")
        if not cfg.cameras:
            raise ValueError("pear needs at least one camera")
        if cfg.keep_images is not None and cfg.keep_images < 1:
            raise ValueError("pear keep_images must be >= 1 (or unset to keep all)")
        if cfg.gripper_span_cm <= 0:
            raise ValueError("pear gripper_span_cm must be > 0")
        self._cfg = cfg
        self._gripper = cfg.gripper or cfg.ee
        self._base = self._parse_base(cfg.base_pose, "native_kwargs.base_pose")
        self._environment = LIBERO_ENVIRONMENT if cfg.environment is None else cfg.environment
        self._transport = transport
        self._client: Any = None
        self._lock = threading.Lock()
        self._messages: List[Dict[str, Any]] = []
        self._opening: Optional[float] = None   # last commanded gripper opening

    @staticmethod
    def _parse_base(value: Any, where: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if value is None:
            return None
        pose = np.asarray(value, dtype=np.float64).reshape(-1)
        if pose.shape[0] != 7 or not np.all(np.isfinite(pose)) or np.linalg.norm(pose[3:]) < 1e-6:
            raise ValueError(f"{where} must be 7 finite numbers [x, y, z, qx, qy, qz, qw]")
        return pose[:3], quat_to_matrix(pose[3:])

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
            self._messages = []
            self._opening = None

    def unload(self) -> None:
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    def metadata(self) -> Dict[str, Any]:
        c = self._cfg
        return {"pear": {"model": c.model, "base_url": c.base_url, "ee": c.ee,
                         "gripper": self._gripper, "cameras": list(c.cameras),
                         "hold_steps": c.hold_steps}}

    # --- inference ----------------------------------------------------------

    def predict(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        base = self._base_frame(inputs)
        values = self._measured(inputs, base)
        state = {part: {q: round(values[q], DECIMALS[q]) + 0.0 for q in qs}
                 for part, qs in SCHEMA.items()}
        content: List[Dict[str, Any]] = [
            {"type": "text", "text": json.dumps(state) + "\n\n" + REMINDER}]
        for cam in self._cfg.cameras:
            content.append({"type": "text", "text": f"[{cam}]"})
            content.append({"type": "image_url", "image_url": {"url": self._image_url(inputs, cam)}})
        user = {"role": "user", "content": content}
        with self._lock:
            if self._client is None:
                raise RuntimeError("PearBackend.load() must be called first")
            if not self._messages:
                self._messages = [{"role": "system", "content": self._system_prompt(inputs)}]
            messages = self._trim([*self._messages, user])
            answer, reasoning = self._chat(messages)
            action = parse_action(answer)
            chunk = self._to_chunk(action, values, base, inputs)
            # Kept only once the answer is a valid action: a failed turn can be retried.
            self._messages += [user, {"role": "assistant", "content": answer,
                                      **({"reasoning": reasoning} if reasoning else {})}]
        return chunk

    def _system_prompt(self, obs: Dict[str, Any]) -> str:
        instruction = obs.get("instruction") or self._cfg.instruction
        if not instruction or not str(instruction).strip():
            raise ValueError("pear needs a non-empty instruction (observation 'instruction' or "
                             "native_kwargs.instruction)")
        instruction = str(instruction)
        if self._cfg.mirror_sides:
            instruction = re.sub(r"\b(left|right)\b",
                                 lambda g: {"left": "right", "right": "left"}[g.group(1)], instruction)
        env = f"## ENVIRONMENT\n\n{self._environment}\n\n" if self._environment else ""
        return SYSTEM_PROMPT.replace("{environment}", env).replace("{instruction}", instruction)

    def _trim(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Replace the images of all but the newest ``keep_images`` user turns with a notice."""
        keep = self._cfg.keep_images
        users = [i for i, m in enumerate(messages) if m["role"] == "user"]
        if keep is None or len(users) <= keep:
            return messages
        old = set(users[:-keep])
        out = []
        for i, m in enumerate(messages):
            if i in old:
                m = {**m, "content": [p if p["type"] != "image_url" else
                                      {"type": "text", "text": IMAGE_OMITTED} for p in m["content"]]}
            out.append(m)
        return out

    def _chat(self, messages: List[Dict[str, Any]]) -> Tuple[str, str]:
        c = self._cfg
        body: Dict[str, Any] = {
            "model": c.model, "messages": messages, "temperature": c.temperature,
            "top_p": c.top_p, "top_k": c.top_k,
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True,
                                     "reasoning_effort": c.reasoning_effort}}
        if c.max_tokens is not None:
            body["max_tokens"] = c.max_tokens
        r = self._client.post("/chat/completions", json=body)
        if r.status_code != 200:
            raise PearError(f"POST /chat/completions -> HTTP {r.status_code}: {r.text[:300]}")
        try:
            msg = r.json()["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise PearError("response has no choices[0].message") from exc
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        return msg.get("content") or "", reasoning

    def _to_chunk(self, action: Dict[str, Dict[str, float]], values: Dict[str, float],
                  base: Tuple[np.ndarray, np.ndarray], obs: Dict[str, Any]) -> Dict[str, Any]:
        b_pos, b_rot = base
        t = {q: values[q] + float(action["arm"][q]) for q in SCHEMA["arm"]}
        pos = b_pos + b_rot @ (np.array([t["x"], t["y"], t["z"]]) / 100.0)
        quat = matrix_to_quat(b_rot @ rpy_to_matrix([t["roll"], t["pitch"], t["yaw"]]))
        width = float(action["gripper"]["width"])
        if width > 0:
            self._opening = 1.0
        elif width < 0:
            self._opening = 0.0
        elif self._opening is None:
            self._opening = self._observed_opening(obs)
        rows = self._cfg.hold_steps
        target = np.concatenate([pos, quat])
        return {"mode": "cartesian",
                "ee_targets": {self._cfg.ee: np.repeat(target[None], rows, 0).astype(np.float32)},
                "gripper": {self._gripper: np.full(rows, self._opening, np.float32)},
                "extra": {"action": action}}

    # --- observation --------------------------------------------------------

    def _base_frame(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        extra = obs.get("extra") or {}
        if isinstance(extra, dict) and extra.get("robot_base_pose") is not None:
            return self._parse_base(extra["robot_base_pose"], "extra.robot_base_pose")
        if self._base is not None:
            return self._base
        return np.zeros(3), np.eye(3)

    def _measured(self, obs: Dict[str, Any], base: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
        ee = self._cfg.ee
        poses = obs.get("ee_poses") or {}
        if ee not in poses:
            raise ValueError(f"pear needs ee_poses[{ee!r}] (got {sorted(poses)})")
        pose = np.asarray(poses[ee], dtype=np.float64).reshape(-1)
        if pose.shape[0] != 7 or not np.all(np.isfinite(pose)) or np.linalg.norm(pose[3:]) < 1e-6:
            raise ValueError(f"ee_poses[{ee!r}] must be 7 finite numbers [x, y, z, qx, qy, qz, qw]")
        b_pos, b_rot = base
        pos = b_rot.T @ (pose[:3] - b_pos) * 100.0
        rpy = matrix_to_rpy(b_rot.T @ quat_to_matrix(pose[3:]))
        values = dict(zip(SCHEMA["arm"], [*pos.tolist(), *rpy.tolist()]))
        values["width"] = self._observed_opening(obs) * self._cfg.gripper_span_cm
        return values

    def _observed_opening(self, obs: Dict[str, Any]) -> float:
        grippers = obs.get("gripper") or {}
        if self._gripper not in grippers:
            raise ValueError(f"pear needs gripper[{self._gripper!r}] (got {sorted(grippers)})")
        return float(np.clip(np.asarray(grippers[self._gripper], dtype=np.float64).reshape(-1)[0],
                             0.0, 1.0))

    def _image_url(self, obs: Dict[str, Any], cam: str) -> str:
        from PIL import Image

        images = obs.get("images") or {}
        if cam not in images:
            raise ValueError(f"pear needs images[{cam!r}] (got {sorted(images)})")
        img = np.asarray(images[cam])
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"images[{cam!r}] has shape {img.shape}, expected HxWx3 RGB")
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=self._cfg.jpeg_quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class PearAdapter(ModelAdapter):
    """Serve PEAR (Qwen3.8-27B-PEAR, via its vLLM server) as a hiVLA backend.

    One conversation per episode: state JSON and images in, one pose change per
    answer out; see :class:`PearBackend`.
    """

    name = "pear"
    config_class = PearConfig
    setup = ModelSetup(
        extras=("server", "client", "vision"),
        gpu=False,
        docs="docs/models/pear.md",
    )

    def build_backend(self, spec: ModelSpec) -> ModelBackend:
        return PearBackend(spec)

    def build_transforms(self, spec: ModelSpec):
        return rename_transforms(spec)
