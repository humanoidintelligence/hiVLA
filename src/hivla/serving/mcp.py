"""Serve one model as an MCP server: ``hivla mcp`` (extra ``hivla[mcp]``).

Model tools only; nothing here touches a robot. :class:`ModelTools` holds the
tools and does not depend on the ``mcp`` SDK. It wraps either a started
:class:`~hivla.serving.engine.InferenceEngine` in this process (session
``"mcp"``) or a :class:`~hivla.client.VlaClient` connected to a running
``hivla serve``. The tools:

* ``describe_model``: the model's ``/metadata``.
* ``predict_actions``: observation -> one action chunk, not executed.
* ``reset_session``: start an episode (a stateful model needs it first).

Every result has ``structuredContent`` ``{ok, code, message, data, frames}``;
arrays with more than :data:`INLINE_MAX` elements are left out of ``data``:
it holds ``{uri, dtype, shape}`` and the ``.npy`` bytes are an MCP resource
(``resources/read``). :func:`build_server` wraps the tools in an ``mcp``
low-level ``Server``; :func:`serve_mcp` runs it over stdio or streamable HTTP.

``mcp``, ``anyio``, Pillow and ``httpx`` are imported only when used.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import io
import json
import logging
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple
from urllib.parse import quote

import numpy as np

logger = logging.getLogger(__name__)

#: MIME type of an array resource (NumPy ``.npy``).
NPY_MIME = "application/x-npy"
#: MIME type of a long non-numeric list resource (a JSON list).
JSON_MIME = "application/json"
#: JSON-RPC error code for an unknown resource URI (MCP specification).
RESOURCE_NOT_FOUND = -32002
#: Arrays with at most this many elements go into ``data`` as JSON lists.
INLINE_MAX = 64
#: The session the in-process engine is driven with.
SESSION = "mcp"
_INSTALL = "pip install 'hivla[mcp]'"

#: Error codes a result can carry (the ones every hi* MCP server shares; hiVLA adds none).
ERROR_CODES = {
    "INVALID_INPUT": "bad arguments, an observation the model cannot use, or a stateful "
                     "model used before reset_session",
    "FRAME_MISMATCH": "an input in the wrong coordinate frame (hiVLA does not use it)",
    "BACKEND_UNAVAILABLE": "the model server cannot be reached or failed (connection "
                           "refused, HTTP 5xx other than 504)",
    "BUSY": "another session holds the stateful model",
    "TIMEOUT": "the model server did not answer in time (or HTTP 504)",
    # hiVLA's own, not one of the codes the hi* MCP servers share.
    "MODEL_OUTPUT_INVALID": "the model ran but its action chunk breaks the ActionChunk "
                            "rules (NaN / inf, a wrong shape or horizon)",
    "INTERNAL": "an unexpected error",
}

#: ``Observation`` array fields (hiRobot) a ``predict_actions`` observation may carry.
_ARRAY_FIELDS = ("joint_pos", "joint_vel", "joint_torque", "base_orientation",
                 "base_angular_velocity", "base_linear_acceleration", "base_position",
                 "base_linear_velocity")
#: Of those, the ones with one value per joint (a list or ``{joint name: value}``).
_JOINT_FIELDS = ("joint_pos", "joint_vel", "joint_torque")
#: Every observation field ``predict_actions`` takes; ``stamps`` is accepted and ignored.
OBSERVATION_FIELDS = (*_ARRAY_FIELDS, "base_frame", "ee_poses", "gripper", "images",
                      "instruction", "extra", "stamps")


class ToolError(Exception):
    """A tool call that failed; the message goes back to the caller.

    Args:
        message: Why, for the caller.
        code: One of :data:`ERROR_CODES`.
        data: Diagnostics returned with the error (JSON-able).
    """

    def __init__(self, message: str, code: str = "INVALID_INPUT",
                 data: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = dict(data or {})


@dataclass
class ArrayResource:
    """One array a result points to: an MCP resource holding ``.npy`` bytes, or, for a
    long non-numeric list, its JSON text (``mime_type`` :data:`JSON_MIME`)."""

    uri: str
    name: str
    content: bytes
    meta: Dict[str, Any]
    mime_type: str = NPY_MIME


@dataclass
class ToolResult:
    """What a tool returns: JSON-able ``data`` plus the arrays it links to."""

    data: Dict[str, Any]
    arrays: List[ArrayResource] = field(default_factory=list)
    code: str = "OK"
    message: str = ""
    frames: Dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.code == "OK"


@dataclass(frozen=True)
class ToolSpec:
    """One tool: name, description, argument schema, ``data`` schema and MCP hints."""

    name: str
    description: str
    schema: Dict[str, Any]
    output: Dict[str, Any] = field(default_factory=lambda: {"type": "object"})
    read_only: bool = False
    idempotent: bool = False
    category: str = "policy"


def jsonable(value: Any) -> Any:
    """``value`` with numpy arrays and scalars as lists and numbers; NaN / inf become ``None``."""
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if hasattr(value, "value") and isinstance(getattr(value, "value"), str):  # an Enum
        return value.value
    return str(value)  # anything else JSON cannot carry


# --------------------------------------------------------------------- tool specs

_OBJ, _BOOL, _INT, _NUM = {"type": "object"}, {"type": "boolean"}, {"type": "integer"}, {"type": "number"}
_STR, _LIST = {"type": "string"}, {"type": "array"}
_NO_ARGS: Dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}

_ARRAY_ARG = ("a list of numbers (nested for 2-D), the absolute path of a .npy file on this "
              "machine, or 'data:application/x-npy;base64,<.npy bytes>'")
_JOINT_ARG = (f"one value per joint: {_ARRAY_ARG}, or {{joint name: value}} naming every joint "
              "of describe_model's joint_names")


def _out(**props: Any) -> Dict[str, Any]:
    """The JSON Schema of a result's ``data`` (more fields may come)."""
    return {"type": "object", "properties": props}


def _observation_schema() -> Dict[str, Any]:
    props: Dict[str, Any] = {k: {"description": _JOINT_ARG} for k in _JOINT_FIELDS}
    props.update({k: {"description": _ARRAY_ARG} for k in _ARRAY_FIELDS if k not in _JOINT_FIELDS})
    props.update({
        "base_frame": {"type": "string", "description": "The frame base_position / "
                                                        "base_orientation are in."},
        "ee_poses": {"type": "object", "description": "End effector -> [x, y, z, qx, qy, qz, "
                                                      "qw] (" + _ARRAY_ARG + ")."},
        "gripper": {"type": "object", "description": "End effector -> gripper opening in "
                                                     "[0, 1] (a number)."},
        "images": {"type": "object", "additionalProperties": {"type": "string"},
                   "description": "Camera -> image: an absolute path on this machine, base64 "
                                  "image bytes, or 'data:image/<png|jpeg>;base64,...'. Decoded "
                                  "to RGB. describe_model lists the cameras the model reads."},
        "instruction": {"type": "string", "description": "The task, in words."},
        "extra": {"type": "object", "description": "Model-specific inputs, passed through."},
        "stamps": {"type": "object", "description": "Source -> {t, seq} (as hiRobot's "
                                                    "get_observation returns); the image times "
                                                    "are passed on as image_timestamps."},
    })
    return {"type": "object", "properties": props, "additionalProperties": False,
            "description": "hiRobot Observation fields, the shape of hiRobot get_observation's "
                           "data.observation; give the fields the model reads (describe_model: "
                           "state_layout, cameras)."}


def tool_specs(stateful: Optional[bool]) -> List[ToolSpec]:
    """The tools. ``stateful`` (``None``: unknown) sets ``predict_actions``' hints."""
    pure = stateful is False
    return [
        ToolSpec("describe_model",
                 "[policy] What the served model is and wants: its /metadata (model, model_type, "
                 "action_horizon, n_action_steps, action_dim, control_mode, cameras, "
                 "state_layout, joint_names, gripper, stateful, observe). Call this first.",
                 _NO_ARGS,
                 _out(model=_STR, model_type=_STR, action_horizon=_INT, n_action_steps=_INT,
                      action_dim=_INT, control_mode=_STR, stateful=_BOOL, observe=_STR),
                 read_only=True, idempotent=True),
        ToolSpec("predict_actions",
                 "[policy] Run the model on one observation and return the action chunk it "
                 "predicts (mode, horizon, n_action_steps, chunk, latency_ms). Nothing is sent "
                 "to a robot. chunk has hiRobot ActionChunk fields (joint_targets (horizon, "
                 "dof), ee_targets, gripper, ...); an array with more than "
                 f"{INLINE_MAX} elements is {{uri, dtype, shape}}: read its .npy with "
                 "resources/read (a long non-numeric list is {uri, mimeType: application/json, "
                 "length}). ee_targets are in the same frame as the input ee_poses, and "
                 "base_target in the same frame as base_position (or base_frame); the result's "
                 "frames names them only when frames gives the input frame. A stateful model "
                 "(describe_model: stateful) needs reset_session first, and its state advances "
                 "with each call.",
                 {"type": "object", "properties": {
                     "observation": _observation_schema(),
                     "frames": {"type": "object", "additionalProperties": {"type": "string"},
                                "description": "Coordinate frame of observation fields, as "
                                               "hiRobot get_observation's result frames "
                                               "(pass it as is): {\"observation.ee_poses\": "
                                               "\"base\", ...}; the observation. prefix is "
                                               "optional and unknown keys are ignored."}},
                  "required": ["observation"], "additionalProperties": False},
                 # mode is null for a parts chunk whose parts have different modes.
                 _out(mode={"type": ["string", "null"]}, horizon=_INT, n_action_steps=_INT,
                      chunk=_OBJ,
                      latency_ms=_NUM),
                 read_only=pure, idempotent=pure),
        ToolSpec("reset_session",
                 "[policy] Start an episode. A stateful model must have it before "
                 "predict_actions (it forgets earlier observations, and takes the model over "
                 "from any other session); for a stateless model it only clears cached chunks.",
                 _NO_ARGS, _out(reset=_BOOL, stateful=_BOOL), idempotent=True),
    ]


# --------------------------------------------------------------------- the tools

class ModelTools:
    """The MCP tools of one model (see the module doc).

    Args:
        model: A started :class:`~hivla.serving.engine.InferenceEngine` (driven
            with session :data:`SESSION`) or a :class:`~hivla.client.VlaClient`.
        keep: How many chunks' array resources stay readable.
        owns: Stop the engine / close the client on :meth:`close`.

    :meth:`call` is safe from any thread. Use :meth:`from_config` /
    :meth:`from_endpoint` to build one that owns its model.
    """

    def __init__(self, model: Any, keep: int = 8, owns: bool = False) -> None:
        if int(keep) < 1:
            raise ValueError(f"keep must be at least 1, got {keep!r}")
        self.model = model
        self.keep = int(keep)
        self._owns = owns
        self._remote = hasattr(model, "act") and not hasattr(model, "infer")
        self._metadata: Optional[Dict[str, Any]] = None
        self._meta_lock = threading.Lock()
        # seq -> that chunk's resources; uri -> resource.
        self._chunks: Dict[int, List[ArrayResource]] = {}
        self._arrays: Dict[str, ArrayResource] = {}
        self._arrays_lock = threading.Lock()
        self._seq = 0
        self._closed = False
        stateful: Optional[bool]
        try:
            stateful = bool(self.metadata().get("stateful", False))
        except Exception as exc:  # noqa: BLE001 - a server that is down now may be up later
            logger.warning("model metadata unavailable (%s); predict_actions is marked stateful", exc)
            stateful = None
        self.specs = tool_specs(stateful)
        self._by_name = {s.name: s for s in self.specs}

    @classmethod
    def from_config(cls, config: Any, keep: int = 8) -> "ModelTools":
        """Load the model of ``config`` (a path or a dict) in this process."""
        from hivla import build_engine, load_config

        engine = build_engine(load_config(config) if isinstance(config, str) else config)
        engine.start()
        return cls(engine, keep=keep, owns=True)

    @classmethod
    def from_endpoint(cls, endpoint: str, api_key: Optional[str] = None, timeout: float = 10.0,
                      keep: int = 8) -> "ModelTools":
        """Use the model of a running ``hivla serve`` at ``endpoint`` (HTTP, JSON wire)."""
        from hivla.client import VlaClient

        return cls(VlaClient(endpoint, timeout=timeout, api_key=api_key), keep=keep, owns=True)

    # ------------------------------------------------------------ metadata

    def metadata(self) -> Dict[str, Any]:
        """The model's ``/metadata`` (fetched once from a server, then kept)."""
        if not self._remote:
            return dict(self.model.metadata)
        with self._meta_lock:
            if self._metadata is None:
                client = self.model
                with client._lock:
                    resp = client._ensure_client().get(f"{client.endpoint}/metadata")
                resp.raise_for_status()
                meta = resp.json()
                if not isinstance(meta, dict):
                    raise RuntimeError(f"{client.endpoint}/metadata is not an object")
                self._metadata = meta
            return dict(self._metadata)

    @property
    def model_name(self) -> str:
        """The model's name (``model`` in its metadata), ``vla`` if unknown."""
        try:
            return str(self.metadata().get("model") or "vla")
        except Exception:  # noqa: BLE001
            return "vla"

    # ------------------------------------------------------------- calling

    def call(self, name: str, args: Optional[Mapping[str, Any]] = None) -> ToolResult:
        """Run tool ``name`` with ``args`` (a JSON object).

        Raises :class:`ToolError` (with an error code) for any failure.
        """
        if self._closed:
            raise ToolError("the model tools are closed", "BACKEND_UNAVAILABLE")
        spec = self._by_name.get(name)
        if spec is None:
            raise ToolError(f"unknown tool {name!r}; the tools are {sorted(self._by_name)}")
        args = dict(args or {})
        _check_args(spec, args)
        try:
            return getattr(self, "_tool_" + name)(**args)
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001 - every failure goes back with a code
            code, message = error_code(exc)
            if code == "INTERNAL":
                logger.exception("MCP tool %s failed", name)
            raise ToolError(message, code) from exc

    def _tool_describe_model(self) -> ToolResult:
        return ToolResult(jsonable(self.metadata()))

    def _tool_reset_session(self) -> ToolResult:
        meta = self.metadata()
        if self._remote:
            # Not VlaClient.reset(): it ignores a server that is down.
            client = self.model
            with client._lock:
                client._ensure_client().post(f"{client.endpoint}/reset").raise_for_status()
        else:
            self.model.reset(SESSION)
        return ToolResult({"reset": True, "stateful": bool(meta.get("stateful", False))})

    def _tool_predict_actions(self, observation: Mapping[str, Any],
                              frames: Optional[Mapping[str, Any]] = None) -> ToolResult:
        meta = self.metadata()
        given = _input_frames(frames)
        obs = decode_observation(observation, meta.get("joint_names"))
        t0 = time.perf_counter()
        chunk = self.model.act(obs) if self._remote else self.model.infer(obs, session=SESSION)
        latency = round(1000 * (time.perf_counter() - t0), 2)
        with self._arrays_lock:
            self._seq += 1
            seq = self._seq
        # Output frames come from the input, never guessed: ee_targets are in the frame of
        # ee_poses, base_target in that of base_position (else Observation.base_frame).
        base = given.get("base_position") or obs.get("base_frame")
        chunk_frames = _chunk_frames(chunk, "", given.get("ee_poses"), base)
        arrays: List[ArrayResource] = []
        data_chunk = self._chunk_data(chunk, "", seq, arrays, chunk_frames)
        self._keep(seq, arrays)
        horizon = _horizon(chunk)
        return ToolResult({"mode": _mode(chunk), "horizon": horizon,
                           "n_action_steps": int(meta.get("n_action_steps") or horizon),
                           "chunk": data_chunk, "latency_ms": latency}, arrays=arrays,
                          frames={f"chunk.{k}": v for k, v in chunk_frames.items()})

    # ----------------------------------------------------------- resources

    def _chunk_data(self, value: Any, path: str, seq: int, arrays: List[ArrayResource],
                    frames: Optional[Dict[str, str]] = None) -> Any:
        """``value`` as JSON: small arrays as lists, big ones as resource references
        (numeric: ``.npy``; otherwise a JSON list). ``frames`` maps a chunk path to its
        coordinate frame, written into the resource's ``_meta.frame``."""
        frames = frames or {}
        arr = _as_array(value)
        if arr is not None:
            if arr.size <= INLINE_MAX:
                return jsonable(arr)
            if arr.dtype.kind not in "biuf":
                return self._json_ref(jsonable(arr), list(arr.shape), path, seq, arrays)
            res = self._resource(arr, path, seq, _frame_of(frames, path))
            arrays.append(res)
            return {"uri": res.uri, "dtype": res.meta["dtype"], "shape": res.meta["shape"]}
        if isinstance(value, (list, tuple)) and len(value) > INLINE_MAX and not all(
                isinstance(v, Mapping) for v in value):
            return self._json_ref(jsonable(list(value)), None, path, seq, arrays)
        if isinstance(value, Mapping):
            return {str(k): self._chunk_data(v, f"{path}.{k}" if path else str(k), seq, arrays,
                                             frames)
                    for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._chunk_data(v, f"{path}.{i}", seq, arrays, frames)
                    for i, v in enumerate(value)]
        if hasattr(value, "value") and isinstance(getattr(value, "value"), str):  # an Enum
            return value.value
        return jsonable(value)

    def _uri(self, path: str, seq: int) -> str:
        model = quote(self.model_name, safe="-_.")
        return f"hivla://{model}/chunk/{quote(path, safe='-_.')}/{seq}"

    def _resource(self, arr: np.ndarray, path: str, seq: int,
                  frame: Optional[str] = None) -> ArrayResource:
        arr = np.ascontiguousarray(arr)
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        meta: Dict[str, Any] = {"dtype": str(arr.dtype), "shape": list(arr.shape),
                                "field": path, "chunk": seq}
        if frame is not None:
            meta["frame"] = frame
        return ArrayResource(self._uri(path, seq), f"chunk {seq} {path}", buf.getvalue(), meta)

    def _json_ref(self, items: List[Any], shape: Optional[List[int]], path: str, seq: int,
                  arrays: List[ArrayResource]) -> Dict[str, Any]:
        """A long non-numeric list as a JSON resource; returns its reference for ``data``."""
        size: Dict[str, Any] = ({"shape": shape} if shape is not None and len(shape) > 1
                                else {"length": len(items)})
        text = json.dumps(items, separators=(",", ":"), default=str)
        res = ArrayResource(self._uri(path, seq), f"chunk {seq} {path}", text.encode("utf-8"),
                            {**size, "field": path, "chunk": seq}, mime_type=JSON_MIME)
        arrays.append(res)
        return {"uri": res.uri, "mimeType": JSON_MIME, **size}

    def _keep(self, seq: int, arrays: List[ArrayResource]) -> None:
        with self._arrays_lock:
            self._chunks[seq] = arrays
            for res in arrays:
                self._arrays[res.uri] = res
            while len(self._chunks) > self.keep:
                # The oldest chunk, not the first stored: concurrent calls may store out of order.
                old = self._chunks.pop(min(self._chunks))
                for res in old:
                    self._arrays.pop(res.uri, None)

    def read_array(self, uri: str) -> ArrayResource:
        """An array a recent ``predict_actions`` linked to; safe from any thread.

        Only the arrays of the last ``keep`` chunks are kept. Raises
        :class:`ToolError` for any other URI.
        """
        with self._arrays_lock:
            res = self._arrays.get(uri)
        if res is None:
            raise ToolError(f"no resource {uri!r}: it was never returned, or more than "
                            f"{self.keep} chunks came after it")
        return res

    def list_arrays(self) -> List[ArrayResource]:
        """The array resources that can still be read, oldest first."""
        with self._arrays_lock:
            return [res for seq in sorted(self._chunks) for res in self._chunks[seq]]

    # ---------------------------------------------------------------- close

    def close(self) -> None:
        """Stop the engine / close the client if these tools own it."""
        if self._closed:
            return
        self._closed = True
        if self._owns:
            (self.model.close if self._remote else self.model.stop)()

    def __enter__(self) -> "ModelTools":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _as_array(value: Any) -> Optional[np.ndarray]:
    """``value`` as an ndarray if it is one, or a non-empty rectangular list of numbers."""
    if isinstance(value, np.ndarray):
        return value
    if not isinstance(value, (list, tuple)) or not value:
        return None
    first = value[0]
    while isinstance(first, (list, tuple)) and first:
        first = first[0]
    if not isinstance(first, (int, float, np.number)) or isinstance(first, bool):
        return None
    try:
        arr = np.asarray(value)
    except ValueError:  # ragged
        return None
    return arr if arr.dtype.kind in "biuf" else None


def _mode(chunk: Mapping[str, Any]) -> Optional[str]:
    mode = chunk.get("mode")
    if mode is None and chunk.get("parts"):
        modes = {_mode(sub) for sub in chunk["parts"].values()}
        return modes.pop() if len(modes) == 1 else None
    return None if mode is None else str(getattr(mode, "value", mode))


def _input_frames(frames: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """``predict_actions``' ``frames`` argument, keys without the ``observation.`` prefix."""
    out: Dict[str, str] = {}
    for key, val in (frames or {}).items():
        if not isinstance(val, str) or not val:
            raise ToolError(f"frames.{key}: must be a frame name (a non-empty string), "
                            f"got {val!r}")
        key = str(key)
        out[key[len("observation."):] if key.startswith("observation.") else key] = val
    return out


def _chunk_frames(chunk: Mapping[str, Any], path: str, ee: Optional[str],
                  base: Optional[str]) -> Dict[str, str]:
    """Chunk path -> frame for the fields whose frame follows the input (parts included)."""
    out: Dict[str, str] = {}
    if ee and chunk.get("ee_targets"):
        out[path + "ee_targets"] = ee
    if base and chunk.get("base_target") is not None:
        out[path + "base_target"] = base
    for name, sub in (chunk.get("parts") or {}).items():
        if isinstance(sub, Mapping):
            out.update(_chunk_frames(sub, f"{path}parts.{name}.", ee, base))
    return out


def _frame_of(frames: Mapping[str, str], path: str) -> Optional[str]:
    """The frame of ``path`` or of the nearest field it lies in (``ee_targets.eef``)."""
    while path:
        if path in frames:
            return frames[path]
        path = path.rpartition(".")[0]
    return None


def _horizon(chunk: Mapping[str, Any]) -> int:
    """The chunk's number of steps (0 if it has nothing per step)."""
    for key in ("joint_targets", "base_velocity", "base_target", "latent"):
        val = chunk.get(key)
        if val is not None:
            return int(np.shape(val)[0])
    for key in ("ee_targets", "gripper"):
        for val in (chunk.get(key) or {}).values():
            return int(np.shape(val)[0])
    for sub in (chunk.get("parts") or {}).values():
        return _horizon(sub)
    return 0


# ------------------------------------------------------------ observation input

_NPY_PREFIX = "data:application/x-npy;base64,"


def decode_observation(observation: Mapping[str, Any],
                       joint_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """A ``predict_actions`` observation (JSON) as the dict of arrays the model takes.

    Joint arrays may be ``{joint name: value}``, put in ``joint_names`` order;
    arrays may be lists, absolute ``.npy`` paths or ``.npy`` data URIs; images
    are decoded to HxWx3 ``uint8``. Raises :class:`ToolError` (``INVALID_INPUT``).
    """
    if not isinstance(observation, Mapping):
        raise ToolError(f"observation: must be an object, got {type(observation).__name__}")
    unknown = sorted(set(observation) - set(OBSERVATION_FIELDS))
    if unknown:
        raise ToolError(f"observation: unknown field(s) {unknown}; the fields are "
                        f"{list(OBSERVATION_FIELDS)}")
    out: Dict[str, Any] = {}
    for key, val in observation.items():
        where = f"observation.{key}"
        if val is None:
            continue
        if key in _JOINT_FIELDS and isinstance(val, Mapping):
            out[key] = _by_name(val, joint_names, where)
        elif key in _ARRAY_FIELDS:
            out[key] = _array(val, where)
        elif key == "ee_poses":
            out[key] = {str(k): _array(v, f"{where}.{k}") for k, v in _mapping(val, where).items()}
        elif key == "gripper":
            out[key] = {str(k): _gripper(v, f"{where}.{k}") for k, v in _mapping(val, where).items()}
        elif key == "images":
            out[key] = {str(k): decode_image(v, f"{where}.{k}") for k, v in _mapping(val, where).items()}
        elif key in ("instruction", "base_frame"):
            if not isinstance(val, str):
                raise ToolError(f"{where}: must be a string, got {type(val).__name__}")
            out[key] = val
        elif key == "extra":
            out[key] = dict(_mapping(val, where))
        elif key == "stamps":
            times = {}
            for cam in out.get("images", observation.get("images") or {}):
                stamp = _mapping(val, where).get(cam)
                if isinstance(stamp, Mapping) and isinstance(stamp.get("t"), (int, float)):
                    times[str(cam)] = float(stamp["t"])
            if times:
                out["image_timestamps"] = times
    return out


def _mapping(val: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(val, Mapping):
        raise ToolError(f"{where}: must be an object, got {type(val).__name__}")
    return val


def _by_name(val: Mapping[str, Any], joint_names: Optional[List[str]], where: str) -> np.ndarray:
    if not joint_names:
        raise ToolError(f"{where}: the model reports no joint_names (describe_model), so give "
                        "a list in the model's joint order")
    missing = [n for n in joint_names if n not in val]
    unknown = [k for k in val if k not in set(joint_names)]
    if missing or unknown:
        raise ToolError(f"{where}: name every joint of the model's joint_names; "
                        + "; ".join(p for p in (f"missing {missing}" if missing else "",
                                                f"unknown {unknown}" if unknown else "") if p))
    return _array([val[n] for n in joint_names], where)


def _gripper(val: Any, where: str) -> Any:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if not math.isfinite(val):
            raise ToolError(f"{where}: must be finite")
        return float(val)
    return _array(val, where)


def _array(val: Any, where: str) -> np.ndarray:
    """A numeric array from a list / number, an absolute ``.npy`` path or a ``.npy`` data URI."""
    if isinstance(val, str):
        arr = _load_npy(val, where)
    else:
        try:
            arr = np.asarray(val, dtype=np.float64)
        except (TypeError, ValueError):
            raise ToolError(f"{where}: must be a number, a list of numbers, an absolute .npy "
                            f"path or '{_NPY_PREFIX}...'") from None
    if arr.dtype.kind not in "biuf":
        raise ToolError(f"{where}: dtype {arr.dtype} is not numeric")
    if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
        raise ToolError(f"{where}: must be finite")
    return np.atleast_1d(arr)


def _load_npy(val: str, where: str) -> np.ndarray:
    if val.startswith(_NPY_PREFIX):
        try:
            raw = base64.b64decode(val[len(_NPY_PREFIX):], validate=True)
        except (binascii.Error, ValueError):
            raise ToolError(f"{where}: the data URI is not valid base64") from None
        src: Any = io.BytesIO(raw)
    elif os.path.isabs(val):
        if not os.path.isfile(val):
            raise ToolError(f"{where}: no file {val!r} on the model's machine")
        src = val
    else:
        raise ToolError(f"{where}: a string must be an absolute .npy path or '{_NPY_PREFIX}...'")
    try:
        arr = np.load(src, allow_pickle=False)
    except (ValueError, OSError, EOFError) as exc:
        raise ToolError(f"{where}: not a .npy array ({exc})") from None
    if not isinstance(arr, np.ndarray):  # an .npz archive
        close = getattr(arr, "close", None)
        if close is not None:
            close()
        raise ToolError(f"{where}: a .npz archive; give one array as .npy")
    return arr


def decode_image(val: Any, where: str = "image") -> np.ndarray:
    """An HxWx3 ``uint8`` RGB image from an absolute path, base64 bytes or a ``data:image/`` URI."""
    if not isinstance(val, str) or not val:
        raise ToolError(f"{where}: must be a string (an absolute path, base64, or "
                        "'data:image/...;base64,...')")
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError:
        raise ImportError(f"images in predict_actions need Pillow: {_INSTALL}") from None
    if val.startswith("data:"):
        head, sep, body = val.partition(",")
        if not sep or not head.startswith("data:image/") or not head.endswith(";base64"):
            raise ToolError(f"{where}: a data URI must be 'data:image/<type>;base64,...'")
        raw = _b64(body, where)
    elif os.path.isabs(val) and os.path.isfile(val):  # base64 JPEG starts with '/9j/' too
        with open(val, "rb") as f:
            raw = f.read()
    else:
        raw = _b64(val, where, hint=" (or no such absolute path)" if val.startswith("/") else "")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Image.DecompressionBombError as exc:
        raise ToolError(f"{where}: image too large ({exc})") from None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ToolError(f"{where}: not an image Pillow can read ({exc})") from None


def _b64(text: str, where: str, hint: str = "") -> bytes:
    try:
        return base64.b64decode("".join(text.split()), validate=True)
    except (binascii.Error, ValueError):
        raise ToolError(f"{where}: not valid base64{hint}") from None


# --------------------------------------------------------------------- errors

def error_code(exc: BaseException) -> Tuple[str, str]:
    """The error code and message for an exception the model (or its server) raised."""
    from hivla.core.policy import ChunkError
    from hivla.serving.engine import SessionError

    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, SessionError):
        return _session_code(str(exc))
    if isinstance(exc, ChunkError):
        return "MODEL_OUTPUT_INVALID", f"the model's action chunk is invalid: {exc}"
    httpx = _httpx()
    if httpx is not None:
        if isinstance(exc, httpx.TimeoutException):
            return "TIMEOUT", f"the model server did not answer in time ({text})"
        if isinstance(exc, httpx.TransportError):
            return "BACKEND_UNAVAILABLE", f"cannot reach the model server ({text})"
        if isinstance(exc, httpx.HTTPStatusError):
            return _http_code(exc.response)
    if isinstance(exc, (ValueError, KeyError)):
        return "INVALID_INPUT", f"the model refused the observation: {text}"
    return "INTERNAL", text


def _session_code(detail: str) -> Tuple[str, str]:
    if "call reset before" in detail:
        return "INVALID_INPUT", ("the model is stateful: call reset_session before "
                                 "predict_actions")
    return "BUSY", (f"{detail} (reset_session takes the model over, ending the other "
                    "session's episode)")


def _http_code(resp: Any) -> Tuple[str, str]:
    status = resp.status_code
    try:
        body = resp.json()
    except Exception:  # noqa: BLE001 - not JSON
        body = None
    coded = _coded_detail(body)
    if coded is not None:
        return coded[0], f"HTTP {status} from the model server: {coded[1]}"
    if isinstance(body, dict):
        detail = str(body.get("detail", body))
    else:
        detail = str(body) if body is not None else resp.text[:500]
    text = f"HTTP {status} from the model server: {detail}"
    if status == 409:
        code, msg = _session_code(detail)
        return code, msg
    if status in (401, 403):
        # A configuration error: retrying will not help.
        return "INTERNAL", (f"{text} (the model server refused the API key: check the "
                            "--api-key setting)")
    if status in (400, 413, 422):
        return "INVALID_INPUT", text
    if status == 504:
        return "TIMEOUT", text
    if 500 <= status < 600:
        return "BACKEND_UNAVAILABLE", text
    return "INTERNAL", text


def _coded_detail(body: Any) -> Optional[Tuple[str, str]]:
    """``(code, message)`` when an error body carries one of :data:`ERROR_CODES`.

    ``hivla serve`` answers ``{"detail": {"code", "message"}}``; ``hivla route``
    relays a backend's error body as text in its own ``detail``, so that text is
    parsed once more.
    """
    for _ in range(2):
        if not isinstance(body, dict):
            return None
        detail = body.get("detail")
        if isinstance(detail, dict):
            code = detail.get("code")
            if isinstance(code, str) and code in ERROR_CODES:
                return code, str(detail.get("message", ""))
            return None
        if not isinstance(detail, str):
            return None
        try:
            body = json.loads(detail)
        except ValueError:
            return None
    return None


def _httpx() -> Any:
    try:
        import httpx
    except ImportError:
        return None
    return httpx


def _check_args(spec: ToolSpec, args: Mapping[str, Any]) -> None:
    """The argument names and top-level types a tool takes (the tool checks the rest)."""
    props = spec.schema.get("properties", {})
    unknown = sorted(set(args) - set(props))
    if unknown:
        raise ToolError(f"{spec.name}: unknown argument(s) {unknown}; it takes {sorted(props)}")
    missing = [k for k in spec.schema.get("required", []) if k not in args]
    if missing:
        raise ToolError(f"{spec.name}: missing argument(s) {missing}")
    py = {"boolean": bool, "integer": int, "string": str, "array": (list, tuple), "object": Mapping}
    for key, val in args.items():
        want = props[key].get("type")
        if val is None or want is None:
            continue
        kinds = want if isinstance(want, list) else [want]
        ok = any(isinstance(val, py[k]) and not (k == "integer" and isinstance(val, bool))
                 for k in kinds if k in py)
        if not ok:
            raise ToolError(f"{spec.name}: {key} must be {' or '.join(kinds)}, "
                            f"got {type(val).__name__}")


# --------------------------------------------------------------------- the server

def output_schema(spec: ToolSpec) -> dict:
    """The ``outputSchema`` of a tool: the result shape every hi* server shares, with
    the tool's own ``data``."""
    return {
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "code": {"type": "string", "pattern": "^[A-Z][A-Z0-9_]*$"},
            "message": {"type": "string"},
            "data": spec.output,
            "frames": {"type": "object", "additionalProperties": {"type": "string"}},
        },
        "required": ["ok", "code", "message", "data", "frames"],
    }


def envelope(result: ToolResult) -> dict:
    """``structuredContent`` of a result: ``{ok, code, message, data, frames}``."""
    return {"ok": result.ok, "code": result.code, "message": result.message,
            "data": result.data, "frames": dict(result.frames)}


def summary(tool: str, result: ToolResult) -> str:
    """The text block: ``<tool>: ok`` or ``<tool> failed: <CODE>: <message>``, then
    ``data`` as compact JSON (big arrays are only resource references there)."""
    head = (f"{tool}: ok" + (f", {result.message}" if result.message else "") if result.ok
            else f"{tool} failed: {result.code}: {result.message}")
    if not result.data:
        return head
    return head + "\n" + json.dumps(result.data, separators=(",", ":"), default=str)


def _import_mcp() -> Any:
    try:
        import mcp  # noqa: F401
        import mcp_types
        from mcp.server.lowlevel import Server
    except ImportError:
        raise ImportError(f"the MCP server needs the mcp package: {_INSTALL}") from None
    return Server, mcp_types


def build_server(tools: ModelTools, name: Optional[str] = None) -> Any:
    """An ``mcp.server.lowlevel.Server`` serving ``tools``.

    Usable in-process (``mcp.Client(server)``). A tool call runs in a worker
    thread (``anyio.to_thread``), so the event loop stays free while the model
    runs. Every result, success or failure, has ``structuredContent``
    ``{ok, code, message, data, frames}`` (:func:`envelope`) and a text block
    (:func:`summary`); a failure also has ``isError`` set. The arrays a chunk
    links to are listed and read as resources (``application/x-npy``); an
    unknown or expired URI is JSON-RPC error ``-32002``.
    """
    Server, types = _import_mcp()
    import anyio

    from hivla import __version__

    model = tools.model_name
    listed = [types.Tool(
        name=spec.name, description=spec.description, input_schema=spec.schema,
        output_schema=output_schema(spec), meta={"category": spec.category},
        annotations=types.ToolAnnotations(
            read_only_hint=spec.read_only, destructive_hint=False,
            idempotent_hint=spec.idempotent,
            # The model tools never act on the world: no robot is involved.
            open_world_hint=False))
        for spec in tools.specs]

    async def on_list_tools(ctx: Any, params: Any) -> Any:
        return types.ListToolsResult(tools=listed)

    def reply(name: str, result: ToolResult) -> Any:
        content: list = [types.TextContent(text=summary(name, result))]
        # Arrays only as links: the bytes come with resources/read, never in the result.
        for arr in result.arrays:
            content.append(types.ResourceLink(name=arr.name, uri=arr.uri, mime_type=arr.mime_type,
                                              size=len(arr.content), meta=arr.meta))
        return types.CallToolResult(content=content, structured_content=envelope(result),
                                    is_error=not result.ok)

    async def on_call_tool(ctx: Any, params: Any) -> Any:
        try:
            result = await anyio.to_thread.run_sync(
                tools.call, params.name, dict(params.arguments or {}), abandon_on_cancel=True)
        except ToolError as exc:
            result = ToolResult(exc.data, code=exc.code, message=str(exc))
        except Exception as exc:  # noqa: BLE001 - still a result with a code
            logger.exception("MCP tool %s failed", params.name)
            result = ToolResult({}, code="INTERNAL", message=f"{type(exc).__name__}: {exc}")
        try:
            return reply(params.name, result)
        except Exception as exc:  # noqa: BLE001 - a result we could not encode
            logger.exception("MCP tool %s: cannot encode the result", params.name)
            return reply(params.name, ToolResult(
                {}, code="INTERNAL", message=f"cannot encode the result: {type(exc).__name__}: {exc}"))

    async def on_list_resources(ctx: Any, params: Any) -> Any:
        return types.ListResourcesResult(resources=[
            types.Resource(name=a.name, uri=a.uri, mime_type=a.mime_type, size=len(a.content),
                           meta=a.meta)
            for a in tools.list_arrays()])

    async def on_read_resource(ctx: Any, params: Any) -> Any:
        try:
            arr = tools.read_array(str(params.uri))
        except ToolError as exc:
            from mcp import MCPError

            raise MCPError(RESOURCE_NOT_FOUND, str(exc)) from None
        if arr.mime_type == JSON_MIME:
            body: Any = types.TextResourceContents(uri=arr.uri, mime_type=JSON_MIME,
                                                   text=arr.content.decode("utf-8"), meta=arr.meta)
        else:
            body = types.BlobResourceContents(
                uri=arr.uri, mime_type=arr.mime_type,
                blob=base64.b64encode(arr.content).decode("ascii"), meta=arr.meta)
        return types.ReadResourceResult(contents=[body])

    return Server(
        name or f"hivla-{model}", version=__version__,
        instructions=(f"Tools for the VLA model {model!r} (hiVLA); they never move a robot. "
                      "Call describe_model first: it gives the cameras the model reads, the "
                      "state it needs (state_layout, joint_names: the order joint lists use), "
                      "action_horizon, n_action_steps, control_mode and whether it is "
                      "stateful. A stateful model needs reset_session before predict_actions. "
                      "predict_actions returns one action chunk without executing it; an array "
                      f"with more than {INLINE_MAX} elements comes as a resource link "
                      "{uri, dtype, shape}: read its .npy with resources/read (a long "
                      "non-numeric list is a JSON resource, {uri, mimeType, length}; only the "
                      f"last {tools.keep} chunks are kept). Pass the observation's frames "
                      "(e.g. hiRobot get_observation's result frames) to get the frames of "
                      "ee_targets and base_target, which follow the input ee_poses and "
                      "base_position. Every result's structuredContent is "
                      "{ok, code, message, data, frames}."),
        on_list_tools=on_list_tools, on_call_tool=on_call_tool,
        on_list_resources=on_list_resources, on_read_resource=on_read_resource)


def serve_mcp(*, config: Any = None, endpoint: Optional[str] = None,
              api_key: Optional[str] = None, timeout: float = 10.0,
              transport: str = "stdio", host: str = "127.0.0.1", port: int = 8000,
              path: str = "/mcp", name: Optional[str] = None, keep: int = 8) -> None:
    """Serve one model as an MCP server until the client disconnects (stdio) or the process stops.

    Args:
        config: Load this model in this process (a config path or dict).
        endpoint: Or use the model of a running ``hivla serve`` at this URL.
        api_key, timeout: For ``endpoint``.
        transport: ``"stdio"`` or ``"http"`` (streamable HTTP at ``http://host:port/path``).
        host, port, path: Where the HTTP transport listens (default: local only).
        name: The server name the client sees; default ``hivla-<model name>``.
        keep: How many chunks' array resources stay readable.
    """
    if (config is None) == (endpoint is None):
        raise ValueError("give exactly one of config and endpoint")
    if transport not in ("stdio", "http"):
        raise ValueError(f"transport must be 'stdio' or 'http', got {transport!r}")
    if int(keep) < 1:
        raise ValueError(f"keep must be at least 1, got {keep!r}")
    _import_mcp()  # fail before the model loads
    # Under stdio, fd 1 is the MCP stream: what the model prints while it loads goes to stderr.
    with (_stdout_to_stderr() if transport == "stdio" else contextlib.nullcontext()):
        tools = (ModelTools.from_config(config, keep=keep) if config is not None else
                 ModelTools.from_endpoint(endpoint, api_key=api_key, timeout=timeout, keep=keep))
    with tools:
        server = build_server(tools, name)
        import anyio

        anyio.run(_serve_stdio if transport == "stdio" else _serve_http, server,
                  *(() if transport == "stdio" else (host, port, path)))


@contextlib.contextmanager
def _stdout_to_stderr() -> Iterator[None]:
    """Send stdout to stderr, both ``sys.stdout`` and fd 1 (C extensions, subprocesses)."""
    sys.stdout.flush()
    saved = None
    try:
        saved = os.dup(1)
        os.dup2(2, 1)
    except OSError:  # no fd 1 / 2 (embedded): sys.stdout alone
        saved = None
    try:
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        if saved is not None:
            sys.stdout.flush()
            os.dup2(saved, 1)
            os.close(saved)


async def _serve_stdio(server: Any) -> None:
    from mcp.server.stdio import stdio_server

    async with stdio_server() as (read, write):
        # stdio_server() serves the stream from a private copy of fd 1 and points fd 1
        # at stderr. sys.stdout goes to stderr as well, so a print from a tool call never
        # reaches the stream, even where the SDK serves sys.stdout's own buffer.
        real, sys.stdout = sys.stdout, sys.stderr
        try:
            await server.run(read, write, server.create_initialization_options())
        finally:
            sys.stdout = real


async def _serve_http(server: Any, host: str, port: int, path: str) -> None:
    import uvicorn

    app = server.streamable_http_app(streamable_http_path=path, host=host)
    if host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning("MCP server on %s:%d: anyone who can reach it can run the model",
                       host, port)
    await uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="info")).serve()
