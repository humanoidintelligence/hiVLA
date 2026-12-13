"""RLinf backend: an RLinf π0 / π0.5 checkpoint via ``rlinf.models.embodiment.openpi``.

RLinf reimplements openpi π0/π0.5 in PyTorch (numerically aligned with the JAX
reference) and publishes its SFT and RL-finetuned checkpoints in that form:
``model.safetensors`` plus ``<asset_id>/norm_stats.json`` (e.g.
``RLinf/RLinf-Pi05-LIBERO-SFT``). ``get_model(cfg)`` with ``openpi.task: eval``
builds ``Pi0Eval`` and installs openpi's input/output transforms for
``config_name``, so normalization, the 224 resize and tokenization happen inside
the model, as in RLinf's own eval.

``Pi0Eval.predict_action_batch(env_obs)`` reads RLinf's env-worker dict (batched):

* ``images[robot_cam]`` -> ``env_obs[key]`` per ``native_kwargs.cameras``
  (LIBERO: ``agentview: main_images``, ``wrist: wrist_images``), uint8 as captured.
* ``joint_pos`` -> ``states`` (LIBERO: eef pos 3 | axis-angle 3 | gripper qpos 2).
* ``instruction`` -> ``task_descriptions``.

An observation that already carries ``main_images`` (openpi-wire form) is passed
through as is. Actions come back unnormalized as
``(action_horizon, action_dim)`` and leave per ``native_kwargs.action_layout``
(see :mod:`hivla.models.openpi.modeling_openpi`). ``predict_batch`` stacks requests
into one forward pass.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

import numpy as np

from hivla.models.base import (Checkout, ModelAdapter, ModelSetup, Requirement, Step,
                                 rename_transforms)
from hivla.runtimes.base import ModelBackend
from hivla.models.openpi.modeling_openpi import parse_action_layout, split_actions
from hivla.models.rlinf.configuration_rlinf import RlinfConfig
from hivla.core.spec import ModelSpec

# Pi0.5 shape and eval runtime, from RLinf's examples/embodiment/config/model/pi0_5.yaml.
_OPENPI_DEFAULTS: Dict[str, Any] = {
    "task": "eval",
    "model_action_dim": 32,
    "paligemma_variant": "gemma_2b",
    "action_expert_variant": "gemma_300m",
    "max_token_len": 200,
    "torch_compile": True,
}


class RlinfBackend(ModelBackend):
    """Run an RLinf openpi checkpoint (``model.safetensors`` + norm stats).

    Args:
        spec: The :class:`~hivla.core.spec.ModelSpec`. ``checkpoint`` is the local
            checkpoint dir; ``action_horizon`` is the executed chunk RLinf returns
            (``num_action_chunks``). ``native_kwargs`` is an :class:`RlinfConfig`.
    """

    def __init__(self, spec: ModelSpec) -> None:
        self._spec = spec
        self._cfg = RlinfConfig.from_spec(spec)
        self._cameras: Dict[str, str] = dict(self._cfg.cameras or {})
        self._layout = parse_action_layout(self._cfg.action_layout)
        self._model: Optional[Any] = None
        self._rng: Optional[Any] = None
        self._lock = threading.Lock()

    def build_cfg(self) -> Dict[str, Any]:
        """The ``cfg`` handed to ``get_model`` (an ``actor.model`` section)."""
        cfg = self._cfg
        horizon = int(self._spec.action_horizon)
        num_steps = cfg.num_steps
        openpi = dict(_OPENPI_DEFAULTS)
        openpi.update(
            config_name=cfg.config,
            action_chunk=horizon,
            action_env_dim=int(self._spec.action_dim),
            num_steps=num_steps,
        )
        openpi.update(cfg.openpi or {})
        return {
            "model_type": "openpi",
            "model_path": self._spec.checkpoint,
            "precision": cfg.precision,
            "pi05": cfg.pi05,
            "num_action_chunks": horizon,
            "action_dim": int(self._spec.action_dim),
            "num_steps": num_steps,
            "openpi": openpi,
        }

    def load(self) -> None:
        try:
            import torch
            from omegaconf import OmegaConf
            from rlinf.models.embodiment.openpi import get_model
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "RlinfBackend needs the 'rlinf' package; serve from the rlinf env "
                "(see https://github.com/RLinf/RLinf)."
            ) from exc
        if not self._spec.checkpoint:
            raise ValueError("model type 'rlinf' requires model.checkpoint (local dir)")
        model = get_model(OmegaConf.create(self.build_cfg()))
        device = self._spec.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self._model = model.to(device).eval()
        if self._cfg.seed is not None:
            self._rng = torch.Generator(device=device).manual_seed(self._cfg.seed)

    def _env_obs(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Stack canonical observations into RLinf's batched env-obs dict."""
        if all("main_images" in obs for obs in batch):
            return {
                key: [obs[key] for obs in batch] if key == "task_descriptions"
                else np.stack([np.asarray(obs[key]) for obs in batch])
                for key in batch[0]
            }
        env_obs: Dict[str, Any] = {}
        for cam, key in self._cameras.items():
            frames = []
            for obs in batch:
                images = obs.get("images") or {}
                if cam not in images:
                    raise ValueError(f"images are missing camera {cam!r} (got {sorted(images)})")
                frames.append(np.asarray(images[cam], dtype=np.uint8))
            env_obs[key] = np.stack(frames)
        if any("joint_pos" not in obs for obs in batch):
            raise ValueError("observation needs joint_pos (the model's state vector)")
        env_obs["states"] = np.stack(
            [np.asarray(obs["joint_pos"], dtype=np.float32).reshape(-1) for obs in batch]
        )
        env_obs["task_descriptions"] = [
            str(obs.get("instruction") or obs.get("task") or "") for obs in batch
        ]
        return env_obs

    def predict(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return self.predict_batch([inputs])[0]

    def predict_batch(self, batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run the batch through one ``predict_action_batch`` call."""
        if self._model is None:
            raise RuntimeError("RlinfBackend.load() must be called before predict().")
        env_obs = self._env_obs(batch)
        # The generator advances on every call; requests arrive from a thread pool.
        with self._lock:
            actions, _ = self._model.predict_action_batch(env_obs, mode="eval", rng=self._rng)
        if hasattr(actions, "detach"):
            actions = actions.detach().float().cpu().numpy()
        actions = np.asarray(actions, dtype=np.float32)
        horizon = self._spec.action_horizon
        return [split_actions(a[:horizon], self._layout) for a in actions]

    def unload(self) -> None:
        self._model = None
        self._rng = None


class RlinfAdapter(ModelAdapter):
    """Delegate to RLinf's openpi PyTorch reimplementation.

    RLinf loads π0/π0.5 via ``rlinf.models.embodiment.openpi.get_model``. The
    model does its own preprocessing/normalization, so hiVLA only renames keys;
    obs should arrive
    in openpi-wire form (``main_images``/``states``/``task_descriptions``).
    """

    name = "rlinf"
    config_class = RlinfConfig
    setup = ModelSetup(
        requires=(
            Requirement("rlinf", "RLinf with its openpi fork, as RLinf's "
                        "requirements/install.sh does for the openpi model; keep it out of "
                        "an openpi env"),
            Requirement("omegaconf", "pip install omegaconf", pip=True),
        ),
        torch=True,
        python=("3.11",),
        tested="rlinf-openpi 0.1.1, torch 2.7.1, jax[cuda12] 0.5.3, Python 3.11",
        docs="docs/models/rlinf.md",
        # As the verified env was built (RLinf's install.sh, openpi model): the openpi
        # fork and its pins in one resolve, then openpi's transformers patches copied
        # over the stock modules.
        checkout=Checkout(
            url="https://github.com/RLinf/RLinf",
            python="3.11",
            steps=(
                Step("rlinf", ("rlinf-openpi==0.1.1", "torch==2.7.1", "-r",
                               "{src}/requirements/embodied/models/openpi.txt",
                               "tokenizers>=0.21,<0.22", "-e", "{src}")),
                Step("transformers patches", (
                    "{python}", "-c",
                    "import shutil, sysconfig; p = sysconfig.get_paths()['purelib']; "
                    "shutil.copytree(p + '/openpi/models_pytorch/transformers_replace', "
                    "p + '/transformers', dirs_exist_ok=True)"), tool="run"),
            ),
            no_pin="the verified env's RLinf commit was not recorded",
        ),
    )

    def build_backend(self, spec: ModelSpec) -> ModelBackend:
        return RlinfBackend(spec)

    def build_transforms(self, spec: ModelSpec):
        return rename_transforms(spec)
