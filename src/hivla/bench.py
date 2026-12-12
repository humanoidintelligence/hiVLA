"""A hiBench policy that evaluates a model served by hiVLA.

The model runs in its own environment behind ``hivla serve``; the benchmark
runs in the benchmark's environment, which needs only ``hivla[client]`` (no
torch, no model code) next to hiBench and hiRobot::

    # model environment
    hivla serve --config <model> --port 8011
    # benchmark environment
    hibench run libero --policy hivla -p model=openpi-pi05-libero -p endpoint=http://127.0.0.1:8011

The policy is registered under ``hibench.policies`` as ``hivla``. Each episode
is one :func:`hivla.robot.run_episode` on hiBench's evaluator: it connects and
resets the robot (the evaluator forces the episode's seed), resets the model's
session, then runs chunk after chunk until the evaluator reports ``done``.
Scoring is hiBench's alone; a model that says it finished (``extra["done"]``
on a chunk) only shows up in the returned :class:`~hibench.types.SelfReport`.

Options (``-p key=value``, strings from the command line). hiBench pools runs
whose identity options are equal and leaves the location options out of that
identity (:attr:`hibench.policy.Policy.location_options`); both are written to
the result file.

Identity, which model is evaluated and how:

* ``model``: the model's name, e.g. the config's ``model.name``. Recommended:
  it is what tells two models apart. With only ``endpoint`` given, results of
  different models served on the same or different ports pool into one run.
  On the first episode it is compared with the ``model`` the server reports in
  ``/metadata``, and a mismatch warns (the server's default name ``vla`` is not
  checked).
* ``checkpoint``: the checkpoint path or hash, instead of or next to ``model``.
* ``n_action_steps``: steps executed per chunk before asking again
  (default: the server's ``n_action_steps``, else the whole chunk).

Location, where the server is, not part of the identity:

* ``endpoint`` (required): ``http(s)://`` uses :class:`~hivla.client.VlaClient`,
  ``ws(s)://`` :class:`~hivla.client.VlaWsClient`.
* ``timeout``: seconds per request (default 10).
* ``wire``: ``json`` or ``msgpack`` (default: the client's).

The server's ``server.api_key`` comes from the ``HIVLA_API_KEY`` environment
variable only. hiBench writes every option into the result file, so ``-p
api_key=...`` is refused.

One policy talks to one server. A stateful model serves one session at a time,
so parallel ``hibench run`` processes each get their own server and endpoint.

``import hivla`` does not import this module; hiBench loads it through the
entry point, so it imports hibench at the top.
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Optional

from hibench.policy import Policy
from hibench.types import Episode, SelfReport

__all__ = ["API_KEY_ENV", "HiVlaPolicy", "make_client"]

#: Environment variable the policy reads the server's ``api_key`` from.
API_KEY_ENV = "HIVLA_API_KEY"

#: ``ModelSpec.name`` when a config sets none; says nothing about the model.
_UNNAMED = "vla"


def make_client(endpoint: str, *, wire: Optional[str] = None, timeout: Optional[float] = None,
                api_key: Optional[str] = None) -> Any:
    """The hiVLA client for ``endpoint``: HTTP for ``http(s)://``, WebSocket for ``ws(s)://``."""
    from hivla.client import VlaClient, VlaWsClient

    kwargs: dict = {"api_key": api_key}
    if wire:
        kwargs["wire"] = wire
    if timeout is not None:
        kwargs["timeout"] = float(timeout)
    if endpoint.startswith(("ws://", "wss://")):
        return VlaWsClient(endpoint, **kwargs)
    if endpoint.startswith(("http://", "https://")):
        return VlaClient(endpoint, **kwargs)
    raise ValueError(f"endpoint must start with http(s):// or ws(s)://, got {endpoint!r}")


class HiVlaPolicy(Policy):
    """Drives hiBench's evaluator with a model served by ``hivla serve``."""

    location_options = ("endpoint", "timeout", "wire")

    def __init__(self, act: Any = None, **options: Any) -> None:
        secret = [k for k in options if k.replace("-", "_").lower() == "api_key"]
        if secret:
            raise ValueError(f"do not pass the API key as -p {secret[0]}=...: hiBench writes "
                             f"policy options into the result file. Set {API_KEY_ENV} instead.")
        super().__init__(act, **options)
        self.client: Any = None
        #: The last episode's :class:`hivla.robot.EpisodeResult`.
        self.last_result: Any = None
        self._checked_model = False

    def setup(self) -> None:
        endpoint = self.options.get("endpoint")
        if not endpoint:
            raise ValueError("the hivla policy needs the model server's address: "
                             "-p endpoint=http://HOST:PORT (start it with `hivla serve`)")
        if not (self.options.get("model") or self.options.get("checkpoint")):
            warnings.warn("the hivla policy was given no -p model=NAME (or checkpoint=): "
                          "runs of different models behind any endpoint pool into one result",
                          stacklevel=2)
        timeout = self.options.get("timeout")
        self.client = make_client(str(endpoint), wire=self.options.get("wire") or None,
                                  timeout=float(timeout) if timeout not in (None, "") else None,
                                  api_key=os.environ.get(API_KEY_ENV) or None)

    def rollout(self, robot: Any, episode: Episode) -> Optional[SelfReport]:
        from hivla.robot import run_episode

        if self.client is None:
            self.setup()
        steps = self.options.get("n_action_steps")
        result = run_episode(robot, self.client, episode.max_steps,
                             instruction=episode.instruction,
                             n_action_steps=int(steps) if steps not in (None, "") else None,
                             reset_robot=True, connect=True)
        self.last_result = result
        self._check_model(result.metadata)
        if result.model_done:
            return SelfReport(success=True,
                              summary=f"model reported done after {result.steps} steps "
                                      f"({result.chunks} chunks)")
        return None

    def _check_model(self, metadata: dict) -> None:
        """Warn once if ``-p model=`` differs from the name the server reports."""
        if self._checked_model:
            return
        self._checked_model = True
        wanted, served = self.options.get("model"), metadata.get("model")
        if wanted and served and served != _UNNAMED and str(wanted) != str(served):
            warnings.warn(f"-p model={wanted} but the server at {self.options.get('endpoint')} "
                          f"serves {served!r}", stacklevel=3)

    def teardown(self) -> None:
        client, self.client = self.client, None
        close = getattr(client, "close", None)
        if close is not None:
            close()
