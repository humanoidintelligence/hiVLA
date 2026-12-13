"""The router in front of real ``hivla serve`` backends (uvicorn on free ports).

Covers what the fake-client tests in ``test_router.py`` cannot: a stateful
model's episode through ``hivla.client`` over HTTP and ``/ws``, the ``/ws``
relay (handshake, text and binary frames, auth), and a backend that reports a
session conflict.
"""

from __future__ import annotations

import socket
import threading
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
pytest.importorskip("httpx")
pytest.importorskip("websockets")
pytest.importorskip("msgpack")

from hivla.runtimes.base import ModelBackend  # noqa: E402

T, DOF = 4, 3


class Counting(ModelBackend):
    """A stateful model: every chunk is filled with how many observations it has seen.

    ``tag`` lets a test tell backends apart by their chunks.
    """

    stateful = True
    observe_mode = "every_step"

    dof = DOF

    def __init__(self, tag: int = 0) -> None:
        self.tag, self.seen = tag, 0
        self.observed = 0

    def load(self) -> None:
        pass

    def reset(self) -> None:
        self.seen = 0

    def observe(self, inputs) -> None:
        self.seen += 1
        self.observed += 1

    def predict(self, inputs):
        self.seen += 1
        out = np.full((T, self.dof), self.seen, np.float32)
        out[:, -1] = self.tag
        return {"joint_targets": out}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run(app) -> tuple:
    import uvicorn

    from hivla.serving.server import UVICORN_WS_KWARGS

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                           log_level="warning", **UVICORN_WS_KWARGS))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(400):
        if server.started or not thread.is_alive():
            break
        time.sleep(0.05)
    assert server.started, "uvicorn did not start"
    return server, thread, f"http://127.0.0.1:{port}"


@pytest.fixture
def stack():
    """``start(n, api_key=None) -> (router_url, backends)``: n stateful backends + a router."""
    from hivla.core.policy import VlaPolicy
    from hivla.serving.engine import InferenceEngine
    from hivla.serving.router import create_router_app
    from hivla.serving.server import create_app

    running = []

    def start(n: int, api_key=None, make_backend=Counting):
        backends, urls = [], []
        for i in range(n):
            backend = make_backend(tag=i)
            engine = InferenceEngine(VlaPolicy(backend, action_horizon=T,
                                               default_mode="position",
                                               metadata={"model": "counting"}))
            engine.start()
            server, thread, url = _run(create_app(engine, api_key=api_key))
            running.append((server, thread))
            backends.append(backend)
            urls.append(url)
        server, thread, router_url = _run(create_router_app(urls, api_key=api_key,
                                                            startup_timeout=10))
        running.append((server, thread))
        return router_url, backends

    yield start
    for server, thread in reversed(running):
        server.should_exit = True
        thread.join(timeout=5)


def _obs() -> dict:
    return {"joint_pos": np.zeros(DOF, np.float32)}


@pytest.mark.parametrize("wire", ["json", "msgpack"])
@pytest.mark.parametrize("scheme", ["http", "ws"])
def test_stateful_episodes_through_the_router(stack, scheme, wire):
    from hivla.client import VlaClient, VlaWsClient

    url, _ = stack(3)
    make = VlaWsClient if scheme == "ws" else VlaClient
    clients = [make(url, wire=wire) for _ in range(6)]
    try:
        tags = set()
        for client in clients:
            meta = client.reset()
            assert meta["stateful"] is True and meta["model"] == "counting"
            first = client.act(_obs())["joint_targets"]
            client.observe(_obs())
            second = client.act(_obs())["joint_targets"]
            # Same backend all episode: the count goes 1, (observe) 2, 3, and the tag holds.
            assert first[0, 0] == 1 and second[0, 0] == 3
            assert first[0, -1] == second[0, -1]
            tags.add(int(first[0, -1]))
        if scheme == "ws":
            assert tags == {0, 1, 2}        # fewest-open: 6 connections over 3 backends
    finally:
        for client in clients:
            client.close()


@pytest.mark.parametrize("n", [2, 4])
def test_n_interleaved_episodes_on_n_backends(stack, n):
    # Random session ids, as many episodes as backends, run step by step in
    # turn: every episode gets its own backend, so none sees another's steps.
    from hivla.client import VlaClient

    url, _ = stack(n)
    clients = [VlaClient(url) for _ in range(n)]
    try:
        for client in clients:
            client.reset()
        for step in range(1, 4):
            tags = set()
            for client in clients:
                chunk = client.act(_obs())["joint_targets"]
                assert chunk[0, 0] == step
                tags.add(int(chunk[0, -1]))
            assert tags == set(range(n))
    finally:
        for client in clients:
            client.close()


def test_extra_session_takes_over_the_idlest_backend(stack):
    import httpx

    from hivla.client import VlaClient

    url, _ = stack(2)
    a, b, c = VlaClient(url), VlaClient(url), VlaClient(url)
    try:
        a.reset()
        b.reset()
        b.act(_obs())                       # a is now the least recently active
        c.reset()                           # takes a's backend over
        assert c.act(_obs())["joint_targets"][0, 0] == 1
        assert b.act(_obs())["joint_targets"][0, 0] == 2   # b undisturbed
        with pytest.raises(httpx.HTTPStatusError) as err:
            a.act(_obs())                   # evicted: hash fallback, backend says 409
        assert err.value.response.status_code == 409
        a.reset()                           # a starts over, taking over the idlest again
        assert a.act(_obs())["joint_targets"][0, 0] == 1
    finally:
        for client in (a, b, c):
            client.close()


def test_ws_relays_text_and_binary_frames(stack):
    import json

    from websockets.sync.client import connect

    from hivla.protocol import encode_observation, pack, unpack

    url, _ = stack(1)
    with connect(url.replace("http", "ws") + "/ws", compression=None) as ws:
        hello = json.loads(ws.recv(timeout=5))
        assert hello["type"] == "metadata" and hello["metadata"]["model"] == "counting"
        ws.send(json.dumps({"type": "reset"}))
        assert json.loads(ws.recv(timeout=5)) == {"type": "reset"}
        ws.send(pack({"type": "act", "observation": encode_observation(_obs(), binary=True)}))
        reply = ws.recv(timeout=5)
        assert isinstance(reply, bytes) and unpack(reply)["type"] == "action"
        ws.send("not json")
        assert json.loads(ws.recv(timeout=5))["type"] == "error"   # connection stays up


def test_ws_needs_the_api_key(stack):
    from websockets.sync.client import connect

    from hivla.client import VlaWsClient

    url, _ = stack(1, api_key="k")
    with pytest.raises(Exception):
        with connect(url.replace("http", "ws") + "/ws", compression=None) as ws:
            ws.recv(timeout=5)
    client = VlaWsClient(url, api_key="k")
    try:
        client.reset()
        assert client.act(_obs())["joint_targets"][0, 0] == 1
    finally:
        client.close()


def test_http_routes_need_the_api_key(stack):
    import httpx

    from hivla.client import VlaClient

    url, _ = stack(2, api_key="k")
    assert httpx.post(f"{url}/reset").status_code == 401
    client = VlaClient(url, api_key="k")
    try:
        client.reset()
        assert client.act(_obs())["joint_targets"][0, 0] == 1
    finally:
        client.close()


class _Ur5eCounting(Counting):
    """``Counting`` sized for hiRobot's toy ``ur5e_dual`` (12 joints)."""

    dof = 12


@pytest.mark.parametrize("scheme", ["http", "ws"])
def test_run_episode_through_the_router(stack, scheme):
    # hivla.client + hivla.robot.run_episode on a toy robot, through the router:
    # every step's observe and every act reach the episode's one backend.
    hirobot = pytest.importorskip("hirobot")

    from hivla.client import VlaClient, VlaWsClient
    from hivla.robot import run_episode

    url, backends = stack(2, make_backend=_Ur5eCounting)
    make = VlaWsClient if scheme == "ws" else VlaClient
    for _ in range(3):
        client = make(url)
        try:
            result = run_episode(hirobot.make_robot("ur5e_dual"), client, 10, instruction="go")
        finally:
            client.close()
        # 10 steps in chunks of T=4: 3 acts, observes for steps 2-4, 6-8, 10.
        assert (result.steps, result.chunks, result.observes) == (10, 3, 7)
        assert result.metadata["stateful"] is True
    assert sum(b.observed for b in backends) == 21
    # Each episode's state stayed on one backend: its count only reset at /reset.
    assert all(b.seen in (0, 10) for b in backends)
