"""examples/benchmark/hibench_policy.py: the hiBench policy, end to end on hiBench's ``reach`` suite.

The policy is glue outside the ``hivla`` package, so the tests load it from its
file the way hiBench's ``--policy path.py:Class`` does. The model side is a
real ``hivla serve`` app (uvicorn on a free port) whose backend steers the
reach arm toward the goal in ``Observation.extra["goal"]``; the bench side is
hiBench's runner. Skipped without hiBench (it is not on PyPI);
``test_no_hibench.py`` checks that the ``hivla`` package never imports hiBench.
"""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

hibench = pytest.importorskip("hibench")
pytest.importorskip("hirobot")
pytest.importorskip("uvicorn")
pytest.importorskip("httpx")

from hivla.runtimes.base import ModelBackend

POLICY_FILE = Path(__file__).resolve().parents[1] / "examples" / "benchmark" / "hibench_policy.py"


def _load_policy_module():
    name = "_hivla_example_hibench_policy"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, POLICY_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


HiVlaPolicy = _load_policy_module().HiVlaPolicy


class _ReachBackend(ModelBackend):
    """Moves every joint toward ``extra["goal"]``; optionally says done after ``done_after`` calls."""

    def __init__(self, horizon: int = 4, done_after: int = 0) -> None:
        self.horizon, self.done_after, self.calls = horizon, done_after, 0

    def load(self) -> None:
        pass

    def predict(self, inputs):
        self.calls += 1
        q = np.asarray(inputs["joint_pos"], dtype=np.float32)
        goal = np.asarray(inputs["extra"]["goal"], dtype=np.float32)
        steps = np.linspace(0.0, 1.0, self.horizon + 1, dtype=np.float32)[1:, None]
        out = {"joint_targets": q + steps * (goal - q)}
        if self.done_after and self.calls >= self.done_after:
            out["extra"] = {"done": True}
        return out


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def serve():
    """Start a hivla server around a backend; yields ``start(backend, ...) -> endpoint``."""
    import uvicorn

    from hivla.core.policy import VlaPolicy
    from hivla.serving.engine import InferenceEngine
    from hivla.serving.server import UVICORN_WS_KWARGS, create_app

    servers = []

    def start(backend, name: str = "reach-test", api_key=None) -> str:
        engine = InferenceEngine(VlaPolicy(backend, default_mode="position",
                                           metadata={"model": name}))
        engine.start()
        port = _free_port()
        app = create_app(engine, api_key=api_key)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                               log_level="warning", **UVICORN_WS_KWARGS))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started, "uvicorn did not start"
        servers.append((server, thread))
        return f"http://127.0.0.1:{port}"

    yield start
    for server, thread in servers:
        server.should_exit = True
        thread.join(timeout=5)


def _run(policy, **kwargs):
    from hibench.benchmarks.reach import ReachBenchmark
    from hibench.runner import run_benchmark

    return run_benchmark(ReachBenchmark(), policy, **kwargs)


def test_policy_is_a_hibench_policy_named_hivla():
    from hibench import make_benchmark, run_spec
    from hibench.policy import Policy

    assert issubclass(HiVlaPolicy, Policy)
    assert HiVlaPolicy.name == "hivla"
    # The run identity names the policy, not the file it was loaded from.
    spec = run_spec(make_benchmark("reach", trials=1), HiVlaPolicy(model="m", endpoint="http://x:1"))
    assert "hibench_policy.py" not in json.dumps(spec, default=str)


def test_missing_endpoint_is_a_clear_error():
    with pytest.raises(ValueError, match="endpoint"):
        HiVlaPolicy(model="m").setup()
    with pytest.raises(ValueError, match="http"):
        HiVlaPolicy(model="m", endpoint="127.0.0.1:8011").setup()


@pytest.mark.parametrize("scheme", ["http", "ws"])
def test_reach_end_to_end(serve, scheme):
    endpoint = serve(_ReachBackend())
    if scheme == "ws":
        endpoint = endpoint.replace("http://", "ws://")
    policy = HiVlaPolicy(model="reach-test", endpoint=endpoint)
    summary = _run(policy, trials=2)
    records = summary.episodes
    assert len(records) == 6  # 3 tasks x 2 trials
    assert all(r.success and r.ended == "success" for r in records)
    assert all(r.self_success is None for r in records)


def test_no_step_limit_runs_until_done(serve):
    """``max_steps`` None (the evaluator's own budget ends it) is not a crash."""
    from types import SimpleNamespace

    from hibench.benchmarks.reach import ReachRobot

    policy = HiVlaPolicy(model="reach-test", endpoint=serve(_ReachBackend(horizon=2)))
    policy.setup()
    robot = ReachRobot(np.array([0.5, -0.5, 0.2]), "reach")
    episode = SimpleNamespace(max_steps=None, instruction="reach", seed=0)
    try:
        assert policy.rollout(robot, episode) is None
    finally:
        policy.teardown()
    assert policy.last_result.stopped_by == "success" and policy.last_result.steps > 2


def test_model_done_goes_to_self_report(serve):
    # Says done on the first chunk, a 1-step chunk: the arm is still far from the goal.
    policy = HiVlaPolicy(model="reach-test",
                         endpoint=serve(_ReachBackend(horizon=1, done_after=1)))
    summary = _run(policy, trials=1, task_ids=[1])
    (record,) = summary.episodes
    assert record.self_success is True and "model reported done" in record.self_summary
    assert record.success is False  # the claim is not scored
    assert record.steps == 1


def test_endpoint_timeout_wire_are_location_model_is_identity(serve):
    from hibench import SuiteResult, make_benchmark, run_benchmark, run_spec

    bench = make_benchmark("reach", trials=1)
    a_url, b_url = serve(_ReachBackend()), serve(_ReachBackend())
    a = run_benchmark(bench, HiVlaPolicy(model="reach-test", endpoint=a_url), task_ids=[0])
    b = run_benchmark(bench, HiVlaPolicy(model="reach-test", endpoint=b_url.replace("http", "ws"),
                                         wire="json", timeout="30"), task_ids=[1, 2])
    assert a.meta["spec"]["policy_options"] == {"model": "reach-test"}
    assert b.meta["policy_location"]["wire"] == "json"
    merged = SuiteResult.merge([a, b])  # one model behind two servers is one run
    assert merged.num_episodes == 3 and merged.success_rate == 1.0

    assert run_spec(bench, HiVlaPolicy(model="m", endpoint="http://x:1")) == \
        run_spec(bench, HiVlaPolicy(model="m", endpoint="ws://y:2", timeout="5"))
    assert run_spec(bench, HiVlaPolicy(model="m", endpoint="http://x:1")) != \
        run_spec(bench, HiVlaPolicy(model="other", endpoint="http://x:1"))
    assert run_spec(bench, HiVlaPolicy(checkpoint="a.pt", endpoint="http://x:1")) != \
        run_spec(bench, HiVlaPolicy(checkpoint="b.pt", endpoint="http://x:1"))


def test_no_model_option_warns_that_runs_will_pool(serve):
    policy = HiVlaPolicy(endpoint=serve(_ReachBackend()))
    with pytest.warns(UserWarning, match="model=NAME"):
        policy.setup()
    policy.teardown()


def test_model_mismatch_with_metadata_warns_but_runs(serve):
    policy = HiVlaPolicy(model="pi05", endpoint=serve(_ReachBackend(), name="gr00t"))
    with pytest.warns(UserWarning, match="serves 'gr00t'"):
        summary = _run(policy, trials=1, task_ids=[0])
    assert summary.episodes[0].success
    # The server's default name ("vla", no model.name in the config) is not checked.
    policy = HiVlaPolicy(model="pi05", endpoint=serve(_ReachBackend(), name="vla"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _run(policy, trials=1, task_ids=[0])


@pytest.mark.parametrize("key", ["api_key", "api-key", "API_KEY"])
def test_api_key_option_is_refused(key):
    with pytest.raises(ValueError, match="HIVLA_API_KEY"):
        HiVlaPolicy(model="m", endpoint="http://x:1", **{key: "secret"})


def test_api_key_comes_from_the_environment_and_is_not_recorded(serve, monkeypatch, tmp_path):
    endpoint = serve(_ReachBackend(), api_key="s3cret-key")
    monkeypatch.delenv("HIVLA_API_KEY", raising=False)
    policy = HiVlaPolicy(model="reach-test", endpoint=endpoint)
    with pytest.raises(Exception, match="401"):  # the server wants the key
        _run(policy, trials=1, task_ids=[0])

    monkeypatch.setenv("HIVLA_API_KEY", "s3cret-key")
    policy = HiVlaPolicy(model="reach-test", endpoint=endpoint)
    summary = _run(policy, trials=1, task_ids=[0])
    assert summary.episodes[0].success
    assert "s3cret-key" not in json.dumps([policy.identity_options, policy.location])
    out = tmp_path / "result.json"
    out.write_text(json.dumps(summary.to_dict(), default=str))
    assert "s3cret-key" not in out.read_text()
