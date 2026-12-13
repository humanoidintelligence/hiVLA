"""The MCP server (``hivla.serving.mcp``) and ``hivla mcp``: tools, conventions, transports."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import socket
import sys
import threading
import time

import numpy as np
import pytest

from hivla import build_engine
from hivla.cli import main
from hivla.core.policy import VlaPolicy
from hivla.runtimes.base import ModelBackend
from hivla.serving.engine import InferenceEngine
from hivla.serving.mcp import ERROR_CODES, ModelTools, ToolError, decode_observation
from conftest import example

HORIZON, DOF = 16, 7  # 112 elements: joint_targets goes through a resource
JOINTS = [f"j{i}" for i in range(DOF)]
CONFIG = {"model": {"name": "echo", "backend": "echo", "action_horizon": HORIZON,
                    "n_action_steps": 8},
          "policy": {"action_dim": DOF, "control_mode": "position", "cameras": ["head"],
                     "joint_names": JOINTS}}


class Echoing(ModelBackend):
    """Each chunk row is the joint_pos it got, plus a small gripper chunk."""

    def load(self) -> None:
        pass

    def predict(self, inputs):
        row = np.asarray(inputs["joint_pos"], np.float32)
        return {"joint_targets": np.tile(row, (HORIZON, 1)),
                "gripper": {"eef": np.linspace(0, 1, HORIZON, dtype=np.float32)}}


class Stateful(Echoing):
    stateful = True


def _tools(backend=None, keep=8) -> ModelTools:
    if backend is None:
        engine = build_engine(CONFIG)
    else:
        engine = InferenceEngine(VlaPolicy(backend, action_horizon=HORIZON,
                                           metadata={"model": "fake", "joint_names": JOINTS}))
    engine.start()
    return ModelTools(engine, keep=keep, owns=True)


def _npy(arr) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(arr), allow_pickle=False)
    return buf.getvalue()


def _png(arr) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _arrays_in(value, path="", limit=64):
    """Paths of lists longer than ``limit`` in ``value``: no big arrays in structuredContent."""
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in _arrays_in(v, f"{path}.{k}", limit)]
    if isinstance(value, list):
        here = [path] if len(value) > limit and not all(isinstance(v, dict) for v in value) else []
        return here + [p for i, v in enumerate(value) for p in _arrays_in(v, f"{path}[{i}]", limit)]
    return []


# ------------------------------------------------------------- the tool layer

def test_joint_maps_follow_the_models_joint_names():
    shuffled = {n: float(i) for i, n in reversed(list(enumerate(JOINTS)))}
    obs = decode_observation({"joint_pos": shuffled, "joint_vel": list(range(DOF))}, JOINTS)
    assert obs["joint_pos"].tolist() == list(range(DOF))
    assert obs["joint_vel"].tolist() == list(range(DOF))
    with pytest.raises(ToolError, match="missing"):
        decode_observation({"joint_pos": {"j0": 1.0}}, JOINTS)
    with pytest.raises(ToolError, match="unknown"):
        decode_observation({"joint_pos": {**shuffled, "x": 1.0}}, JOINTS)
    with pytest.raises(ToolError, match="no joint_names") as err:
        decode_observation({"joint_pos": shuffled}, None)
    assert err.value.code == "INVALID_INPUT"


def test_arrays_as_lists_npy_paths_and_data_uris(tmp_path):
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    path = tmp_path / "a.npy"
    np.save(path, arr)
    uri = "data:application/x-npy;base64," + base64.b64encode(_npy(arr)).decode()
    for given in (arr.tolist(), str(path), uri):
        got = decode_observation({"base_position": given})["base_position"]
        assert np.array_equal(got, arr)
    pickled = io.BytesIO()
    np.save(pickled, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    bad = "data:application/x-npy;base64," + base64.b64encode(pickled.getvalue()).decode()
    for wrong in ("relative.npy", str(tmp_path / "none.npy"), bad, [1.0, float("nan")], ["a"]):
        with pytest.raises(ToolError):
            decode_observation({"joint_pos": wrong})


def test_images_from_base64_data_uri_and_path(tmp_path):
    pytest.importorskip("PIL")
    img = np.zeros((4, 5, 3), np.uint8)
    img[1, 2] = (10, 20, 30)
    png = _png(img)
    path = tmp_path / "head.png"
    path.write_bytes(png)
    grey = _png(np.full((4, 5), 7, np.uint8))
    for given in (base64.b64encode(png).decode(), "data:image/png;base64," + base64.b64encode(png).decode(),
                  str(path)):
        got = decode_observation({"images": {"head": given}})["images"]["head"]
        assert got.dtype == np.uint8 and np.array_equal(got, img)
    got = decode_observation({"images": {"head": base64.b64encode(grey).decode()}})["images"]["head"]
    assert got.shape == (4, 5, 3) and (got == 7).all()
    for wrong in ("not base64!", base64.b64encode(b"text").decode(), str(tmp_path / "x.png")):
        with pytest.raises(ToolError):
            decode_observation({"images": {"head": wrong}})


def test_observation_fields_pass_through():
    obs = decode_observation({"instruction": "pick", "gripper": {"eef": 0.5},
                              "ee_poses": {"eef": [0, 0, 0, 0, 0, 0, 1]}, "extra": {"k": 1},
                              "images": {}, "stamps": {"head": {"t": 1.5, "seq": 2}}})
    assert obs["instruction"] == "pick" and obs["gripper"] == {"eef": 0.5}
    assert obs["ee_poses"]["eef"].shape == (7,) and obs["extra"] == {"k": 1}
    with pytest.raises(ToolError, match="unknown field"):
        decode_observation({"depth": {}})


def test_chunk_arrays_inline_or_as_resources_and_expire():
    with _tools(Echoing(), keep=2) as tools:
        res = tools.call("predict_actions", {"observation": {"joint_pos": list(range(DOF))}})
        data = res.data
        assert (data["mode"], data["horizon"], data["n_action_steps"]) == ("position", HORIZON, HORIZON)
        ref = data["chunk"]["joint_targets"]
        assert ref == {"uri": "hivla://fake/chunk/joint_targets/1", "dtype": "float32",
                       "shape": [HORIZON, DOF]}
        assert len(data["chunk"]["gripper"]["eef"]) == HORIZON  # 16 <= 64: inline
        (arr,) = res.arrays
        got = np.load(io.BytesIO(tools.read_array(ref["uri"]).content), allow_pickle=False)
        assert np.array_equal(got, np.tile(np.arange(DOF, dtype=np.float32), (HORIZON, 1)))
        for _ in range(2):
            tools.call("predict_actions", {"observation": {"joint_pos": [0] * DOF}})
        assert [a.uri.rsplit("/", 1)[1] for a in tools.list_arrays()] == ["2", "3"]
        with pytest.raises(ToolError, match="no resource"):
            tools.read_array(ref["uri"])


def test_argument_checks_and_error_codes():
    with _tools(Stateful()) as tools:
        assert tools.specs[1].read_only is False and tools.specs[1].idempotent is False
        with pytest.raises(ToolError, match="unknown tool") as err:
            tools.call("nope")
        assert err.value.code == "INVALID_INPUT"
        with pytest.raises(ToolError, match="missing"):
            tools.call("predict_actions", {})
        with pytest.raises(ToolError, match="must be object"):
            tools.call("predict_actions", {"observation": [1]})
        with pytest.raises(ToolError, match="reset_session") as err:
            tools.call("predict_actions", {"observation": {"joint_pos": [0] * DOF}})
        assert err.value.code == "INVALID_INPUT"
        assert tools.call("reset_session").data == {"reset": True, "stateful": True}
        tools.call("predict_actions", {"observation": {"joint_pos": [0] * DOF}})
        tools.model.reset("someone-else")
        with pytest.raises(ToolError) as err:
            tools.call("predict_actions", {"observation": {"joint_pos": [0] * DOF}})
        assert err.value.code == "BUSY"
        # The model rejecting the observation: this backend needs joint_pos (KeyError).
        tools.call("reset_session")
        with pytest.raises(ToolError) as err:
            tools.call("predict_actions", {"observation": {}})
        assert err.value.code == "INVALID_INPUT"
    with pytest.raises(ToolError) as err:
        tools.call("describe_model")
    assert err.value.code == "BACKEND_UNAVAILABLE"


# ----------------------------------------------------------------- MCP server

def _call_all():
    return {"describe_model": {}, "reset_session": {},
            "predict_actions": {"observation": {"joint_pos": dict(zip(JOINTS, range(DOF))),
                                                "instruction": "pick"}}}


def test_results_follow_the_hi_mcp_conventions():
    """Every tool: the shared result shape, error codes, no big arrays, all four hints."""
    pytest.importorskip("mcp")
    import anyio
    from mcp import Client

    from hivla.serving.mcp import build_server

    async def go():
        with _tools() as tools:
            server = build_server(tools)
            assert server.name == "hivla-echo"
            async with Client(server) as client:
                listed = (await client.list_tools()).tools
                assert [t.name for t in listed] == ["describe_model", "predict_actions",
                                                     "reset_session"]
                for tool in listed:
                    a = tool.annotations
                    hints = (a.read_only_hint, a.destructive_hint, a.idempotent_hint,
                             a.open_world_hint)
                    assert None not in hints, tool.name
                    ro = tool.name != "reset_session"  # the echo model is stateless
                    assert hints == (ro, False, True, False), tool.name
                    assert tool.meta["category"] == "policy"
                    assert tool.description.startswith("[policy] ")
                    assert tool.output_schema["required"] == ["ok", "code", "message", "data",
                                                              "frames"]
                calls = list(_call_all().items()) + [
                    ("predict_actions", {"observation": {"joint_pos": "bad"}}),
                    ("predict_actions", {"nope": 1}), ("nope", {})]
                # The client checks each successful result against its outputSchema.
                results = [(name, await client.call_tool(name, args)) for name, args in calls]
                for name, res in results:
                    env = res.structured_content
                    assert set(env) == {"ok", "code", "message", "data", "frames"}, name
                    assert env["ok"] is (not res.is_error) is (env["code"] == "OK"), name
                    assert re.fullmatch(r"[A-Z][A-Z0-9_]*", env["code"]), name
                    assert env["code"] == "OK" or env["code"] in ERROR_CODES, name
                    head = res.content[0].text.split("\n")[0]
                    assert head == (f"{name}: ok" if env["ok"]
                                    else f"{name} failed: {env['code']}: {env['message']}")
                    if env["ok"] and env["data"]:
                        assert json.loads(res.content[0].text.split("\n", 1)[1]) == env["data"]
                    assert not _arrays_in(env), (name, _arrays_in(env))
                assert [r.structured_content["code"] for _, r in results[3:]] == ["INVALID_INPUT"] * 3
                meta = results[0][1].structured_content["data"]
                assert (meta["action_horizon"], meta["joint_names"], meta["stateful"]) == (
                    HORIZON, JOINTS, False)

    anyio.run(go)


def test_stateful_hints_and_reset_error_over_mcp():
    pytest.importorskip("mcp")
    import anyio
    from mcp import Client

    from hivla.serving.mcp import build_server

    async def go():
        with _tools(Stateful()) as tools:
            async with Client(build_server(tools, name="hivla-test")) as client:
                tool = {t.name: t for t in (await client.list_tools()).tools}["predict_actions"]
                assert (tool.annotations.read_only_hint, tool.annotations.idempotent_hint) == (
                    False, False)
                args = {"observation": {"joint_pos": [0.0] * DOF}}
                res = await client.call_tool("predict_actions", args)
                assert res.is_error and res.structured_content["code"] == "INVALID_INPUT"
                assert "call reset_session" in res.structured_content["message"]
                assert not (await client.call_tool("reset_session", {})).is_error
                assert not (await client.call_tool("predict_actions", args)).is_error

    anyio.run(go)


def test_resource_round_trip_and_expired_uri():
    pytest.importorskip("mcp")
    import anyio
    from mcp import Client, MCPError

    from hivla.serving.mcp import RESOURCE_NOT_FOUND, build_server

    async def go():
        with _tools(Echoing(), keep=1) as tools:
            async with Client(build_server(tools)) as client:
                obs = {"observation": {"joint_pos": list(range(DOF))}}
                res = await client.call_tool("predict_actions", obs)
                assert [b.type for b in res.content] == ["text", "resource_link"]
                link = res.content[1]
                ref = res.structured_content["data"]["chunk"]["joint_targets"]
                assert str(link.uri) == ref["uri"] and link.mime_type == "application/x-npy"
                assert (link.meta["dtype"], link.meta["shape"]) == ("float32", [HORIZON, DOF])
                assert "blob" not in json.dumps(res.structured_content)
                listed = (await client.list_resources()).resources
                assert [str(r.uri) for r in listed] == [ref["uri"]]
                (blob,) = (await client.read_resource(link.uri)).contents
                got = np.load(io.BytesIO(base64.b64decode(blob.blob)), allow_pickle=False)
                chunk = tools.model.infer({"joint_pos": np.arange(DOF, dtype=np.float32)})
                assert np.array_equal(got, chunk["joint_targets"])
                await client.call_tool("predict_actions", obs)  # keep=1: the first expires
                with pytest.raises(MCPError, match="no resource") as err:
                    await client.read_resource(link.uri)
                assert err.value.error.code == RESOURCE_NOT_FOUND

    anyio.run(go)


# --------------------------------------------------- --endpoint and transports

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def served():
    """A real ``hivla serve`` app (create_app) on the echo backend, with an API key."""
    pytest.importorskip("httpx")
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")

    from hivla.serving.server import create_app

    engine = build_engine(CONFIG)
    engine.start()
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(engine, api_key="k"), host="127.0.0.1",
                                           port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    assert server.started
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)
    engine.stop()


def test_endpoint_mode_against_a_real_server(served):
    pytest.importorskip("PIL")
    img = base64.b64encode(_png(np.zeros((8, 8, 3), np.uint8))).decode()
    with ModelTools.from_endpoint(served, api_key="k", keep=2) as tools:
        assert tools.model_name == "echo"
        meta = tools.call("describe_model").data
        assert (meta["model"], meta["n_action_steps"], meta["joint_names"]) == ("echo", 8, JOINTS)
        assert tools.call("reset_session").data == {"reset": True, "stateful": False}
        res = tools.call("predict_actions", {"observation": {
            "joint_pos": dict(zip(JOINTS, range(DOF))), "images": {"head": img},
            "instruction": "pick"}})
        assert (res.data["horizon"], res.data["n_action_steps"]) == (HORIZON, 8)
        got = np.load(io.BytesIO(tools.read_array(res.data["chunk"]["joint_targets"]["uri"]).content))
        assert got.shape == (HORIZON, DOF) and not got.any()
    with ModelTools.from_endpoint(served, api_key="wrong") as tools, \
            pytest.raises(ToolError) as err:
        tools.call("predict_actions", {"observation": {"joint_pos": [0] * DOF}})
    assert err.value.code == "INTERNAL" and "401" in str(err.value)


def test_endpoint_down_and_http_errors_map_to_codes():
    httpx = pytest.importorskip("httpx")
    from hivla.core.policy import ChunkError
    from hivla.serving.engine import SessionError
    from hivla.serving.mcp import error_code

    with ModelTools.from_endpoint(f"http://127.0.0.1:{_free_port()}", timeout=2) as tools:
        with pytest.raises(ToolError) as err:
            tools.call("describe_model")
        assert err.value.code == "BACKEND_UNAVAILABLE"

    def status(code, detail="x"):
        req = httpx.Request("POST", "http://h/act")
        resp = httpx.Response(code, json={"detail": detail}, request=req)
        return httpx.HTTPStatusError("e", request=req, response=resp)

    def coded(code, name="MODEL_OUTPUT_INVALID"):
        req = httpx.Request("POST", "http://h/act")
        resp = httpx.Response(code, json={"detail": {"code": name, "message": "bad chunk"}},
                              request=req)
        return httpx.HTTPStatusError("e", request=req, response=resp)

    def routed(code):
        req = httpx.Request("POST", "http://h/act")
        inner = json.dumps({"detail": {"code": "MODEL_OUTPUT_INVALID", "message": "bad chunk"}})
        resp = httpx.Response(code, json={"detail": inner}, request=req)
        return httpx.HTTPStatusError("e", request=req, response=resp)

    cases = {status(400): "INVALID_INPUT", status(422): "INVALID_INPUT",
             status(409, "the model is stateful: call reset before the first request"): "INVALID_INPUT",
             status(409, "another session holds it"): "BUSY",
             status(502): "BACKEND_UNAVAILABLE", status(503): "BACKEND_UNAVAILABLE",
             status(500): "BACKEND_UNAVAILABLE", status(507): "BACKEND_UNAVAILABLE",
             status(504): "TIMEOUT", status(401): "INTERNAL", status(403): "INTERNAL",
             status(404): "INTERNAL", status(413): "INVALID_INPUT", httpx.ReadTimeout("slow"): "TIMEOUT",
             httpx.ConnectError("refused"): "BACKEND_UNAVAILABLE",
             SessionError("another session holds it"): "BUSY",
             ValueError("bad shape"): "INVALID_INPUT", RuntimeError("boom"): "INTERNAL",
             ChunkError("chunk joint_targets has 1 non-finite value(s)"): "MODEL_OUTPUT_INVALID",
             # hivla serve's coded 500, directly and relayed by hivla route
             coded(500): "MODEL_OUTPUT_INVALID", routed(500): "MODEL_OUTPUT_INVALID",
             # a code hiVLA does not know is not trusted
             coded(500, "SOMETHING_ELSE"): "BACKEND_UNAVAILABLE"}
    for exc, code in cases.items():
        assert error_code(exc)[0] == code, exc
    for auth in (401, 403):
        assert "--api-key" in error_code(status(auth))[1]


def test_round_trip_over_stdio(tmp_path):
    pytest.importorskip("mcp")
    import anyio
    from mcp import Client, StdioServerParameters

    cfg = tmp_path / "echo.yaml"
    cfg.write_text(f"model: {{name: echo, backend: echo, action_horizon: {HORIZON}}}\n"
                   f"policy: {{action_dim: {DOF}}}\n")
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    path = os.pathsep.join(p for p in (src, os.environ.get("PYTHONPATH")) if p)

    async def go():
        params = StdioServerParameters(command=sys.executable,
                                       args=["-m", "hivla.cli", "mcp", "--config", str(cfg)],
                                       env={"PYTHONPATH": path})
        with anyio.fail_after(60):
            async with Client(params) as client:
                assert len((await client.list_tools()).tools) == 3
                res = await client.call_tool("predict_actions",
                                             {"observation": {"joint_pos": [0.0] * DOF}})
                ref = res.structured_content["data"]["chunk"]["joint_targets"]
                (blob,) = (await client.read_resource(ref["uri"])).contents
                got = np.load(io.BytesIO(base64.b64decode(blob.blob)), allow_pickle=False)
                assert got.shape == (HORIZON, DOF)

    anyio.run(go)


@pytest.mark.parametrize("version", [(3, 11, 0), (3, 9, 18)])
def test_cli_without_mcp_installed(monkeypatch, capsys, version):
    import importlib.util
    import types

    from hivla import cli

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "mcp" else real(name, *a))
    monkeypatch.setattr(cli, "sys", types.SimpleNamespace(version_info=version,
                                                          stderr=sys.stderr))
    assert main(["mcp", "--config", example("echo.yaml")]) == 1
    err = capsys.readouterr().err
    if version >= (3, 10):
        assert "pip install 'hivla[mcp]'" in err
    else:
        assert "Python 3.10 or newer" in err and "pip install" not in err


def test_cli_needs_config_or_endpoint(capsys):
    with pytest.raises(SystemExit):
        main(["mcp"])
    with pytest.raises(SystemExit):
        main(["mcp", "--config", example("echo.yaml"), "--endpoint", "http://x"])


def test_serve_mcp_checks_arguments():
    from hivla.serving.mcp import serve_mcp

    with pytest.raises(ValueError, match="exactly one"):
        serve_mcp()
    with pytest.raises(ValueError, match="transport"):
        serve_mcp(config=CONFIG, transport="sse")
    with pytest.raises(ValueError, match="keep"):
        serve_mcp(config=CONFIG, keep=0)


def test_import_does_not_load_mcp_pillow_or_httpx():
    import subprocess

    code = ("import sys, hivla.cli, hivla.serving.mcp; "
            "bad = [m for m in ('mcp', 'mcp_types', 'PIL', 'anyio', 'httpx') if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.returncode == 0, out.stdout + out.stderr


# ------------------------------------------------------------- review fixes

class Parts(ModelBackend):
    """A chunk with two parts in different modes, plus a free-form extra."""

    def load(self) -> None:
        pass

    def predict(self, inputs):
        return {"parts": {
            "arm": {"mode": "position", "joint_targets": np.zeros((HORIZON, DOF), np.float32)},
            "base": {"mode": "base_velocity", "base_velocity": np.zeros((HORIZON, 3), np.float32)}},
            "extra": {"note": object(), "labels": ["x"] * 100, "codes": np.array(["a"] * 100)}}


def test_parts_chunk_with_mixed_modes_over_mcp():
    pytest.importorskip("mcp")
    import anyio
    from mcp import Client

    from hivla.serving.mcp import build_server

    async def go():
        with _tools(Parts()) as tools:
            async with Client(build_server(tools)) as client:
                res = await client.call_tool("predict_actions", {"observation": {}})
                assert not res.is_error, res.content[0].text
                data = res.structured_content["data"]
                assert (data["mode"], data["horizon"]) == (None, HORIZON)
                parts = data["chunk"]["parts"]
                assert parts["arm"]["mode"] == "position"
                assert parts["arm"]["joint_targets"]["shape"] == [HORIZON, DOF]
                assert len(parts["base"]["base_velocity"]) == HORIZON  # 48 elements: inline
                extra = data["chunk"]["extra"]
                assert isinstance(extra["note"], str)  # not JSON: written as text
                assert extra["labels"] == {"uri": "hivla://fake/chunk/extra.labels/1",
                                           "mimeType": "application/json", "length": 100}
                assert extra["codes"]["mimeType"] == "application/json"
                assert extra["codes"]["length"] == 100
                links = {str(b.uri): b for b in res.content if b.type == "resource_link"}
                assert links[extra["labels"]["uri"]].mime_type == "application/json"
                (text,) = (await client.read_resource(extra["labels"]["uri"])).contents
                assert text.mime_type == "application/json" and json.loads(text.text) == ["x"] * 100
                assert text.meta["length"] == 100 and text.meta["field"] == "extra.labels"
                assert not _arrays_in(res.structured_content)

    anyio.run(go)


def test_a_result_that_cannot_be_encoded_is_an_internal_error(monkeypatch):
    pytest.importorskip("mcp")
    import anyio
    from mcp import Client

    from hivla.serving import mcp as hmcp

    real = hmcp.summary
    monkeypatch.setattr(hmcp, "summary", lambda tool, result: real(tool, result) if not result.ok
                        else (_ for _ in ()).throw(TypeError("boom")))

    async def go():
        with _tools() as tools:
            async with Client(hmcp.build_server(tools)) as client:
                res = await client.call_tool("describe_model", {})
                env = res.structured_content
                assert res.is_error and env["code"] == "INTERNAL" and "boom" in env["message"]

    anyio.run(go)


def test_resources_are_evicted_oldest_seq_first():
    from hivla.serving.mcp import ArrayResource

    with _tools(keep=2) as tools:
        def res(seq):
            return [ArrayResource(f"hivla://t/chunk/x/{seq}", f"x {seq}", b"", {})]

        for seq in (2, 3, 1):  # concurrent calls may store out of order
            tools._keep(seq, res(seq))
        assert [a.uri[-1] for a in tools.list_arrays()] == ["2", "3"]
        tools._keep(4, res(4))
        assert [a.uri[-1] for a in tools.list_arrays()] == ["3", "4"]
        with pytest.raises(ToolError):
            tools.read_array("hivla://t/chunk/x/2")


def test_npz_archives_and_huge_images_are_invalid_input(tmp_path, monkeypatch):
    path = tmp_path / "a.npz"
    np.savez(path, a=np.zeros(3))
    uri = "data:application/x-npy;base64," + base64.b64encode(path.read_bytes()).decode()
    for given in (str(path), uri):
        with pytest.raises(ToolError, match="npz") as err:
            decode_observation({"joint_pos": given})
        assert err.value.code == "INVALID_INPUT"
    PIL = pytest.importorskip("PIL.Image")
    png = base64.b64encode(_png(np.zeros((40, 40, 3), np.uint8))).decode()
    monkeypatch.setattr(PIL, "MAX_IMAGE_PIXELS", 10)  # 1600 > 2 * 10: a bomb
    with pytest.raises(ToolError, match="too large") as err:
        decode_observation({"images": {"head": png}})
    assert err.value.code == "INVALID_INPUT"


_PRINTING = """\
import os, sys
import numpy as np
from hivla.runtimes.echo import EchoBackend

load, predict = EchoBackend.load, EchoBackend.predict

def noisy_load(self):
    print("loading the model")
    os.write(1, b"C-level noise on fd 1\\n")
    load(self)

def noisy_predict(self, inputs):
    print("predicting")
    os.write(1, b"more fd 1 noise\\n")
    return predict(self, inputs)

EchoBackend.load, EchoBackend.predict = noisy_load, noisy_predict
from hivla.cli import main
sys.exit(main(sys.argv[1:]))
"""


def test_stdio_survives_a_model_that_prints(tmp_path):
    """A model that prints (Python and fd 1) while loading and predicting: stdout stays JSON-RPC."""
    pytest.importorskip("mcp")
    import subprocess

    cfg = tmp_path / "echo.yaml"
    cfg.write_text(f"model: {{name: echo, backend: echo, action_horizon: {HORIZON}}}\n"
                   f"policy: {{action_dim: {DOF}}}\n")
    script = tmp_path / "noisy_mcp.py"
    script.write_text(_PRINTING)
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    path = os.pathsep.join(p for p in (src, os.environ.get("PYTHONPATH")) if p)
    call = {"name": "predict_actions", "arguments": {"observation": {"joint_pos": [0.0] * DOF}}}
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": call},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": call}]
    proc = subprocess.Popen([sys.executable, str(script), "mcp", "--config", str(cfg)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env={**os.environ, "PYTHONPATH": path})
    replies = []
    try:
        for msg in msgs:
            proc.stdin.write((json.dumps(msg) + "\n").encode())
            proc.stdin.flush()
            if "id" in msg:
                line = proc.stdout.readline()
                replies.append(json.loads(line))  # a print on fd 1 would fail here
        proc.stdin.close()
        proc.wait(timeout=30)
        rest, err = proc.stdout.read(), proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()
    assert not rest.strip(), rest
    assert b"loading the model" in err and b"C-level noise" in err and b"predicting" in err
    assert [r["id"] for r in replies] == [1, 2, 3]
    for r in replies[1:]:
        env = r["result"]["structuredContent"]
        assert env["ok"] and env["data"]["horizon"] == HORIZON


class Cartesian(ModelBackend):
    """A cartesian chunk (ee_targets as a resource, base_target inline), or the same in parts."""

    def __init__(self, parts: bool = False) -> None:
        self.parts = parts

    def load(self) -> None:
        pass

    def predict(self, inputs):
        chunk = {"mode": "cartesian",
                 "ee_targets": {"eef": np.zeros((HORIZON, 7), np.float32)},
                 "base_target": np.zeros((HORIZON, 3), np.float32)}
        return {"parts": {"left": chunk}} if self.parts else chunk


def test_chunk_frames_follow_the_input_frames():
    with _tools(Cartesian()) as tools:
        # hiRobot get_observation's result frames, passed as is.
        hirobot_frames = {"observation.ee_poses": "base", "observation.base_position": "odom",
                          "camera_poses": "base"}
        res = tools.call("predict_actions", {"observation": {"ee_poses": {"eef": [0] * 7}},
                                             "frames": hirobot_frames})
        assert res.frames == {"chunk.ee_targets": "base", "chunk.base_target": "odom"}
        (arr,) = res.arrays
        assert arr.meta["field"] == "ee_targets.eef" and arr.meta["frame"] == "base"
        # Without the prefix; base_target falls back to Observation.base_frame.
        res = tools.call("predict_actions", {"observation": {"base_frame": "world"},
                                             "frames": {"ee_poses": "camera:head", "x": "y"}})
        assert res.frames == {"chunk.ee_targets": "camera:head", "chunk.base_target": "world"}
        # No input frame known: no frame keys at all, nothing guessed.
        res = tools.call("predict_actions", {"observation": {}})
        assert res.frames == {} and "frame" not in res.arrays[0].meta
        for bad in ({"ee_poses": 1}, {"ee_poses": ""}):
            with pytest.raises(ToolError, match="frames.ee_poses") as err:
                tools.call("predict_actions", {"observation": {}, "frames": bad})
            assert err.value.code == "INVALID_INPUT"
        with pytest.raises(ToolError, match="frames must be object"):
            tools.call("predict_actions", {"observation": {}, "frames": ["base"]})
    with _tools(Cartesian(parts=True)) as tools:
        res = tools.call("predict_actions", {"observation": {"base_frame": "odom"},
                                             "frames": {"observation.ee_poses": "base"}})
        assert res.frames == {"chunk.parts.left.ee_targets": "base",
                              "chunk.parts.left.base_target": "odom"}
        assert res.arrays[0].meta["frame"] == "base"


def test_frames_over_mcp():
    pytest.importorskip("mcp")
    import anyio
    from mcp import Client

    from hivla.serving.mcp import build_server

    async def go():
        with _tools(Cartesian()) as tools:
            async with Client(build_server(tools)) as client:
                tool = {t.name: t for t in (await client.list_tools()).tools}["predict_actions"]
                assert tool.input_schema["properties"]["frames"]["additionalProperties"] == {
                    "type": "string"}
                assert "same frame as the input ee_poses" in tool.description
                res = await client.call_tool("predict_actions", {
                    "observation": {}, "frames": {"observation.ee_poses": "base"}})
                env = res.structured_content
                assert env["frames"] == {"chunk.ee_targets": "base"}
                assert env["data"]["chunk"]["ee_targets"]["eef"]["shape"] == [HORIZON, 7]
                (link,) = [b for b in res.content if b.type == "resource_link"]
                assert link.meta["frame"] == "base"
                res = await client.call_tool("predict_actions", {"observation": {}})
                assert res.structured_content["frames"] == {}
                (link,) = [b for b in res.content if b.type == "resource_link"]
                assert "frame" not in link.meta

    anyio.run(go)
