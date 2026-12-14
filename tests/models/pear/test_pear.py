"""PEAR: PearBackend against a fake vLLM server (httpx.MockTransport)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("PIL")

from hivla import build_engine_from_spec  # noqa: E402
from hivla.core.spec import ModelSpec  # noqa: E402
from hivla.models import available_models  # noqa: E402
from hivla.models.pear.modeling_pear import (  # noqa: E402
    IMAGE_OMITTED, REMINDER, SYSTEM_PROMPT, PearBackend, PearError, matrix_to_quat,
    matrix_to_rpy, parse_action, quat_to_matrix, rpy_to_matrix)

# Gripper pointing straight down (180 deg about x): roll pi, pitch 0, yaw 0.
DOWN = [1.0, 0.0, 0.0, 0.0]
POSE = [0.10, -0.05, 0.30, *DOWN]


def _action(dx=0.0, dy=0.0, dz=0.0, droll=0.0, dpitch=0.0, dyaw=0.0, width=0.0):
    return {"arm": {"x": dx, "y": dy, "z": dz, "roll": droll, "pitch": dpitch, "yaw": dyaw},
            "gripper": {"width": width}}


def _answer(action, prose="Moving."):
    return f"{prose}\n\n```json\n{json.dumps(action)}\n```"


class FakeVllm:
    def __init__(self, *answers, reasoning="thinking..."):
        self.answers = list(answers)
        self.bodies = []
        self.reasoning = reasoning

    def handler(self, request):
        assert request.url.path == "/v1/chat/completions"
        self.bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {
            "role": "assistant", "content": self.answers.pop(0), "reasoning": self.reasoning}}]})


def _spec(**native):
    hold = native.get("hold_steps", 20)
    return ModelSpec(name="pear", type="pear", action_horizon=hold, device="cpu",
                     control_mode="cartesian", warmup=False,
                     native_kwargs={"model": "mit-han-lab/Qwen3.8-27B-PEAR", "ee": "eef",
                                    "cameras": ["agentview", "wrist"], **native})


def _obs(pose=POSE, opening=1.0, instruction="put the bowl on the left plate", extra=None):
    obs = {"ee_poses": {"eef": np.array(pose, np.float64)}, "gripper": {"eef": opening},
           "images": {"agentview": np.full((64, 64, 3), 10, np.uint8),
                      "wrist": np.full((64, 64, 3), 20, np.uint8)},
           "instruction": instruction}
    if extra:
        obs["extra"] = extra
    return obs


def _backend(api, **native):
    b = PearBackend(_spec(**native), transport=httpx.MockTransport(api.handler))
    b.load()
    return b


def test_registered():
    assert "pear" in available_models()


@pytest.mark.parametrize("rpy", [(0.3, -0.4, 1.2), (math.pi, 0.0, 0.0), (-2.0, 1.0, -3.0)])
def test_rpy_and_quaternion_round_trip(rpy):
    m = rpy_to_matrix(rpy)
    np.testing.assert_allclose(rpy_to_matrix(matrix_to_rpy(m)), m, atol=1e-9)
    np.testing.assert_allclose(quat_to_matrix(matrix_to_quat(m)), m, atol=1e-9)


def test_first_turn_matches_pear():
    api = FakeVllm(_answer(_action()))
    _backend(api, mirror_sides=True).predict(_obs())
    (body,) = api.bodies
    assert body["model"] == "mit-han-lab/Qwen3.8-27B-PEAR"
    assert (body["temperature"], body["top_p"], body["top_k"]) == (1.0, 0.95, -1)
    assert body["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": True,
                                            "reasoning_effort": "xhigh"}
    assert "max_tokens" not in body
    system, user = body["messages"]
    assert system["role"] == "system"
    assert system["content"].startswith("You are controlling a robot.")
    assert "## ENVIRONMENT\n\n- agentview: a fixed camera" in system["content"]
    # LIBERO's images are rotated 180 degrees, so PEAR swaps the sides.
    assert system["content"].endswith("## TASK\n\nput the bowl on the right plate\n")
    text, l1, i1, l2, i2 = user["content"]
    assert text["text"] == ('{"arm": {"x": 10.0, "y": -5.0, "z": 30.0, "roll": 3.14, "pitch": 0.0, '
                            '"yaw": 0.0}, "gripper": {"width": 8.0}}\n\n' + REMINDER)
    assert [l1["text"], l2["text"]] == ["[agentview]", "[wrist]"]
    assert i1["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_system_prompt_is_pears():
    assert SYSTEM_PROMPT.count("{environment}") == 1 and SYSTEM_PROMPT.count("{instruction}") == 1
    assert "End your response with exactly one fenced json block" in SYSTEM_PROMPT


def test_environment_can_be_left_out():
    api = FakeVllm(_answer(_action()))
    _backend(api, environment="").predict(_obs())
    assert "ENVIRONMENT" not in api.bodies[0]["messages"][0]["content"]


def test_position_change_in_cm():
    api = FakeVllm(_answer(_action(dx=2.0, dy=-1.0, dz=-5.0)))
    chunk = _backend(api).predict(_obs())
    assert chunk["mode"] == "cartesian"
    target = chunk["ee_targets"]["eef"]
    assert target.shape == (20, 7) and chunk["gripper"]["eef"].shape == (20,)
    np.testing.assert_allclose(target[0, :3], [0.12, -0.06, 0.25], atol=1e-6)
    np.testing.assert_allclose(np.abs(target[0, 3:]), DOWN, atol=1e-6)
    assert (target == target[0]).all()


def test_yaw_change_turns_about_base_z():
    api = FakeVllm(_answer(_action(dyaw=math.pi / 2)))
    target = _backend(api).predict(_obs())["ee_targets"]["eef"][0]
    want = rpy_to_matrix([math.pi, 0.0, math.pi / 2])
    np.testing.assert_allclose(quat_to_matrix(target[3:]), want, atol=1e-6)
    # = Rz(90) applied in the base frame to the current orientation
    rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
    np.testing.assert_allclose(quat_to_matrix(target[3:]), rz @ quat_to_matrix(DOWN), atol=1e-6)


def test_base_pose_maps_world_to_base_and_back():
    # Base at (1, 2, 0) turned 90 deg about z: base +x is world +y.
    base = [1.0, 2.0, 0.0, 0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
    world = [1.0, 2.5, 0.3, *DOWN]   # 0.5 m along base +x
    api = FakeVllm(_answer(_action(dx=10.0)), _answer(_action()))
    b = _backend(api, base_pose=base)
    target = b.predict(_obs(pose=world))["ee_targets"]["eef"][0]
    state = json.loads(api.bodies[0]["messages"][1]["content"][0]["text"].split("\n\n")[0])
    assert (state["arm"]["x"], state["arm"]["y"], state["arm"]["z"]) == (50.0, 0.0, 30.0)
    np.testing.assert_allclose(target[:3], [1.0, 2.6, 0.3], atol=1e-6)   # +10 cm base x = world +y
    # extra.robot_base_pose overrides the config
    b.predict(_obs(pose=world, extra={"robot_base_pose": [0, 0, 0, 0, 0, 0, 1]}))
    state = json.loads(api.bodies[1]["messages"][-1]["content"][0]["text"].split("\n\n")[0])
    assert state["arm"]["x"] == 100.0 and state["arm"]["y"] == 250.0


def test_gripper_follows_the_sign():
    api = FakeVllm(*(_answer(_action(width=w)) for w in (0.0, -0.5, 0.0, 3.0)))
    b = _backend(api)
    got = [b.predict(_obs(opening=0.6))["gripper"]["eef"][0] for _ in range(4)]
    assert got == pytest.approx([0.6, 0.0, 0.0, 1.0])   # 0 first keeps the observed opening


def test_history_grows_and_reset_clears_it():
    api = FakeVllm(*(_answer(_action()) for _ in range(3)))
    b = _backend(api)
    b.predict(_obs())
    b.predict(_obs())
    second = api.bodies[1]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert second[2] == {"role": "assistant", "content": _answer(_action()),
                         "reasoning": "thinking..."}
    b.reset()
    b.predict(_obs())
    assert [m["role"] for m in api.bodies[2]["messages"]] == ["system", "user"]


def test_keep_images_replaces_old_images():
    api = FakeVllm(*(_answer(_action()) for _ in range(3)))
    b = _backend(api, keep_images=1)
    for _ in range(3):
        b.predict(_obs())
    msgs = api.bodies[2]["messages"]
    users = [m for m in msgs if m["role"] == "user"]
    for old in users[:-1]:
        assert [p["type"] for p in old["content"]] == ["text"] * 5
        assert old["content"][2]["text"] == IMAGE_OMITTED
    assert [p["type"] for p in users[-1]["content"]].count("image_url") == 2
    assert [p["type"] for p in b._messages[1]["content"]].count("image_url") == 2  # stored intact


@pytest.mark.parametrize("text, match", [
    ("no block here", "no ```json block"),
    ("```json\n{bad}\n```", "not valid JSON"),
    (_answer({"arm": _action()["arm"]}), "exactly the parts"),
    (_answer({**_action(), "arm": {"x": 1}}), "exactly its quantities"),
    (_answer(_action(dx=True)), "finite number"),
])
def test_invalid_answers(text, match):
    with pytest.raises(PearError, match=match):
        parse_action(text)


def test_last_block_after_think_wins():
    text = ("<think>maybe ```json\n" + json.dumps(_action(dx=9)) + "\n```</think>"
            + _answer(_action(dx=1)) + "\n" + _answer(_action(dx=2)))
    assert parse_action(text)["arm"]["x"] == 2


def test_invalid_answer_raises_and_is_not_kept():
    api = FakeVllm("I am not sure.", _answer(_action()))
    b = _backend(api)
    with pytest.raises(PearError):
        b.predict(_obs())
    b.predict(_obs())
    assert [m["role"] for m in api.bodies[1]["messages"]] == ["system", "user"]


@pytest.mark.parametrize("native, match", [
    ({"hold_steps": 0}, "hold_steps"),
    ({"keep_images": 0}, "keep_images"),
    ({"base_pose": [0, 0, 0]}, "base_pose"),
])
def test_bad_config(native, match):
    spec = _spec(**native)
    if native.get("hold_steps") == 0:
        spec = spec.model_copy(update={"action_horizon": None})
    with pytest.raises(ValueError, match=match):
        PearBackend(spec)


def test_horizon_must_equal_hold_steps():
    with pytest.raises(ValueError, match="action_horizon: 20"):
        PearBackend(_spec().model_copy(update={"action_horizon": 5}))


@pytest.mark.parametrize("drop, match", [("ee_poses", "ee_poses"), ("gripper", "gripper"),
                                         ("images", "images")])
def test_missing_inputs(drop, match):
    obs = _obs()
    del obs[drop]
    with pytest.raises(ValueError, match=match):
        _backend(FakeVllm(_answer(_action()))).predict(obs)


def test_engine_end_to_end(monkeypatch):
    api = FakeVllm(_answer(_action(dz=1.0)))
    import hivla.models.pear.modeling_pear as m
    orig = m.PearBackend.__init__
    monkeypatch.setattr(m.PearBackend, "__init__",
                        lambda self, spec, transport=None: orig(
                            self, spec, transport=httpx.MockTransport(api.handler)))
    engine = build_engine_from_spec(_spec(hold_steps=4))
    engine.start()
    try:
        assert engine.metadata["stateful"] is True and engine.metadata["pear"]["hold_steps"] == 4
        engine.reset()
        chunk = engine.infer(_obs())
        assert chunk["ee_targets"]["eef"].shape == (4, 7)
        np.testing.assert_allclose(chunk["ee_targets"]["eef"][0, 2], 0.31, atol=1e-6)
    finally:
        engine.stop()
