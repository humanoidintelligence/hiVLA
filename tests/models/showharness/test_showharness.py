"""Show-Harness: ShowHarnessBackend against a fake vLLM server (httpx.MockTransport)."""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("PIL")

from hivla import build_engine_from_spec  # noqa: E402
from hivla.core.spec import ModelSpec  # noqa: E402
from hivla.models import available_models  # noqa: E402
from hivla.models.showharness.modeling_showharness import (  # noqa: E402
    PROMPT, ShowHarnessBackend, ShowHarnessError, letterbox, parse_token)

POSE = [0.5, 0.1, 0.3, 0.0, 0.0, 0.0, 1.0]


class FakeVllm:
    """One /chat/completions endpoint answering the queued replies in order."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.bodies = []
        self.status = 200

    def handler(self, request):
        assert request.url.path == "/v1/chat/completions"
        self.bodies.append(json.loads(request.content))
        if self.status != 200:
            return httpx.Response(self.status, text="boom")
        return httpx.Response(200, json={"choices": [{"message": {
            "role": "assistant", "content": self.answers.pop(0)}}]})


def _spec(**native):
    return ModelSpec(name="sh", type="showharness", action_horizon=1, device="cpu",
                     control_mode="cartesian", warmup=False,
                     native_kwargs={"model": "qwen3_5_2b_showharness_ft", "ee": "eef", **native})


def _obs(pose=POSE, instruction="put the cup on the plate"):
    return {"ee_poses": {"eef": np.array(pose, np.float32)},
            "images": {"agentview": np.full((480, 640, 3), 50, np.uint8),
                       "wrist": np.full((256, 256, 3), 200, np.uint8)},
            "instruction": instruction}


def _backend(api, **native):
    b = ShowHarnessBackend(_spec(**native), transport=httpx.MockTransport(api.handler))
    b.load()
    return b


def _decode(url):
    from PIL import Image
    assert url.startswith("data:image/png;base64,")
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))))


def test_registered():
    assert "showharness" in available_models()


def test_request_matches_show_harness():
    api = FakeVllm("MV_FWD")
    _backend(api).predict(_obs())
    (body,) = api.bodies
    assert body["model"] == "qwen3_5_2b_showharness_ft"
    assert body["temperature"] == 0 and body["max_tokens"] == 24
    assert body["chat_template_kwargs"] == {"enable_thinking": False, "thinking": False}
    (msg,) = body["messages"]
    assert msg["role"] == "user"
    agent, wrist, text = msg["content"]
    a, w = _decode(agent["image_url"]["url"]), _decode(wrist["image_url"]["url"])
    assert a.shape == w.shape == (256, 256, 3)
    # 640x480 letterboxed: 256x192 picture, 32 black rows above and below.
    assert (a[:32] == 0).all() and (a[-32:] == 0).all() and (a[32:224] == 50).all()
    assert (w == 200).all()
    assert text["text"] == PROMPT.format(task="put the cup on the plate", recent_moves="none")


def test_prompt_is_show_harness_v3_template():
    assert PROMPT.startswith("You are controlling a robot arm with two cameras:")
    assert PROMPT.endswith("Return the single token only, no punctuation, no explanation:")
    assert "{task}" in PROMPT and "{recent_moves}" in PROMPT


def test_moves_on_the_franka_axes():
    api = FakeVllm("MV_FWD", "MV_LEFT", "MV_UP")
    b = _backend(api)
    want = {"MV_FWD": [0.52, 0.1, 0.3], "MV_LEFT": [0.5, 0.08, 0.3], "MV_UP": [0.5, 0.1, 0.32]}
    for token, xyz in want.items():
        chunk = b.predict(_obs())
        assert chunk["mode"] == "cartesian"
        target = chunk["ee_targets"]["eef"]
        assert target.shape == (1, 7)
        np.testing.assert_allclose(target[0, :3], xyz, atol=1e-6)
        np.testing.assert_allclose(target[0, 3:], POSE[3:])
        assert chunk["gripper"]["eef"].tolist() == [1.0]  # open at the start
        assert chunk["extra"] == {"token": token}


def test_step_sizes_and_axis_map_are_configurable():
    api = FakeVllm("MV_UP", "MV_LEFT")
    b = _backend(api, step_m=0.021, up_step_m=0.04, axes={"MV_LEFT": "+y"})
    np.testing.assert_allclose(b.predict(_obs())["ee_targets"]["eef"][0, :3], [0.5, 0.1, 0.34],
                               atol=1e-6)
    np.testing.assert_allclose(b.predict(_obs())["ee_targets"]["eef"][0, :3], [0.5, 0.121, 0.3],
                               atol=1e-6)


@pytest.mark.parametrize("native, match", [
    ({"axes": {"MV_SIDEWAYS": "+x"}}, "unknown moves"),
    ({"axes": {"MV_UP": "up"}}, "must be one of"),
    ({"step_m": 0}, "must be > 0"),
])
def test_bad_config(native, match):
    with pytest.raises(ValueError, match=match):
        ShowHarnessBackend(_spec(**native))


def test_horizon_must_equal_hold_steps():
    spec = _spec().model_copy(update={"action_horizon": 4})
    with pytest.raises(ValueError, match="action_horizon: 1"):
        ShowHarnessBackend(spec)


def test_hold_steps_repeats_the_target():
    api = FakeVllm("MV_FWD")
    spec = _spec(hold_steps=4).model_copy(update={"action_horizon": 4})
    b = ShowHarnessBackend(spec, transport=httpx.MockTransport(api.handler))
    b.load()
    chunk = b.predict(_obs())
    target = chunk["ee_targets"]["eef"]
    assert target.shape == (4, 7) and chunk["gripper"]["eef"].shape == (4,)
    np.testing.assert_allclose(target[:, 0], [0.52] * 4, atol=1e-6)


def test_grasp_release_keep_the_pose_and_set_the_gripper():
    api = FakeVllm("GRASP", "MV_UP", "RELEASE")
    b = _backend(api)
    grasp = b.predict(_obs())
    np.testing.assert_allclose(grasp["ee_targets"]["eef"][0], POSE)
    assert grasp["gripper"]["eef"].tolist() == [0.0]
    assert b.predict(_obs())["gripper"]["eef"].tolist() == [0.0]  # a move keeps it closed
    assert b.predict(_obs())["gripper"]["eef"].tolist() == [1.0]


def test_done_sets_extra_done_and_holds():
    api = FakeVllm("DONE")
    chunk = _backend(api).predict(_obs())
    assert chunk["extra"] == {"token": "DONE", "done": True}
    np.testing.assert_allclose(chunk["ee_targets"]["eef"][0], POSE)


def test_recent_moves_newest_first_five_at_most_no_gripper_tokens_reset_clears():
    answers = ["MV_FWD", "GRASP", "MV_UP", "MV_LEFT", "MV_LEFT", "MV_DOWN", "MV_BACK", "MV_FWD"]
    api = FakeVllm(*answers, "MV_UP")
    b = _backend(api)
    for _ in answers:
        b.predict(_obs())
    texts = [body["messages"][0]["content"][-1]["text"] for body in api.bodies]
    line = [t.split("Recent moves, newest first: ")[1].split("\n")[0] for t in texts]
    assert line[0] == "none"
    assert line[2] == "MV_FWD"  # GRASP is not listed
    assert line[7] == "MV_BACK, MV_DOWN, MV_LEFT, MV_LEFT, MV_UP"
    b.reset()
    b.predict(_obs())
    assert "Recent moves, newest first: none" in api.bodies[-1]["messages"][0]["content"][-1]["text"]


@pytest.mark.parametrize("text, token", [
    ("MV_FWD", "MV_FWD"),
    ("  DONE\n", "DONE"),
    ("<think>hmm</think>GRASP", "GRASP"),
    ('{"token": "MV_UP"}', "MV_UP"),
    ("The answer is MV_LEFT.", "MV_LEFT"),
])
def test_parse_token(text, token):
    assert parse_token(text) == token


@pytest.mark.parametrize("text", ["", "move forward", "MV_FWD or MV_BACK?", "MV_SIDEWAYS"])
def test_unreadable_answer_raises_and_keeps_history(text):
    api = FakeVllm(text)
    b = _backend(api)
    with pytest.raises(ShowHarnessError, match="not one of"):
        b.predict(_obs())
    assert b._recent == []


def test_http_error_raises():
    api = FakeVllm()
    api.status = 503
    with pytest.raises(ShowHarnessError, match="HTTP 503"):
        _backend(api).predict(_obs())


@pytest.mark.parametrize("obs, match", [
    ({"images": {}}, "ee_poses"),
    ({"ee_poses": {"eef": POSE}, "images": {}, "instruction": "x"}, "images"),
    ({**_obs(), "instruction": ""}, "instruction"),
])
def test_missing_inputs(obs, match):
    with pytest.raises(ValueError, match=match):
        _backend(FakeVllm()).predict(obs)


def test_letterbox_keeps_a_square_image():
    img = np.full((256, 256, 3), 7, np.uint8)
    assert letterbox(img, 256) is img


def test_api_key_header(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "DONE"}}]})

    monkeypatch.setenv("SHOWHARNESS_API_KEY", "k")
    b = ShowHarnessBackend(_spec(), transport=httpx.MockTransport(handler))
    b.load()
    b.predict(_obs())
    monkeypatch.delenv("SHOWHARNESS_API_KEY")
    b = ShowHarnessBackend(_spec(), transport=httpx.MockTransport(handler))
    b.load()
    b.predict(_obs())
    assert seen == ["Bearer k", None]


def test_engine_end_to_end(monkeypatch):
    """Through the engine: the chunk passes hiVLA's checks, extra.done survives."""
    api = FakeVllm("MV_RIGHT", "DONE")
    import hivla.models.showharness.modeling_showharness as m
    orig = m.ShowHarnessBackend.__init__

    def init(self, spec, transport=None):
        orig(self, spec, transport=httpx.MockTransport(api.handler))

    monkeypatch.setattr(m.ShowHarnessBackend, "__init__", init)
    engine = build_engine_from_spec(_spec())
    engine.start()
    try:
        assert engine.metadata["stateful"] is True
        assert engine.metadata["showharness"]["step_m"] == 0.02
        engine.reset()
        first = engine.infer(_obs())
        np.testing.assert_allclose(first["ee_targets"]["eef"][0, :3], [0.5, 0.12, 0.3], atol=1e-6)
        assert engine.infer(_obs())["extra"]["done"] is True
    finally:
        engine.stop()


def test_rotate_turns_an_image_180_degrees():
    wrist = np.zeros((256, 256, 3), np.uint8)
    wrist[0, 0] = [255, 0, 0]          # red top-left
    obs = _obs()
    obs["images"]["wrist"] = wrist
    api = FakeVllm("MV_FWD", "MV_FWD")
    _backend(api, wrist_rotate=180).predict(obs)
    _backend(api).predict(obs)
    rotated = _decode(api.bodies[0]["messages"][0]["content"][1]["image_url"]["url"])
    plain = _decode(api.bodies[1]["messages"][0]["content"][1]["image_url"]["url"])
    assert tuple(rotated[-1, -1]) == (255, 0, 0) and tuple(rotated[0, 0]) == (0, 0, 0)
    assert tuple(plain[0, 0]) == (255, 0, 0)
    # the agentview is untouched
    agent = _decode(api.bodies[0]["messages"][0]["content"][0]["image_url"]["url"])
    assert (agent[32:224] == 50).all()


def test_rotate_must_be_0_or_180():
    with pytest.raises(ValueError, match="0 or 180"):
        ShowHarnessBackend(_spec(wrist_rotate=90))
