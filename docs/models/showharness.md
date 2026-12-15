# Show-Harness

English | [简体中文](./showharness.zh-CN.md)

Type: `showharness`. [Show-Harness](https://github.com/showlab/Show-Harness)
fine-tunes small VLMs to drive a robot arm one token at a time. On each call
the model sees an overhead image and a wrist image, the task and its last five
moves. It answers one token: `MV_FWD`, `MV_BACK`, `MV_LEFT`, `MV_RIGHT`,
`MV_UP`, `MV_DOWN`, `GRASP`, `RELEASE` or `DONE`. The released checkpoints are
LoRA adapters in [`showlab/Show-Harness-VLMs`](https://huggingface.co/showlab/Show-Harness-VLMs)
(Apache-2.0):

| Folder | Base model |
|---|---|
| `qwen3_5_0_8b`, `qwen3_5_2b`, `qwen3_5_4b`, `qwen3_5_9b` | `Qwen/Qwen3.5-0.8B` / `-2B` / `-4B` / `-9B` |
| `gemma4_e4b` | `google/gemma-4-E4B-it` |
| `qwen3_5_2b_sim` | `Qwen/Qwen3.5-2B` (trained on RoboLab and ManiSkill only) |

vLLM serves the adapter behind its OpenAI API. hiVLA is the client. It builds
the request exactly as Show-Harness's v3 interface does (every released
checkpoint is v3) and turns the token into an absolute end-effector target. hiVLA
loads no weights and needs no GPU.

The model type is **stateful**. The last five moves are part of the prompt, so
`reset` clears them and the server serves one session at a time.

## Environment

hiVLA needs `httpx` and Pillow:

```bash
pip install "hivla[server,client,vision]"
```

The vLLM server needs its own environment with a vLLM that supports the base
model, plus Show-Harness's chat template for that model
(`models/chat_templates/qwen3_5_nothink.jinja` or `gemma4n.jinja` in the
Show-Harness repository). Start it as Show-Harness's `scripts/serve_vlm.sh` does:

```bash
hf download showlab/Show-Harness-VLMs --include 'qwen3_5_2b/*' --local-dir cache/showharness
vllm serve Qwen/Qwen3.5-2B --dtype bfloat16 --max-model-len 8192 --port 8001 \
  --override-generation-config '{"temperature": 0, "top_p": 1.0, "top_k": -1}' \
  --trust-remote-code --chat-template <Show-Harness>/models/chat_templates/qwen3_5_nothink.jinja \
  --enable-lora --max-lora-rank 64 \
  --lora-modules qwen3_5_2b_showharness_ft=cache/showharness/qwen3_5_2b
```

If the server wants a key, put it in the variable named by `api_key_env`
(default `SHOWHARNESS_API_KEY`). The backend sends no key when that variable is
unset.

## Configuration

`examples/showharness/qwen3_5_2b.yaml`:

```yaml
model:
  type: showharness
  action_horizon: 4        # = hold_steps
  n_action_steps: 4

native_kwargs:
  base_url: http://127.0.0.1:8001/v1
  model: qwen3_5_2b_showharness_ft   # the --lora-modules name
  ee: eef
  agentview: agentview
  wrist: wrist
  step_m: 0.02
  hold_steps: 4

policy:
  control_mode: cartesian
```

| Key | Default | Meaning |
|---|---|---|
| `model` | required | The served LoRA name (`--lora-modules <name>=...`) |
| `ee` | required | End effector for the pose in and the target out |
| `agentview`, `wrist` | `agentview`, `wrist` | The two cameras, sent in this order |
| `base_url` | `http://127.0.0.1:8001/v1` | The vLLM server's OpenAI API |
| `api_key_env` | `SHOWHARNESS_API_KEY` | Variable holding the server key (optional) |
| `gripper` | `ee` | Gripper name |
| `step_m` | `0.02` | Metres per `MV_*` token (Show-Harness's Franka config: 0.021) |
| `up_step_m` | `step_m` | Metres for `MV_UP` (Franka config: 0.04) |
| `axes` | Franka map | Base-frame axis per move: `{MV_LEFT: "+y", ...}` |
| `hold_steps` | `1` | Rows of the chunk: the same target repeated. Must equal `action_horizon` |
| `agentview_rotate`, `wrist_rotate` | `0` | Rotate that image 180 degrees first (0 or 180). Show-Harness's LIBERO frames keep the raw wrist render; hiBench's LIBERO driver rotates it 180, so set `wrist_rotate: 180` there |
| `image_size` | `256` | Square size the images are letterboxed to |
| `instruction` | none | Used when the observation has none |
| `max_tokens`, `timeout` | `24`, `30` | Completion budget, seconds per request |

The default `axes` is Show-Harness's Franka map in the robot base frame:
`MV_FWD` +x, `MV_BACK` -x, `MV_LEFT` -y, `MV_RIGHT` +y, `MV_UP` +z,
`MV_DOWN` -z. Show-Harness's AgileX Piper rig differs: on Piper it moves in
the wrist frame, `MV_LEFT` is +y, and the released adapters emit `MV_FWD` and
`MV_BACK` swapped. Set `axes` to match your robot.

## I/O

In:

* `ee_poses[ee]`: `[x, y, z, qx, qy, qz, qw]`, the frame `axes` refers to.
* `images[agentview]`, `images[wrist]`: HxWx3 RGB. Each is letterboxed to
  `image_size` (scaled to fit, black padding), as Show-Harness sends them.
* `instruction`: the task.

The model gets no gripper state. Show-Harness reads it off the wrist image.

Out (`mode: cartesian`), `hold_steps` rows of the same target:

| Token | `ee_targets[ee]` | `gripper[gripper]` |
|---|---|---|
| `MV_*` | the measured pose moved by one step along its axis, orientation unchanged | as last commanded |
| `GRASP` | the measured pose | 0 (closed) |
| `RELEASE` | the measured pose | 1 (open) |
| `DONE` | the measured pose, plus `extra.done: true` | as last commanded |

The gripper starts open after `reset`, as Show-Harness's rollout starts with
`RELEASE`. `extra.token` always carries the model's token. A client that
honours `extra.done` stops asking after `DONE` (see the
[API](../api.md#wire-format)).

## Failures

An answer that is not one token raises `ShowHarnessError`, and the server
returns an error for that request. The backend accepts the bare token, a JSON
`token` / `answer` key, or the one token the text ends with. Show-Harness's own
runner falls back to `MV_DOWN` instead; this backend never moves the robot on
an answer it cannot read. The move history is unchanged, so the next request
can retry. An HTTP error from the server raises the same way.

## Verified

Offline only: `tests/models/showharness` checks the request (image order and
letterbox, the v3 prompt, the move history, sampling), the token-to-target
mapping, `hold_steps`, `DONE` and the failures against a fake vLLM server.

Not verified: a real vLLM server, any benchmark or robot.

## LIBERO scores

On LIBERO this model runs through hiBench's absolute-pose `cartesian` mode
(added 2026-12-14), not LIBERO's own `cartesian_delta` control. Its scores
cannot be compared directly with those of methods that send deltas. Say so
wherever its results are reported. hiBench also records the mode: each
episode's result and the result file carry `action_modes`, and the
`hibench run` summary prints it.

## Pitfalls

* **vLLM fails to start compiling flashinfer's sampler.** vLLM 0.24 with a
  system nvcc 12.0 fails there (seen 2026-12-14). Start it with
  `VLLM_USE_FLASHINFER_SAMPLER=0`.
* **Wrong axis map.** A Piper or a differently mounted Franka moves the wrong
  way with the default map. Set `axes`.
* **Robot without `cartesian`.** The chunk is an absolute pose; a robot that
  takes only deltas cannot run it.
* **Not behind `hivla route`.** The router does not forward `/reset`, so a
  stateful model behind it would mix episodes.
* **Wrong chat template.** Show-Harness serves with its own no-thinking
  templates. The stock template may let the model think and run out of its
  24-token budget before the token.
