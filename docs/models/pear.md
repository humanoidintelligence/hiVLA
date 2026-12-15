# PEAR

English | [简体中文](./pear.zh-CN.md)

Type: `pear`. [PEAR](https://github.com/mit-han-lab/pear) trains a VLM to drive
a robot in one long chat. Each user turn carries the robot's state as JSON and
its camera images. The model thinks, then ends its answer with one fenced
`json` block that changes every quantity. Checkpoints on Hugging Face:
`mit-han-lab/Qwen3.8-27B-PEAR` (27.4B parameters), `-LIBERO_only` and
`-NVFP4`. The PEAR code is Apache-2.0. The model card states no license
(2026-12-14).

vLLM serves the model. hiVLA is the client. It holds the conversation the way
PEAR's LIBERO family does (`pear/envs/libero`, with the sampling settings of
PEAR's station client) and turns each answer into an absolute end-effector target. hiVLA
loads no weights and needs no GPU.

The model type is **stateful**. The conversation is the state: `reset` starts
a new one, and the server serves one session at a time.

## Environment

hiVLA needs `httpx` and Pillow (`pip install "hivla[server,client,vision]"`).
The vLLM server needs a GPU that holds a 27B model (BF16 weights alone are
about 55 GB). These are the main settings of PEAR's
`pear/models/qwen3_5/deploy.yaml`, without its DFlash draft and custom
kernels:

```bash
vllm serve mit-han-lab/Qwen3.8-27B-PEAR --port 8002 --reasoning-parser qwen3 \
  --max-model-len 260096 --limit-mm-per-prompt '{"image": 1016}' \
  --override-generation-config '{"temperature": 1.0, "top_k": -1, "top_p": 0.95}'
```

The `qwen3` reasoning parser matters: it returns the thinking apart from the
answer, and the backend reads the action from the answer only.

## Configuration

`examples/pear/qwen3_8_27b_libero.yaml`:

| Key | Default | Meaning |
|---|---|---|
| `model` | required | The served model name |
| `ee` | required | End effector for the pose in and the target out |
| `cameras` | required | Cameras sent each turn, in order, each after a `[name]` label |
| `base_url` | `http://127.0.0.1:8002/v1` | The vLLM server's OpenAI API |
| `api_key_env` | `PEAR_API_KEY` | Variable holding the server key (optional) |
| `gripper` | `ee` | Gripper name |
| `base_pose` | none | The robot base `[x, y, z, qx, qy, qz, qw]` in the frame of `ee_poses`; none: `ee_poses` is in the base frame |
| `gripper_span_cm` | `8.0` | Finger gap at opening 1 (Panda: 8 cm) |
| `environment` | PEAR's LIBERO facts | The system prompt's ENVIRONMENT section; `""` leaves it out |
| `instruction` | none | Used when the observation has none |
| `mirror_sides` | `false` | Swap "left" and "right" in the instruction (PEAR does on LIBERO) |
| `hold_steps` | `20` | Rows of the chunk: the same target repeated. Must equal `action_horizon` |
| `keep_images` | all | Keep images of only the newest N turns; older images become a text notice |
| `temperature`, `top_p`, `top_k` | `1.0`, `0.95`, `-1` | Sampling (PEAR's) |
| `reasoning_effort` | `xhigh` | Passed to the chat template |
| `max_tokens` | server limit | Completion budget |
| `jpeg_quality`, `timeout` | `90`, `600` | Image encoding, seconds per request |

## I/O

In:

* `ee_poses[ee]`: `[x, y, z, qx, qy, qz, qw]`. With `base_pose` (or
  `extra.robot_base_pose` in the observation, which overrides it) the pose is
  moved into the base frame first.
* `gripper[gripper]`: opening in [0, 1].
* `images[camera]` for each of `cameras`: HxWx3 RGB, sent as JPEG.
* `instruction`: the task, put in the system prompt on the first turn.

Each user turn is `json.dumps(state)`, a blank line, PEAR's reminder, and then
`[camera]` with the image for each camera. The state has the same shape and
rounding as PEAR's:

```json
{"arm": {"x": 10.0, "y": -5.0, "z": 30.0, "roll": 3.14, "pitch": 0.0, "yaw": 0.0},
 "gripper": {"width": 8.0}}
```

The position is in cm (1 decimal). Roll, pitch and yaw are fixed-axis angles in
radians, `Rz(yaw) Ry(pitch) Rx(roll)` (2 decimals). The width is
`opening * gripper_span_cm`.

Out (`mode: cartesian`), `hold_steps` rows of one target:

* Position: the measured position plus the change, converted from cm.
* Orientation: the measured roll / pitch / yaw plus the changes.
* Gripper: 1 (open) for a positive width change, 0 (closed) for a negative one.
  A zero change keeps the last command, or the observed opening on the first
  turn.
* `extra.action`: the model's action as parsed.

PEAR's own controller runs one action closed loop until the target is reached
at rest (3 mm / 0.02 rad, at most 100 ticks). Here the robot runs the chunk's
`hold_steps` ticks, and the next turn reports where the arm got to. The
backend cannot stop a chunk early when the target is reached.

PEAR has no done signal: the episode ends when the robot or benchmark says so.

## Failures

The backend reads the last fenced `json` block after `</think>`. It must have
exactly the parts `arm` (x, y, z, roll, pitch, yaw) and `gripper` (width),
each a finite number. Otherwise the backend raises `PearError` and the request
fails. The failed turn is not kept, so the next request asks again from the
same conversation.

## Verified

Offline only: `tests/models/pear` checks the request (system prompt, state
JSON and rounding, image labels, sampling), the base-frame conversion, the
target pose against hand-computed values, the gripper rule, the history,
`keep_images` and the parse errors against a fake vLLM server.

Not verified: a real vLLM server (the 27B model does not fit the 24 GB GPUs
it was developed on), any benchmark or robot.

## LIBERO scores

On LIBERO this model runs through hiBench's absolute-pose `cartesian` mode
(added 2026-12-14), not LIBERO's own `cartesian_delta` control. Its scores
cannot be compared directly with those of methods that send deltas. Say so
wherever its results are reported. hiBench also records the mode: each
episode's result and the result file carry `action_modes`, and the
`hibench run` summary prints it.

## Pitfalls

* **Pose in the wrong frame.** PEAR reads the tool point in the robot base
  frame. hiBench's LIBERO driver reports world-frame poses and no base pose:
  set `base_pose` to the scene's `robot0_base` pose.
* **Images not rotated.** PEAR's LIBERO images are rotated 180 degrees, and
  `mirror_sides` swaps left and right to match. hiBench's LIBERO driver
  rotates them the same way. Another source must rotate them too, or must
  leave `mirror_sides` off.
* **Step budgets.** One PEAR action may take up to 100 ticks in PEAR's own
  evaluation. A benchmark with a fixed tick budget (LIBERO: 220 to 520) may
  give lower success rates than PEAR reports.
* **No reasoning parser.** Without `--reasoning-parser qwen3` the thinking
  stays in the answer. The backend still takes the last block after
  `</think>`, but the history then carries the thinking as answer text.
* **Robot without `cartesian`.** The chunk is an absolute pose; a robot that
  takes only deltas cannot run it.
* **Not behind `hivla route`.** The router does not forward `/reset`.
