# Models

English | [简体中文](./README.zh-CN.md)

A model type is one kind of checkpoint hiVLA knows how to load and run. Each model type
runs the model through its own code and pre- / post-processing, so results
match the original release; hiVLA adds a common entry point around it. Each guide
covers the environment the model needs, the config keys, how hiRobot's
observation fields reach the model and how its output comes back as an action
chunk, what has been verified, and common pitfalls.

## Supported model types

| Type | Models | Upstream | Example config | Stateful | Verified | Guide |
|---|---|---|---|---|---|---|
| `generic` | Any torch / ONNX / TensorRT checkpoint | none | [`generic.yaml`](../../examples/generic.yaml) | no |  | [generic.md](generic.md) |
| `lerobot` | LeRobot **v0.6.2** single-observation policies such as ACT | [huggingface/lerobot](https://github.com/huggingface/lerobot) | [`lerobot/act_aloha.yaml`](../../examples/lerobot/act_aloha.yaml) | no | ACT ALOHA: chunk shapes over HTTP / WS | [lerobot.md](lerobot.md) |
| `openpi` | π₀, π₀.₅, π₀-FAST from Physical Intelligence (JAX or PyTorch) | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | [`openpi/pi05_libero.yaml`](../../examples/openpi/pi05_libero.yaml) | no | π₀.₅ LIBERO: 97.05% mean over 4 suites (openpi: 96.85%) | [openpi.md](openpi.md) |
| `gr00t` | NVIDIA GR00T **N1.6** / N1.7 | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | [`gr00t/n1d6_gr1.yaml`](../../examples/gr00t/n1d6_gr1.yaml) | no | N1.6 RoboCasa GR-1: 5 / 10 episodes | [gr00t.md](gr00t.md) |
| `starvla` | StarVLA `baseframework` checkpoints (QwenGR00T, QwenOFT, ...) | [starVLA/starVLA](https://github.com/starVLA/starVLA) | [`starvla/qwengr00t_gr1.yaml`](../../examples/starvla/qwengr00t_gr1.yaml) | no | QwenGR00T RoboCasa GR-1: 37 / 50 (StarVLA: 0.58–0.74) | [starvla.md](starvla.md) |
| `xpolicylab` | Any XPolicyLab policy (`ModelTemplate` interface) | [XPolicyLab/XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) | [`xpolicylab/demo_g1.yaml`](../../examples/xpolicylab/demo_g1.yaml) | yes | `demo_policy` on the MuJoCo G1 | [xpolicylab.md](xpolicylab.md) |
| `rlinf` | π₀ / π₀.₅ in RLinf's PyTorch reimplementation | [RLinf/RLinf](https://github.com/RLinf/RLinf) | [`rlinf/pi05_libero.yaml`](../../examples/rlinf/pi05_libero.yaml) | no | Pi05-LIBERO-SFT ran LIBERO spatial | [rlinf.md](rlinf.md) |
| `pokebot` | Pokebot's cloud model `poke-aurora` through RoboAPI (HTTP, no local weights) | [RoboAPI docs](https://developers.pokebot.com/docs/roboapi/latest) | [`pokebot/aurora.yaml`](../../examples/pokebot/aurora.yaml) | yes | One real turn: a (40, 8) pose block in 1.7 s | [pokebot.md](pokebot.md) |
| `showharness` | Show-Harness LoRA VLMs (Qwen3.5 0.8B–9B, Gemma4-E4B), one motion token per step, through a vLLM server | [showlab/Show-Harness](https://github.com/showlab/Show-Harness) | [`showharness/qwen3_5_2b.yaml`](../../examples/showharness/qwen3_5_2b.yaml) | yes | Offline tests against a fake server only | [showharness.md](showharness.md) |
| `pear` | PEAR's Qwen3.8-27B: one end-effector pose change per chat turn, through a vLLM server | [mit-han-lab/pear](https://github.com/mit-han-lab/pear) | [`pear/qwen3_8_27b_libero.yaml`](../../examples/pear/qwen3_8_27b_libero.yaml) | yes | Offline tests against a fake server only | [pear.md](pear.md) |

**Stateful** model types keep state between requests (an observation window, the
policy's own buffers). The server serves one session at a time for them and
reports `stateful: true` in `/metadata`; see the
[Architecture](../architecture.md) and the
[XPolicyLab guide](xpolicylab.md).

## General workflow

1. **One environment per model.** Each model type pins its own torch /
   transformers / jax versions, and they conflict. Install the model type's own
   code by its instructions, then hiVLA into the same environment:
   `pip install "hivla[server,client]"`.
2. **Check the config without loading weights:**
   `hivla inspect --config <path>`, with a file from the repository's
   [`examples/`](../../examples/README.md) or your own YAML.
3. **Serve it.** In the model's environment, `hivla serve --config ...`. From
   any other environment with hiVLA, add a `launch.env` section to the config
   and run `hivla launch --config ...`: it starts the server with that env's
   Python and waits until `/health` answers.
4. **Drive a robot.** From the robot's environment, `hivla.robot.run_episode`
   runs a hiRobot `Robot` against the server with only `hivla[client]`
   installed; hiAgent does the same inside its agent loop. See
   [Drive a hiRobot robot](../getting_started.md#drive-a-hirobot-robot).

Every model type maps the same observation fields (`joint_pos`, `images`,
`instruction`, ...) and returns the same chunk fields (`joint_targets`,
`ee_targets`, `gripper`, `mode`), so the caller does not change between them.
Two config options shared by all model types adjust the robot side:
`policy.state_layout` builds `joint_pos` from other observation fields, and
`policy.gripper_range` maps the model's gripper values to hiRobot's opening
(0 closed, 1 open). Both are described in the
[API reference](../api.md#serving-config).

## Adding a model type

A new model type is one `ModelAdapter` (which backend, which transforms) and
usually one backend class. See [Models](../api.md#models) in
the API reference, and use an existing guide here as the template for its doc.
