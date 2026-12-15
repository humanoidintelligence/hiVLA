# 👋 hiVLA: A Unified Serving Layer for Deploying Diverse VLA Models

<div align="center">

**Author:** [The Humanoid Intelligence Team](https://humanoidintelligence.github.io)

[OpenMOSS Group](https://openmoss.ai) / [Shanghai Innovation Institute](https://www.sii.edu.cn/) / [Fudan University](https://www.fudan.edu.cn/en/)

**English** | [简体中文](./README.zh-CN.md) · **Docs:** [Models](docs/models/README.md) · [Getting started](docs/getting_started.md) · [Architecture](docs/architecture.md) · [Performance](docs/performance.md) · [API reference](docs/api.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [PyPI](https://pypi.org/project/hivla/)

**Companions:** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiTool](https://github.com/humanoidintelligence/hiTool) · [hiAgent](https://github.com/humanoidintelligence/hiAgent) · [hiUI](https://github.com/humanoidintelligence/hiUI)

<!-- models-gallery:start -->

<table>
<tr><td align="center"><a href="docs/models/lerobot.md"><img src="assets/models/lerobot.png" width="120" alt="LeRobot"></a><br><sub>LeRobot</sub></td><td align="center"><a href="docs/models/openpi.md"><img src="assets/models/openpi.png" width="120" alt="openpi"></a><br><sub>openpi</sub></td><td align="center"><a href="docs/models/gr00t.md"><img src="assets/models/gr00t.png" width="120" alt="GR00T"></a><br><sub>GR00T</sub></td><td align="center"><a href="docs/models/starvla.md"><img src="assets/models/starvla.png" width="120" alt="StarVLA"></a><br><sub>StarVLA</sub></td></tr>
<tr><td align="center"><a href="docs/models/rlinf.md"><img src="assets/models/rlinf.png" width="120" alt="RLinf"></a><br><sub>RLinf</sub></td><td align="center"><a href="docs/models/xpolicylab.md"><img src="assets/models/xpolicylab.png" width="120" alt="XPolicyLab"></a><br><sub>XPolicyLab</sub></td><td align="center"><a href="docs/models/pokebot.md"><img src="assets/models/pokebot.png" width="120" alt="PokeBot"></a><br><sub>PokeBot</sub></td><td align="center"><a href="docs/models/showharness.md"><img src="assets/models/showharness.png" width="120" alt="Show-Harness"></a><br><sub>Show-Harness</sub></td></tr>
<tr><td align="center"><a href="docs/models/pear.md"><img src="assets/models/pear.png" width="120" alt="PEAR"></a><br><sub>PEAR</sub></td><td align="center"><a href="docs/models/README.md"><img src="assets/models/more.png" width="120" alt="See all →"></a><br><sub>See all →</sub></td></tr>
</table>

<!-- models-gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>Contents</b></summary>

- [Introduction](#introduction)
- [Architecture](#architecture)
- [Unified interface](#unified-interface)
- [Supported models, benchmarks and robots](#supported-models-benchmarks-and-robots)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Next steps](#next-steps)
- [Contact](#contact)
- [Citation](#citation)
- [License](#license)

</details>

<!-- /toc -->

## Introduction

hiVLA serves vision-language-action (VLA) models over the network. You point
it at a checkpoint and start `hivla serve`; a robot-side caller sends an
observation (joint state, camera images, an instruction) and gets back a chunk
of actions to execute. Everything model-specific runs on the server.

- **One interface, many models**: the caller does not change when the
  model does.
- **One environment per model**: each model type keeps its own torch / jax
  versions; `hivla launch` starts the server with that environment's Python.
- **Decoupled from the robot**: requests and replies use
  [hiRobot](https://github.com/humanoidintelligence/hiRobot)'s `Observation`
  and `ActionChunk` fields. One VLA serves several robots (XPolicyLab's
  `demo_policy`: Unitree G1 and dual UR5e), and one robot calls several VLAs
  (the Fourier GR-1 in RoboCasa: GR00T N1.6 and StarVLA).
- **Natively agent friendly**: `hivla mcp` serves a model to an LLM agent such
  as Claude Code.
- **Fast serving**: dynamic batching, a repeat-observation cache,
  `torch.compile`, an async engine, and `hivla route` for a pool of GPUs.
- **Detailed docs**: a guide per model type (environment, config keys, what was
  verified, pitfalls) and an API reference for every endpoint and call.

> [!WARNING]
> **Status: early development.** APIs are unstable and may change.
>
> **Safety on real robots.** The action chunks hiVLA serves reach a robot through
> hiRobot (from `hivla.robot` or hiAgent), and a robot under software control
> can injure people and damage itself. Before running on hardware, read this
> repository and hiRobot's [setup guide](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)
> for your robot. Debug in simulation first, then go step by step: read-only,
> then hung on a gantry at low gains, with an e-stop within reach and nobody
> inside the robot's reach.

## Architecture

![hiVLA architecture, drawn like a server: the model on top, callers at the bottom, and a request travelling up. On top, the model code (lerobot, openpi, Isaac-GR00T, starVLA, XPolicyLab, RLinf) and checkpoints that the backends load. Inside hiVLA, from the top: the ModelBackend (native model types lerobot, openpi, gr00t, starvla, xpolicylab, rlinf in their own env, or generic on the runtimes torch, onnx, tensorrt, echo, remote), VlaPolicy (input transforms ConcatState, RenameKeys and the model type's transforms, the backend, then the model type's output transforms, RenameKeys, GripperToOpening and the chunk check against hiRobot's ActionChunk rules), the InferenceEngine (observation cache, dynamic batching, one session at a time for a stateful model), the Server (/act, /reset, /observe, /ws, /metadata, /health, optional api_key), the network (JSON or msgpack, no pickle) and two callers side by side: hivla mcp (the MCP server, with the tools describe_model, predict_actions and reset_session; it returns one chunk without executing it and holds no robot; it reaches the Server with --endpoint or builds its own engine with --config) and hivla.client (VlaClient over HTTP, VlaWsClient over WebSocket, in the robot's process, where hivla.robot.run_episode drives a hiRobot Robot: get_observation, /act, send_action). On the right, a YAML config (a path, such as examples/<type>/*.yaml) becomes a ModelSpec, a ModelAdapter and build_engine, which builds the stack; beside it /metadata, hivla.protocol, hivla inspect and AsyncInferenceEngine. On the left, one env per model type (hivla launch starts it from any env) and the optional hivla route gateway in front of a pool. At the bottom, hiAgent (or any MCP client, such as Claude Code) sends observations to hivla mcp over MCP (stdio or streamable HTTP) and gets action chunks back, then runs them on the robot itself through hiRobot's own MCP server (get_observation, send_actions). hiRobot exchanges observations and actions with hivla.client through hivla.robot, in-process. The companions are optional: the server and hivla mcp import neither, hivla.robot imports hiRobot only when it runs, and everywhere else hiVLA follows hiRobot's Observation / ActionChunk field names and rules without importing it.](assets/architecture.png)

Resizing, normalization, tokenization, the forward pass and unnormalization all
happen on the server. A YAML config builds the stack: `ModelSpec` →
`ModelAdapter` → `ModelBackend` → `VlaPolicy` → `InferenceEngine` → `Server`.
The request path and the core concepts are in [Architecture](docs/architecture.md).

## Unified interface

Every model is served behind the same API: the caller sends hiRobot's
`Observation` fields and gets back hiRobot's `ActionChunk` fields, whatever the
model type. Switching models changes only the config file.

| Piece | What it is |
|---|---|
| [`hivla serve --config <path>`](docs/api.md#cli) | Builds the model from a YAML config (examples in [`examples/`](examples/README.md)) and serves it; `hivla launch` does it with the Python of the model's own env |
| [Network API](docs/api.md#network-api) | `POST /act` (observation in, chunk out), `/reset`, `/observe`, `GET /metadata`, `/health`, `WS /ws`; [wire format](docs/api.md#wire-format) JSON or msgpack, never pickle |
| [`hivla.client`](docs/api.md#clients-hivlaclient) | `VlaClient` (HTTP) and `VlaWsClient` (WebSocket): `reset()`, `act(obs)`, `observe(obs)`; needs only `hivla[client]` |
| [`hivla.robot.run_episode`](docs/getting_started.md#drive-a-hirobot-robot) | `run_episode(robot, client, max_steps)` runs a served model on a hiRobot `Robot` |
| [`hivla mcp`](docs/api.md#mcp-server) | MCP tools `describe_model`, `predict_actions`, `reset_session` for an LLM agent; it predicts and never moves a robot |
| [`hivla route`](docs/api.md#router) | A gateway with the same API in front of a pool of servers |
| [`build_engine`](docs/api.md#building-an-engine) | The same stack in your own process, no server |

## Supported models, benchmarks and robots

- **Models:** `generic` (torch / ONNX / TensorRT), `lerobot` (ACT), `openpi` (π₀ / π₀.₅ / π₀-FAST), `gr00t` (N1.6 / N1.7), `starvla` (QwenGR00T, QwenOFT, ...), `xpolicylab` (any XPolicyLab policy), `rlinf` (π₀ / π₀.₅), `pokebot` (cloud `poke-aurora`), `showharness` (Show-Harness VLMs via vLLM), `pear` (PEAR's Qwen3.8-27B via vLLM)
- **Benchmarks:** LIBERO (π₀.₅ 97.05% over 4 suites), RoboCasa GR-1 (GR00T N1.6 5 / 10, QwenGR00T 37 / 50), hiBench suites through [`examples/benchmark/hibench_policy.py`](examples/benchmark/hibench_policy.py) (run on LIBERO)
- **Robots:** any hiRobot `Robot`: Unitree G1 in MuJoCo, LIBERO's arm and the RoboCasa GR-1 in simulation, dual UR5e (chunk shapes only); no real robot yet

Numbers were measured with hiVLA; `lerobot` and `pokebot` have only chunk-shape or single-request checks, `showharness` and `pear` only offline tests, and `generic` no recorded run (details per model type in [Models](docs/models/README.md)).

## Repository structure

<details>
<summary><b>Show the tree</b></summary>

```
hiVLA/
├── src/hivla/
│   ├── client.py            # VlaClient / VlaWsClient (no model dependencies)
│   ├── protocol.py          # wire format (JSON + base64, or msgpack)
│   ├── robot.py             # run_episode: a hiRobot Robot against a server
│   ├── cli.py               # `hivla serve` / `launch` / `inspect` / `route` / `setup` / `mcp`
│   ├── core/
│   │   ├── spec.py          # ModelSpec: one served model
│   │   ├── config.py        # load a config by path, ${VAR} expansion
│   │   ├── transforms.py    # Transform steps
│   │   ├── policy.py        # VlaPolicy: input transforms → backend → output transforms → chunk check
│   │   └── build.py         # config → ModelSpec → backend → policy → engine
│   ├── serving/
│   │   ├── engine.py        # InferenceEngine / AsyncInferenceEngine: cache, batching, sessions
│   │   ├── server.py        # FastAPI app: /act, /reset, /observe, /metadata, /health, /ws
│   │   ├── router.py        # `hivla route` and its routing policies
│   │   ├── mcp.py           # `hivla mcp`: the model's tools over MCP
│   │   └── launch.py        # `hivla launch`: serve a model with its own env's Python
│   ├── runtimes/            # run one checkpoint format (used by `generic`)
│   │   ├── base.py          # ModelBackend interface
│   │   ├── echo.py          # dependency-free test backend
│   │   ├── torch.py, onnx.py, tensorrt.py
│   │   └── remote.py        # forwards to another hiVLA server
│   └── models/              # one directory per model type (transformers-style layout)
│       ├── base.py          # ModelAdapter interface, ModelSetup
│       ├── native.py        # adapter for any package with an obs -> action factory
│       ├── generic/         # hiVLA loads the checkpoint through a runtime
│       ├── openpi/          # modeling_openpi.py: its adapter and backend
│       ├── lerobot/, gr00t/, starvla/, xpolicylab/, rlinf/
│       ├── pokebot/         # Pokebot's cloud RoboAPI over HTTP
│       ├── showharness/     # Show-Harness VLMs through a vLLM server
│       └── pear/            # PEAR through a vLLM server
├── examples/                # serving configs to copy (not in the wheel; --config takes a path)
│   ├── echo.yaml, generic.yaml, router.yaml
│   ├── <type>/<checkpoint>.yaml   # e.g. openpi/pi05_libero.yaml, gr00t/n1d6_gr1.yaml
│   └── benchmark/
│       ├── hibench_policy.py  # HiVlaPolicy: the hiBench policy (glue; hivla does not import hiBench)
│       └── hibench_libero.sh  # starts hivla serve and runs hiBench's LIBERO with HiVlaPolicy
├── scripts/
│   ├── smoke_gr00t_n1d6.py, smoke_lerobot_act.py  # GPU smoke tests (in-process or over the network)
│   └── fetch_parallel.py    # parallel checkpoint downloads
├── tests/                   # pytest suite; model types are faked, no GPU needed
├── docs/
│   ├── getting_started.md   # beyond the README: a real model, GR00T worked example, robots, MCP
│   ├── architecture.md      # the request path, core concepts and this tree
│   ├── performance.md       # serving benchmarks: one server, and a pool behind `hivla route`
│   ├── add_a_model.md       # a config, a model type or a ModelAdapter for a new model
│   ├── api.md               # API reference
│   └── models/              # one guide per model type
│                            # (each with a Chinese twin, *.zh-CN.md)
├── CHANGELOG.md             # changes in each release (CHANGELOG.zh-CN.md: Chinese)
└── CONTRIBUTING.md          # what each kind of change needs
```

</details>

## Quick start

**Setup.** Install hiVLA into the model's environment, then let `hivla setup`
check what a config needs there (Python, packages, GPU / CUDA / torch,
environment variables, weights). It pip-installs what it can and prints the
command for the rest; see [Getting started](docs/getting_started.md#check-an-environment-with-hivla-setup).

```bash
pip install 'hivla[server,client]'   # from PyPI
# from source: git clone https://github.com/humanoidintelligence/hiVLA.git && pip install -e './hiVLA[server,client]'
git clone https://github.com/humanoidintelligence/hiVLA.git && cd hiVLA   # for the example configs in examples/
hivla setup <config> --check   # what's missing, and how to get it; drop --check to install it
```

**Try it without a model.** The `echo` backend returns a zero action chunk, so
no checkpoint, GPU or deep-learning stack is needed:

```bash
hivla serve --config examples/echo.yaml   # HTTP + WebSocket on :8000
curl localhost:8000/health          # from another shell: {"status":"ok"}
curl localhost:8000/metadata        # what the model expects and returns
```

```python
import numpy as np
from hivla.client import VlaClient

client = VlaClient("http://localhost:8000")
client.reset()                  # also fetches /metadata into client.metadata
chunk = client.act({
    "joint_pos": np.zeros(7, np.float32),
    "images": {"head": np.zeros((224, 224, 3), np.uint8)},
    "instruction": "pick up the cube",
})
print(chunk["mode"], chunk["joint_targets"].shape)   # position (16, 7)
```

`VlaWsClient` has the same methods over one WebSocket. `reset()` also starts an
episode, which a stateful model (XPolicyLab) needs before the first `act`.

## Next steps

| To | Read |
|---|---|
| Serve a real model: install, `hivla launch`, the GR00T worked example | [Getting started](docs/getting_started.md#install-for-a-real-model), [Models](docs/models/README.md) |
| Run a served model on a robot | [Getting started](docs/getting_started.md#drive-a-hirobot-robot) |
| Give a model to an AI agent | [Getting started](docs/getting_started.md#ai-agents-mcp) |
| Serve faster, or many GPUs behind one address | [Performance](docs/performance.md) |
| Add a checkpoint or a model type | [Add a new model](docs/add_a_model.md), [Contributing](CONTRIBUTING.md) |

## Contact

- [Peng Li](https://artpli.github.io): pengli.ds [at] gmail.com
- [Xipeng Qiu](https://xpqiu.github.io): xpqiu [at] fudan.edu.cn

## Citation

If you use hiVLA in your research, please cite it:

```bibtex
@misc{hivla,
  title  = {hiVLA: A Unified Serving Layer for Deploying Diverse VLA Models},
  author = {Li, Peng and Zhang, Yifei and Zhang, Haozhe and Qiu, Xipeng},
  year   = {2026},
  url    = {https://github.com/humanoidintelligence/hiVLA}
}
```

## License

[Apache License 2.0](LICENSE).
