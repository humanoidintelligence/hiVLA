# 👋 hiVLA: A Unified Serving Layer for Deploying Diverse VLA Models

<div align="center">

**Author:** [The Humanoid Intelligence Team](https://humanoidintelligence.github.io)

[OpenMOSS Group](https://openmoss.ai) / [Shanghai Innovation Institute](https://www.sii.edu.cn/) / [Fudan University](https://www.fudan.edu.cn/en/)

**English** | [简体中文](./README.zh-CN.md) · **Docs:** [Model families](docs/families/README.md) · [Getting started](docs/getting_started.md) · [Architecture](docs/architecture.md) · [Performance](docs/performance.md) · [API reference](docs/api.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

**Companions:** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiTool](https://github.com/humanoidintelligence/hiTool) · [hiAgent](https://github.com/humanoidintelligence/hiAgent) · [hiApp](https://github.com/humanoidintelligence/hiApp)

<!-- families-gallery:start -->

<table>
<tr><td align="center"><a href="docs/families/lerobot.md"><img src="assets/families/lerobot.png" width="120" alt="LeRobot"></a><br><sub>LeRobot</sub></td><td align="center"><a href="docs/families/openpi.md"><img src="assets/families/openpi.png" width="120" alt="openpi"></a><br><sub>openpi</sub></td><td align="center"><a href="docs/families/gr00t.md"><img src="assets/families/gr00t.png" width="120" alt="GR00T"></a><br><sub>GR00T</sub></td><td align="center"><a href="docs/families/starvla.md"><img src="assets/families/starvla.png" width="120" alt="StarVLA"></a><br><sub>StarVLA</sub></td><td align="center"><a href="docs/families/xpolicylab.md"><img src="assets/families/xpolicylab.png" width="120" alt="XPolicyLab"></a><br><sub>XPolicyLab</sub></td><td align="center"><a href="docs/families/rlinf.md"><img src="assets/families/rlinf.png" width="120" alt="RLinf"></a><br><sub>RLinf</sub></td><td align="center"><a href="docs/families/pokebot.md"><img src="assets/families/pokebot.png" width="120" alt="PokeBot"></a><br><sub>PokeBot</sub></td></tr>
<tr><td align="center"><a href="docs/families/lerobot.md"><img src="assets/families/lerobot.gif" width="120" alt="LeRobot on LIBERO"></a><br><sub>LIBERO</sub></td><td align="center"><a href="docs/families/openpi.md"><img src="assets/families/openpi.gif" width="120" alt="openpi on LIBERO"></a><br><sub>LIBERO</sub></td><td align="center"><a href="docs/families/gr00t.md"><img src="assets/families/gr00t.gif" width="120" alt="GR00T on RoboCasa GR-1"></a><br><sub>RoboCasa GR-1</sub></td><td align="center"><a href="docs/families/starvla.md"><img src="assets/families/starvla.gif" width="120" alt="StarVLA on RoboCasa GR-1"></a><br><sub>RoboCasa GR-1</sub></td><td align="center"><a href="docs/families/xpolicylab.md"><img src="assets/families/xpolicylab.gif" width="120" alt="XPolicyLab on RoboCasa GR-1"></a><br><sub>RoboCasa GR-1</sub></td><td align="center"><a href="docs/families/rlinf.md"><img src="assets/families/rlinf.gif" width="120" alt="RLinf on LIBERO"></a><br><sub>LIBERO</sub></td><td align="center"><a href="docs/families/pokebot.md"><img src="assets/families/pokebot.gif" width="120" alt="PokeBot on LIBERO"></a><br><sub>LIBERO</sub></td></tr>
</table>

<!-- families-gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>Contents</b></summary>

- [Introduction](#introduction)
- [Architecture](#architecture)
- [Repository structure](#repository-structure)
- [Supported models](#supported-models)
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

- **One interface, many model families**: LeRobot, openpi, GR00T, StarVLA,
  XPolicyLab, RLinf and plain torch / ONNX / TensorRT checkpoints share one
  request and reply format, so the caller does not change when the model does.
- **One environment per model**: each family keeps its own torch / jax
  versions; `hivla launch` starts the server with that environment's Python
  from wherever you are.
- **Decoupled from the robot**: requests and replies use
  [hiRobot](https://github.com/humanoidintelligence/hiRobot)'s `Observation`
  and `ActionChunk` fields. One VLA serves several robots with a config per
  robot (XPolicyLab's `demo_policy`: Unitree G1 and dual UR5e), and one robot
  calls several VLAs (the Fourier GR-1 in RoboCasa: GR00T N1.6 and StarVLA).
- **Natively agent friendly**: `hivla mcp` serves a model to an LLM agent such
  as Claude Code; it returns a chunk and never moves the robot itself.
- **Fast serving**: dynamic batching, a repeat-observation cache,
  `torch.compile`, an async engine, and `hivla route` to put a pool of GPUs
  behind one address.
- **Detailed docs**: each family has a guide (environment, config keys, how
  fields reach the model, what was verified, pitfalls), and every endpoint and
  call is in the API reference.

> [!WARNING]
> **Status: early development.** APIs are unstable and may change.
>
> **Safety on real robots.** The action chunks hiVLA serves reach a robot through
> hiRobot (from `hivla.robot` or hiAgent), and a robot under software control
> can injure people and damage itself. Read this repository carefully before running it on hardware,
> and hiRobot's [setup guide](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)
> for your robot.
> Debug in simulation until it works, then move to the real robot step by step:
> read-only first, then the robot hung on a gantry at low gains, with an e-stop
> within reach and nobody inside the robot's reach.

## Architecture

![hiVLA architecture, drawn like a server: the model on top, callers at the bottom, and a request travelling up. On top, the model code (lerobot, openpi, Isaac-GR00T, starVLA, XPolicyLab, RLinf) and checkpoints that the backends load. Inside hiVLA, from the top: the ModelBackend (native families lerobot, openpi, gr00t, starvla, xpolicylab, rlinf in their own env, or generic on the runtimes torch, onnx, tensorrt, echo, remote), VlaPolicy (input transforms ConcatState, RenameKeys and the family's transforms, the backend, then the family's output transforms, RenameKeys, GripperToOpening and the chunk check against hiRobot's ActionChunk rules), the InferenceEngine (observation cache, dynamic batching, one session at a time for a stateful model), the Server (/act, /reset, /observe, /ws, /metadata, /health, optional api_key), the network (JSON or msgpack, no pickle) and two callers side by side: hivla mcp (the MCP server, with the tools describe_model, predict_actions and reset_session; it returns one chunk without executing it and holds no robot; it reaches the Server with --endpoint or builds its own engine with --config) and hivla.client (VlaClient over HTTP, VlaWsClient over WebSocket, in the robot's process, where hivla.robot.run_episode drives a hiRobot Robot: get_observation, /act, send_action). On the right, configs/*.yaml (a path or a built-in name) become a ModelSpec, a FamilyAdapter and build_engine, which builds the stack; beside it /metadata, hivla.protocol, hivla inspect and AsyncInferenceEngine. On the left, one env per family (hivla launch starts it from any env) and the optional hivla route gateway in front of a pool. At the bottom, hiAgent (or any MCP client, such as Claude Code) sends observations to hivla mcp over MCP (stdio or streamable HTTP) and gets action chunks back, then runs them on the robot itself through hiRobot's own MCP server (get_observation, send_actions). hiRobot exchanges observations and actions with hivla.client through hivla.robot, in-process. The companions are optional: the server and hivla mcp import neither, hivla.robot imports hiRobot only when it runs, and everywhere else hiVLA follows hiRobot's Observation / ActionChunk field names and rules without importing it.](assets/architecture.png)

The caller sends a plain observation and gets back a ready-to-run action chunk;
resizing, normalization, tokenization, the forward pass and unnormalization all
happen on the server. A YAML config builds the stack: `ModelSpec` →
`FamilyAdapter` → `ModelBackend` → `VlaPolicy` → `InferenceEngine` → `Server`.
The request path, the core concepts and the repository tree are in
[Architecture](docs/architecture.md).

## Repository structure

<details>
<summary><b>Show the tree</b></summary>

```
hiVLA/
├── src/hivla/
│   ├── client.py            # VlaClient / VlaWsClient (no model dependencies)
│   ├── protocol.py          # wire format (JSON + base64, or msgpack)
│   ├── robot.py             # run_episode: a hiRobot Robot against a server
│   ├── cli.py               # `hivla serve` / `launch` / `inspect` / `route` / `configs`
│   ├── core/
│   │   ├── spec.py          # ModelSpec: one served model
│   │   ├── config.py        # config by path or built-in name, ${VAR} expansion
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
│   ├── families/            # one file per model family: its adapter and backend
│   │   ├── base.py          # FamilyAdapter interface
│   │   ├── generic.py       # hiVLA loads the checkpoint through a runtime
│   │   ├── lerobot.py, openpi.py, gr00t.py, starvla.py, xpolicylab.py, rlinf.py
│   │   ├── pokebot.py       # Pokebot's cloud RoboAPI over HTTP
│   │   └── native.py        # adapter for any package with an obs -> action factory
│   └── configs/             # built-in configs, one per served checkpoint (`hivla configs`)
├── scripts/
│   ├── smoke_gr00t_n1d6.py, smoke_lerobot_act.py  # GPU smoke tests (in-process or over the network)
│   └── fetch_parallel.py    # parallel checkpoint downloads
├── tests/                   # pytest suite; model families are faked, no GPU needed
├── docs/
│   ├── getting_started.md   # beyond the README: a real model, GR00T worked example, robots, MCP
│   ├── architecture.md      # the request path, core concepts and this tree
│   ├── performance.md       # serving benchmarks: one server, and a pool behind `hivla route`
│   ├── add_a_model.md       # a config, a family or a FamilyAdapter for a new model
│   ├── api.md               # API reference
│   └── families/            # one guide per model family
│                            # (each with a Chinese twin, *.zh-CN.md)
├── CHANGELOG.md             # changes in each release (CHANGELOG.zh-CN.md: Chinese)
└── CONTRIBUTING.md          # what each kind of change needs
```

</details>

What changed in each release is in [CHANGELOG.md](CHANGELOG.md).

## Supported models

Eight families: `generic`, `lerobot`, `openpi`, `gr00t`, `starvla`,
`xpolicylab`, `rlinf` and `pokebot`. Their models, built-in configs, what has
been verified and a guide for each are in [Model families](docs/families/README.md).

## Quick start

**Try it without a model.** The `echo` backend returns a zero action chunk, so you can try the server and
the client with no checkpoint, GPU, or deep-learning stack:

```bash
git clone https://github.com/humanoidintelligence/hiVLA.git && cd hiVLA
pip install -e ".[server,client]"
hivla serve --config echo_example         # HTTP + WebSocket on :8000
```

From another shell:

```bash
curl localhost:8000/health      # {"status":"ok"}
curl localhost:8000/metadata    # what the model expects and returns
```

```python
import numpy as np
from hivla.client import VlaClient

client = VlaClient("http://localhost:8000")
client.reset()                  # fetches /metadata into client.metadata
chunk = client.act({
    "joint_pos": np.zeros(7, np.float32),
    "images": {"head": np.zeros((224, 224, 3), np.uint8)},
    "instruction": "pick up the cube",
})
print(chunk["mode"], chunk["joint_targets"].shape)   # position (16, 7)
```

`VlaWsClient` has the same methods over one persistent WebSocket connection.
`reset()` also starts an episode on the server, which a stateful model
(XPolicyLab) needs before the first `act`.
The observation fields and the chunk fields are listed in the
[API reference](docs/api.md#wire-format).

## Next steps

| To | Read |
|---|---|
| See the interface: `/act`, the observation and chunk fields, `hivla.client` | [API reference](docs/api.md#wire-format) |
| Serve a real model: install, `hivla launch`, the GR00T worked example | [Getting started](docs/getting_started.md#install-for-a-real-model), [Model families](docs/families/README.md) |
| Run a served model on a robot | [Getting started](docs/getting_started.md#drive-a-hirobot-robot) |
| Give a model to an AI agent | [Getting started](docs/getting_started.md#ai-agents-mcp), [API reference](docs/api.md#mcp-server) |
| Serve faster, or many GPUs behind one address | [Performance](docs/performance.md), [API reference](docs/api.md#router) |
| Add a model or a family | [Add a new model](docs/add_a_model.md), [Contributing](CONTRIBUTING.md) |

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

[Apache License 2.0](LICENSE). See [LICENSE](LICENSE) for the full terms.
