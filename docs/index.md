# hiVLA: A Unified Serving Layer for Deploying Diverse VLA Models

**English** | [简体中文](./index.zh-CN.md) · [GitHub](https://github.com/humanoidintelligence/hiVLA) · [Changelog](../CHANGELOG.md)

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

![hiVLA architecture: the model code and checkpoints on top; inside hiVLA the ModelBackend, VlaPolicy with its transforms, the InferenceEngine and the Server; at the bottom the callers, hivla mcp for AI agents and hivla.client in the robot's process.](../assets/architecture.png)

> [!WARNING]
> **Status: early development.** APIs are unstable and may change.
>
> **Safety on real robots.** The action chunks hiVLA serves reach a robot through
> hiRobot (from `hivla.robot` or hiAgent), and a robot under software control
> can injure people and damage itself. Before running on hardware, read
> hiRobot's [setup guide](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)
> for your robot. Debug in simulation first, then go step by step: read-only,
> then hung on a gantry at low gains, with an e-stop within reach and nobody
> inside the robot's reach.

## Install

Install hiVLA into the model's environment, then let `hivla setup` check what a
config needs there (Python, packages, GPU / CUDA / torch, environment
variables, weights). It pip-installs what it can and prints the command for the
rest; see [Getting started](getting_started.md#check-an-environment-with-hivla-setup).

```bash
pip install 'hivla[server,client]'   # from PyPI
# from source: git clone https://github.com/humanoidintelligence/hiVLA.git && pip install -e './hiVLA[server,client]'
git clone https://github.com/humanoidintelligence/hiVLA.git && cd hiVLA   # for the example configs in examples/
hivla setup <config> --check   # what's missing, and how to get it; drop --check to install it
```

## Quick start

The `echo` backend returns a zero action chunk, so no checkpoint, GPU or
deep-learning stack is needed:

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
[Getting started](getting_started.md) goes on from here.

## Pages

| Page | What is in it |
| --- | --- |
| [Getting started](getting_started.md) | A real model in its own environment, `hivla setup`, the GR00T worked example, robots, hiBench, AI agents |
| [Models](models/README.md) | One guide per model type: environment, config keys, what was verified, pitfalls |
| [Architecture](architecture.md) | The request path and the core concepts, from config to server |
| [Performance](performance.md) | Batching, the observation cache, `torch.compile`, `hivla route` over many GPUs |
| [API reference](api.md) | Every endpoint, call, config key and CLI command |
| [Add a model](add_a_model.md) | A new checkpoint or a new model type |
