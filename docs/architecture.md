# Architecture

**English** | [简体中文](./architecture.zh-CN.md)

The caller sends a plain observation and gets back a ready-to-run action chunk.
All model-specific processing happens on the server, the same split openpi and
GR00T use for their own deployments. The caller's client
does not change when you switch models, and it needs only numpy plus an HTTP /
WebSocket library (`hivla[client]`), none of the model's dependencies.

![hiVLA architecture, drawn like a server: the model on top, callers at the bottom, and a request travelling up. On top, the model code (lerobot, openpi, Isaac-GR00T, starVLA, XPolicyLab, RLinf) and checkpoints that the backends load. Inside hiVLA, from the top: the ModelBackend (native families lerobot, openpi, gr00t, starvla, xpolicylab, rlinf in their own env, or generic on the runtimes torch, onnx, tensorrt, echo, remote), VlaPolicy (input transforms ConcatState, RenameKeys and the family's transforms, the backend, then the family's output transforms, RenameKeys, GripperToOpening and the chunk check against hiRobot's ActionChunk rules), the InferenceEngine (observation cache, dynamic batching, one session at a time for a stateful model), the Server (/act, /reset, /observe, /ws, /metadata, /health, optional api_key), the network (JSON or msgpack, no pickle) and two callers side by side: hivla mcp (the MCP server, with the tools describe_model, predict_actions and reset_session; it returns one chunk without executing it and holds no robot; it reaches the Server with --endpoint or builds its own engine with --config) and hivla.client (VlaClient over HTTP, VlaWsClient over WebSocket, in the robot's process, where hivla.robot.run_episode drives a hiRobot Robot: get_observation, /act, send_action). On the right, configs/*.yaml (a path or a built-in name) become a ModelSpec, a FamilyAdapter and build_engine, which builds the stack; beside it /metadata, hivla.protocol, hivla inspect and AsyncInferenceEngine. On the left, one env per family (hivla launch starts it from any env) and the optional hivla route gateway in front of a pool. At the bottom, hiAgent (or any MCP client, such as Claude Code) sends observations to hivla mcp over MCP (stdio or streamable HTTP) and gets action chunks back, then runs them on the robot itself through hiRobot's own MCP server (get_observation, send_actions). hiRobot exchanges observations and actions with hivla.client through hivla.robot, in-process. The companions are optional: the server and hivla mcp import neither, hivla.robot imports hiRobot only when it runs, and everywhere else hiVLA follows hiRobot's Observation / ActionChunk field names and rules without importing it.](../assets/architecture.png)

Read the diagram from the bottom up, the way a request travels:

1. **`hivla.client`** (`VlaClient` over HTTP, `VlaWsClient` over WebSocket)
   encodes the observation and sends it, as JSON (arrays in base64) or msgpack
   (arrays as raw bytes). Nothing is pickled. **`hivla mcp`** sits beside it:
   with `--endpoint` it sends the agent's observation the same way and returns
   the chunk as an MCP tool result.
2. **`Server`** receives it on `/act` or `/ws`. `/metadata` tells the caller what
   the model expects and returns (cameras, state layout, joint names, action
   horizon, whether it is stateful) and `/health` is for probes. `/reset` starts
   an episode and `/observe` hands a stateful model one observation without
   asking for a chunk. With `server.api_key` set, `/act`, `/reset` and
   `/observe` require the key; `/ws` does not check it yet, so keep the port on
   a trusted network.
3. **`InferenceEngine`** replays the cached chunk if the observation repeats,
   and groups concurrent requests into one batch. For a stateful model it
   instead serves one session at a time: the one that called `reset` last
   (an HTTP client's `X-Hivla-Session` header, or one WebSocket connection).
   `AsyncInferenceEngine` is the in-process variant that predicts the next chunk
   in the background.
4. **`VlaPolicy`** runs the input transforms, the backend, then the output
   transforms. It finally checks that the chunk is one hiRobot can execute:
   a known control mode, consistent shapes, one horizon.
5. **`ModelBackend`** runs the model: the family's own pipeline, or for
   `generic` a torch / ONNX / TensorRT session. `echo` returns zeros and
   `remote` forwards to another hiVLA server.

A YAML config builds the whole stack: it is parsed into a **`ModelSpec`**, the
spec's family picks a **`FamilyAdapter`** (which backend and transforms to use),
and `build_engine` assembles the layers above.

Core concepts:

| Concept | Responsibility |
| --- | --- |
| `ModelSpec` | Everything about one served model: family, checkpoint, backend, action horizon, normalization stats, transforms. Built from a YAML config. |
| `FamilyAdapter` | What is specific to one model family: how to load and run it, and how its keys map to hiRobot's. |
| `ModelBackend` | Runs one model format (`echo` / `torch` / `onnx` / `tensorrt` / `remote`, or a family's own pipeline). Arrays in, arrays out. |
| `Transform` | One step `dict -> dict` (rename, normalize, pad, slice, sin/cos encode, resize). Chained into the input and output pipelines. |
| `VlaPolicy` | Runs input transforms, the backend and output transforms, then checks the chunk. |
| `InferenceEngine` | Owns the policy while serving: warm-up, the repeat-observation cache, dynamic batching. `AsyncInferenceEngine` predicts in a background worker. |
| `Server` | Exposes the engine over HTTP (`/act`, `/reset`, `/observe`, `/metadata`, `/health`) and WebSocket (`/ws`) with one wire format. |

## Repository structure

```
hiVLA/
├── src/hivla/
│   ├── client.py            # VlaClient / VlaWsClient (no model dependencies)
│   ├── protocol.py          # wire format (JSON + base64, or msgpack)
│   ├── robot.py             # run_episode: a hiRobot Robot against a server
│   ├── bench.py             # HiVlaPolicy: the `hivla` policy for hiBench
│   ├── cli.py               # `hivla serve` / `launch` / `inspect` / `route` / `configs` / `mcp`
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

What changed in each release is in [CHANGELOG.md](../CHANGELOG.md).
