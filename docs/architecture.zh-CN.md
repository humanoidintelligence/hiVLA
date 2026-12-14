# 架构

[English](./architecture.md) | **简体中文**

调用方发来一份原始的观测，拿回一段可以直接执行的 action chunk。所有和模型相关的处理都在服务端完成，
openpi 和 GR00T 自己部署时也是这样划分的。换模型时调用方的客户端不用改，而且它只需要 numpy 和一个
HTTP / WebSocket 库（`hivla[client]`），不需要模型的任何依赖。

![hiVLA 架构图，画法像一台服务器：模型在上，调用方在下，请求从下往上走。最上面是模型代码（lerobot、openpi、Isaac-GR00T、starVLA、XPolicyLab、RLinf）和后端加载的 checkpoint。hiVLA 内部从上往下：ModelBackend（原生模型类型 lerobot、openpi、gr00t、starvla、xpolicylab、rlinf，各在自己的环境里，或跑在 runtime torch、onnx、tensorrt、echo、remote 上的 generic）；VlaPolicy（输入 transform ConcatState、RenameKeys 和模型类型自己的 transform，然后是后端，再是模型类型自己的输出 transform、RenameKeys、GripperToOpening，最后按 hiRobot 的 ActionChunk 规则检查 chunk）；InferenceEngine（观测缓存、动态合批，有状态模型一次服务一个会话）；Server（/act、/reset、/observe、/ws、/metadata、/health，可选 api_key）；网络（JSON 或 msgpack，不用 pickle）；最下面并排两个调用方：hivla mcp（MCP 服务，工具有 describe_model、predict_actions 和 reset_session；它只返回一段 chunk、不执行，内部没有机器人；用 --endpoint 连到 Server，或用 --config 自己建一个引擎）和 hivla.client（HTTP 用 VlaClient，WebSocket 用 VlaWsClient，跑在机器人的进程里，hivla.robot.run_episode 在那里驱动 hiRobot 的 Robot：get_observation、/act、send_action）。右边，一份 YAML 配置（路径，如 examples/<type>/*.yaml）变成 ModelSpec、ModelAdapter 和 build_engine，由它搭起整个栈；旁边是 /metadata、hivla.protocol、hivla inspect 和 AsyncInferenceEngine。左边是每个模型类型一个环境（hivla launch 从任意环境启动它），以及放在一组服务前面的可选网关 hivla route。最下面，hiAgent（或任何 MCP 客户端，比如 Claude Code）通过 MCP（stdio 或 streamable HTTP）把观测发给 hivla mcp、拿回 action chunk，再自己通过 hiRobot 的 MCP 服务（get_observation、send_actions）在机器人上执行。hiRobot 通过 hivla.robot 在同一进程里和 hivla.client 交换观测和动作。这些配套项目都是可选的：服务端和 hivla mcp 都不导入它们，hivla.robot 只在运行时导入 hiRobot，其余地方 hiVLA 遵循 hiRobot 的 Observation / ActionChunk 字段名和规则，但不导入它。](../assets/architecture.png)

按请求经过的顺序，从下往上看这张图：

1. **`hivla.client`**（HTTP 用 `VlaClient`，WebSocket 用 `VlaWsClient`）把观测编码后发出去，格式是 JSON
   （数组用 base64）或 msgpack（数组是原始字节）。全程不用 pickle。旁边是 **`hivla mcp`**：用 `--endpoint` 时
   它用同样的方式发出 agent 给的观测，再把 chunk 作为 MCP 工具结果返回。
2. **`Server`** 在 `/act` 或 `/ws` 上接收请求。`/metadata` 告诉调用方模型要什么、返回什么（相机、状态布局、
   关节名、action horizon、是否有状态），`/health` 用于探活。`/reset` 开始一个 episode，`/observe` 把一帧
   观测交给有状态的模型、不要 chunk。设置了 `server.api_key` 后，`/act`、`/reset` 和 `/observe` 要求带上
   密钥；`/ws` 目前还不检查，所以端口要放在可信的网络里。
3. **`InferenceEngine`** 在观测重复时重放缓存的 chunk，并把并发请求合成一个批次。对有状态的模型，它改为
   一次只服务一个会话：最后调用 `reset` 的那个（HTTP 客户端的 `X-Hivla-Session` 头，或一条 WebSocket 连接）。
   `AsyncInferenceEngine` 是在进程内使用的版本，在后台预测下一段 chunk。
4. **`VlaPolicy`** 依次运行输入 transform、后端、输出 transform，最后检查这段 chunk 是 hiRobot 能执行的：
   控制模式合法、形状一致、只有一个 horizon、没有 NaN 或 inf。没通过的 chunk 是模型或配置的问题，不是调用方的，
   服务端返回错误码 `MODEL_OUTPUT_INVALID`（见[线协议](api.zh-CN.md#线协议)）。
5. **`ModelBackend`** 运行模型：用模型类型自己的流水线，或者对 `generic` 用 torch / ONNX / TensorRT 会话。
   `echo` 返回全零，`remote` 转发给另一台 hiVLA 服务。

一份 YAML 配置就能搭起整个栈：它被解析成 **`ModelSpec`**，spec 里的模型类型选出一个 **`ModelAdapter`**
（决定用哪个后端和哪些 transform），再由 `build_engine` 组装上面这几层。

核心概念：

| 概念 | 职责 |
| --- | --- |
| `ModelSpec` | 一个部署模型的全部描述：模型类型、checkpoint、后端、action horizon、归一化统计量、transform。由 YAML 配置构建。 |
| `ModelAdapter` | 一个模型类型特有的部分：怎么加载、怎么运行，以及它的字段怎么和 hiRobot 的字段对应。 |
| `ModelBackend` | 运行一种模型格式（`echo` / `torch` / `onnx` / `tensorrt` / `remote`，或某个模型类型自己的流水线）。输入数组，输出数组。 |
| `Transform` | 一步 `dict -> dict` 的处理（重命名、归一化、填充、切片、sin/cos 编码、缩放），串成输入和输出两条流水线。 |
| `VlaPolicy` | 运行输入 transform、后端和输出 transform，然后检查 chunk。 |
| `InferenceEngine` | 部署时持有 policy：预热、重复观测缓存、动态合批。`AsyncInferenceEngine` 在后台 worker 里预测。 |
| `Server` | 通过 HTTP（`/act`、`/reset`、`/observe`、`/metadata`、`/health`）和 WebSocket（`/ws`）对外提供引擎，两者用同一种线协议。 |

## 仓库结构

```
hiVLA/
├── src/hivla/
│   ├── client.py            # VlaClient / VlaWsClient（不依赖模型）
│   ├── protocol.py          # 线协议（JSON + base64，或 msgpack）
│   ├── robot.py             # run_episode：让 hiRobot Robot 对接一个服务
│   ├── cli.py               # `hivla serve` / `launch` / `inspect` / `route` / `setup` / `mcp`
│   ├── core/
│   │   ├── spec.py          # ModelSpec：一个部署的模型
│   │   ├── config.py        # 按路径读配置，展开 ${VAR}
│   │   ├── transforms.py    # Transform 步骤
│   │   ├── policy.py        # VlaPolicy：输入 transform → 后端 → 输出 transform → chunk 检查
│   │   └── build.py         # 配置 → ModelSpec → 后端 → policy → 引擎
│   ├── serving/
│   │   ├── engine.py        # InferenceEngine / AsyncInferenceEngine：缓存、合批、会话
│   │   ├── server.py        # FastAPI 应用：/act、/reset、/observe、/metadata、/health、/ws
│   │   ├── router.py        # `hivla route` 和它的路由策略
│   │   ├── mcp.py           # `hivla mcp`：通过 MCP 提供模型的工具
│   │   └── launch.py        # `hivla launch`：用模型自己环境的 Python 启动服务
│   ├── runtimes/            # 按 checkpoint 格式运行（`generic` 用）
│   │   ├── base.py          # ModelBackend 接口
│   │   ├── echo.py          # 无依赖的测试后端
│   │   ├── torch.py, onnx.py, tensorrt.py
│   │   └── remote.py        # 转发给另一台 hiVLA 服务
│   └── models/              # 每个模型类型一个目录（照 transformers 的布局）
│       ├── base.py          # ModelAdapter 接口、ModelSetup
│       ├── native.py        # 给任何带 obs -> action 工厂函数的包用的 adapter
│       ├── generic/         # hiVLA 经 runtime 加载 checkpoint
│       ├── openpi/          # modeling_openpi.py：它的 adapter 和后端
│       ├── lerobot/, gr00t/, starvla/, xpolicylab/, rlinf/
│       ├── pokebot/         # 通过 HTTP 调 Pokebot 云端 RoboAPI
│       ├── showharness/     # 经 vLLM 服务调 Show-Harness VLM
│       └── pear/            # 经 vLLM 服务调 PEAR
├── examples/                # 可以照抄的部署配置（不进 wheel；--config 只收路径）
│   ├── echo.yaml, generic.yaml, router.yaml
│   ├── <type>/<checkpoint>.yaml   # 如 openpi/pi05_libero.yaml、gr00t/n1d6_gr1.yaml
│   └── benchmark/
│       ├── hibench_policy.py  # HiVlaPolicy：给 hiBench 用的 policy（胶水，hivla 包不 import hiBench）
│       └── hibench_libero.sh  # 起 hivla serve，用 HiVlaPolicy 跑 hiBench 的 LIBERO
├── scripts/
│   ├── smoke_gr00t_n1d6.py, smoke_lerobot_act.py  # GPU 冒烟测试（进程内或走网络）
│   └── fetch_parallel.py    # 并行下载 checkpoint
├── tests/                   # pytest 测试；模型类型都是假的，不需要 GPU
├── docs/
│   ├── getting_started.md   # README 之后：真实模型、GR00T 完整示例、机器人、MCP
│   ├── architecture.md      # 请求经过的路径、核心概念和这棵目录树
│   ├── performance.md       # 部署性能：单个服务，以及 `hivla route` 后面的一组服务
│   ├── add_a_model.md       # 新模型：一份配置、一个现成模型类型或一个 ModelAdapter
│   ├── api.md               # API 参考
│   └── models/              # 每个模型类型一篇指南
│                            # （都有中文版 *.zh-CN.md）
├── CHANGELOG.md             # 每个版本的变化（中文：CHANGELOG.zh-CN.md）
└── CONTRIBUTING.md          # 每类改动需要什么
```

每个版本改了什么见 [CHANGELOG.zh-CN.md](../CHANGELOG.zh-CN.md)。
