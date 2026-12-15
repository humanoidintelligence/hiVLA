# 👋 hiVLA：部署多种 VLA 模型的统一服务层

<div align="center">

**作者：**[人形智能小组](https://humanoidintelligence.github.io)

[OpenMOSS](https://openmoss.ai) / [上海创智学院](https://www.sii.edu.cn/) / [复旦大学](https://www.fudan.edu.cn/)

[English](./README.md) | **简体中文** · **文档：** [模型](docs/models/README.zh-CN.md) · [入门](docs/getting_started.zh-CN.md) · [架构](docs/architecture.zh-CN.md) · [性能](docs/performance.zh-CN.md) · [API 参考](docs/api.zh-CN.md) · [更新日志](CHANGELOG.zh-CN.md) · [贡献指南](CONTRIBUTING.md) · [PyPI](https://pypi.org/project/hivla/)

**配套项目：** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiTool](https://github.com/humanoidintelligence/hiTool) · [hiAgent](https://github.com/humanoidintelligence/hiAgent) · [hiUI](https://github.com/humanoidintelligence/hiUI)

<!-- models-gallery:start -->

<table>
<tr><td align="center"><a href="docs/models/lerobot.zh-CN.md"><img src="assets/models/lerobot.png" width="120" alt="LeRobot"></a><br><sub>LeRobot</sub></td><td align="center"><a href="docs/models/openpi.zh-CN.md"><img src="assets/models/openpi.png" width="120" alt="openpi"></a><br><sub>openpi</sub></td><td align="center"><a href="docs/models/gr00t.zh-CN.md"><img src="assets/models/gr00t.png" width="120" alt="GR00T"></a><br><sub>GR00T</sub></td><td align="center"><a href="docs/models/starvla.zh-CN.md"><img src="assets/models/starvla.png" width="120" alt="StarVLA"></a><br><sub>StarVLA</sub></td></tr>
<tr><td align="center"><a href="docs/models/rlinf.zh-CN.md"><img src="assets/models/rlinf.png" width="120" alt="RLinf"></a><br><sub>RLinf</sub></td><td align="center"><a href="docs/models/xpolicylab.zh-CN.md"><img src="assets/models/xpolicylab.png" width="120" alt="XPolicyLab"></a><br><sub>XPolicyLab</sub></td><td align="center"><a href="docs/models/pokebot.zh-CN.md"><img src="assets/models/pokebot.png" width="120" alt="PokeBot"></a><br><sub>PokeBot</sub></td><td align="center"><a href="docs/models/showharness.zh-CN.md"><img src="assets/models/showharness.png" width="120" alt="Show-Harness"></a><br><sub>Show-Harness</sub></td></tr>
<tr><td align="center"><a href="docs/models/pear.zh-CN.md"><img src="assets/models/pear.png" width="120" alt="PEAR"></a><br><sub>PEAR</sub></td><td align="center"><a href="docs/models/README.zh-CN.md"><img src="assets/models/more.png" width="120" alt="查看全部 →"></a><br><sub>查看全部 →</sub></td></tr>
</table>

<!-- models-gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>目录</b></summary>

- [简介](#简介)
- [架构](#架构)
- [统一接口](#统一接口)
- [支持的模型、基准和机器人](#支持的模型基准和机器人)
- [仓库结构](#仓库结构)
- [快速开始](#快速开始)
- [下一步](#下一步)
- [联系方式](#联系方式)
- [引用](#引用)
- [许可证](#许可证)

</details>

<!-- /toc -->

## 简介

hiVLA 通过网络部署视觉-语言-动作（VLA）模型。把它指向一个 checkpoint，启动 `hivla serve`；
机器人一侧的调用方发来观测（关节状态、相机图像、一条指令），拿回一段可以执行的动作（action chunk）。
所有和模型相关的处理都在服务端完成。

- **一个接口，多种模型**：换模型时调用方不用改。
- **一个模型一个环境**：每个模型类型保留自己的 torch / jax 版本；`hivla launch` 用那个环境的 Python 起服务。
- **与机器人解耦**：请求和回复使用 [hiRobot](https://github.com/humanoidintelligence/hiRobot) 的
  `Observation` 和 `ActionChunk` 字段。一个 VLA 能服务多款机器人（XPolicyLab 的 `demo_policy`：
  Unitree G1 和双臂 UR5e），一台机器人也能调用多款 VLA（RoboCasa 里的 Fourier GR-1：GR00T N1.6 和 StarVLA）。
- **原生 Agent 友好**：`hivla mcp` 把模型提供给 Claude Code 这样的 LLM agent。
- **更快的推理服务**：动态合批、重复观测缓存、`torch.compile`、异步引擎，以及给一组 GPU 用的 `hivla route`。
- **文档详细**：每个模型类型一篇指南（环境、配置项、验证过什么、常见问题），每个端点和调用都写在 API 参考里。

> [!WARNING]
> **状态：早期开发阶段。** API 不稳定，可能会变。
>
> **真机安全。** hiVLA 输出的 action chunk 经由 hiRobot（从 `hivla.robot` 或 hiAgent 发出）到达机器人，而软件控制下的机器人
> 可能伤人，也可能损坏自身。上硬件之前，请阅读本仓库和 hiRobot 中对应机器人的
> [配置指南](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)。先在仿真里调通，再一步步来：
> 先只读，再吊在龙门架上、用低增益运行，急停按钮放在手边，机器人够得着的范围内不要站人。

## 架构

![hiVLA 架构图，画法像一台服务器：模型在上，调用方在下，请求从下往上走。最上面是模型代码（lerobot、openpi、Isaac-GR00T、starVLA、XPolicyLab、RLinf）和后端加载的 checkpoint。hiVLA 内部从上往下：ModelBackend（原生模型类型 lerobot、openpi、gr00t、starvla、xpolicylab、rlinf，各在自己的环境里，或跑在 runtime torch、onnx、tensorrt、echo、remote 上的 generic）；VlaPolicy（输入 transform ConcatState、RenameKeys 和模型类型自己的 transform，然后是后端，再是模型类型自己的输出 transform、RenameKeys、GripperToOpening，最后按 hiRobot 的 ActionChunk 规则检查 chunk）；InferenceEngine（观测缓存、动态合批，有状态模型一次服务一个会话）；Server（/act、/reset、/observe、/ws、/metadata、/health，可选 api_key）；网络（JSON 或 msgpack，不用 pickle）；最下面并排两个调用方：hivla mcp（MCP 服务，工具有 describe_model、predict_actions 和 reset_session；它只返回一段 chunk、不执行，内部没有机器人；用 --endpoint 连到 Server，或用 --config 自己建一个引擎）和 hivla.client（HTTP 用 VlaClient，WebSocket 用 VlaWsClient，跑在机器人的进程里，hivla.robot.run_episode 在那里驱动 hiRobot 的 Robot：get_observation、/act、send_action）。右边，一份 YAML 配置（路径，如 examples/<type>/*.yaml）变成 ModelSpec、ModelAdapter 和 build_engine，由它搭起整个栈；旁边是 /metadata、hivla.protocol、hivla inspect 和 AsyncInferenceEngine。左边是每个模型类型一个环境（hivla launch 从任意环境启动它），以及放在一组服务前面的可选网关 hivla route。最下面，hiAgent（或任何 MCP 客户端，比如 Claude Code）通过 MCP（stdio 或 streamable HTTP）把观测发给 hivla mcp、拿回 action chunk，再自己通过 hiRobot 的 MCP 服务（get_observation、send_actions）在机器人上执行。hiRobot 通过 hivla.robot 在同一进程里和 hivla.client 交换观测和动作。这些配套项目都是可选的：服务端和 hivla mcp 都不导入它们，hivla.robot 只在运行时导入 hiRobot，其余地方 hiVLA 遵循 hiRobot 的 Observation / ActionChunk 字段名和规则，但不导入它。](assets/architecture.png)

缩放图像、归一化、分词、前向推理和反归一化都在服务端完成。一份 YAML 配置搭起整个栈：`ModelSpec` →
`ModelAdapter` → `ModelBackend` → `VlaPolicy` → `InferenceEngine` → `Server`。请求经过的路径和核心概念见
[架构](docs/architecture.zh-CN.md)。

## 统一接口

所有模型都在同一套 API 后面：不管哪个模型类型，调用方发 hiRobot 的 `Observation` 字段，拿回 hiRobot 的
`ActionChunk` 字段。换模型只换配置文件。

| 组成 | 是什么 |
|---|---|
| [`hivla serve --config <路径>`](docs/api.zh-CN.md#cli) | 用一份 YAML 配置（示例在 [`examples/`](examples/README.md)）搭起模型并提供服务；`hivla launch` 用模型自己环境的 Python 做同样的事 |
| [网络 API](docs/api.zh-CN.md#网络-api) | `POST /act`（观测进，chunk 出）、`/reset`、`/observe`、`GET /metadata`、`/health`、`WS /ws`；[线协议](docs/api.zh-CN.md#线协议)是 JSON 或 msgpack，不用 pickle |
| [`hivla.client`](docs/api.zh-CN.md#客户端hivlaclient) | `VlaClient`（HTTP）和 `VlaWsClient`（WebSocket）：`reset()`、`act(obs)`、`observe(obs)`；只需要 `hivla[client]` |
| [`hivla.robot.run_episode`](docs/getting_started.zh-CN.md#驱动-hirobot-机器人) | `run_episode(robot, client, max_steps)` 让部署好的模型驱动 hiRobot 的 `Robot` |
| [`hivla mcp`](docs/api.zh-CN.md#mcp-服务) | 给 LLM agent 的 MCP 工具 `describe_model`、`predict_actions`、`reset_session`；只预测，从不驱动机器人 |
| [`hivla route`](docs/api.zh-CN.md#路由器) | 放在一组服务前面的网关，接口相同 |
| [`build_engine`](docs/api.zh-CN.md#构建引擎) | 在你自己的进程里搭同一个栈，不起服务 |

## 支持的模型、基准和机器人

- **模型：**`generic`（torch / ONNX / TensorRT）、`lerobot`（ACT）、`openpi`（π₀ / π₀.₅ / π₀-FAST）、`gr00t`（N1.6 / N1.7）、`starvla`（QwenGR00T、QwenOFT 等）、`xpolicylab`（任意 XPolicyLab 策略）、`rlinf`（π₀ / π₀.₅）、`pokebot`（云端 `poke-aurora`）、`showharness`（经 vLLM 调 Show-Harness VLM）、`pear`（经 vLLM 调 PEAR 的 Qwen3.8-27B）
- **基准：**LIBERO（π₀.₅ 4 个 suite 平均 97.05%）、RoboCasa GR-1（GR00T N1.6 5 / 10，QwenGR00T 37 / 50）、通过 [`examples/benchmark/hibench_policy.py`](examples/benchmark/hibench_policy.py) 接 hiBench 的 suite（在 LIBERO 上跑过）
- **机器人：**任意 hiRobot `Robot`：MuJoCo 里的 Unitree G1，仿真里的 LIBERO 机械臂和 RoboCasa GR-1，双臂 UR5e（只查了 chunk 形状）；还没上过真机

数字都是用 hiVLA 测的；`lerobot` 和 `pokebot` 只查过 chunk 形状或单次请求，`showharness` 和 `pear` 只有离线测试，`generic` 没有记录的运行（各模型类型的情况见[模型](docs/models/README.zh-CN.md)）。

## 仓库结构

<details>
<summary><b>显示目录树</b></summary>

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

</details>

## 快速开始

**安装。**把 hiVLA 装进模型的环境，再用 `hivla setup` 检查某个配置在这个环境里缺什么（Python、包、GPU / CUDA / torch、
环境变量、权重）。能用 pip 装的它直接装，其余的打印出安装命令，见[入门](docs/getting_started.zh-CN.md#用-hivla-setup-检查环境)。

```bash
pip install 'hivla[server,client]'   # 从 PyPI 装
# 从源码装：git clone https://github.com/humanoidintelligence/hiVLA.git && pip install -e './hiVLA[server,client]'
git clone https://github.com/humanoidintelligence/hiVLA.git && cd hiVLA   # examples/ 里的示例配置在仓库里
hivla setup <配置> --check   # 只检查：缺什么、怎么装；去掉 --check 就会装
```

**不装模型先试一下。**`echo` 后端返回全零的 action chunk，不需要 checkpoint、GPU 或深度学习框架：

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

`VlaWsClient` 方法相同，走一条 WebSocket。`reset()` 同时开始一个 episode，有状态的模型（XPolicyLab）在第一次 `act` 之前需要它。

## 下一步

| 想要 | 看 |
|---|---|
| 部署真实模型：安装、`hivla launch`、GR00T 完整示例 | [入门](docs/getting_started.zh-CN.md#为真实模型安装)、[模型](docs/models/README.zh-CN.md) |
| 把部署好的模型跑在机器人上 | [入门](docs/getting_started.zh-CN.md#驱动-hirobot-机器人) |
| 把模型交给 AI agent | [入门](docs/getting_started.zh-CN.md#ai-agentmcp) |
| 更快的推理，或多块 GPU 一个地址 | [性能](docs/performance.zh-CN.md) |
| 添加 checkpoint 或模型类型 | [添加新模型](docs/add_a_model.zh-CN.md)、[贡献指南](CONTRIBUTING.md) |

## 联系方式

- [Peng Li](https://artpli.github.io)：pengli.ds [at] gmail.com
- [Xipeng Qiu](https://xpqiu.github.io)：xpqiu [at] fudan.edu.cn

## 引用

如果你在研究中用到了 hiVLA，请引用：

```bibtex
@misc{hivla,
  title  = {hiVLA: A Unified Serving Layer for Deploying Diverse VLA Models},
  author = {Li, Peng and Zhang, Yifei and Zhang, Haozhe and Qiu, Xipeng},
  year   = {2026},
  url    = {https://github.com/humanoidintelligence/hiVLA}
}
```

## 许可证

[Apache License 2.0](LICENSE)。

