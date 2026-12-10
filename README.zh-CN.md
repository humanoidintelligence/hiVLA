# hiVLA: A Unified Serving Layer for Deploying Diverse VLA Models

<div align="center">

**Author:** [The Humanoid Intelligence Team](https://humanoidintelligence.github.io)

[OpenMOSS Group](https://openmoss.ai) / [Shanghai Innovation Institute](https://www.sii.edu.cn/) / [Fudan University](https://www.fudan.edu.cn/en/)

[English](./README.md) | **简体中文** · **文档：** [模型系列](docs/families/README.zh-CN.md) · [入门](docs/getting_started.zh-CN.md) · [架构](docs/architecture.zh-CN.md) · [性能](docs/performance.zh-CN.md) · [API 参考](docs/api.zh-CN.md) · [更新日志](CHANGELOG.zh-CN.md) · [贡献指南](CONTRIBUTING.md)

**配套项目：** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiTool](https://github.com/humanoidintelligence/hiTool) · [hiAgent](https://github.com/humanoidintelligence/hiAgent) · [hiApp](https://github.com/humanoidintelligence/hiApp)

<!-- families-gallery:start -->

<table>
<tr><td align="center"><a href="docs/families/lerobot.zh-CN.md"><img src="assets/families/lerobot.png" width="120" alt="LeRobot"></a><br><sub>LeRobot</sub></td><td align="center"><a href="docs/families/openpi.zh-CN.md"><img src="assets/families/openpi.png" width="120" alt="openpi"></a><br><sub>openpi</sub></td><td align="center"><a href="docs/families/gr00t.zh-CN.md"><img src="assets/families/gr00t.png" width="120" alt="GR00T"></a><br><sub>GR00T</sub></td><td align="center"><a href="docs/families/starvla.zh-CN.md"><img src="assets/families/starvla.png" width="120" alt="StarVLA"></a><br><sub>StarVLA</sub></td><td align="center"><a href="docs/families/xpolicylab.zh-CN.md"><img src="assets/families/xpolicylab.png" width="120" alt="XPolicyLab"></a><br><sub>XPolicyLab</sub></td><td align="center"><a href="docs/families/rlinf.zh-CN.md"><img src="assets/families/rlinf.png" width="120" alt="RLinf"></a><br><sub>RLinf</sub></td><td align="center"><a href="docs/families/pokebot.zh-CN.md"><img src="assets/families/pokebot.png" width="120" alt="PokeBot"></a><br><sub>PokeBot</sub></td></tr>
<tr><td align="center"><a href="docs/families/lerobot.zh-CN.md"><img src="assets/families/lerobot.gif" width="120" alt="LeRobot on LIBERO"></a><br><sub>LIBERO</sub></td><td align="center"><a href="docs/families/openpi.zh-CN.md"><img src="assets/families/openpi.gif" width="120" alt="openpi on LIBERO"></a><br><sub>LIBERO</sub></td><td align="center"><a href="docs/families/gr00t.zh-CN.md"><img src="assets/families/gr00t.gif" width="120" alt="GR00T on RoboCasa GR-1"></a><br><sub>RoboCasa GR-1</sub></td><td align="center"><a href="docs/families/starvla.zh-CN.md"><img src="assets/families/starvla.gif" width="120" alt="StarVLA on RoboCasa GR-1"></a><br><sub>RoboCasa GR-1</sub></td><td align="center"><a href="docs/families/xpolicylab.zh-CN.md"><img src="assets/families/xpolicylab.gif" width="120" alt="XPolicyLab on RoboCasa GR-1"></a><br><sub>RoboCasa GR-1</sub></td><td align="center"><a href="docs/families/rlinf.zh-CN.md"><img src="assets/families/rlinf.gif" width="120" alt="RLinf on LIBERO"></a><br><sub>LIBERO</sub></td><td align="center"><a href="docs/families/pokebot.zh-CN.md"><img src="assets/families/pokebot.gif" width="120" alt="PokeBot on LIBERO"></a><br><sub>LIBERO</sub></td></tr>
</table>

<!-- families-gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>目录</b></summary>

- [简介](#简介)
- [架构](#架构)
- [仓库结构](#仓库结构)
- [支持的模型](#支持的模型)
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

- **一个接口，多种模型系列**：LeRobot、openpi、GR00T、StarVLA、XPolicyLab、RLinf 和普通的
  torch / ONNX / TensorRT checkpoint 都用同一种请求和回复格式，换模型时调用方不用改。
- **一个模型一个环境**：每个系列保留自己的 torch / jax 版本；`hivla launch` 在任何环境下都能用
  那个环境的 Python 把服务起起来。
- **与机器人解耦**：请求和回复使用 [hiRobot](https://github.com/humanoidintelligence/hiRobot) 的
  `Observation` 和 `ActionChunk` 字段。一个 VLA 每款机器人一份配置就能服务多款机器人（XPolicyLab 的
  `demo_policy`：Unitree G1 和双臂 UR5e），一台机器人也可以调用多款 VLA（RoboCasa 里的 Fourier GR-1：
  GR00T N1.6 和 StarVLA）。
- **原生 Agent 友好**：`hivla mcp` 把模型提供给 Claude Code 这样的 LLM agent；它只返回 chunk，
  自己从不驱动机器人。
- **更快的推理服务**：动态合批、重复观测缓存、`torch.compile`、异步引擎，以及用 `hivla route`
  把一组 GPU 放在一个地址后面。
- **文档详细**：每个系列一篇指南（环境、配置项、字段怎样送进模型、验证过什么、常见问题），
  每个端点和调用都写在 API 参考里。

> [!WARNING]
> **状态：早期开发阶段。** API 不稳定，可能会变。
>
> **真机安全。** hiVLA 输出的 action chunk 经由 hiRobot（从 `hivla.robot` 或 hiAgent 发出）到达机器人，而软件控制下的机器人
> 可能伤人，也可能损坏自身。在硬件上运行之前，请仔细阅读本仓库，以及 hiRobot 中对应机器人的
> [配置指南](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)。
> 先在仿真里调通，再一步步上真机：先只读，再把机器人吊在龙门架上、用低增益运行，急停按钮放在手边，
> 机器人够得着的范围内不要站人。

## 架构

![hiVLA 架构图，画法像一台服务器：模型在上，调用方在下，请求从下往上走。最上面是模型代码（lerobot、openpi、Isaac-GR00T、starVLA、XPolicyLab、RLinf）和后端加载的 checkpoint。hiVLA 内部从上往下：ModelBackend（原生系列 lerobot、openpi、gr00t、starvla、xpolicylab、rlinf，各在自己的环境里，或跑在 runtime torch、onnx、tensorrt、echo、remote 上的 generic）；VlaPolicy（输入 transform ConcatState、RenameKeys 和系列自己的 transform，然后是后端，再是系列自己的输出 transform、RenameKeys、GripperToOpening，最后按 hiRobot 的 ActionChunk 规则检查 chunk）；InferenceEngine（观测缓存、动态合批，有状态模型一次服务一个会话）；Server（/act、/reset、/observe、/ws、/metadata、/health，可选 api_key）；网络（JSON 或 msgpack，不用 pickle）；最下面并排两个调用方：hivla mcp（MCP 服务，工具有 describe_model、predict_actions 和 reset_session；它只返回一段 chunk、不执行，内部没有机器人；用 --endpoint 连到 Server，或用 --config 自己建一个引擎）和 hivla.client（HTTP 用 VlaClient，WebSocket 用 VlaWsClient，跑在机器人的进程里，hivla.robot.run_episode 在那里驱动 hiRobot 的 Robot：get_observation、/act、send_action）。右边，configs/*.yaml（路径或内置名字）变成 ModelSpec、FamilyAdapter 和 build_engine，由它搭起整个栈；旁边是 /metadata、hivla.protocol、hivla inspect 和 AsyncInferenceEngine。左边是每个系列一个环境（hivla launch 从任意环境启动它），以及放在一组服务前面的可选网关 hivla route。最下面，hiAgent（或任何 MCP 客户端，比如 Claude Code）通过 MCP（stdio 或 streamable HTTP）把观测发给 hivla mcp、拿回 action chunk，再自己通过 hiRobot 的 MCP 服务（get_observation、send_actions）在机器人上执行。hiRobot 通过 hivla.robot 在同一进程里和 hivla.client 交换观测和动作。这些配套项目都是可选的：服务端和 hivla mcp 都不导入它们，hivla.robot 只在运行时导入 hiRobot，其余地方 hiVLA 遵循 hiRobot 的 Observation / ActionChunk 字段名和规则，但不导入它。](assets/architecture.png)

调用方发来一份原始的观测，拿回一段可以直接执行的 action chunk；缩放图像、归一化、分词、前向推理和
反归一化都在服务端完成。一份 YAML 配置搭起整个栈：`ModelSpec` → `FamilyAdapter` → `ModelBackend` →
`VlaPolicy` → `InferenceEngine` → `Server`。请求经过的路径、核心概念和仓库目录树见
[架构](docs/architecture.zh-CN.md)。

## 仓库结构

<details>
<summary><b>显示目录树</b></summary>

```
hiVLA/
├── src/hivla/
│   ├── client.py            # VlaClient / VlaWsClient（不依赖模型）
│   ├── protocol.py          # 线协议（JSON + base64，或 msgpack）
│   ├── robot.py             # run_episode：让 hiRobot Robot 对接一个服务
│   ├── cli.py               # `hivla serve` / `launch` / `inspect` / `route` / `configs`
│   ├── core/
│   │   ├── spec.py          # ModelSpec：一个部署的模型
│   │   ├── config.py        # 按路径或内置名字读配置，展开 ${VAR}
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
│   ├── families/            # 每个模型系列一个文件：它的 adapter 和后端
│   │   ├── base.py          # FamilyAdapter 接口
│   │   ├── generic.py       # hiVLA 经 runtime 加载 checkpoint
│   │   ├── lerobot.py, openpi.py, gr00t.py, starvla.py, xpolicylab.py, rlinf.py
│   │   ├── pokebot.py       # 通过 HTTP 调 Pokebot 云端 RoboAPI
│   │   └── native.py        # 给任何带 obs -> action 工厂函数的包用的 adapter
│   └── configs/             # 内置配置，每个部署的 checkpoint 一份（`hivla configs`）
├── scripts/
│   ├── smoke_gr00t_n1d6.py, smoke_lerobot_act.py  # GPU 冒烟测试（进程内或走网络）
│   └── fetch_parallel.py    # 并行下载 checkpoint
├── tests/                   # pytest 测试；模型系列都是假的，不需要 GPU
├── docs/
│   ├── getting_started.md   # README 之后：真实模型、GR00T 完整示例、机器人、MCP
│   ├── architecture.md      # 请求经过的路径、核心概念和这棵目录树
│   ├── performance.md       # 部署性能：单个服务，以及 `hivla route` 后面的一组服务
│   ├── add_a_model.md       # 新模型：一份配置、一个现成系列或一个 FamilyAdapter
│   ├── api.md               # API 参考
│   └── families/            # 每个模型系列一篇指南
│                            # （都有中文版 *.zh-CN.md）
├── CHANGELOG.md             # 每个版本的变化（中文：CHANGELOG.zh-CN.md）
└── CONTRIBUTING.md          # 每类改动需要什么
```

</details>

每个版本改了什么见 [CHANGELOG.zh-CN.md](CHANGELOG.zh-CN.md)。

## 支持的模型

共 8 个系列：`generic`、`lerobot`、`openpi`、`gr00t`、`starvla`、`xpolicylab`、`rlinf` 和 `pokebot`。
各自的模型、内置配置、验证结果和指南见[模型系列](docs/families/README.zh-CN.md)。

## 快速开始

**不装模型先试一下。**`echo` 后端返回全零的 action chunk，所以不需要 checkpoint、GPU 或深度学习框架，就能试用服务端和客户端：

```bash
git clone https://github.com/humanoidintelligence/hiVLA.git && cd hiVLA
pip install -e ".[server,client]"
hivla serve --config echo_example         # HTTP + WebSocket on :8000
```

在另一个终端里：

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

`VlaWsClient` 提供同样的方法，走一条持久的 WebSocket 连接。`reset()` 同时在服务端开始一个 episode，
有状态的模型（XPolicyLab）在第一次 `act` 之前需要它。观测字段和 chunk 字段列在
[API 参考](docs/api.zh-CN.md#线协议)里。

## 下一步

| 想要 | 看 |
|---|---|
| 看接口是什么：`/act`、观测和 chunk 字段、`hivla.client` | [API 参考](docs/api.zh-CN.md#线协议) |
| 部署真实模型：安装、`hivla launch`、GR00T 完整示例 | [入门](docs/getting_started.zh-CN.md#为真实模型安装)、[模型系列](docs/families/README.zh-CN.md) |
| 把部署好的模型跑在机器人上 | [入门](docs/getting_started.zh-CN.md#驱动-hirobot-机器人) |
| 把模型交给 AI agent | [入门](docs/getting_started.zh-CN.md#ai-agentmcp)、[API 参考](docs/api.zh-CN.md#mcp-服务) |
| 更快的推理，或多块 GPU 一个地址 | [性能](docs/performance.zh-CN.md)、[API 参考](docs/api.zh-CN.md#路由器) |
| 添加模型或系列 | [添加新模型](docs/add_a_model.zh-CN.md)、[贡献指南](CONTRIBUTING.md) |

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

[Apache License 2.0](LICENSE)。完整条款见 [LICENSE](LICENSE)。

