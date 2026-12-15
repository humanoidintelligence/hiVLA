# hiVLA：统一部署多种 VLA 模型的服务层

[English](./index.md) | **简体中文** · [GitHub](https://github.com/humanoidintelligence/hiVLA) · [更新日志](../CHANGELOG.zh-CN.md)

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

![hiVLA 架构：上面是模型代码和 checkpoint；hiVLA 内部是 ModelBackend、带 transform 的 VlaPolicy、InferenceEngine 和 Server；最下面是调用方，给 AI agent 用的 hivla mcp 和跑在机器人进程里的 hivla.client。](../assets/architecture.png)

> [!WARNING]
> **状态：早期开发阶段。** API 不稳定，可能会变。
>
> **真机安全。** hiVLA 输出的 action chunk 经由 hiRobot（从 `hivla.robot` 或 hiAgent 发出）到达机器人，而软件控制下的机器人
> 可能伤人，也可能损坏自身。上硬件之前，请阅读 hiRobot 中对应机器人的
> [配置指南](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)。先在仿真里调通，再一步步来：
> 先只读，再吊在龙门架上、用低增益运行，急停按钮放在手边，机器人够得着的范围内不要站人。

## 安装

把 hiVLA 装进模型的环境，再用 `hivla setup` 检查某个配置在这个环境里缺什么（Python、包、GPU / CUDA / torch、
环境变量、权重）。能用 pip 装的它直接装，其余的打印出安装命令，见[入门](getting_started.zh-CN.md#用-hivla-setup-检查环境)。

```bash
pip install 'hivla[server,client]'   # 从 PyPI 装
# 从源码装: git clone https://github.com/humanoidintelligence/hiVLA.git && pip install -e './hiVLA[server,client]'
git clone https://github.com/humanoidintelligence/hiVLA.git && cd hiVLA   # examples/ 里的示例配置在仓库里
hivla setup <配置> --check   # 只检查：缺什么、怎么装；去掉 --check 就会装
```

## 快速开始

`echo` 后端返回全零的 action chunk，不需要 checkpoint、GPU 或深度学习框架：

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

`VlaWsClient` 方法相同，走一条 WebSocket。`reset()` 同时开始一个 episode，有状态的模型（XPolicyLab）在第一次 `act`
之前需要它。接下来看[入门](getting_started.zh-CN.md)。

## 页面

| 页面 | 内容 |
| --- | --- |
| [入门](getting_started.zh-CN.md) | 在模型自己的环境里跑真模型、`hivla setup`、GR00T 完整示例、机器人、hiBench、AI agent |
| [模型](models/README.zh-CN.md) | 每个模型类型一篇指南：环境、配置项、验证过什么、常见问题 |
| [架构](architecture.zh-CN.md) | 请求路径和核心概念，从配置到服务 |
| [性能](performance.zh-CN.md) | 合批、观测缓存、`torch.compile`、用 `hivla route` 带多块 GPU |
| [API 参考](api.zh-CN.md) | 每个端点、调用、配置项和 CLI 命令 |
| [添加新模型](add_a_model.zh-CN.md) | 新模型或新模型类型 |
