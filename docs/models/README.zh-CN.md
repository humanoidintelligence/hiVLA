# 模型

[English](./README.md) | 简体中文

一个模型类型是 hiVLA 知道怎样加载和运行的一类 checkpoint。每个模型类型都用模型自己的代码和前后处理来运行模型，
所以结果和原始发布一致；hiVLA 在外面加一个统一的入口。每篇指南讲模型需要的环境、配置项、hiRobot 的观测
字段怎样送进模型、模型输出怎样变回 action chunk、已经验证过什么，以及常见问题。

## 支持的模型类型

| 类型 | 模型 | 上游 | 示例配置 | 有状态 | 已验证 | 指南 |
|---|---|---|---|---|---|---|
| `generic` | 任意 torch / ONNX / TensorRT checkpoint | 无 | [`generic.yaml`](../../examples/generic.yaml) | 否 |  | [generic.zh-CN.md](generic.zh-CN.md) |
| `lerobot` | LeRobot **v0.6.2** 的单帧观测 policy，例如 ACT | [huggingface/lerobot](https://github.com/huggingface/lerobot) | [`lerobot/act_aloha.yaml`](../../examples/lerobot/act_aloha.yaml) | 否 | ACT ALOHA：HTTP / WS 下 chunk 形状正确 | [lerobot.zh-CN.md](lerobot.zh-CN.md) |
| `openpi` | Physical Intelligence 的 π₀、π₀.₅、π₀-FAST（JAX 或 PyTorch） | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | [`openpi/pi05_libero.yaml`](../../examples/openpi/pi05_libero.yaml) | 否 | π₀.₅ LIBERO：4 个 suite 平均 97.05%（openpi：96.85%） | [openpi.zh-CN.md](openpi.zh-CN.md) |
| `gr00t` | NVIDIA GR00T **N1.6** / N1.7 | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | [`gr00t/n1d6_gr1.yaml`](../../examples/gr00t/n1d6_gr1.yaml) | 否 | N1.6 RoboCasa GR-1：10 集成功 5 集 | [gr00t.zh-CN.md](gr00t.zh-CN.md) |
| `starvla` | StarVLA `baseframework` checkpoint（QwenGR00T、QwenOFT 等） | [starVLA/starVLA](https://github.com/starVLA/starVLA) | [`starvla/qwengr00t_gr1.yaml`](../../examples/starvla/qwengr00t_gr1.yaml) | 否 | QwenGR00T RoboCasa GR-1：50 集成功 37 集（StarVLA：0.58–0.74） | [starvla.zh-CN.md](starvla.zh-CN.md) |
| `xpolicylab` | 任意 XPolicyLab policy（`ModelTemplate` 接口） | [XPolicyLab/XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) | [`xpolicylab/demo_g1.yaml`](../../examples/xpolicylab/demo_g1.yaml) | 是 | `demo_policy` 在 MuJoCo G1 上 | [xpolicylab.zh-CN.md](xpolicylab.zh-CN.md) |
| `rlinf` | RLinf 用 PyTorch 重新实现的 π₀ / π₀.₅ | [RLinf/RLinf](https://github.com/RLinf/RLinf) | [`rlinf/pi05_libero.yaml`](../../examples/rlinf/pi05_libero.yaml) | 否 | Pi05-LIBERO-SFT 跑过 LIBERO spatial | [rlinf.zh-CN.md](rlinf.zh-CN.md) |
| `pokebot` | Pokebot 云端模型 `poke-aurora`，经 RoboAPI 调用（HTTP，本地无权重） | [RoboAPI 文档](https://developers.pokebot.com/docs/roboapi/latest) | [`pokebot/aurora.yaml`](../../examples/pokebot/aurora.yaml) | 是 | 真实请求一轮：1.7 s 返回 (40, 8) 位姿 | [pokebot.zh-CN.md](pokebot.zh-CN.md) |
| `showharness` | Show-Harness 的 LoRA VLM（Qwen3.5 0.8B–9B、Gemma4-E4B），每步一个动作 token，经 vLLM 服务调用 | [showlab/Show-Harness](https://github.com/showlab/Show-Harness) | [`showharness/qwen3_5_2b.yaml`](../../examples/showharness/qwen3_5_2b.yaml) | 是 | 只对假服务跑过离线测试 | [showharness.zh-CN.md](showharness.zh-CN.md) |
| `pear` | PEAR 的 Qwen3.8-27B：每轮对话给一次末端位姿变化，经 vLLM 服务调用 | [mit-han-lab/pear](https://github.com/mit-han-lab/pear) | [`pear/qwen3_8_27b_libero.yaml`](../../examples/pear/qwen3_8_27b_libero.yaml) | 是 | 只对假服务跑过离线测试 | [pear.zh-CN.md](pear.zh-CN.md) |

**有状态**的模型类型在请求之间保留状态（观测窗口、policy 自己的缓冲）。服务端对它们一次只服务一个会话，并在
`/metadata` 里报告 `stateful: true`；见[架构](../architecture.zh-CN.md)和
[XPolicyLab 指南](xpolicylab.zh-CN.md)。

## 通用流程

1. **一个模型一个环境。** 每个模型类型锁定自己的 torch / transformers / jax 版本，而且互相冲突。按模型类型自己的
   说明装好它的代码，再把 hiVLA 装进同一个环境：`pip install "hivla[server,client]"`。
2. **不加载权重先检查配置：** `hivla inspect --config <路径>`，用仓库 [`examples/`](../../examples/README.md) 里的文件，或你自己的 YAML。
3. **启动服务。** 在模型的环境里运行 `hivla serve --config ...`。在任何装了 hiVLA 的其他环境里，也可以在
   配置里加一节 `launch.env`，再运行 `hivla launch --config ...`：它用那个环境的 Python 启动服务，等到
   `/health` 应答为止。
4. **驱动机器人。** 在机器人的环境里，`hivla.robot.run_episode` 只需 `hivla[client]` 就能让一个 hiRobot
   `Robot` 对接服务；hiAgent 在它的 agent 循环里做同样的事。见
   [驱动 hiRobot 机器人](../getting_started.zh-CN.md#驱动-hirobot-机器人)。

每个模型类型都映射同样的观测字段（`joint_pos`、`images`、`instruction` 等），返回同样的 chunk 字段
（`joint_targets`、`ee_targets`、`gripper`、`mode`），所以换模型类型时调用方不用改。所有模型类型共用两个配置项来
适配机器人一侧：`policy.state_layout` 用其他观测字段拼出 `joint_pos`，`policy.gripper_range` 把模型的夹爪值
映射成 hiRobot 的开合度（0 闭合，1 张开）。两者见 [API 参考](../api.zh-CN.md#服务配置)。

## 添加模型类型

一个新模型类型就是一个 `ModelAdapter`（用哪个后端、哪些 transform），通常再加一个后端类。见 API 参考里的
[模型类型](../api.zh-CN.md#模型类型)，并以这里现有的指南为模板写它的文档。
