# 更新日志

每个 hiVLA 版本用户看得到的变化，新的在上面。格式参照
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。0.1.0 之前任何版本都可能有不兼容的接口或线协议改动，
这类改动列在"移除"或"变更"下，并标 **不兼容**。

## [0.0.5] - 2026-12-12

加了 hiBench 策略，hiBench 可以在自己的环境里评测 hiVLA 部署的模型。

### 新增

- hiBench 策略 `hivla`（`hivla.bench:HiVlaPolicy`，注册在 entry point `hibench.policies` 下）：`hibench run <suite> --policy hivla -p
  model=NAME -p endpoint=http://HOST:PORT`。评测环境需要 hiBench、hiRobot 和 `hivla[client]`，不需要模型的任何包。`model`、
  `checkpoint`、`n_action_steps` 决定这次运行是哪一个；`endpoint`（`http(s)://` 或 `ws(s)://`）、`timeout`、`wire` 只说明服务在哪，
  不算进运行的身份。服务端的 API key 从 `HIVLA_API_KEY` 读；hiBench 会把所有选项写进结果文件，所以不接受 `-p api_key`。
  见 `docs/getting_started.zh-CN.md` 的"在 hiBench 上评测"一节。

### 变更

- `hivla.robot.run_episode`：`max_steps` 可以是 `None` 或 `0`，表示不限步数（跑到机器人报 `success` 或 `done`）。
  chunk 的 `extra["done"]` 为真时，执行完这个 chunk 的步就结束，`stopped_by="model_done"`，新字段 `EpisodeResult.model_done=True`。
- README：精简了，细节移到 `docs/getting_started.md`、`docs/architecture.md`、`docs/performance.md` 和 `docs/add_a_model.md`（各有中文版）。
  模型表只留在 `docs/families/README.md`，加了"已验证"一列。模型系列照片墙改成两行 logo，最后一格是"查看全部"；benchmark 动图那一行去掉了。

### 修复

- `run_episode` 收到没有步、也没带 `extra["done"]` 的 chunk 时报错，不再无限地要 chunk。

## [0.0.4] - 2026-12-09

加了 MCP 服务，LLM agent 可以向部署好的模型要动作 chunk。

### 新增

- `hivla mcp`（extra `hivla[mcp]`，Python 3.10+）：把一个模型作为 MCP 服务提供给 LLM agent（Claude Code、Claude Desktop、
  hiAgent 或任何 MCP 客户端），走 stdio 或 streamable HTTP。三个工具：`describe_model`（模型的 `/metadata`）、
  `predict_actions`（给一个观测，返回一段动作 chunk，不执行）和 `reset_session`。模型来自已经在运行的 `hivla serve`
  （`--endpoint`），或者在同一个进程里加载（`--config`）。服务里没有机器人，agent 通过 hiRobot 自己的 MCP 服务执行 chunk。
  - 观测的字段和 hiRobot `get_observation` 相同，还可以把它的 `frames` 一起传进来，chunk 里的目标就带上同样的坐标系。
  - 结果用 hiRobot、hiTool 的 MCP 服务共用的格式：`structuredContent` `{ok, code, message, data, frames}`、共用错误码，
    超过 64 个元素的数组作为 `.npy` 资源，用 `resources/read` 读取。
  - Python 接口：`hivla.serving.mcp`（`ModelTools`、`build_server`、`serve_mcp`）。见 `docs/api.zh-CN.md` 的"MCP 服务"一节。
- extra `hivla[robot]`，给 `hivla.robot` 用：`hirobot>=0.0.2` 和 `hivla[client]`。hiRobot 不在 PyPI 上，要先从 GitHub 安装。
  在 hiRobot 0.0.2 到 0.0.11 上测过。
- GitHub Actions 上的 CI。

### 变更

- **不兼容**：`openpi_pi05_libero` 和 `rlinf_pi05_libero` 的夹爪改用末端名返回，`gripper["eef"]`（原来是
  `gripper["gripper"]`），和 `ee_targets["eef"]` 一致，也和 hiRobot 取 `gripper` 键的方式一致。自己写的配置里
  `gripper_range: {gripper: ...}` 要改成 `{eef: ...}`。
- README：配套项目（hiRobot、hiWBC、hiTool、hiAgent、hiApp）移到顶部一行；架构图改成 hiAgent 通过 MCP 调用 hiVLA、
  hiRobot 通过 `hivla.client` 调用；新增"AI agent（MCP）"一节。

## [0.0.3] - 2026-11-15

有状态模型的 WebSocket 连接断开后，客户端会告诉调用方这个 episode 丢了。

### 变更

- `VlaWsClient`：已经开始的 episode 断了连接后，对有状态模型的下一次 `act` 或 `observe` 会重新连接、reset 新会话，
  然后抛出新的 `hivla.client.SessionLost`（`RuntimeError` 的子类）。以前是把请求发给没 reset 过的会话，收到服务端报错。
  捕获到它就从头开始这个 episode，下一次调用照常工作。无状态模型和以前一样只重连。

## [0.0.2] - 2026-11-14

初步支持 Pokebot 云端 RoboAPI。

### 新增

- `pokebot` family：通过 RoboAPI（`https://api.pokebot.com/v1`）调用 Pokebot 云端模型 `poke-aurora`，内置配置
  `pokebot_aurora`。输入一张腕部相机图、末端位姿和夹爪开度，返回末端绝对位姿，作为 `cartesian` 模式的 `ee_targets`。
  这个 family 有状态：每个 episode 一个 RoboAPI 会话，并按 API 要求发送执行回执。请求超时后先向服务端查这一轮的结果，
  不重发，同一段动作不会取两次。API key 从 `POKEBOT_API_KEY` 读取。已对真实 API 验证，还没上真机。
- 指南 `docs/families/pokebot.zh-CN.md`（和英文版），包括上真机前要做的 RoboAPI 标定和工具坐标系设置。
- README 的 family 画廊和 family 表里加了 PokeBot。

### 修正

- `docs/api.zh-CN.md`：`VlaWsClient` 接收服务的基础 URL，`/ws` 由客户端自己加。

## [0.0.1] - 2026-11-14

第一个公开版本：把一个 VLA checkpoint 放在统一的网络接口后面提供服务。机器人一侧发来观测，拿回一段动作
（action chunk）；所有跟模型有关的处理都在服务端。

### 新增

- **模型系列**：`lerobot`（LeRobot v0.6.2 的单帧观测 policy，比如 ACT）、`openpi`（π₀、π₀.₅、π₀-FAST）、
  `gr00t`（GR00T N1.6 / N1.7）、`starvla`（`baseframework` checkpoint，比如 QwenGR00T、QwenOFT）、
  `xpolicylab`（任意 XPolicyLab policy，有状态）和 `rlinf`（RLinf 的 PyTorch 版 π₀ / π₀.₅）。每个系列都用模型自己的代码
  和前后处理运行。`generic` 系列部署普通的 torch / ONNX / TensorRT checkpoint，用配置里的 `norm_stats` 做归一化。
  新增一个系列只需要一个 `FamilyAdapter`。
- **内置配置**，按名字使用（`hivla configs` 列出全部）：`lerobot_act_aloha`、`openpi_pi05_libero`、`gr00t_n1d6_gr1`、
  `starvla_qwengr00t_gr1`、`xpolicylab_demo_g1`、`xpolicylab_demo_ur5e_dual`、`rlinf_pi05_libero`，以及
  `example` / `echo_example` / `router_example`。checkpoint 路径从环境变量读（`${HIVLA_MODELS}`、`${OPENPI_DATA_HOME}`、
  `${RLINF_CKPT}`）；变量没设又没有默认值时直接报错，不会悄悄解析到错误的路径。
- **服务端**：`hivla serve` 在 HTTP 上提供 `POST /act`、`POST /reset`、`POST /observe`、`GET /metadata` 和
  `GET /health`，WebSocket（`/ws`）上是同样的约定。请求体是 JSON（数组用 base64 编码）或 msgpack。object dtype 的数组
  会被拒绝，所以请求里带不进 pickle。可选的 `server.api_key` 保护 HTTP 端点（`/ws` 还不查）。
- **线上用 hiRobot 的字段**：观测和回复用 hiRobot `Observation`、`ActionChunk` 的字段名（`joint_targets`、`mode`、
  `kp`、`kd`、`ee_targets`、`gripper`、`parts` 等）。`policy.state_layout` 用这些字段拼出模型的状态向量，
  `policy.gripper_range` 把模型的夹爪输出映射到 hiRobot 的开合度（0 闭合，1 张开）。`/metadata` 报告
  `protocol_version`（3）、`n_action_steps` 和模型需要机器人提供什么。
- **有状态模型的会话**：在请求之间保留历史的模型，每个 episode 开始时会被 reset，还可以读到每一个执行过的步
  （`/metadata` 里 `observe: every_step`）。有状态模型一次只服务一个会话，第二个会话会收到 `409`。
- **客户端**：`hivla.client.VlaClient`（HTTP）和 `VlaWsClient`（WebSocket）只需要 numpy 和 `hivla[client]`，
  不需要模型的任何依赖。`hivla.robot.run_episode` 让部署好的模型驱动一台 hiRobot `Robot`。
- **更快的服务**：并发请求动态合批（`max_batch_size`）；重复观测直接返回上一段动作的缓存；`torch.compile`；
  `AsyncInferenceEngine` 在机器人执行当前这段动作时预测下一段。
- **多张 GPU 共用一个地址**：`hivla route` 把 `POST /act` 分到多个服务（轮询、最少在途请求或一致性哈希）。
  连不上的后端立刻返回 `502`。
- **每个模型一个环境**：`hivla launch` 从任意环境里用配置指定的那个环境的 Python 启动服务。
  `hivla inspect` 不加载权重就能看配置解析成什么。
- 已验证：π₀.₅ 在 LIBERO 上 4 个 suite 平均 97.05%（openpi 报告 96.85%）；GR00T N1.6 在 RoboCasa GR-1 上
  5 / 10 个 episode；StarVLA QwenGR00T 在 RoboCasa GR-1 上 37 / 50；RLinf Pi05-LIBERO-SFT 跑了 LIBERO spatial；
  LeRobot ACT ALOHA 在 HTTP 和 WebSocket 上的动作形状；XPolicyLab `demo_policy` 在 hiRobot 的 MuJoCo G1 上。
  还没有部署过带真实权重的 XPolicyLab policy。

[0.0.5]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/humanoidintelligence/hiVLA/releases/tag/v0.0.1
