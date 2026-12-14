# 更新日志

每个 hiVLA 版本用户看得到的变化，新的在上面。格式参照
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。0.1.0 之前任何版本都可能有不兼容的接口或线协议改动，
这类改动列在"移除"或"变更"下，并标 **不兼容**。

## [0.0.7] - 2026-12-14

### 新增

- `showharness` 模型类型：调用跑着 Show-Harness LoRA VLM（`showlab/Show-Harness-VLMs`）的 vLLM 服务。每次发俯视图和腕部图，
  用 Show-Harness 的 v3 prompt，把模型回答的一个 token 换成末端绝对目标位姿（`cartesian`）。`DONE` 会设 `extra.done`。
  示例 `examples/showharness/qwen3_5_2b.yaml`，指南 `docs/models/showharness.zh-CN.md`。`agentview_rotate` / `wrist_rotate`
  （0 或 180）先把图像转一下；用 hiBench 的 LIBERO driver 时设 `wrist_rotate: 180`。`examples/showharness/fake_done.yaml`
  配 `examples/showharness/fake_vllm.py` 不用 GPU 就能代替模型，用来测客户端怎么处理 `extra.done`。
- `pear` 模型类型：调用跑着 PEAR `mit-han-lab/Qwen3.8-27B-PEAR` 的 vLLM 服务。每个 episode 一段对话：每轮按 PEAR 的
  LIBERO family 发位姿（base 坐标系，cm / rad）和图像，把回答里的位姿变化换成末端绝对目标位姿（`cartesian`），重复
  `hold_steps` 行。示例 `examples/pear/qwen3_8_27b_libero.yaml`，指南 `docs/models/pear.zh-CN.md`。
- `docs/api.zh-CN.md` 写明 chunk 上的 `extra.done` 是模型的任务完成标记：客户端执行完这个 chunk 的窗口后不再请求。
- README 模型墙加了 Show-Harness 和 PEAR。

### 变更

- 文档站的构建文件（Jekyll 配置、插件、includes、样式、Gemfile）从 `docs/` 移到 `.github/docs-site/`，`docs/` 只放页面。

## [0.0.6] - 2026-12-13

"模型系列"（family）改叫"模型类型"（model type），目录照 transformers 排；部署配置移出包，放到 `examples/`。
旧配置、旧 import 和旧命令行参数都不能再用，下面列出要怎么改。新功能：`hivla setup` 检查并安装一份配置要的东西，
`hivla route` 支持有状态模型。

### 新增

- `hivla setup CONFIG`：检查一份配置在当前环境里要什么（Python、hiVLA 的 extra、模型类型的包、GPU / CUDA / torch、
  配置读的环境变量、权重），缺的 extra 先问再用 pip 装上，其余的打印怎么获取。选项有 `--check`、`--dry-run`、
  `--yes`、`--json`（各 hi* 仓库共用的 setup 报告，schema 1）、`--smoke`（加载模型、跑一次推理）、
  `--download-weights`（只下 Hugging Face 上的权重）、`--env`（给另一个环境装）和 `--robot`（再跑 `hirobot setup`，
  要求 hiRobot 0.0.16 及以后）。退出码：0 就绪，1 有缺的，2 参数错或配置读不了。配置可以带一节 `setup:`，只有这个命令读。
- `hivla setup CONFIG --install-env [--prefix DIR] [--ref REF]`：给配置的模型类型新建一个 uv 环境，在固定提交上克隆
  模型的上游代码（openpi、gr00t、lerobot、xpolicylab 有固定提交；starvla、rlinf 要给 `--ref`），在里面装上 hiVLA，
  再在那里检查这份配置。默认前缀是 `$HIVLA_HOME/envs/<type>`。
- `hivla route` 支持有状态模型：转发 `/metadata`（启动时各后端的必须一致，最多等新配置项 `router.startup_timeout`）、
  `/reset`、`/observe` 和 `/ws`。有状态模型的会话固定在它 `/reset` 时分到的后端上，后端数不少于并行回合数时，
  两个回合不会共用一个后端。每条 `/ws` 连接固定在一个后端上。
- 外部模型类型：包里声明 `hivla.models` entry point（`my_model = "my_pkg.hivla_model:MyAdapter"`），或在配置里按路径写适配器（`type: my_pkg.hivla_model:MyAdapter`）。内置类型列在 `hivla.models.auto.MODELS`，用到时才 import。
- 服务端拒绝浮点数组里有 NaN 或 inf 的 action chunk，报错写出字段和第一个坏值的下标。
- 新错误码 `MODEL_OUTPUT_INVALID`，用于没通过服务端检查的 chunk：`predict_actions` 返回它（`--config` 和 `--endpoint`
  都是），`/act` 返回 500 和 `{"detail": {"code", "message"}}`，`/ws` 的 `error` 带 `code`。以前 MCP 把这种 chunk
  报成 `INVALID_INPUT`，像是观测错了。Python 里是 `hivla.core.policy.ChunkError`，`ValueError` 的子类。
- `examples/benchmark/hibench_libero.sh` 用 π₀.₅-LIBERO 起 `hivla serve`，再对它跑 hiBench 的 LIBERO。

### 变更

- **不兼容** 配置键 `model.family` 改为 `model.type`（取值不变：`generic`、`openpi` 等）。还写着 `family`
  的配置加载时报错，并告诉你新键名。
- **不兼容** `--config` 只接受路径。包里不再带 YAML；原来的内置配置在仓库的 `examples/` 里，每个 checkpoint
  一份，按类型分目录（`examples/openpi/pi05_libero.yaml`、`examples/gr00t/n1d6_gr1.yaml` 等），另有 `echo.yaml`、
  `generic.yaml`、`router.yaml`。只写名字（如 `--config openpi_pi05_libero`）会报错并指向 `examples/`。
  源码包（sdist）带 `examples/`，wheel 不带。
- **不兼容** hiBench policy 从模块改成仓库里的一个文件：`examples/benchmark/hibench_policy.py`（`HiVlaPolicy`）。
  用 `hibench run ... --policy <hiVLA 检出>/examples/benchmark/hibench_policy.py:HiVlaPolicy` 加载，需要支持按路径
  加载 policy 的 hiBench。运行身份里的 policy 名还是 `hivla`，所以以前的运行照样能合并、续跑。
- **不兼容** Python 包 `hivla.families` 改为 `hivla.models`，每个类型一个目录（`hivla.models.openpi.modeling_openpi`）。
  改名：`FamilyAdapter` → `ModelAdapter`、`NativeFamily` → `NativeAdapter`、`<X>Family` → `<X>Adapter`、
  `available_families` → `available_models`、`register_family` → `register_model`、`ModelSpec.family` → `ModelSpec.type`。
- **不兼容** 线协议升到 4：`/metadata` 和 MCP 工具 `describe_model` 报 `model_type`，不再报 `family`。
  `n_action_steps`、`observe` 以及 `/act` 的请求和回复不变；`hivla.client` 接受任何协议版本的服务。
- **不兼容** 模型类型的 `native_kwargs` 按它的配置类检查（`models/<类型>/configuration_<类型>.py`，
  如 `OpenpiConfig`）。以前不认识的键会被静默忽略，现在直接报错，并给出最接近的已知键；缺必填键、
  值的类型不对也报错。`hivla inspect` 不加载权重就把这些列在 `problems` 里，有问题时退出码为 1。
- `hivla route` 除了 `/act`，也在 `/reset`、`/observe` 和 `/ws` 上检查 `api_key`。
- 文档：各模型的指南从 `docs/families/` 移到 `docs/models/`（站点上是 `/models/`），README 照片墙的图片从
  `assets/families/` 移到 `assets/models/`。指向 `docs/families/...` 的旧链接会断。

### 移除

- **不兼容** `hivla.bench` 模块和它的 `hibench.policies` entry point：`hibench run ... --policy hivla` 找不到这个
  policy 了。改用上面的文件路径。
- **不兼容** `hivla configs`（不再有内置配置可列）。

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

[0.0.7]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.6...v0.0.7
[0.0.6]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.5...v0.0.6
[0.0.5]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/humanoidintelligence/hiVLA/releases/tag/v0.0.1
