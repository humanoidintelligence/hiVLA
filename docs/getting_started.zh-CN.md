# 入门

[English](./getting_started.md) | **简体中文**

README [快速开始](../README.zh-CN.md#快速开始)之后的内容：在模型自己的环境里部署真实模型、GR00T N1.6 的完整示例、
把部署好的模型跑在机器人上，以及 AI agent。

## 为真实模型安装

每个模型类型都锁定了自己的 torch / transformers 版本，而且互相冲突。所以 hiVLA 不自带深度学习框架：
你把它作为一个轻量库**装进模型自己的环境**，每个模型跑一个服务进程。按需选择 extra：

| Extra | 增加的内容 |
| --- | --- |
| `server` | `hivla serve` 和 `hivla route`（FastAPI、uvicorn） |
| `client` | `hivla.client` 和 `remote` 后端（httpx、websockets） |
| `torch` / `onnx` / `tensorrt` | `generic` 模型类型的各个后端 |
| `vision` | 用 Pillow 缩放图像 |
| `dev` | pytest 和 ruff |

服务不一定要在模型的环境里启动。`hivla launch` 读配置里的 `launch.env`（conda 环境名、环境目录或 Python
路径），检查那个环境里能 import hiVLA、端口没被占用，再用那个 Python 启动 `hivla serve`，等到 `/health`
应答为止：

```yaml
launch:
  env: gr00tn1d6           # the model's environment
  ready_timeout: 600       # seconds to wait for /health
```

```bash
hivla launch --config <model>             # from any env with hiVLA
```

每个模型类型的环境和 checkpoint 见它的[指南](models/README.zh-CN.md)。

### 用 `hivla setup` 检查环境

`hivla setup <配置>` 在当前环境里检查这个配置要什么，pip 能装的就装上：这个模型类型要的 hiVLA extra、模型自己的包、
Python 版本、GPU、驱动支持的 CUDA 和 torch 的编译版本、配置读的环境变量，以及权重（来源、许可证、要不要登录）。
要检出或编译的包（openpi、Isaac-GR00T、flash-attn）只检查，报告里打印装法和模型类型指南的链接。不跑 sudo。
安装或下载前先列出命令、问一下；`--yes` 不问，没有终端可问（又没加 `--yes`）就只检查。
退出码：0 就绪，1 缺必需项，2 参数错或配置读不了。

```bash
hivla setup examples/gr00t/n1d6_gr1.yaml --check           # 只查，不装
hivla setup examples/gr00t/n1d6_gr1.yaml                   # 缺的 extra 用 pip 装上（先问）
hivla setup examples/gr00t/n1d6_gr1.yaml --yes             # 不问，直接装
hivla setup examples/gr00t/n1d6_gr1.yaml --env gr00tn1d6   # 处理另一个环境（那边没有 hiVLA 就先装）
hivla setup examples/rlinf/pi05_libero.yaml --download-weights   # 顺便下载 Hugging Face 上的权重
hivla setup examples/echo.yaml --smoke             # 然后加载模型、跑一次推理
hivla setup examples/gr00t/n1d6_gr1.yaml --robot fourier_gr1t2   # 再跑一次 `hirobot setup fourier_gr1t2`
```

`--dry-run` 打印会装什么、下载什么。`--json` 打印给 agent 的报告，格式是各 hi* 仓库共用的 setup 报告
（和 hiRobot 的 `hirobot setup --json` 一样，schema 1）：顶层 `tool`、`schema`、`mode`（`apply`、`check` 或
`dry_run`；没确认的 apply 写 `check`）、`ready`、`targets`。唯一的 target 就是这个配置（`target`、`kind`、`path`、
`ready`、`items`、apply 会跑的 `commands`、`notes`，另有 `model`、`model_type`、`python`）。每项有 `kind`、`name`、
`required`、`status`，`status` 是 `ok`、`missing`、`installed`、`downloaded`、`failed`（本次试了失败）、
`blocked`（等别的项，见 `blocked_by`）、`external`、`unknown` 之一；`note` 是查到了什么，`how` 是怎么补，
`error` 是失败原因，`auto` 表示 `hivla setup` 自己会装。dry run 时剩下的都是 `auto` 就算就绪。机器人那一侧是
hiRobot 自己的 `hirobot setup`，hiVLA 调用它（能 import hiRobot 时在进程内调），整份报告放在 target 的
`delegated` 里；`--robot` 要求 hiRobot 带 `hirobot setup`（0.0.16 及以后）。对 `pokebot` 配置用 `--smoke` 会发一次付费请求。

### 用 `--install-env` 建一个模型的环境

`hivla setup <配置> --install-env` 不查当前环境，而是给配置的模型类型新建一个环境：在固定的提交上克隆模型的上游仓库，
用它要的 Python 建一个 [uv](https://docs.astral.sh/uv/) 环境，按模型指南的装法装好上游代码和 hiVLA，再在新环境里跑
`hivla setup <配置>`。要有 `uv` 和 `git`；缺 uv 时报告里写怎么装。

```bash
hivla setup examples/openpi/pi05_libero.yaml --install-env --dry-run   # 列出要跑的命令
hivla setup examples/openpi/pi05_libero.yaml --install-env             # 先问，再装
hivla setup examples/xpolicylab/demo_g1.yaml --install-env --yes --smoke
hivla setup examples/starvla/qwengr00t_gr1.yaml --install-env --ref <提交>
```

全部放在 `--prefix` 下（默认 `$HIVLA_HOME/envs/<类型>`，`HIVLA_HOME` 默认 `~/.cache/hivla`）：检出在
`<prefix>/<仓库名>`，环境在 `<prefix>/env`（用 `<prefix>/env/bin/hivla serve --config ...` 起服务，或把配置的
`launch.env` 指向它），做过什么记在 `<prefix>/hivla-env.json`。它不往当前环境里装，也不用不是它建的非空目录；
在自己的 prefix 上再跑一次会跳过已做完的步骤。

| 类型 | 固定在 | Python | 环境 |
|---|---|---|---|
| openpi | `650c5b0` | 3.11 | 按 openpi 的 `uv.lock` 做 `uv sync` |
| gr00t | tag `n1.6-release` | 3.12 | 按 Isaac-GR00T 的 `uv.lock` 做 `uv sync`（含 flash-attn 的 wheel） |
| lerobot | `9f45b7b`（v0.6.2） | 3.12 | `uv venv`，torch 2.10，lerobot 可编辑安装 |
| xpolicylab | `6baccd5` | 3.11 | `uv venv`，XPolicyLab 可编辑安装 |
| starvla、rlinf | 没有：用 `--ref` 给 | 3.10、3.11 | `uv venv`，按指南的步骤 |

要对着本机 CUDA 编译的（StarVLA 的 flash-attn）和只属于某个 XPolicyLab policy 的（它的 `install.sh`）只打印，不跑。
确认和上面一样：一次列出所有命令问一次，`--yes` 不问，没有终端只检查。新环境的报告放在 target 的 `delegated` 里
（`by: "hivla setup"`）；装的时候确认了才跑它的 `--smoke`，`--download-weights` 只在 `--yes` 时下载。报告里查本机的
（uv、git、prefix）是 `system`，装的步骤（检出、环境、包）是 `python`。

配置里可选的 `setup:` 一节列出权重和自检的输入，加载时不读：

```yaml
setup:
  env:
    HIVLA_MODELS: directory holding the downloaded base checkpoints
  weights:
    - name: GR00T-N1.6-3B
      path: ${HIVLA_MODELS}/Isaac-GR00T-n1.6/checkpoints/GR00T-N1.6-3B
      source: hf://nvidia/GR00T-N1.6-3B   # hf:// is downloaded by --download-weights
      license: NVIDIA's, in the repo's LICENSE file
      login: true
  smoke:
    image_size: [256, 256]     # per camera, unless policy.cameras gives sizes
    state_dim: 29              # joint_pos length (default policy.action_dim)
```

## 完整示例：在 Fourier GR-1 上部署 GR00T N1.6

从全新 clone 开始，为 Fourier GR-1 人形机器人（embodiment tag `gr1`）部署 NVIDIA 的 GR00T N1.6-3B。

**1. 装进 GR00T 环境。** 按 [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) n1.6 的说明配好环境
（Python 3.12、torch 2.7.1+cu128），再把 Eagle backbone 需要的 `flash-attn` 和 hiVLA 装进同一个环境：

```bash
git clone https://github.com/humanoidintelligence/hiVLA.git && cd hiVLA
conda activate gr00tn1d6                              # your GR00T environment
pip install flash-attn --no-build-isolation          # the Eagle backbone needs it
pip install 'hivla[server,client]'
```

**2. 从 Hugging Face 下载 checkpoint。** GR00T 的 VLM backbone 需要申请权限，所以先在
[`nvidia/GR00T-N1.6-3B`](https://huggingface.co/nvidia/GR00T-N1.6-3B) 申请访问，并用 `hf auth login` 登录：

```bash
export HIVLA_MODELS=/path/to/your/models
hf download nvidia/GR00T-N1.6-3B --local-dir $HIVLA_MODELS/Isaac-GR00T-n1.6/checkpoints/GR00T-N1.6-3B
```

`examples/gr00t/n1d6_gr1.yaml` 从 `${HIVLA_MODELS}` 读取 checkpoint 路径。配置会展开 `~`、`$VAR`、`${VAR}`
和 `${VAR:-default}`，所以里面没有和机器相关的路径。没设置、又没有默认值的变量会直接报错，路径不会
悄悄指到错误的地方。

**3. 先检查配置，再启动服务。** `hivla inspect` 解析配置但不加载权重：

```bash
hivla inspect --config examples/gr00t/n1d6_gr1.yaml     # prints what will be served
hivla serve   --config examples/gr00t/n1d6_gr1.yaml     # loads GR00T on the GPU, listens on :8000
```

**4. 确认它能应答**，在另一个终端里：

```bash
curl localhost:8000/health        # {"status":"ok"}
curl localhost:8000/metadata      # action_dim 29, cameras, action_horizon, ...
```

不启动服务也可以测试模型：`scripts/smoke_gr00t_n1d6.py` 在进程内加载模型，发送合成的观测，检查每段
chunk 的形状（`--http` / `--ws` 会走一个它自己起的本地服务）：

```bash
python scripts/smoke_gr00t_n1d6.py --config examples/gr00t/n1d6_gr1.yaml --iters 10
```

**5. 用它驱动机器人**，用 `hivla.robot`（见下一节），或通过 hiAgent：把 hiAgent 机器人配置里的
`vla.endpoint` 设为 `http://<host>:8000`。见 hiAgent 的[快速开始](https://github.com/humanoidintelligence/hiAgent#quick-start)。

其他模型类型的用法相同，各自在自己的环境里，各有自己的示例配置（在 [`examples/`](../examples/README.md) 里），步骤见各自的
[指南](models/README.zh-CN.md)。每份配置从一个必须设置的环境变量读取 checkpoint：`gr00t` 和 `starvla` 用 `${HIVLA_MODELS}`，`openpi` 用 `${OPENPI_DATA_HOME}`，
`rlinf` 用 `${RLINF_CKPT}`（它的 tokenizer 还要 `${OPENPI_DATA_HOME}`）。

## 驱动 hiRobot 机器人

[hiRobot](https://github.com/humanoidintelligence/hiRobot) 是机器人一侧：用一个 `Robot` 接口控制不同的机器人，
读取观测，并在每条命令到达硬件之前检查它。人形机器人上，[hiWBC](https://github.com/humanoidintelligence/hiWBC)
在它下面负责平衡和行走。hiVLA 不导入 hiRobot，只有 `hivla.robot` 在被调用时才导入。

`hivla.robot.run_episode` 把部署好的模型跑在一个 hiRobot `Robot` 上。机器人那边的环境只需要 hiRobot 和
`hivla[client]`，不需要模型的任何包：

```python
from hirobot import make_robot
from hivla.client import VlaWsClient
from hivla.robot import run_episode

robot = make_robot("unitree_g1_mujoco", sim=True)
result = run_episode(robot, VlaWsClient("http://127.0.0.1:8012"), max_steps=100,
                     instruction="wave")
print(result.steps, result.chunks, result.stopped_by)   # 100 50 max_steps
```

它先 reset 机器人和服务端，要一段 chunk，用 `send_action` 逐步发出，执行完服务端的 `n_action_steps` 后再要
下一段。对每执行一步都要读观测的模型（`/metadata` 里 `observe: every_step`），它在之后的每一步前发一次
`observe`。真机按 `control_hz` 定速，仿真能跑多快就跑多快。出异常时先让机器人 `hold()`，再抛出错误。

不用权重也能试：为 MuJoCo G1 部署 XPolicyLab 的 `demo_policy`（`examples/xpolicylab/demo_g1.yaml`，见
[XPolicyLab 指南](models/xpolicylab.zh-CN.md)），再在 hiRobot 的环境里运行上面的代码。

`run_episode` 只是一个最小的循环。完整的 agent 循环在
[hiAgent](https://github.com/humanoidintelligence/hiAgent) 里，它通过 `hivla.client` 调用 hiVLA，再把返回的 chunk 在 hiRobot 上执行。

## 在 hiBench 上评测

[hiBench](https://github.com/humanoidintelligence/hiBench) 在自己的环境里跑基准，通过网络和模型通信，仿真器和模型不共用任何包。
hiBench policy 是 hiVLA 检出目录里的脚本 [`examples/benchmark/hibench_policy.py`](../examples/benchmark/hibench_policy.py)（`HiVlaPolicy`），
`hivla` 包本身不 import、也不依赖 hiBench。hiBench 按文件路径加载这个 policy，基准那边的环境需要 hiBench、hiRobot 和 `hivla[client]`：

```bash
# 模型环境
hivla serve --config examples/openpi/pi05_libero.yaml --host 127.0.0.1 --port 8011
# 基准环境
hibench run libero -o gripper=raw \
    --policy <hiVLA 检出目录>/examples/benchmark/hibench_policy.py:HiVlaPolicy \
    -p model=openpi-pi05-libero -p endpoint=http://127.0.0.1:8011
```

openpi 的 LIBERO 模型要加 `-o gripper=raw`：它输出的夹爪已经是 LIBERO 自己的 `[-1, 1]`，用 hiBench 默认的
`openness` 会再换算一次，夹爪就反了。这个选项见 hiBench 的 LIBERO 文档。

[`examples/benchmark/hibench_libero.sh`](../examples/benchmark/hibench_libero.sh) 把两步合在一起：在 127.0.0.1 上起 `hivla serve`，
等它起来，跑上面的命令，最后停掉服务。两个环境的可执行文件由 `HIVLA` 和 `HIBENCH` 指定，其余参数传给 `hibench run`：

```bash
HIVLA=<openpi 环境>/bin/hivla HIBENCH=<hiBench 环境>/bin/hibench \
    examples/benchmark/hibench_libero.sh --tasks 0 --trials 1
```

运行身份里的 policy 名是 `hivla`，不是文件路径，所以从不同检出目录、不同机器启动的运行照样能合并、续跑。

每个回合是在 hiBench 的 evaluator 上跑一次 `run_episode`，直到 evaluator 结束它。成功与否只由 hiBench 判定。
模型自己说做完了（chunk 带 `extra["done"]`）会结束这个回合，这个说法记在 hiBench 的判定旁边，不计分。

hiBench 把 policy 选项相同的结果合成一次运行，只说明服务在哪的选项不算在内。这个 policy 的这类选项是 `endpoint`、`timeout`
和 `wire`，所以不同端口上的 worker 会合成一次运行，换了端口也能续跑。用 `-p model=`（或 `-p checkpoint=`）写明模型：
**只给 `endpoint` 时，不同模型的结果会合成一次运行。** 没给 `model` 时 policy 会警告；`model` 和服务端 `/metadata`
里报的 `model` 名字不一致时也会警告。

| `-p` 选项 | 算不算运行的身份 | 含义 |
| --- | --- | --- |
| `model` | 算 | 模型名，比如配置里的 `model.name` |
| `checkpoint` | 算 | checkpoint 路径或哈希，可以代替 `model`，也可以一起给 |
| `n_action_steps` | 算 | 每个 chunk 执行几步（默认用服务端的） |
| `endpoint` | 不算 | `http(s)://HOST:PORT` 走 HTTP，`ws(s)://HOST:PORT` 走 WebSocket |
| `timeout` | 不算 | 每个请求的秒数（默认 10） |
| `wire` | 不算 | `json` 或 `msgpack` |

hiBench 会把所有选项写进结果文件，所以服务端的 `server.api_key` 从环境变量 `HIVLA_API_KEY` 读，`-p api_key=...` 会被拒绝。

一个 policy 只连一个服务。有状态模型（比如 XPolicyLab）一次只服务一个 session，所以每个并行的 `hibench run` 进程要有自己的服务和自己的
`-p endpoint=`，或者都连同一个 [`hivla route`](api.zh-CN.md#路由器)，它的后端数量不少于并行进程数。无状态模型可以共用一个服务。

## AI agent（MCP）

`hivla mcp` 把模型作为 MCP 服务提供给 LLM agent（Claude Code、Claude Desktop、hiAgent），有三个工具：
`describe_model`、`predict_actions`（给一个观测，返回一段 chunk，不执行）和 `reset_session`。结果格式是 hi* 各 MCP 服务共用的，
和 [hiTool](https://github.com/humanoidintelligence/hiTool)（感知和规划工具）、hiRobot 自带的 MCP 服务一样，所以一个 agent
可以同时连这三个。需要 Python 3.10+ 和 `pip install 'hivla[mcp]'`：

```bash
hivla serve --config examples/echo.yaml --port 8000 &       # 或任何模型，在它自己的环境里
claude mcp add hivla -- hivla mcp --endpoint http://127.0.0.1:8000
```

工具、参数和错误码见 [API 参考](api.zh-CN.md#mcp-服务)。
