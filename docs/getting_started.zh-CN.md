# 入门

[English](./getting_started.md) | **简体中文**

README [快速开始](../README.zh-CN.md#快速开始)之后的内容：在模型自己的环境里部署真实模型、GR00T N1.6 的完整示例、
把部署好的模型跑在机器人上，以及 AI agent。

## 为真实模型安装

每个模型系列都锁定了自己的 torch / transformers 版本，而且互相冲突。所以 hiVLA 不自带深度学习框架：
你把它作为一个轻量库**装进模型自己的环境**，每个模型跑一个服务进程。按需选择 extra：

| Extra | 增加的内容 |
| --- | --- |
| `server` | `hivla serve` 和 `hivla route`（FastAPI、uvicorn） |
| `client` | `hivla.client` 和 `remote` 后端（httpx、websockets） |
| `torch` / `onnx` / `tensorrt` | `generic` 系列的各个后端 |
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

每个系列的环境和 checkpoint 见它的[指南](families/README.zh-CN.md)。

## 完整示例：在 Fourier GR-1 上部署 GR00T N1.6

从全新 clone 开始，为 Fourier GR-1 人形机器人（embodiment tag `gr1`）部署 NVIDIA 的 GR00T N1.6-3B。

**1. 装进 GR00T 环境。** 按 [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) n1.6 的说明配好环境
（Python 3.12、torch 2.7.1+cu128），再把 Eagle backbone 需要的 `flash-attn` 和 hiVLA 装进同一个环境：

```bash
git clone https://github.com/humanoidintelligence/hiVLA.git && cd hiVLA
conda activate gr00tn1d6                              # your GR00T environment
pip install flash-attn --no-build-isolation          # the Eagle backbone needs it
pip install -e ".[server,client]"
```

**2. 从 Hugging Face 下载 checkpoint。** GR00T 的 VLM backbone 需要申请权限，所以先在
[`nvidia/GR00T-N1.6-3B`](https://huggingface.co/nvidia/GR00T-N1.6-3B) 申请访问，并用 `hf auth login` 登录：

```bash
export HIVLA_MODELS=/path/to/your/models
hf download nvidia/GR00T-N1.6-3B --local-dir $HIVLA_MODELS/Isaac-GR00T-n1.6/checkpoints/GR00T-N1.6-3B
```

`src/hivla/configs/gr00t_n1d6_gr1.yaml` 从 `${HIVLA_MODELS}` 读取 checkpoint 路径。配置会展开 `~`、`$VAR`、`${VAR}`
和 `${VAR:-default}`，所以里面没有和机器相关的路径。没设置、又没有默认值的变量会直接报错，路径不会
悄悄指到错误的地方。

**3. 先检查配置，再启动服务。** `hivla inspect` 解析配置但不加载权重：

```bash
hivla inspect --config gr00t_n1d6_gr1     # prints what will be served
hivla serve   --config gr00t_n1d6_gr1     # loads GR00T on the GPU, listens on :8000
```

**4. 确认它能应答**，在另一个终端里：

```bash
curl localhost:8000/health        # {"status":"ok"}
curl localhost:8000/metadata      # action_dim 29, cameras, action_horizon, ...
```

不启动服务也可以测试模型：`scripts/smoke_gr00t_n1d6.py` 在进程内加载模型，发送合成的观测，检查每段
chunk 的形状（`--http` / `--ws` 会走一个它自己起的本地服务）：

```bash
python scripts/smoke_gr00t_n1d6.py --config gr00t_n1d6_gr1 --iters 10
```

**5. 用它驱动机器人**，用 `hivla.robot`（见下一节），或通过 hiAgent：把 hiAgent 机器人配置里的
`vla.endpoint` 设为 `http://<host>:8000`。见 hiAgent 的[快速开始](https://github.com/humanoidintelligence/hiAgent#quick-start)。

其他系列的用法相同，各自在自己的环境里，各有自己的内置配置（`hivla configs` 列出全部），步骤见各自的
[指南](families/README.zh-CN.md)。每份配置从一个必须设置的环境变量读取 checkpoint：`gr00t` 和 `starvla` 用 `${HIVLA_MODELS}`，`openpi` 用 `${OPENPI_DATA_HOME}`，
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

不用权重也能试：为 MuJoCo G1 部署 XPolicyLab 的 `demo_policy`（`src/hivla/configs/xpolicylab_demo_g1.yaml`，见
[XPolicyLab 指南](families/xpolicylab.zh-CN.md)），再在 hiRobot 的环境里运行上面的代码。

`run_episode` 只是一个最小的循环。完整的 agent 循环在
[hiAgent](https://github.com/humanoidintelligence/hiAgent) 里，它通过 `hivla.client` 调用 hiVLA，再把返回的 chunk 在 hiRobot 上执行。

## AI agent（MCP）

`hivla mcp` 把模型作为 MCP 服务提供给 LLM agent（Claude Code、Claude Desktop、hiAgent），有三个工具：
`describe_model`、`predict_actions`（给一个观测，返回一段 chunk，不执行）和 `reset_session`。结果格式是 hi* 各 MCP 服务共用的，
和 [hiTool](https://github.com/humanoidintelligence/hiTool)（感知和规划工具）、hiRobot 自带的 MCP 服务一样，所以一个 agent
可以同时连这三个。需要 Python 3.10+ 和 `pip install 'hivla[mcp]'`：

```bash
hivla serve --config echo_example --port 8000 &       # 或任何模型，在它自己的环境里
claude mcp add hivla -- hivla mcp --endpoint http://127.0.0.1:8000
```

工具、参数和错误码见 [API 参考](api.zh-CN.md#mcp-服务)。
