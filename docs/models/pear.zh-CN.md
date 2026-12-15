# PEAR

[English](./pear.md) | 简体中文

类型：`pear`。[PEAR](https://github.com/mit-han-lab/pear) 训练 VLM 在一段长对话里控制机器人。每个用户轮次带着机器人状态的 JSON 和相机图像；模型先思考，回答最后是一个 fenced `json` 块，给出每个量的变化量。Hugging Face 上的权重：`mit-han-lab/Qwen3.8-27B-PEAR`（27.4B 参数）、`-LIBERO_only`、`-NVFP4`。PEAR 的代码是 Apache-2.0，模型卡没写许可证（2026-12-14）。

模型由 vLLM 加载，hiVLA 是客户端。hiVLA 按 PEAR 的 LIBERO family（`pear/envs/libero`）维护对话，采样参数用 PEAR station 客户端的，再把每次回答换成一个末端绝对目标位姿。hiVLA 不加载权重，也不需要 GPU。

这个模型类型是**有状态**的：对话就是状态，`reset` 开一段新对话，服务一次只服务一个会话。

## 环境

hiVLA 这边需要 `httpx` 和 Pillow（`pip install "hivla[server,client,vision]"`）。vLLM 服务需要放得下 27B 模型的 GPU（光 BF16 权重就约 55 GB）。下面是 PEAR `pear/models/qwen3_5/deploy.yaml` 的主要设置，去掉了 DFlash draft 和它自己的 kernel：

```bash
vllm serve mit-han-lab/Qwen3.8-27B-PEAR --port 8002 --reasoning-parser qwen3 \
  --max-model-len 260096 --limit-mm-per-prompt '{"image": 1016}' \
  --override-generation-config '{"temperature": 1.0, "top_k": -1, "top_p": 0.95}'
```

`qwen3` reasoning parser 要开：它把思考和回答分开返回，backend 只从回答里读动作。

## 配置

`examples/pear/qwen3_8_27b_libero.yaml`：

| 键 | 默认值 | 含义 |
|---|---|---|
| `model` | 必填 | 服务上的模型名 |
| `ee` | 必填 | 输入位姿和输出目标所属的末端执行器 |
| `cameras` | 必填 | 每轮发的相机，按顺序，每张前面一个 `[name]` 标签 |
| `base_url` | `http://127.0.0.1:8002/v1` | vLLM 服务的 OpenAI API |
| `api_key_env` | `PEAR_API_KEY` | 存服务 key 的环境变量（可不设） |
| `gripper` | `ee` | 夹爪名 |
| `base_pose` | 无 | 机器人 base 在 `ee_poses` 坐标系里的位姿 `[x, y, z, qx, qy, qz, qw]`；不设表示 `ee_poses` 已经在 base 坐标系里 |
| `gripper_span_cm` | `8.0` | 开度为 1 时两指间距（Panda 是 8 cm） |
| `environment` | PEAR 的 LIBERO 说明 | system prompt 的 ENVIRONMENT 一节；`""` 表示不要这一节 |
| `instruction` | 无 | 观测里没有 instruction 时用它 |
| `mirror_sides` | `false` | 把 instruction 里的 "left" 和 "right" 互换（PEAR 在 LIBERO 上这么做） |
| `hold_steps` | `20` | chunk 的行数，同一个目标重复。必须等于 `action_horizon` |
| `keep_images` | 全部 | 只保留最近 N 轮的图像，更早的换成一句文字说明 |
| `temperature`、`top_p`、`top_k` | `1.0`、`0.95`、`-1` | 采样参数（PEAR 的） |
| `reasoning_effort` | `xhigh` | 传给 chat template |
| `max_tokens` | 服务的上限 | 生成上限 |
| `jpeg_quality`、`timeout` | `90`、`600` | 图像编码质量，每次请求的超时秒数 |

## 输入输出

输入：

* `ee_poses[ee]`：`[x, y, z, qx, qy, qz, qw]`。设了 `base_pose`（或观测里带 `extra.robot_base_pose`，它优先）时，先把位姿换到 base 坐标系。
* `gripper[gripper]`：开度，在 [0, 1] 之间。
* `cameras` 里每个相机的 `images[camera]`：HxWx3 RGB，以 JPEG 发送。
* `instruction`：任务，第一轮放进 system prompt。

每个用户轮次是 `json.dumps(state)`、一个空行、PEAR 的提醒语，然后每个相机一个 `[camera]` 加图像。state 的结构和小数位数和 PEAR 一样：

```json
{"arm": {"x": 10.0, "y": -5.0, "z": 30.0, "roll": 3.14, "pitch": 0.0, "yaw": 0.0},
 "gripper": {"width": 8.0}}
```

位置单位是 cm（1 位小数）。roll、pitch、yaw 是固定轴角，单位 rad，`Rz(yaw) Ry(pitch) Rx(roll)`（2 位小数）。width 是 `开度 * gripper_span_cm`。

输出（`mode: cartesian`）：同一个目标重复 `hold_steps` 行。

* 位置：实测位置加变化量（从 cm 换算）。
* 朝向：实测的 roll / pitch / yaw 加变化量。
* 夹爪：width 变化为正给 1（张开），为负给 0（闭合）；为 0 保持上一次的命令，第一轮用观测到的开度。
* `extra.action`：解析出的模型动作。

PEAR 自己的控制器会闭环执行一个动作，直到到达目标并停稳（3 mm / 0.02 rad，最多 100 个 tick）。这里机器人执行 chunk 的 `hold_steps` 个 tick，下一轮的状态报告机械臂实际到了哪里。到达目标后，backend 没办法让 chunk 提前停下。

PEAR 没有完成信号：episode 什么时候结束由机器人或 benchmark 决定。

## 出错

backend 读 `</think>` 之后最后一个 fenced `json` 块。块里必须正好有 `arm`（x、y、z、roll、pitch、yaw）和 `gripper`（width）两部分，每个都是有限的数。不满足就抛 `PearError`，这次请求失败。失败的这一轮不记进对话，下一次请求从同一段对话重新问。

## 验证情况

只有离线测试：`tests/models/pear` 用一个假的 vLLM 服务，检查请求（system prompt、state JSON 和小数位数、图像标签、采样参数）、base 坐标系换算、目标位姿（和手算的值对比）、夹爪规则、对话历史、`keep_images` 和解析错误。

没验证过：真实的 vLLM 服务（27B 模型放不进开发机的 24 GB GPU）、任何 benchmark 或真机。

## LIBERO 分数

在 LIBERO 上，这个模型走的是 hiBench 的绝对位姿 `cartesian` 模式（2026-12-14 加的），不是 LIBERO 原生的 `cartesian_delta` 控制。它的分数不能和发增量动作的方法直接对比，报结果的地方都要写明。hiBench 也会记录模式：每个 episode 的结果和结果文件里都有 `action_modes`，`hibench run` 打印汇总时也会显示。

## 常见问题

* **位姿坐标系不对。** PEAR 读的是 base 坐标系里的工具点。hiBench 的 LIBERO driver 报的是世界坐标系位姿，也不给 base 位姿：把 `base_pose` 设成场景里 `robot0_base` 的位姿。
* **图像没旋转。** PEAR 的 LIBERO 图像转了 180 度，`mirror_sides` 是为了配合它把左右互换。hiBench 的 LIBERO driver 也是这样转的。别的图像来源要么也这样转，要么不开 `mirror_sides`。
* **步数预算。** 在 PEAR 自己的评测里，一个动作最多跑 100 个 tick。tick 预算固定的 benchmark（LIBERO 是 220 到 520）得到的成功率可能比 PEAR 报的低。
* **没开 reasoning parser。** 不加 `--reasoning-parser qwen3`，思考会留在回答里。backend 仍然取 `</think>` 之后最后一个块，但对话历史里会把思考当成回答文本。
* **机器人不接 `cartesian`。** chunk 是绝对位姿，只接增量的机器人执行不了。
* **不能放在 `hivla route` 后面。** 路由器不转发 `/reset`。
