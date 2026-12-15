# Show-Harness

[English](./showharness.md) | 简体中文

类型：`showharness`。[Show-Harness](https://github.com/showlab/Show-Harness) 微调了几个小 VLM，让它们一步出一个 token 来控制机械臂。每次调用，模型看到一张俯视图、一张腕部相机图、任务和最近 5 步动作，回答一个 token：`MV_FWD`、`MV_BACK`、`MV_LEFT`、`MV_RIGHT`、`MV_UP`、`MV_DOWN`、`GRASP`、`RELEASE` 或 `DONE`。放出的权重是 [`showlab/Show-Harness-VLMs`](https://huggingface.co/showlab/Show-Harness-VLMs) 里的 LoRA adapter（Apache-2.0）：

| 目录 | 基座模型 |
|---|---|
| `qwen3_5_0_8b`、`qwen3_5_2b`、`qwen3_5_4b`、`qwen3_5_9b` | `Qwen/Qwen3.5-0.8B` / `-2B` / `-4B` / `-9B` |
| `gemma4_e4b` | `google/gemma-4-E4B-it` |
| `qwen3_5_2b_sim` | `Qwen/Qwen3.5-2B`（只用 RoboLab 和 ManiSkill 数据训练） |

adapter 由 vLLM 加载，对外提供 OpenAI API，hiVLA 是客户端。hiVLA 完全照 Show-Harness 的 v3 接口拼请求（放出的权重都是 v3），再把 token 换成一个末端绝对目标位姿。hiVLA 不加载权重，也不需要 GPU。

这个模型类型是**有状态**的：最近 5 步动作是 prompt 的一部分，`reset` 会清空它们，服务一次只服务一个会话。

## 环境

hiVLA 这边只需要 `httpx` 和 Pillow：

```bash
pip install "hivla[server,client,vision]"
```

vLLM 服务要单独一个环境，里面的 vLLM 要支持对应的基座模型，还要用 Show-Harness 给这个模型的 chat template（Show-Harness 仓库里的 `models/chat_templates/qwen3_5_nothink.jinja` 或 `gemma4n.jinja`）。启动方式和 Show-Harness 的 `scripts/serve_vlm.sh` 一样：

```bash
hf download showlab/Show-Harness-VLMs --include 'qwen3_5_2b/*' --local-dir cache/showharness
vllm serve Qwen/Qwen3.5-2B --dtype bfloat16 --max-model-len 8192 --port 8001 \
  --override-generation-config '{"temperature": 0, "top_p": 1.0, "top_k": -1}' \
  --trust-remote-code --chat-template <Show-Harness>/models/chat_templates/qwen3_5_nothink.jinja \
  --enable-lora --max-lora-rank 64 \
  --lora-modules qwen3_5_2b_showharness_ft=cache/showharness/qwen3_5_2b
```

服务要 key 的话，放进 `api_key_env` 指定的环境变量（默认 `SHOWHARNESS_API_KEY`）；变量没设就不发 key。

## 配置

`examples/showharness/qwen3_5_2b.yaml`：

```yaml
model:
  type: showharness
  action_horizon: 4        # = hold_steps
  n_action_steps: 4

native_kwargs:
  base_url: http://127.0.0.1:8001/v1
  model: qwen3_5_2b_showharness_ft   # --lora-modules 里的名字
  ee: eef
  agentview: agentview
  wrist: wrist
  step_m: 0.02
  hold_steps: 4

policy:
  control_mode: cartesian
```

| 键 | 默认值 | 含义 |
|---|---|---|
| `model` | 必填 | 服务上 LoRA 的名字（`--lora-modules <name>=...`） |
| `ee` | 必填 | 输入位姿和输出目标所属的末端执行器 |
| `agentview`、`wrist` | `agentview`、`wrist` | 两个相机，按这个顺序发 |
| `base_url` | `http://127.0.0.1:8001/v1` | vLLM 服务的 OpenAI API |
| `api_key_env` | `SHOWHARNESS_API_KEY` | 存服务 key 的环境变量（可不设） |
| `gripper` | `ee` | 夹爪名 |
| `step_m` | `0.02` | 每个 `MV_*` 走多少米（Show-Harness 的 Franka 配置是 0.021） |
| `up_step_m` | `step_m` | `MV_UP` 走多少米（Franka 配置是 0.04） |
| `axes` | Franka 映射 | 每个动作对应 base 坐标系的哪根轴：`{MV_LEFT: "+y", ...}` |
| `hold_steps` | `1` | chunk 的行数，同一个目标重复。必须等于 `action_horizon` |
| `agentview_rotate`、`wrist_rotate` | `0` | 先把这张图转 180 度（0 或 180）。Show-Harness 的 LIBERO 图像用的是 wrist 原始渲染；hiBench 的 LIBERO driver 把它转了 180 度，所以在那里设 `wrist_rotate: 180` |
| `image_size` | `256` | 图像 letterbox 到这个边长的正方形 |
| `instruction` | 无 | 观测里没有 instruction 时用它 |
| `max_tokens`、`timeout` | `24`、`30` | 生成上限，每次请求的超时秒数 |

`axes` 默认是 Show-Harness 的 Franka 映射，在机器人 base 坐标系里：`MV_FWD` +x、`MV_BACK` -x、`MV_LEFT` -y、`MV_RIGHT` +y、`MV_UP` +z、`MV_DOWN` -z。Show-Harness 的 AgileX Piper 不一样：它在腕部坐标系里动，`MV_LEFT` 是 +y，而且放出的 adapter 在 Piper 上会把 `MV_FWD` 和 `MV_BACK` 说反。按你的机器人设置 `axes`。

## 输入输出

输入：

* `ee_poses[ee]`：`[x, y, z, qx, qy, qz, qw]`，和 `axes` 是同一个坐标系。
* `images[agentview]`、`images[wrist]`：HxWx3 RGB，各自 letterbox 到 `image_size`（等比缩放，黑边填充），和 Show-Harness 发的一样。
* `instruction`：任务。

模型拿不到夹爪状态，Show-Harness 是从腕部图里看出来的。

输出（`mode: cartesian`）：同一个目标重复 `hold_steps` 行。

| token | `ee_targets[ee]` | `gripper[gripper]` |
|---|---|---|
| `MV_*` | 实测位姿沿对应轴走一步，朝向不变 | 保持上一次的命令 |
| `GRASP` | 实测位姿 | 0（闭合） |
| `RELEASE` | 实测位姿 | 1（张开） |
| `DONE` | 实测位姿，加 `extra.done: true` | 保持上一次的命令 |

`reset` 之后夹爪从张开开始，因为 Show-Harness 的 rollout 一开始先 `RELEASE`。`extra.token` 总是带着模型给的 token。遵守 `extra.done` 的客户端在 `DONE` 之后不再请求（见 [API](../api.zh-CN.md#线协议)）。

## 出错

回答不是一个 token 时抛 `ShowHarnessError`，服务端对这次请求返回错误。backend 接受三种回答：只有 token、JSON 的 `token` / `answer` 键、或者文本最后一个 token。Show-Harness 自己的 runner 这时会退回 `MV_DOWN`；这个 backend 读不懂回答就不动机器人。动作历史不变，下一次请求可以重试。服务返回 HTTP 错误时同样抛错。

## 验证情况

只有离线测试：`tests/models/showharness` 用一个假的 vLLM 服务，检查请求（图像顺序和 letterbox、v3 prompt、动作历史、采样参数）、token 到目标的换算、`hold_steps`、`DONE` 和出错的情况。

没验证过：真实的 vLLM 服务、任何 benchmark 或真机。

## LIBERO 分数

在 LIBERO 上，这个模型走的是 hiBench 的绝对位姿 `cartesian` 模式（2026-12-14 加的），不是 LIBERO 原生的 `cartesian_delta` 控制。它的分数不能和发增量动作的方法直接对比，报结果的地方都要写明。hiBench 也会记录模式：每个 episode 的结果和结果文件里都有 `action_modes`，`hibench run` 打印汇总时也会显示。

## 常见问题

* **vLLM 启动时编译 flashinfer 的 sampler 失败。** vLLM 0.24 配系统的 nvcc 12.0 会在这一步失败（2026-12-14 遇到）。启动时设 `VLLM_USE_FLASHINFER_SAMPLER=0`。
* **轴映射不对。** Piper 或装法不同的 Franka 用默认映射会往错的方向走。设置 `axes`。
* **机器人不接 `cartesian`。** chunk 是绝对位姿，只接增量的机器人执行不了。
* **不能放在 `hivla route` 后面。** 路由器不转发 `/reset`，有状态的模型放在它后面会把不同 episode 混在一起。
* **chat template 不对。** Show-Harness 用自己的不思考模板。换成默认模板，模型可能会先思考，24 个 token 用完还没给出答案。
