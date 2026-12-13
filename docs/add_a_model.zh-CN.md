# 添加新模型

[English](./add_a_model.md) | **简体中文**

1. **为 checkpoint 写一份配置**，从 `examples/generic.yaml` 开始：模型类型、checkpoint 路径、action horizon，
   以及 `policy` 下的动作宽度、控制模式和相机。`hivla inspect --config ...` 不加载权重就能显示它解析成什么。
2. **有合适的现成模型类型就直接用。** `generic` 部署普通的 torch / ONNX / TensorRT checkpoint，用你的 `norm_stats`
   归一化。其他具名模型类型运行模型自己的代码，从 `native_kwargs` 读取加载选项，各项见它们的
   [指南](models/README.zh-CN.md)。
3. **否则注册一个 `ModelAdapter`。** 它返回运行模型的后端，以及把 hiRobot 字段名映射到模型字段名（和反向映射）
   的输入 / 输出 `Transform` 列表。不需要继承 `VlaPolicy`。它要读 `native_kwargs` 的话，把这些键写成一个
   `ModelConfig` dataclass，设为适配器的 `config_class`，这样 `hivla inspect` 能查出写错的键。放在你自己包里的适配器
   不用改 hiVLA：声明一个 `hivla.models` entry point，或者把它的 import 路径写成配置的 `model.type`
   （`my_pkg.hivla_model:MyAdapter`）。示例见[模型类型](api.zh-CN.md#模型类型)。加进 hiVLA 本身的模型类型放在
   `models/<type>/`，再照现有的指南在 `docs/models/` 下写一篇。请求之间要保留状态的模型在后端上设置 `stateful`（见
   [XPolicyLab 指南](models/xpolicylab.zh-CN.md)）。

如果模型的输入或输出和 hiRobot 的约定不同，两个配置项能覆盖常见情况。`policy.state_layout` 把观测字段
（关节位置、夹爪、末端执行器位姿）拼成模型训练时用的状态向量。`policy.gripper_range` 把模型的夹爪值映射成
hiRobot 的夹爪开合度（0 闭合，1 张开）。

测试把每个模型类型都换成了假的，所以不需要 GPU 或模型权重就能跑：

```bash
pip install -e ".[dev]"
pytest
```

提 pull request 前请阅读 [CONTRIBUTING.md](../CONTRIBUTING.md)：每类改动需要什么，以及怎么说明你实际跑了什么。
