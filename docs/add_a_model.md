# Add a new model

**English** | [简体中文](./add_a_model.zh-CN.md)

1. **Write a config** for the checkpoint, starting from `examples/generic.yaml`:
   the model type, the checkpoint path, the action horizon, and under `policy` the
   action width, control mode and cameras. `hivla inspect --config ...` shows
   how it resolves without loading weights.
2. **Use an existing model type if one fits.** `generic` serves a plain torch / ONNX /
   TensorRT checkpoint and normalizes with your `norm_stats`. The named model types
   run the model's own code and take loader options from `native_kwargs`; their
   [guides](models/README.md) list the keys.
3. **Otherwise register a `ModelAdapter`.** It returns the backend that runs the
   model and the input / output `Transform` lists that map hiRobot's field names
   to the model's and back. You do not subclass `VlaPolicy`. If it takes
   `native_kwargs`, list them in a `ModelConfig` dataclass and set it as the
   adapter's `config_class`, so `hivla inspect` catches wrong keys. An adapter
   kept in your own package needs no change to hiVLA: declare a `hivla.models`
   entry point, or write its import path as the config's `model.type`
   (`my_pkg.hivla_model:MyAdapter`). See [Models](api.md#models) for an
   example. A model type added to hiVLA itself goes in `models/<type>/` and
   gets a guide under `docs/models/` modelled on the existing ones. A model that keeps
   state between requests sets `stateful` on its backend (see the
   [XPolicyLab guide](models/xpolicylab.md)).

If the model's inputs or outputs differ from hiRobot's conventions, two config
options cover the common cases. `policy.state_layout` concatenates observation
fields (joint positions, gripper, end-effector pose) into the state vector the
model was trained on. `policy.gripper_range` maps the model's gripper values to
hiRobot's gripper opening (0 closed, 1 open).

The tests fake every model type, so they run without a GPU or model weights:

```bash
pip install -e ".[dev]"
pytest
```

Before opening a pull request, read [CONTRIBUTING.md](../CONTRIBUTING.md): what
each kind of change needs and how to report what you ran.
