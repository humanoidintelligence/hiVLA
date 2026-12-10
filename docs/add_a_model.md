# Add a new model

**English** | [简体中文](./add_a_model.zh-CN.md)

1. **Write a config** for the checkpoint, starting from `src/hivla/configs/example.yaml`:
   the family, the checkpoint path, the action horizon, and under `policy` the
   action width, control mode and cameras. `hivla inspect --config ...` shows
   how it resolves without loading weights.
2. **Use an existing family if one fits.** `generic` serves a plain torch / ONNX /
   TensorRT checkpoint and normalizes with your `norm_stats`. The named families
   run the model's own code and take loader options from `native_kwargs`; their
   [guides](families/README.md) list the keys.
3. **Otherwise register a `FamilyAdapter`.** It returns the backend that runs the
   model and the input / output `Transform` lists that map hiRobot's field names
   to the model's and back. You do not subclass `VlaPolicy`. See
   [Model families](api.md#model-families) for an example, and add a guide
   under `docs/families/` modelled on the existing ones. A model that keeps
   state between requests sets `stateful` on its backend (see the
   [XPolicyLab guide](families/xpolicylab.md)).

If the model's inputs or outputs differ from hiRobot's conventions, two config
options cover the common cases. `policy.state_layout` concatenates observation
fields (joint positions, gripper, end-effector pose) into the state vector the
model was trained on. `policy.gripper_range` maps the model's gripper values to
hiRobot's gripper opening (0 closed, 1 open).

The tests fake every model family, so they run without a GPU or model weights:

```bash
pip install -e ".[dev]"
pytest
```

Before opening a pull request, read [CONTRIBUTING.md](../CONTRIBUTING.md): what
each kind of change needs and how to report what you ran.
