# Contributing to hiVLA

hiVLA serves many VLA model types behind one interface. Most contributions
add a config for a checkpoint, add a model type, or report how a model ran.
This page says what each kind of change needs so it can be reviewed quickly.

## Set up

```bash
git clone https://github.com/humanoidintelligence/hiVLA.git && cd hiVLA
pip install -e '.[dev]'             # add '.[server,client]' to run hivla serve
python -m pytest                    # run from the repo root; no GPU or model weights needed
ruff check src tests examples --select F     # the lint rules the code is held to
```

Every model type is faked in the tests, so the full suite runs on any machine.
Heavy dependencies (`torch`, `onnxruntime`, `tensorrt`, `fastapi`, the model's
own package) are imported only when a backend loads or the server starts, so
`import hivla` and most tests work without them. A test that needs an extra
should skip without it (`pytest.importorskip`).

## What a change needs

| Change | Add | Don't touch |
|---|---|---|
| New checkpoint for a supported model type | A config in `examples/<type>/<checkpoint>.yaml` (start from that type's existing one), checkpoint path from an environment variable, a line in the model type's guide | Model code |
| New model type | `src/hivla/models/<type>/modeling_<type>.py` with its `ModelAdapter` and backend, registered in `models/__init__.py`; tests in `tests/models/<type>/test_<type>.py` that fake the model's package; an example config `examples/<type>/<checkpoint>.yaml`; a guide `docs/models/<type>.md` (and `.zh-CN.md`) modelled on the existing ones; a row in the README's model table | `VlaPolicy`, other model types |
| New checkpoint format for `generic` | A `ModelBackend` in `src/hivla/runtimes/` | Model types |
| Wire format, `/act` / `/metadata` reply, `hivla.client` | Open an issue first. Robot-side callers depend on these | |
| Glue for another hi tool (hiBench, ...) | A file in `examples/benchmark/` named after the tool (`hibench_policy.py`), with the script that runs it end to end next to it (`hibench_<suite>.sh`); it sets its own names and imports nothing from its directory | `src/hivla` (it must not import the tool) |

[Add a new model](docs/add_a_model.md) has the details. In short:

- The server does all model-specific work (resizing, normalization,
  tokenization, unnormalization). The client sends a plain observation and
  never changes when the model does.
- Use hiRobot's field names on the wire (`joint_targets`, `gripper`,
  `ee_targets`, ...). Map the model's own names in the model type's input and
  output transforms, or with `policy.state_layout` and `policy.gripper_range`.
- Import the model's package inside the backend's `load()`, not at module
  level, and raise an `ImportError` that names what to install.
- A model that keeps state between requests sets `stateful` on its backend.
- Don't put local paths, hostnames or keys into example configs. Read the
  checkpoint path from an environment variable, as the ones in `examples/` do.

## Tests

- `tests/` encodes the contracts: wire format, transforms, engine cache and
  batching, sessions, both transports. A change to one of them comes with a
  test for the new behavior.
- `tests/test_client.py` drives a live server through `hivla.client` over HTTP
  and WebSocket, JSON and msgpack. Run it after touching `protocol.py`,
  `serving/server.py` or `client.py`.
- The tests cannot run a real model. Say in the pull request what you ran
  (checkpoint, GPU, benchmark or robot, and the result), and add it to the
  model guide's "Verified" section.

## Pull requests

- One topic per pull request. Keep refactors separate from behavior changes.
- The tests pass and `ruff check src tests examples --select F` is clean.
- Update the docs your change makes wrong: README tables, `docs/api.md`, the
  model guides, and their Chinese versions.
- Commit messages: a short summary line, then what changed and why.

## Reporting problems

Open a GitHub issue with the model type and checkpoint, the config, the
hiVLA commit, the versions of the model's package and `torch`, and the full
error. For a wrong action, say what the robot or simulator did.

## License

hiVLA is licensed under [Apache-2.0](LICENSE). By contributing you agree that
your contribution is licensed under the same terms.
