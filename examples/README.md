# Example configs

Serving configs to copy and edit. hiVLA ships none in the package: `--config` takes a path to a YAML file.

```bash
hivla serve --config examples/echo.yaml        # no checkpoint, no GPU
hivla inspect --config examples/gr00t/n1d6_gr1.yaml
```

| File | What it serves |
|---|---|
| `echo.yaml` | The echo backend: a zero action chunk, for trying the server and the client |
| `generic.yaml` | Every option, for a raw torch / ONNX / TensorRT checkpoint (`type: generic`) |
| `router.yaml` | `hivla route`: one endpoint in front of several `hivla serve` backends |
| `<type>/<checkpoint>.yaml` | One checkpoint of one model type, e.g. `openpi/pi05_libero.yaml` |
| `benchmark/hibench_policy.py` | `HiVlaPolicy`, the hiBench policy (glue loaded by path; the `hivla` package does not import hiBench) |
| `benchmark/hibench_libero.sh` | Serve openpi's pi0.5-LIBERO and evaluate it with hiBench on LIBERO |

`model.type` picks the adapter that builds the model; the directory name is the type. Each type's guide is in `docs/models/<type>.md`.

Paths in the configs go through environment variables (`${HIVLA_MODELS}`, `${OPENPI_DATA_HOME:-...}`), so no config holds a machine path. `hivla setup <config>` lists the variables a config reads and whether they are set. `.env.example` at the repository root lists the secrets some configs read.
