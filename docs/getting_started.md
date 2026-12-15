# Getting started

**English** | [简体中文](./getting_started.zh-CN.md)

What comes after the README's [Quick start](../README.md#quick-start): a real
model in its own environment, a worked example with GR00T N1.6, running a
served model on a robot, and AI agents.

## Install for a real model

Each model type pins its own torch / transformers versions, and they conflict
with each other. So hiVLA does not bring a deep-learning stack: you install it
as a light library **into the model's own environment**, and run one server per
model. Pick the extras you need:

| Extra | Adds |
| --- | --- |
| `server` | `hivla serve` and `hivla route` (FastAPI, uvicorn) |
| `client` | `hivla.client` and the `remote` backend (httpx, websockets) |
| `torch` / `onnx` / `tensorrt` | The `generic` model type's backends |
| `vision` | Image resizing with Pillow |
| `dev` | pytest and ruff |

The server does not have to be started from the model's environment.
`hivla launch` reads `launch.env` from the config (a conda env name, an env
prefix or a Python path), checks that hiVLA imports there and the port is free,
starts `hivla serve` with that Python and waits until `/health` answers:

```yaml
launch:
  env: gr00tn1d6           # the model's environment
  ready_timeout: 600       # seconds to wait for /health
```

```bash
hivla launch --config <model>             # from any env with hiVLA
```

Each model type's environment and checkpoint are described in its
[guide](models/README.md).

### Check an environment with `hivla setup`

`hivla setup <config>` checks what one config needs in the current environment
and installs what pip can: hiVLA's extras for that model type, the model's own
packages, the Python version, the GPU, driver CUDA and torch build, the
environment variables the config reads, and the weights (with their source,
license and whether a login is needed). Packages that need a checkout or a
build (openpi, Isaac-GR00T, flash-attn) are only checked; the report prints how
to install them and links the model guide. It never runs sudo. Before
installing or downloading it shows the commands and asks; `--yes` skips the
question, and with no terminal to ask on (and no `--yes`) it only checks. It
exits 0 when ready, 1 when something required is missing, 2 on bad arguments or
a config that does not load.

```bash
hivla setup examples/gr00t/n1d6_gr1.yaml --check           # check only, install nothing
hivla setup examples/gr00t/n1d6_gr1.yaml                   # also pip-install missing extras (asks first)
hivla setup examples/gr00t/n1d6_gr1.yaml --yes             # install without asking
hivla setup examples/gr00t/n1d6_gr1.yaml --env gr00tn1d6   # set up another env (installs hiVLA there first)
hivla setup examples/rlinf/pi05_libero.yaml --download-weights   # also fetch Hugging Face weights
hivla setup examples/echo.yaml --smoke             # then load the model and run one inference
hivla setup examples/gr00t/n1d6_gr1.yaml --robot fourier_gr1t2   # also run `hirobot setup fourier_gr1t2`
```

`--dry-run` prints what would be installed or downloaded. `--json` prints the
report for an agent, in the setup report format the hi* repos share (hiRobot's
`hirobot setup --json`, schema 1): top level `tool`, `schema`, `mode` (`apply`,
`check` or `dry_run`; an apply that was not confirmed says `check`), `ready` and
`targets`. The one target is the config (`target`, `kind`, `path`, `ready`,
`items`, `commands` an apply runs, `notes`, plus `model`, `model_type`, `python`).
Each item has `kind`, `name`, `required` and `status`, one of `ok`, `missing`,
`installed`, `downloaded`, `failed` (this run tried and failed), `blocked`
(waits on another item, `blocked_by`), `external` or `unknown`; `note` says what
was found, `how` how to fix it, `error` why it failed, and `auto` whether
`hivla setup` installs it itself. A dry run is ready when everything left is
`auto`. The robot side is hiRobot's own `hirobot setup`; hiVLA calls it
(in-process when hiRobot imports) and puts its whole report under the target's
`delegated`; `--robot` needs a hiRobot that has `hirobot setup` (0.0.16 or
later). `--smoke` on a `pokebot` config makes one paid request.

### Build a model's environment with `--install-env`

`hivla setup <config> --install-env` builds a new environment for the
config's model type instead of checking the current one. It clones the model's
upstream repository at a pinned commit, creates a [uv](https://docs.astral.sh/uv/)
environment with the Python it needs, installs the upstream code the way its guide
does and hiVLA into it, then runs `hivla setup <config>` in that environment.
It needs `uv` and `git`; the report says how to get uv if it is missing.

```bash
hivla setup examples/openpi/pi05_libero.yaml --install-env --dry-run   # list the commands
hivla setup examples/openpi/pi05_libero.yaml --install-env             # asks, then installs
hivla setup examples/xpolicylab/demo_g1.yaml --install-env --yes --smoke
hivla setup examples/starvla/qwengr00t_gr1.yaml --install-env --ref <commit>
```

Everything goes under `--prefix` (default
`$HIVLA_HOME/envs/<type>`, with `HIVLA_HOME` defaulting to
`~/.cache/hivla`): the checkout in `<prefix>/<repo>`, the environment in
`<prefix>/env` (serve with `<prefix>/env/bin/hivla serve --config ...` or point
a config's `launch.env` at it) and a record of what was done in
`<prefix>/hivla-env.json`. It never installs into the running environment
and never uses a non-empty directory it did not create; running it again on
its own prefix skips the steps already done.

| Type | Pinned at | Python | Environment |
|---|---|---|---|
| openpi | `650c5b0` | 3.11 | `uv sync` from openpi's `uv.lock` |
| gr00t | tag `n1.6-release` | 3.12 | `uv sync` from Isaac-GR00T's `uv.lock` (includes the flash-attn wheel) |
| lerobot | `9f45b7b` (v0.6.2) | 3.12 | `uv venv`, torch 2.10, lerobot editable |
| xpolicylab | `6baccd5` | 3.11 | `uv venv`, XPolicyLab editable |
| starvla, rlinf | none: pass `--ref` | 3.10, 3.11 | `uv venv`, the guide's steps |

Steps that build against the machine's CUDA (StarVLA's flash-attn) or belong
to one XPolicyLab policy (its `install.sh`) are printed, not run. The
confirmation is the same as above: one question listing every command, `--yes`
to skip it, only a check with no terminal. The new environment's report is
under the target's `delegated` (`by: "hivla setup"`); its `--smoke` runs when
the install was approved, `--download-weights` only with `--yes`. In the
report the checks of this machine (uv, git, the prefix) are kind `system` and
the install steps (checkout, environment, packages) kind `python`.

A config's optional `setup:` section lists its weights and smoke-test inputs;
loading ignores it:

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

## Worked example: GR00T N1.6 on the Fourier GR-1

This serves NVIDIA's GR00T N1.6-3B for the Fourier GR-1 humanoid (embodiment
tag `gr1`), starting from a fresh clone.

**1. Install into a GR00T environment.** Set up
[Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) n1.6 by its instructions
(Python 3.12, torch 2.7.1+cu128), then add the Eagle backbone's `flash-attn` and
hiVLA into that same environment:

```bash
git clone https://github.com/humanoidintelligence/hiVLA.git && cd hiVLA
conda activate gr00tn1d6                              # your GR00T environment
pip install flash-attn --no-build-isolation          # the Eagle backbone needs it
pip install 'hivla[server,client]'
```

**2. Download the checkpoint** from Hugging Face. GR00T's VLM backbone is gated,
so first request access to
[`nvidia/GR00T-N1.6-3B`](https://huggingface.co/nvidia/GR00T-N1.6-3B) and log in
with `hf auth login`:

```bash
export HIVLA_MODELS=/path/to/your/models
hf download nvidia/GR00T-N1.6-3B --local-dir $HIVLA_MODELS/Isaac-GR00T-n1.6/checkpoints/GR00T-N1.6-3B
```

`examples/gr00t/n1d6_gr1.yaml` reads the checkpoint path from `${HIVLA_MODELS}`.
Configs expand `~`, `$VAR`, `${VAR}` and `${VAR:-default}`, so they hold no
machine-specific paths. An unset variable without a default is an error, so a
path can't silently point at the wrong place.

**3. Check the config, then serve.** `hivla inspect` resolves the config without
loading weights:

```bash
hivla inspect --config examples/gr00t/n1d6_gr1.yaml     # prints what will be served
hivla serve   --config examples/gr00t/n1d6_gr1.yaml     # loads GR00T on the GPU, listens on :8000
```

**4. Check that it answers**, from another shell:

```bash
curl localhost:8000/health        # {"status":"ok"}
curl localhost:8000/metadata      # action_dim 29, cameras, action_horizon, ...
```

To test the model without a running server, `scripts/smoke_gr00t_n1d6.py`
loads it in-process, sends synthetic observations and checks every chunk's
shape (`--http` / `--ws` go through a local server it starts itself):

```bash
python scripts/smoke_gr00t_n1d6.py --config examples/gr00t/n1d6_gr1.yaml --iters 10
```

**5. Drive a robot with it**, with `hivla.robot` (next section) or through
hiAgent: set `vla.endpoint` in a hiAgent robot config to `http://<host>:8000`.
See hiAgent's [quick start](https://github.com/humanoidintelligence/hiAgent#quick-start).

The other model types work the same way, each in its own environment with its own
example config in [`examples/`](../examples/README.md); their [guides](models/README.md) list the
steps. Each config reads its checkpoint from an environment variable you must
set: `gr00t` and `starvla` from `${HIVLA_MODELS}`, `openpi` from
`${OPENPI_DATA_HOME}`, `rlinf` from `${RLINF_CKPT}` (and `${OPENPI_DATA_HOME}`
for its tokenizer).

## Drive a hiRobot robot

[hiRobot](https://github.com/humanoidintelligence/hiRobot) is the robot side:
one `Robot` interface for different robots, which reads observations and checks
every command before it reaches the hardware. On a humanoid,
[hiWBC](https://github.com/humanoidintelligence/hiWBC) runs below it and keeps
the robot balanced and walking. hiVLA does not import hiRobot; only
`hivla.robot` does, when you call it.

`hivla.robot.run_episode` runs a served model on a hiRobot `Robot`. The robot's
environment needs hiRobot and `hivla[client]`, none of the model's packages:

```python
from hirobot import make_robot
from hivla.client import VlaWsClient
from hivla.robot import run_episode

robot = make_robot("unitree_g1_mujoco", sim=True)
result = run_episode(robot, VlaWsClient("http://127.0.0.1:8012"), max_steps=100,
                     instruction="wave")
print(result.steps, result.chunks, result.stopped_by)   # 100 50 max_steps
```

It resets the robot and the server, asks for a chunk, sends its steps with
`send_action`, and asks again after the server's `n_action_steps`. For a
model that reads every executed step (`observe: every_step` in `/metadata`) it
sends an `observe` before each further step. A real robot is paced at its
`control_hz`; a simulator steps as fast as it runs. On an exception the robot
is told to `hold()` before the error is raised.

To try it with no weights, serve XPolicyLab's `demo_policy` for the MuJoCo G1
(`examples/xpolicylab/demo_g1.yaml`, see the [XPolicyLab guide](models/xpolicylab.md))
and run the code above from hiRobot's environment.

`run_episode` is a minimal loop. The full agent loop lives in
[hiAgent](https://github.com/humanoidintelligence/hiAgent), which calls hiVLA
through `hivla.client` and plays the returned chunks on hiRobot.

## Evaluate on hiBench

[hiBench](https://github.com/humanoidintelligence/hiBench) runs the benchmark
in its own environment and talks to the model over the network, so the
simulator and the model never share packages. The hiBench policy is
[`examples/benchmark/hibench_policy.py`](../examples/benchmark/hibench_policy.py)
(`HiVlaPolicy`), a script in the hiVLA checkout. The `hivla` package itself does
not import or depend on hiBench. hiBench loads the policy by file path; the
benchmark's environment needs hiBench, hiRobot and `hivla[client]`:

```bash
# model environment
hivla serve --config examples/openpi/pi05_libero.yaml --host 127.0.0.1 --port 8011
# benchmark environment
hibench run libero -o gripper=raw \
    --policy <hiVLA checkout>/examples/benchmark/hibench_policy.py:HiVlaPolicy \
    -p model=openpi-pi05-libero -p endpoint=http://127.0.0.1:8011
```

`-o gripper=raw` is for openpi's LIBERO models, which already output LIBERO's own
gripper command in `[-1, 1]`. hiBench's default (`openness`) converts it again
and the gripper ends up inverted. See hiBench's LIBERO guide for the option.

[`examples/benchmark/hibench_libero.sh`](../examples/benchmark/hibench_libero.sh) does both steps:
it starts `hivla serve` on 127.0.0.1, waits for it, runs the command above and
stops the server. The two environments' executables come from `HIVLA` and
`HIBENCH`, and arguments go to `hibench run`:

```bash
HIVLA=<openpi env>/bin/hivla HIBENCH=<hiBench env>/bin/hibench \
    examples/benchmark/hibench_libero.sh --tasks 0 --trials 1
```

The policy's name in the run's identity is `hivla`, not the file's path, so
runs started from different checkouts or machines still pool, resume and merge.

Each episode is one `run_episode` on hiBench's evaluator, run until the
evaluator ends it. hiBench alone decides success. A model that says it
finished (a chunk with `extra["done"]`) ends the episode, and its claim is
recorded next to hiBench's verdict without being scored.

hiBench pools results whose policy options match, ignoring the options that
only say where the server is. For this policy those are `endpoint`, `timeout` and
`wire`, so workers on different ports pool into one run and a run can resume
on a new port. Name the model with `-p model=` (or `-p checkpoint=`): **with
only `endpoint` given, results from different models pool into one run.** The
policy warns if `model` is missing, and warns if it differs from the `model`
name the server reports in `/metadata`.

| `-p` option | Counts toward the run's identity | Meaning |
| --- | --- | --- |
| `model` | yes | The model's name, e.g. the config's `model.name` |
| `checkpoint` | yes | Checkpoint path or hash, instead of or next to `model` |
| `n_action_steps` | yes | Steps executed per chunk (default: the server's) |
| `endpoint` | no | `http(s)://HOST:PORT` for HTTP, `ws(s)://HOST:PORT` for the WebSocket |
| `timeout` | no | Seconds per request (default 10) |
| `wire` | no | `json` or `msgpack` |

hiBench writes every option into the result file, so the server's
`server.api_key` is read from the `HIVLA_API_KEY` environment variable, and
`-p api_key=...` is refused.

One policy talks to one server. A stateful model (XPolicyLab, for example)
serves one session at a time, so give every parallel `hibench run` process its
own server and its own `-p endpoint=`, or point them all at one
[`hivla route`](api.md#router) with at least as many backends as parallel
processes. A stateless model can share one server.

## AI agents (MCP)

`hivla mcp` serves a model to an LLM agent (Claude Code, Claude Desktop, hiAgent)
as an MCP server with three tools: `describe_model`, `predict_actions` (an
observation in, one chunk out, nothing executed) and `reset_session`. Results
use the shape the hi* MCP servers share, with
[hiTool](https://github.com/humanoidintelligence/hiTool) (perception and
planning tools) and hiRobot's own MCP server, so one agent can connect to all
three. It needs Python 3.10+ and `pip install 'hivla[mcp]'`:

```bash
hivla serve --config examples/echo.yaml --port 8000 &       # or any model, in its own env
claude mcp add hivla -- hivla mcp --endpoint http://127.0.0.1:8000
```

The tools, arguments and error codes are in the [API reference](api.md#mcp-server).
