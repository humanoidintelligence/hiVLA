# Changelog

User-facing changes in each hiVLA release, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 0.1.0, any
release may change the API or the wire format incompatibly; such changes are
listed under "Removed" or "Changed" and marked **breaking**.

## [0.0.7] - 2026-12-14

### Added

- `showharness` model type: a client of a vLLM server running a Show-Harness
  LoRA VLM (`showlab/Show-Harness-VLMs`). Each call sends the overhead and
  wrist images with Show-Harness's v3 prompt and turns the one-token answer
  into an absolute end-effector target (`cartesian`). `DONE` sets `extra.done`.
  Example `examples/showharness/qwen3_5_2b.yaml`, guide
  `docs/models/showharness.md`. `agentview_rotate` / `wrist_rotate` (0 or
  180) rotate an image first; with hiBench's LIBERO driver set
  `wrist_rotate: 180`. `examples/showharness/fake_done.yaml` with
  `examples/showharness/fake_vllm.py` stands in for the model, with no GPU, to
  test a client's handling of `extra.done`.
- `pear` model type: a client of a vLLM server running PEAR's
  `mit-han-lab/Qwen3.8-27B-PEAR`. One conversation per episode: each turn sends
  the pose (base frame, cm / rad) and the images as PEAR's LIBERO family does
  and turns the answer's pose change into an absolute end-effector target
  (`cartesian`), held `hold_steps` rows. Example
  `examples/pear/qwen3_8_27b_libero.yaml`, guide `docs/models/pear.md`.
- `docs/api.md` documents `extra.done` on a chunk as the model's task-done
  flag: the client runs that chunk's window and asks for no more.
- README model gallery: Show-Harness and PEAR.

### Changed

- The docs site's build files (Jekyll config, plugin, includes, styles,
  Gemfile) moved from `docs/` to `.github/docs-site/`; `docs/` holds only the
  pages.

## [0.0.6] - 2026-12-13

"Model family" is now "model type", laid out like transformers, and the
serving configs moved out of the package into `examples/`. Old configs, imports
and CLI flags stop working; the list below says what to change. New:
`hivla setup`, which checks and installs what a config needs, and `hivla route`
for stateful models.

### Added

- `hivla setup CONFIG`: checks what a config needs in this environment (Python,
  hiVLA's extras, the model type's packages, GPU / CUDA / torch, the
  environment variables the config reads, weights), pip-installs the missing
  extras after asking, and prints how to get the rest. `--check`, `--dry-run`,
  `--yes`, `--json` (the setup report the hi* repositories share, schema 1),
  `--smoke` (load the model and run one inference), `--download-weights`
  (Hugging Face weights only), `--env` (set up another environment) and
  `--robot` (also run `hirobot setup`, which needs hiRobot 0.0.16 or later).
  Exits 0 ready, 1 something missing, 2 bad arguments or a config that does not
  load. Configs can carry a `setup:` section read only by this command.
- `hivla setup CONFIG --install-env [--prefix DIR] [--ref REF]`: builds a new
  uv environment for the config's model type, with the model's upstream code
  cloned at a pinned commit (openpi, gr00t, lerobot and xpolicylab have one;
  starvla and rlinf need `--ref`), installs hiVLA there and checks the config
  in it. The default prefix is `$HIVLA_HOME/envs/<type>`.
- `hivla route` serves stateful models: it answers `/metadata` (every
  backend's must match at startup, waiting up to the new
  `router.startup_timeout`), `/reset`, `/observe` and `/ws`. A stateful
  session keeps the backend its `/reset` got, so with at least as many
  backends as parallel episodes no two episodes share one. Each `/ws`
  connection is pinned to one backend.
- External model types: a package declares a `hivla.models` entry point
  (`my_model = "my_pkg.hivla_model:MyAdapter"`), or a config names the adapter
  by path (`type: my_pkg.hivla_model:MyAdapter`). Built-in types are listed in
  `hivla.models.auto.MODELS` and imported only when used.
- The server refuses an action chunk with NaN or inf in any float array,
  naming the field and the first bad index.
- Error code `MODEL_OUTPUT_INVALID` for a chunk that fails the server's check:
  `predict_actions` returns it (with `--config` and `--endpoint`), `/act`
  answers 500 with `{"detail": {"code", "message"}}`, and a `/ws` `error`
  carries `code`. Such a chunk was `INVALID_INPUT` in MCP before, as if the
  observation were wrong. In Python it is `hivla.core.policy.ChunkError`, a
  `ValueError`.
- `examples/benchmark/hibench_libero.sh` starts `hivla serve` with π₀.₅-LIBERO
  and runs hiBench's LIBERO against it.

### Changed

- **breaking** Config key `model.family` is now `model.type` (same values:
  `generic`, `openpi`, ...). A config that still has `family` fails to load with
  a message naming the new key.
- **breaking** `--config` takes a path only. The package no longer ships YAML;
  the configs that were built in are in the repository's `examples/`, one per
  checkpoint under its type (`examples/openpi/pi05_libero.yaml`,
  `examples/gr00t/n1d6_gr1.yaml`, ...), plus `echo.yaml`, `generic.yaml` and
  `router.yaml`. A bare name such as `--config openpi_pi05_libero` fails with a
  pointer to `examples/`. The source distribution includes `examples/`; the
  wheel does not.
- **breaking** The hiBench policy is a file in the repository instead of a
  module: `examples/benchmark/hibench_policy.py` (`HiVlaPolicy`). Load it with
  `hibench run ... --policy <hiVLA checkout>/examples/benchmark/hibench_policy.py:HiVlaPolicy`,
  which needs a hiBench that loads policies by path. The policy's name in the
  run's identity is still `hivla`, so earlier runs still pool and resume.
- **breaking** Python package `hivla.families` is now `hivla.models`, one
  directory per type (`hivla.models.openpi.modeling_openpi`). Renamed:
  `FamilyAdapter` → `ModelAdapter`, `NativeFamily` → `NativeAdapter`,
  `<X>Family` → `<X>Adapter`, `available_families` → `available_models`,
  `register_family` → `register_model`, `ModelSpec.family` → `ModelSpec.type`.
- **breaking** Wire protocol 4: `/metadata` and the MCP `describe_model` tool
  report `model_type` instead of `family`. `n_action_steps`, `observe` and the
  `/act` request and reply are unchanged; `hivla.client` accepts servers of any
  protocol version.
- **breaking** A model type's `native_kwargs` are checked against its config
  class (`models/<type>/configuration_<type>.py`, e.g. `OpenpiConfig`). An
  unknown key, which was ignored before, now fails with the closest known key;
  a missing required key or a value of the wrong type fails too. `hivla inspect`
  reports these under `problems` without loading weights and exits 1 when there
  are any.
- `hivla route` checks `api_key` on `/reset`, `/observe` and `/ws` as well as
  `/act`.
- Docs: the per-model guides moved from `docs/families/` to `docs/models/`
  (site: `/models/`), and the README gallery images from `assets/families/` to
  `assets/models/`. Old links to `docs/families/...` break.

### Removed

- **breaking** The `hivla.bench` module and its `hibench.policies` entry point:
  `hibench run ... --policy hivla` no longer finds the policy. Use the file path
  above.
- **breaking** `hivla configs` (there are no built-in configs to list).

## [0.0.5] - 2026-12-12

A hiBench policy, so hiBench can evaluate a model served by hiVLA from its own
environment.

### Added

- hiBench policy `hivla` (`hivla.bench:HiVlaPolicy`, registered under the
  `hibench.policies` entry point): `hibench run <suite> --policy hivla -p
  model=NAME -p endpoint=http://HOST:PORT`. The benchmark's environment needs
  hiBench, hiRobot and `hivla[client]`, none of the model's packages. `model`,
  `checkpoint` and `n_action_steps` identify the run; `endpoint` (`http(s)://`
  or `ws(s)://`), `timeout` and `wire` only say where the server is and are left
  out of the run's identity. The server's API key is read from `HIVLA_API_KEY`;
  `-p api_key` is refused because hiBench writes every option into the result
  file. See "Evaluate on hiBench" in `docs/getting_started.md`.

### Changed

- `hivla.robot.run_episode`: `max_steps` can be `None` or `0` for no step
  limit (run until the robot reports `success` or `done`). A chunk whose
  `extra["done"]` is true ends the episode after its steps run, with
  `stopped_by="model_done"` and the new `EpisodeResult.model_done=True`.
- README: shorter; the details moved to `docs/getting_started.md`,
  `docs/architecture.md`, `docs/performance.md` and `docs/add_a_model.md`. The
  model table is only in `docs/families/README.md`, which gained a "Verified"
  column. The family wall is two rows of logos ending in a "See all" tile; the
  row of benchmark GIFs is gone.

### Fixed

- `run_episode` raises on a chunk with no steps (and no `extra["done"]`)
  instead of asking for chunks forever.

## [0.0.4] - 2026-12-09

An MCP server, so an LLM agent can ask a served model for action chunks.

### Added

- `hivla mcp` (extra `hivla[mcp]`, Python 3.10+): serves one model to an LLM
  agent (Claude Code, Claude Desktop, hiAgent, any MCP client) as an MCP server
  over stdio or streamable HTTP. It has three tools: `describe_model` (the
  model's `/metadata`), `predict_actions` (one observation in, one action chunk
  out, nothing executed) and `reset_session`. The model comes from a running
  `hivla serve` (`--endpoint`) or is loaded in the same process (`--config`).
  The server holds no robot; the agent runs the chunk through hiRobot's own MCP
  server.
  - The observation takes the same fields as hiRobot's `get_observation`, and
    its `frames` can be passed along so the chunk's targets carry the same
    coordinate frame.
  - Results use the format hiRobot's and hiTool's MCP servers share:
    `structuredContent` `{ok, code, message, data, frames}`, the shared error
    codes, and arrays over 64 elements as `.npy` resources read with
    `resources/read`.
  - Python API: `hivla.serving.mcp` (`ModelTools`, `build_server`,
    `serve_mcp`). See the "MCP server" section of `docs/api.md`.
- Extra `hivla[robot]` for `hivla.robot`: `hirobot>=0.0.2` and `hivla[client]`.
  hiRobot is not on PyPI, so install it from GitHub first. Tested with hiRobot
  0.0.2 to 0.0.11.
- CI on GitHub Actions.

### Changed

- **breaking**: `openpi_pi05_libero` and `rlinf_pi05_libero` now return the
  gripper under the end-effector name, `gripper["eef"]` (was
  `gripper["gripper"]`). This matches `ee_targets["eef"]` and the way hiRobot
  keys `gripper`. A config of your own with `gripper_range: {gripper: ...}` must
  change it to `{eef: ...}`.
- README: the companion projects (hiRobot, hiWBC, hiTool, hiAgent, hiApp) moved
  to a row at the top. The architecture diagram now shows hiAgent calling hiVLA
  over MCP and hiRobot calling it through `hivla.client`. There is a new
  "AI agents (MCP)" section.

## [0.0.3] - 2026-11-15

A dropped WebSocket connection to a stateful model now tells the caller the
episode is lost.

### Changed

- `VlaWsClient`: after the connection of a started episode drops, the next
  `act` or `observe` to a stateful model reconnects, resets the new session and
  raises the new `hivla.client.SessionLost` (a `RuntimeError`), instead of
  sending the request to an unreset session and failing with a server error.
  Restart the episode when you catch it; the next call works. Stateless models
  reconnect as before.

## [0.0.2] - 2026-11-14

Initial support for Pokebot's cloud RoboAPI.

### Added

- `pokebot` family: Pokebot's cloud model `poke-aurora` through RoboAPI
  (`https://api.pokebot.com/v1`), with the built-in config `pokebot_aurora`.
  One wrist image, the end-effector pose and the gripper opening go in;
  absolute end-effector poses come back as `ee_targets` in `cartesian` mode.
  The family is stateful: one RoboAPI session per episode, with the execution
  receipt the API asks for. A request that times out is looked up on the
  server instead of being sent again, so a block is never fetched twice. The
  API key is read from `POKEBOT_API_KEY`. Checked against the live API; not
  yet run on a real robot.
- Guide `docs/families/pokebot.md` (and the Chinese version), including the
  RoboAPI calibration and tool-frame steps a real robot needs first.
- PokeBot in the README families gallery and the families table.

### Fixed

- `docs/api.md`: `VlaWsClient` takes the server's base URL and appends `/ws`
  itself.

## [0.0.1] - 2026-11-14

First public release: a serving layer that runs a VLA checkpoint behind one
network interface. A robot-side caller sends an observation and gets back an
action chunk; everything model-specific runs on the server.

### Added

- **Model families**: `lerobot` (LeRobot v0.6.2 single-observation policies
  such as ACT), `openpi` (π₀, π₀.₅, π₀-FAST), `gr00t` (GR00T N1.6 / N1.7),
  `starvla` (`baseframework` checkpoints such as QwenGR00T and QwenOFT),
  `xpolicylab` (any XPolicyLab policy, stateful) and `rlinf` (RLinf's PyTorch
  π₀ / π₀.₅). Each runs the model through its own code and pre- /
  post-processing. A `generic` family serves plain torch / ONNX / TensorRT
  checkpoints and normalizes with the config's `norm_stats`. A new family is
  one `FamilyAdapter`.
- **Built-in configs**, usable by name (`hivla configs` lists them):
  `lerobot_act_aloha`, `openpi_pi05_libero`, `gr00t_n1d6_gr1`,
  `starvla_qwengr00t_gr1`, `xpolicylab_demo_g1`, `xpolicylab_demo_ur5e_dual`,
  `rlinf_pi05_libero`, and `example` / `echo_example` / `router_example`.
  Checkpoint paths come from environment variables (`${HIVLA_MODELS}`,
  `${OPENPI_DATA_HOME}`, `${RLINF_CKPT}`); an unset variable without a
  default is an error, not a silent wrong path.
- **Server**: `hivla serve` exposes `POST /act`, `POST /reset`,
  `POST /observe`, `GET /metadata` and `GET /health` over HTTP, and the same
  contract over WebSocket (`/ws`). Bodies are JSON (arrays base64-encoded) or
  msgpack. Object-dtype arrays are rejected, so a request cannot carry a
  pickle. An optional `server.api_key` protects the HTTP endpoints (`/ws` does
  not check it yet).
- **hiRobot fields on the wire**: observations and replies use hiRobot's
  `Observation` and `ActionChunk` field names (`joint_targets`, `mode`, `kp`,
  `kd`, `ee_targets`, `gripper`, `parts`, ...). `policy.state_layout` builds a
  model's state vector from those fields, and `policy.gripper_range` maps its
  gripper output to hiRobot's opening (0 closed, 1 open). `/metadata` reports
  `protocol_version` (3), `n_action_steps` and what the model needs from the
  robot.
- **Sessions for stateful models**: a model that keeps history between
  requests is reset at the start of each episode and can read every executed
  step (`observe: every_step` in `/metadata`). A stateful model serves one
  session at a time; a second session gets `409`.
- **Clients**: `hivla.client.VlaClient` (HTTP) and `VlaWsClient` (WebSocket)
  need only numpy and `hivla[client]`, none of the model's packages.
  `hivla.robot.run_episode` runs a served model on a hiRobot `Robot`.
- **Faster serving**: dynamic batching of concurrent requests
  (`max_batch_size`), a cache that replays the last chunk for a repeated
  observation, `torch.compile`, and `AsyncInferenceEngine`, which predicts
  the next chunk while the robot executes the current one.
- **Many GPUs behind one address**: `hivla route` load-balances `POST /act`
  across several servers (round-robin, least-outstanding or consistent-hash).
  A backend that cannot be reached gives `502` at once.
- **One environment per model**: `hivla launch` starts the server with the
  Python of the environment named in the config, from any environment.
  `hivla inspect` shows how a config resolves without loading weights.
- Verified: π₀.₅ on LIBERO, 97.05% mean over 4 suites (openpi reports
  96.85%); GR00T N1.6 on RoboCasa GR-1, 5 / 10 episodes; StarVLA QwenGR00T
  on RoboCasa GR-1, 37 / 50; RLinf Pi05-LIBERO-SFT on LIBERO spatial; LeRobot
  ACT ALOHA chunk shapes over HTTP and WebSocket; XPolicyLab `demo_policy` on
  hiRobot's MuJoCo G1. No XPolicyLab policy with real weights has been served
  yet.

[0.0.7]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.6...v0.0.7
[0.0.6]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.5...v0.0.6
[0.0.5]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/humanoidintelligence/hiVLA/releases/tag/v0.0.1
