# Changelog

User-facing changes in each hiVLA release, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 0.1.0, any
release may change the API or the wire format incompatibly; such changes are
listed under "Removed" or "Changed" and marked **breaking**.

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

[0.0.5]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.4...v0.0.5
[0.0.4]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/humanoidintelligence/hiVLA/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/humanoidintelligence/hiVLA/releases/tag/v0.0.1
