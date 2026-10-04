# gymnasium_rs

Rust-first [Gymnasium](https://gymnasium.farama.org) environment contracts,
native environments, Python adapters, datasets and terminal tools. Version 0.1
is **pre-release**; remaining work includes ongoing correctness, browser and
downstream compatibility gates.

## Workspace

| Package | Responsibility |
| --- | --- |
| [gymnasium](crates/gymnasium) | Public facade |
| [gymnasium_core](crates/gymnasium_core) | Environment, space, vector, wrapper, dataset and backend contracts |
| [gymnasium_envs](crates/gymnasium_envs) | Native environments and resident implementations |
| [gymnasium_sys](crates/gymnasium_sys) | Generated Python registration bindings |
| [gymnasium_tui](crates/gymnasium_tui) | Terminal widgets and optional runner |
| [gymnasium_cli](crates/gymnasium_cli) | gymnasium executable |
| [gymnasium_py](crates/gymnasium_py) | gymnasium_rs Python extension/package |

Core/sys feed envs and the facade; CLI/TUI/Python consume the facade. Training,
replay policy and learning checkpoints belong to the separate Oniro repository.
Generated artifacts follow the [generator guide](crates/gymnasium_sys/README.md). [web/](web/)
holds the detached browser demo site (not a workspace member).

## Rust and Python

The workspace uses Rust edition 2024 and requires Rust 1.92 or newer. The release
dependency spelling is:

```toml
[dependencies]
gymnasium = "0.1"
```

Before publication, use this checkout through a path dependency. Enable `envs`
for the native implementations; see [Rust examples](crates/gymnasium/examples/).
Registry/make usage is shown by the [registration tests](crates/gymnasium_core/tests/registration.rs).
Native rollouts record through the [rollout API](crates/gymnasium_envs/src/rollout/mod.rs),
which drives the core [dataset recorders and writers](crates/gymnasium_core/src/dataset/mod.rs)
(see the [dataset tests](crates/gymnasium_core/tests/dataset.rs)). API contracts
are documented in rustdoc at their owners.

Build the Python package from this checkout with Python >=3.10:

```bash
python3 -m pip install '.[test]'
```

```python
import gymnasium_rs

env = gymnasium_rs.make("rs/classic_control/cart_pole", render_mode="ansi")
observation, info = env.reset(seed=42)
observation, reward, terminated, truncated, info = env.step(0)
print(env.render())
env.close()

vec = gymnasium_rs.make_vec("rs/classic_control/point_mass", num_envs=2)
observations, infos = vec.reset(seed=42)
observations, rewards, terminated, truncated, infos = vec.step([[0.0, 0.0], [0.0, 0.0]])
vec.close()
```

Importing `gymnasium_rs` also registers every native ID with Gymnasium under a
folded name, so `gymnasium.make("rs/ClassicControlCartPole-v0")` works; there
Gymnasium owns the time limit. The package exports `make`, `make_vec`,
`available_env_ids`, `has_envs`/`HAS_ENVS` (whether the wheel bundles native
environments), `RustEnv`/`RustVectorEnv` (Gymnasium-compatible wrappers) and the
low-level `NativeEnv`/`NativeVectorEnv`.

The host catalog contains CartPole, MountainCar, Acrobot, Pendulum,
MountainCarContinuous, PointMass and Flappy. Discrete and continuous families have
typed scalar/vector factories; PointMass has two-dimensional actions with
independent bounds, and Flappy observes one `[1, 16, 16]` pixel frame. Upstream
Gymnasium registration is scalar-only; native vectors use
`gymnasium_rs.make_vec`. Default native resets return empty info. Python
`render_mode="scene"` returns aspect_ratio and typed primitive dictionaries;
`render_mode="rgb_array"` returns a `(height, width, 3)` uint8 array rasterized
from that scene (CartPole 600x400, Pendulum 500x500, as in Gymnasium).

| Feature | Scope |
| --- | --- |
| ndarray | Facade default CPU tensor storage |
| envs | Native environments |
| python | Object-backed PyO3 interop without the Rust NumPy feature |
| numpy | NumPy array tensors; implies python |
| dataset | Scalar/vector trajectory recording and JSONL |
| arrow | Experimental Arrow interchange and summaries; implies dataset |
| burn | Tensor conversion, not a complete training backend |
| cubecl-wgpu | Facade native resident environments on WGPU; implies envs |
| cubecl-cpu | Facade native resident environments on CubeCL CPU (MLIR/LLVM JIT, host threads); implies envs |
| serde | Serialize/Deserialize for Info, parameter schemas and wrapper statistics snapshots (dataset enables it in core) |
| envs (CLI, default) | Native catalog commands |
| dataset, arrow (CLI) | `record`, `rollout` recording and (with ratatui) `watch`; arrow adds Arrow output, `dataset inspect` and Arrow watch summaries |
| python (CLI) | `check` and `rollout` of Python-hosted Gymnasium IDs from the `gymnasium` executable |
| ratatui (CLI) | Headless and interactive `view` |
| cubecl-wgpu, cubecl-cpu (CLI) | `view --resident` on WGPU or CubeCL CPU (`--runtime`) |

`.github/scripts/check_feature_matrix.py` checks every crate with no default
features, default features, each feature alone, the combinations its manifest
declares under `[package.metadata.feature-matrix]` and all features; CI runs its
`check` mode and its `doc` mode (rustdoc warnings denied, public and private
items). `clippy` and `test` modes and `--package`/`--profile` filters serve local
runs.

PythonEnv handles Box action spaces. PythonDiscreteActionEnv,
PythonMultiBinaryActionEnv and PythonMultiDiscreteActionEnv provide the matching
integer action adapters; Discrete/MultiDiscrete require non-negative values.
Object/NumPy conversion has finite depth/element/string budgets and rejects
cycles; vector reset parameters share one budget across lanes and fail before
changing any lane. Arbitrary Python provider callbacks can still allocate before
admission, so these limits are not a provider-side peak-memory guarantee.
Same-step terminal `final_obs` uses a one-dimensional object array with one
original observation array per completed lane, preserving its numeric dtype even
when every lane finishes together.

## Parameters and wrappers

Environment catalog rows publish an ordered schema with kind, hard domain, default,
search range/scale and Static/Dynamic mutability. Dynamic writes preserve spaces,
shapes, EnvSpec and render_fps; Static values are construction-only. Resident
Static fields must remain at defaults even at construction.

```python
env = gymnasium_rs.make("rs/classic_control/pendulum", gravity=5.0)
env.set_params({"gravity": 8.0})
env.reset(seed=1, options={"params": {"gravity": 12.0}})
print(env.params_schema())
env.close()
```

Parameters persist across resets. Reset options also accept a one-shot
initial_state and opaque tag; non-default parameters and supplied tags appear in
reset info. Domain randomization samples at actual reset boundaries.

Gymnasium-style wrappers include TimeLimit, ActionRepeat, RescaleAction,
ClipAction, observation/reward clipping and normalization, episode statistics,
domain randomization, closure transforms, `FrameStackObservation` and
`DelayObservation`; `space::flat` provides Gymnasium's flatten helpers. Host
reward terms and composition (`reward`), episode metric observers (`metrics`) and
environment checkers (`check_env`, `check_vector_env`,
`check_parameterized_env`) live in `gymnasium_core`. Examples:

```bash
cargo run --locked -p gymnasium --features envs --example reward_composition
cargo run --locked -p gymnasium --features envs,dataset --example episode_metrics
cargo run --locked -p gymnasium --features envs --example curriculum_inputs
```

## CLI and terminal rendering

The executable is `gymnasium`. Build from the checkout:

```bash
cargo run --locked -p gymnasium_cli -- list
cargo run --locked -p gymnasium_cli --features ratatui,dataset,arrow -- --help
```

After publication, install with `cargo install --locked gymnasium_cli` and select
the required optional features (`record` needs `dataset`, `dataset inspect` needs
`arrow`, `view` needs `ratatui`). Commands include:

```bash
gymnasium params rs/classic_control/cart_pole
gymnasium list --params
gymnasium rollout rs/classic_control/cart_pole --param gravity=5
gymnasium record rs/classic_control/pendulum out.jsonl --param gravity=5
gymnasium dataset inspect rollout.arrow
gymnasium view rs/classic_control/pendulum --interactive --count 4
```

Native check, rollout, record and headless/live view cover both action families.
Recording stores integer discrete actions and f32 continuous actions. --param
is accepted for native IDs by check/rollout/record/host view; Python-hosted
check/rollout and `view --resident` reject it. Construction overrides are stored as env_params;
dataset inspect and Arrow watch summaries display that tag. JSONL watch's
per-frame UI does not yet display parameter metadata.

TUI defaults to a backend-independent widget layer; envs adds native adapters,
runner adds Crossterm, and graphics adds experimental ratatui-image protocol
infrastructure. CLI ratatui enables envs/runner, not graphics. Scene rendering
uses Braille and truecolor by default. Any RGB or grayscale image renders through
`ImageWidget` with half blocks, Braille or ASCII, in truecolor, 256-colour,
16-colour or monochrome; `PixelMode::Auto` picks half blocks, or Braille without
colour, and `ColorMode::detect()` reads `COLORTERM`, `TERM` and `NO_COLOR`.
Graphics-protocol tiles fall back to it when the protocol fails;
`SceneWidget::pixel_mode` applies the same pixel choice to vector scenes. `view`
and `watch` switch these with `--render scene|rgb`,
`--pixels auto|half-block|braille|ascii` and
`--color auto|truecolor|indexed|ansi16|mono`; `auto` colour is detected only in
interactive runs (`watch` always is), so live views follow the terminal while
headless output is deterministic. Headless host `view` prints text previews unless one of these
flags is given, `auto` included. `view --count`, `--width`
and `--height` are each capped at 1,024. No production application opts into
terminal protocols; kitty/sixel/iTerm2 support is unclaimed.

```bash
cargo run --locked -p gymnasium_tui --features envs,runner --example dashboard
cargo run --locked -p gymnasium_cli --features cubecl-wgpu -- view rs/classic_control/flappy --resident --count 4
cargo run --locked -p gymnasium_cli --features ratatui -- view rs/classic_control/cart_pole --render rgb --pixels braille
```

## Batch and resident environments

Host batch environments (`HostBatchEnv`, returned by `NativeEnvCatalog::make_batch` as `AnyNativeBatchEnv`)
step every lane of a native row in one call and match catalog vector workers bit
for bit. Resident CartPole, Flappy, Pendulum, MountainCar, MountainCarContinuous,
Acrobot and PointMass keep their state on the device and run the same kernels on
WGPU (`cubecl-wgpu`) or CubeCL CPU (`cubecl-cpu`, native only; its LLVM bundle is
fetched at build time; binaries linked by mold 1.0.3 crash in its JIT, so link
CubeCL CPU builds with the default linker). Resident view uses host readback for
display, and `view --resident --runtime cpu` runs it on CubeCL CPU. Live viewing
of opaque render output remains unsupported.
WgpuHostCartPoleVectorEnv (and `CpuHostCartPoleVectorEnv` on CubeCL CPU) keeps
host state and transfers physics columns each step; it is distinct from resident
environments.

Browser callers must use `step_device_async`; the checked doors validate
actions before any state change. ProviderUnknown/Poisoned resident failures
require reconstruction. `set_lanes_params` validates a batch before replacing
the full parameter buffer once.

## Datasets and resource limits

watch requires CLI ratatui,dataset; Arrow summaries additionally require arrow.
It reads completed files offline, lazily indexes records and decodes at most one
trajectory episode. No growing-file follow mode or Arrow replay controls exist.
Dataset inspect is Arrow-only. Tuple/Dict spaces are flattened homogeneous
tensors; experimental Arrow stores tensor/info payloads as JSON in Utf8 columns.

DatasetLimits are documented at their API owner and watch/record --help owns
the option/default list. `gymnasium record` admits what its recording caps
admit, so reading a large recording back needs matching `watch` limits.
Materialized collections retain all trajectories; none of the limits is a
total-process-memory guarantee.

Path-based create writers require a trusted, stable, pre-existing real parent.
They reject aliases and symlink/reparse paths, stage beside the destination, sync,
verify the target and replace it. Windows claims no observer/crash atomicity or
parent-directory durability. append is non-transactional; multi-output errors
identify published and failed paths.

## Operations and release limits

Libraries emit tracing without subscribers; the CLI filters on stderr through
RUST_LOG, and mandatory errors remain visible with telemetry disabled.

Dockerfile builds the locked checkout with digest-pinned bases and installs its
wheel. [Build](.docker/build.bash), [run](.docker/run.bash),
[development](.docker/dev.bash) and [Dev Container](.devcontainer/devcontainer.json)
helpers are for trusted development, with host/device access opt-in. The
[host installer](.docker/host/install_docker.bash) requires explicit
`DOCKER_INSTALL_ALLOW_SUDO=true` before elevated installation steps.

`ENABLE_GUI=true` requires `DISPLAY`, Python 3.10 or newer and a local Linux
Docker daemon. Each launch mounts its own Xauthority file read-only and removes
it after Docker returns; SIGKILL or host failure can leave its private directory
behind. GUI mode accepts only `--restart no`. These credentials grant access to
the selected X server, so only use GUI mode with trusted images and container
users.

Container smoke tests are not physical-GPU proof, and CubeCL CPU results are
host-CPU evidence, never GPU evidence.

The configured wheel matrix is manylinux_2_28_x86_64, Windows x86_64, macOS x86_64
and macOS arm64. CI selects self-hosted OS/architecture runner labels;
Windows/macOS validation is deferred from the current Linux milestone. Cross-built
Linux arm64 is not claimed. Rust/dataset/PTY evidence is Linux-only.

## Known limits

- Native environments are classic control plus PointMass and Flappy; Box2D,
  MuJoCo, toy_text and Atari are reachable only through the Python adapter.
- Vector environments are synchronous; `make` applies only TimeLimit (no
  OrderEnforcing or PassiveEnvChecker).
- Discrete spaces have shape `[1]` and non-negative values; Text is ASCII
  alphanumeric with `min_len >= 1`.
- Rewards are f32 (Python vector rewards are float32). Python-hosted environments
  need Box observation spaces, stay on their creating thread, hold the GIL while
  stepping and cannot be pickled; vector observation batches are capped at
  1,000,000 elements.
- `rgb_array` frames are rasterized scenes, not Gymnasium's pygame pixels.
- Wheels are built for CPython 3.10 only.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE).
Unless explicitly stated otherwise, contributions intentionally submitted for
inclusion are dual-licensed under those terms without additional conditions.
