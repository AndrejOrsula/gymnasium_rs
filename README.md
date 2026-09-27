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
Generated artifacts follow the [generator guide](crates/gymnasium_sys/README.md).

## Rust and Python

Rust requires 1.92 or newer. The release dependency spelling is:

```toml
[dependencies]
gymnasium = "0.1"
```

Before publication, use this checkout through a path dependency. Enable `envs`
for the native implementations; see [Rust examples](crates/gymnasium/examples/).
Registry/make usage belongs to [registration API docs](crates/gymnasium_core/src/registration.rs)
and [executable examples in tests](crates/gymnasium_core/tests/registration.rs).
Dataset recording/export uses the [rollout API](crates/gymnasium_envs/src/rollout.rs)
and [dataset tests](crates/gymnasium_core/tests/dataset.rs).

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

The host catalog contains CartPole, MountainCar, Acrobot, Pendulum,
MountainCarContinuous and PointMass. Discrete and continuous families have typed
scalar/vector factories; PointMass has two-dimensional actions with independent
bounds. Upstream Gymnasium registration is scalar-only; native vectors use
`gymnasium_rs.make_vec`. Default native resets return empty info. Python
`render_mode="scene"` returns aspect_ratio and typed primitive dictionaries.

| Feature | Scope |
| --- | --- |
| ndarray | Facade default CPU tensor storage |
| envs | Native environments |
| python | Object-backed PyO3 interop without the Rust NumPy feature |
| numpy | NumPy array tensors; implies python |
| dataset | Scalar/vector trajectory recording and JSONL |
| arrow | Experimental Arrow interchange and summaries; implies dataset |
| burn | Tensor conversion, not a complete training backend |
| cubecl-wgpu | Facade native resident WGPU paths; crate wiring differs |
| cubecl-cpu | gymnasium_envs experimental CubeCL/MLIR CPU path; not release-supported |

PythonEnv handles Box action spaces. PythonDiscreteActionEnv,
PythonMultiBinaryActionEnv and PythonMultiDiscreteActionEnv provide the matching
integer action adapters; Discrete/MultiDiscrete require non-negative values.
Object/NumPy conversion has finite depth/element/string budgets and rejects cycles.
Arbitrary Python provider callbacks can allocate before admission; these limits
are not a provider-side peak-memory guarantee. Action adapters validate and forward
one owned snapshot; parameter dict inspection uses bounded built-in operations.

TensorLike::from_tensor preserves dtype, shape and owned values across enabled
backends. to_vec/replace_from_vec are owned export/replacement; optional
with_host_read/with_host_write use guarded borrowing, return None when unavailable,
and report alias conflicts instead of hiding them with a copy.

## Parameters and wrappers

Every catalog row publishes an ordered schema with kind, hard domain, default,
search range/scale and Static/Dynamic mutability. Dynamic writes preserve spaces,
shapes, EnvSpec and render_fps; Static values are construction-only. Resident
Static fields must remain at defaults even at construction. Typed and erased
parameter doors share flat f64, Info-map and text codecs.

```python
env = gymnasium_rs.make("rs/classic_control/pendulum", gravity=5.0)
env.set_params({"gravity": 8.0})
env.reset(seed=1, options={"params": {"gravity": 12.0}})
print(env.params_schema())
env.close()
```

Parameters persist across resets. Reset options also accept a one-shot
initial_state and opaque tag; non-default parameters and supplied tags appear in
reset info. Scalar/vector DomainRandomization sample at actual reset boundaries.
Selected vector lanes draw in ascending order from their own construction
parameters; explicit reset parameters override sampled values. Preflight rejection
preserves the sampler stream; provider failures follow lifecycle disposition rules.
Sampler callbacks and direct callers now use `SamplerRng` (ChaCha12Rng), replacing
sampler-facing `StdRng` annotations. Native environment generators remain `StdRng`.
Sampler transactions copy state through ChaCha12's supported state API; the RNG
type itself does not implement Rust's `Clone` trait.

CheckedEnv enforces lifecycle ordering; SyncVectorEnv::reset_checked checks masks
against previous autoresets. ActionRepeat aggregates rewards and nonzero integer
elapsed_steps, stopping at termination/truncation. Statistics wrappers preserve
raw episode returns when placed closest to the environment. Vector observation
normalization includes reset observations in shared statistics; final observations
are transform-only. Reward/statistics wrappers skip synthetic NextStep rows.
state()/set_state() support wrapper snapshots; set_update_running_mean(false)
freezes observation statistics. Underlying environment positioning and training
checkpoint envelopes remain caller-owned.

## CLI and terminal rendering

The executable is `gymnasium`. Build from the checkout:

```bash
cargo run --locked -p gymnasium_cli -- list
cargo run --locked -p gymnasium_cli --features ratatui,dataset,arrow -- --help
```

After publication, install with `cargo install --locked gymnasium_cli` and select
the required optional features. Commands include:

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
is accepted by check/rollout/record/host view; Python-hosted IDs and
`view --resident` reject it. Construction overrides are stored as env_params;
dataset inspect and Arrow watch summaries display that tag. JSONL watch's
per-frame UI does not yet display parameter metadata.

TUI defaults to a backend-independent widget layer; envs adds native adapters,
runner adds Crossterm, and graphics adds experimental ratatui-image protocol
infrastructure. CLI ratatui enables envs/runner, not graphics. Scene rendering
uses Braille and truecolor by default; octants/indexed color are optional.
FrameWidget provides codec-free RGB half-blocks. No production application opts
into terminal protocols; kitty/sixel/iTerm2 support is unclaimed. Detection is
explicit opt-in and stdout-only; stderr stays portable. Headless/PTY tests do not
prove real terminal protocol support.

```bash
cargo run --locked -p gymnasium_tui --features envs,runner --example dashboard
cargo run --locked -p gymnasium_cli --features ratatui,cubecl-wgpu -- view rs/classic_control/flappy --resident --count 4
```

Resident CartPole, Flappy, Pendulum, MountainCarContinuous and PointMass have
concrete device-aware constructors. Flappy is discoverable and has a typed
catalog constructor, but no host/Python implementation. Resident view uses
portable frames/scenes with host readback for display. Host live RGB/opaque
rendering remains unsupported. WgpuHostCartPoleVectorEnv keeps host state and
transfers physics columns each step; it is distinct from resident environments.

CubeClWgpuBuffer leases retain device-selector, shape and dtype metadata. Checked
`step_device` validates synchronously; `step_device_async(actions).await` awaits
the same validation before stepping. Both resident traits provide the async door;
third-party implementations default to a typed unsupported-capability error.
Browser callers must use the async door. Unsafe unchecked doors require caller
proof of device, shape, dtype, domain, alias and lifetime. Fresh outputs preserve
old leases. ProviderUnknown/Poisoned resident failures require reconstruction;
observed provider validation failures also gate reuse, including errors from
cancelled readback drains. Invalid actions and healthy cancellation remain
recoverable. Resident `disposition()` queries now read runtime health and are no
longer `const fn`. Process aborts, foreign panics and unreported asynchronous
device failures are not contained.
`set_lanes_params` validates a batch before replacing/uploading the full parameter buffer once.

## Datasets and resource limits

watch requires CLI ratatui,dataset; Arrow summaries additionally require arrow.
It reads completed files offline, lazily indexes records and decodes at most one
trajectory episode. No growing-file follow mode or Arrow replay controls exist.
Dataset inspect is Arrow-only. Tuple/Dict spaces are flattened homogeneous
tensors; experimental Arrow stores tensor/info payloads as JSON in Utf8 columns.

DatasetLimits and Python conversion limits are documented at their API owners;
watch/record --help owns the complete option/default list. Dataset reader defaults
include 8 MiB per record, 256 MiB total, 4,096 transitions per episode, depth 64,
1,000,000 JSON/tensor elements and 1 MiB decoded strings. Watch uses 1 MiB records,
8 MiB cache, 10,000,000 indexed frames, 256 metric series, 100,000 points per
series and 1,000,000 total points. Recording defaults to chunks of 64 completed
episodes and active-episode caps of 4,096 transitions/64 MiB logical bytes.
Explicit format selection does not disable limits. Materialized completed
collections retain all trajectories; Arrow may retain both an immutable snapshot
and decoder buffers. None is a total-process-memory guarantee. Writers reject
unsupported metadata versions before emitting batch bytes; Arrow readers charge
one aggregate JSON element budget across each row's payload columns.
JSONL and Arrow's JSON payload columns reject non-finite floats during writing;
they cannot represent those values without data loss. Arrow's native reward
column preserves IEEE floating-point values. Recorders retain the original
environment values, and transactional writers preserve the destination on rejection.

Path-based create writers require a trusted, stable, pre-existing real parent.
They reject aliases and symlink/reparse paths, stage beside the destination, sync,
verify the target and replace it. Missing names follow a conservative ASCII/case
policy, including Windows device/stream/reserved-name restrictions. Unix parent
sync failure reports published output with unknown durability. Windows claims no
observer/crash atomicity or parent-directory durability. append is non-transactional;
multi-output errors identify published and failed paths. Concurrent parent changes
and unsupported filesystem aliases are outside the contract.

## Operations and release limits

Libraries emit tracing without subscribers. The CLI filters on stderr through
RUST_LOG; mandatory errors remain visible even with telemetry disabled.
gymnasium_core::telemetry owns the versioned field/privacy contract. Metrics,
exporters and propagation are not implemented.

Dockerfile builds the locked checkout with digest-pinned bases and installs its
wheel. [Build](.docker/build.bash), [run](.docker/run.bash),
[development](.docker/dev.bash) and [Dev Container](.devcontainer/devcontainer.json)
helpers are for trusted development, with host/device access opt-in. The
[host installer](.docker/host/install_docker.bash) requires explicit
`DOCKER_INSTALL_ALLOW_SUDO=true` before elevated installation steps.
Container startup/PointMass/provider-boundary smoke is not positive physical-GPU
proof. CubeCL CPU needs an equipped MLIR runner; ignored parity tests are not passes.

The configured wheel matrix is manylinux_2_28_x86_64, Windows x86_64, macOS x86_64
and macOS arm64. CI selects self-hosted OS/architecture runner labels;
Windows/macOS validation is deferred from the current Linux milestone. Cross-built
Linux arm64 is not claimed. Rust/dataset/PTY evidence is Linux-only.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE).
Unless explicitly stated otherwise, contributions intentionally submitted for
inclusion are dual-licensed under those terms without additional conditions.
