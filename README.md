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
(see the [dataset tests](crates/gymnasium_core/tests/dataset.rs)).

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
independent bounds, and Flappy observes one `[1, 16, 16]` pixel frame. Upstream Gymnasium registration is scalar-only; native vectors use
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
| cubecl-wgpu | Facade native resident environments on WGPU; crate wiring differs |
| cubecl-cpu | Facade native resident environments on CubeCL CPU (MLIR/LLVM JIT, host threads) |
| serde | Serialize/Deserialize for Info, parameter schemas and wrapper statistics snapshots (dataset enables it in core) |
| python (CLI) | Run Python-hosted Gymnasium IDs from the `gymnasium` executable |

PythonEnv handles Box action spaces. PythonDiscreteActionEnv,
PythonMultiBinaryActionEnv and PythonMultiDiscreteActionEnv provide the matching
integer action adapters; Discrete/MultiDiscrete require non-negative values.
Object/NumPy conversion has finite depth/element/string budgets and rejects cycles.
Info keys/values and space-class names use built-in Unicode length admission before
UTF-8 caching, followed by exact aggregate byte checks before Rust ownership.
Provider Info dictionaries remain live; each `IntoInfo` conversion revalidates
their current contents and returns an owned snapshot.
Arbitrary Python provider callbacks can allocate before admission; these limits
are not a provider-side peak-memory guarantee. Action adapters validate and forward
one owned snapshot; parameter dict inspection uses bounded built-in operations.
Vector reset parameter conversion shares one budget across lane slots and all
expanded maps. Broadcast maps admit every copy before allocation; oversized
inputs fail before changing any lane or its random stream.
Same-step terminal `final_obs` uses a one-dimensional object array with one
original observation array per completed lane, preserving its numeric dtype even
when every lane finishes together.

TensorLike::from_tensor preserves dtype, shape and owned values across enabled
backends. to_vec/replace_from_vec are owned export/replacement; optional
with_host_read/with_host_write use guarded borrowing, return None when unavailable,
and report alias conflicts instead of hiding them with a copy.

`BatchSpace` semantic comparisons retain both batch layout and the single space's
domain. Equal layouts with different bounds or discrete ranges are incompatible,
including inside nested spaces. `SpaceSemantics::Batch { shape, single }` describes them. The witness stores one child
regardless of worker count. External shape-only spaces retain their fallback.

Burn ranked conversions preserve the requested floating dtype and explicit device
placement. Rank zero and non-floating requests return errors; dynamic host
`BurnTensor` still supports scalars and integers. Use `BurnTensor::try_from_ranked`
to validate imported host data immediately. The older `from_ranked` constructor
remains unchecked; typed reads and ranked export reject mismatched storage.
Replacement values must match the ranked tensor's runtime dtype; use typed values
or an explicit `TensorLike<f32>`/`TensorLike<f64>` call when inference is ambiguous.

## Parameters and wrappers

Native Pendulum, MountainCarContinuous and PointMass reward ranges include the
actual f32 action endpoints and reward rounding. MountainCarContinuous and PointMass ranges cover
in-space actions; accepted out-of-space actions retain their raw penalties.

Environment authors can compose host reward functions through
[`reward::RewardTerm`](crates/gymnasium_core/src/reward.rs): signed/absolute
linear, quadratic and log-cosh costs; Gaussian, Laplacian, one-minus-tanh,
Lorentzian and Tukey kernels; constants and hard/soft thresholds. Input transforms
add target tracking, deadbands and one-sided barriers. Configuration and samples
must be finite; terms report signed bounds, and host-slice evaluation leaves all
outputs unchanged on error. Cost caps apply after weighting. These helpers use
host f64 arithmetic and are opt-in; they do not alter native environment rewards.
`RewardComposer` combines a bounded named catalog in explicit order. Terms can
apply every step, on termination, or on either episode end. Static per-step and
episode-bound scaling preserve signs; dense-horizon scaling leaves event terms
unchanged. Horizons count actual evaluated transitions, not seconds or repeated
sub-steps. Detailed outcomes expose `write_info` to attach an optional, versioned
`reward_breakdown`, refusing collisions. Recorders need an Info filter that
includes the required leaf paths, or `InfoFilter::all()` for complete nested
payloads. A native example compares selected and original rewards:

```bash
cargo run --locked -p gymnasium --features envs --example reward_composition
```

`metrics::EpisodeMetrics` and `VectorEpisodeMetrics` observe selected rewards or
Info paths and report bounded sums, means, minima, maxima and last values.
Missing values explicitly fail or skip; skipped samples do not dilute means.
Call the observer once per returned step, before the recorder, and notify it of
resets. Completed summaries use `episode_metrics`; SameStep vector summaries
follow actual transitions into final_infos. No exporter or tracing payload is
installed. This JSONL example records both raw and transformed reward returns:

```bash
cargo run --locked -p gymnasium --features envs,dataset --example episode_metrics
```

Environment catalog rows publish an ordered schema with kind, hard domain, default,
search range/scale and Static/Dynamic mutability. Dynamic writes preserve spaces,
shapes, EnvSpec and render_fps; Static values are construction-only. Resident
Static fields must remain at defaults even at construction. Typed and erased
parameter doors share flat f64, Info-map and text codecs.

Native rollout recorders derive the `env_params` metadata tag from `with_params_map`
for scalar/vector, materialized/streamed runs. The summary uses canonical field
names in schema order and includes explicitly supplied defaults. Empty maps add
no tag. A caller-supplied final `env_params` tag must match the summary; conflicting
provenance fails before environment construction, observers or chunk writes.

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
Sampler callbacks and direct callers use `SamplerRng` (ChaCha12Rng); native
environment generators use `StdRng`.
Sampler transactions copy state through ChaCha12's supported state API; the RNG
type itself does not implement Rust's `Clone` trait.

`ParamSampler::over_default_ranges` validates defaults before use. For one field,
prefer `ParamDistribution::try_from_field` for immediate errors. Singleton float
ranges are fixed; integer and Bool defaults draw only representable values inside
their declared closed ranges. Wide integer ranges use bounded storage. Direct
schema map/text application leaves the supplied values unchanged on rejection.

`check_parameterized_env` checks schema/codecs, identity writes, raw map/text
rejection, parameter preservation, spaces and render_fps. Use
`check_parameterized_env_with_probes` with caller-constructed invalid candidates
to check typed setter rejection or clamping; the checker never bypasses a typed
parameter constructor's invariants. `check_params_reset_stability` compares
seeded controls and unseeded continuations around parameter writes, so reseeding
cannot conceal consumed random draws. These diagnostic probes mutate/reset the
environment; they do not snapshot or restore arbitrary hidden state.

`check_env` and `check_vector_env` reject invalid sampled actions before stepping
and attempt close before returning strict-mode errors. Invalid scalar observations
stop subsequent normal/terminal step probes. The vector checker validates
primary/final observations, worker fields and autoreset rules through the same
return validators used by runtime adapters. Its initial full reset must acknowledge
every worker. Failed or invalid reset/step returns stop normal operations before
cleanup; successful close permits the intentional post-close rejection probes.
`check_env_with_factory` and `check_vector_env_with_factory` add Gymnasium's
seeded determinism probe on two fresh instances (floats within `allclose`
tolerances), then reseed the first instance (`reset(seed)`, `reset()` twice
over) like Gymnasium's `check_reset_seed_determinism`, reporting a mismatch as
`determinism_reseed`, and close every instance they build.

`DynEnv` erases a typed scalar family and retains original provider/conversion
errors under `ProviderUnknown`. It adds no recovery state or automatic cleanup.
An Info conversion can fail after a wrapped provider already completed its call;
the caller must stop normal use, then explicitly reset for recovery or close.

Rust reset callers can use `ResetOptions::with_params`, `with_initial_state` and
`with_tag` to encode the reserved fields while preserving other options. Each
builder replaces its own value; `with_info` replaces the complete map. Environment
validation still owns admissible parameters and states. For a named level, call
`PointMassEnv::level_schema().split_level_map(&level)?.into_reset_options()` and then
attach a seed/tag. Missing parameter fields remain sticky; a tag is provenance,
not a level selector.

The `curriculum_inputs` example chooses easy/hard training reset ranges in the
application, seeds training once, and uses separate environments for a fixed
evaluation level. It prints reproducible scalar/vector traces; evaluation cannot
advance either training stream. Vector autoreset is disabled so each reset can
carry the application's next inputs and tag. No learner policy is embedded.

```bash
cargo run --locked -p gymnasium --features envs --example curriculum_inputs
```

CheckedEnv enforces lifecycle ordering; SyncVectorEnv::reset_checked checks masks
against previous autoresets; `VectorResetOptions::with_base_seed` seeds worker `i`
with `seed + i`. Gymnasium-style `RescaleAction`, `ClipAction` (to the action
box's own bounds; wrap each worker for vector clipping), observation/reward
clipping, closure transforms, `FrameStackObservation` and `DelayObservation`
complement the wrappers below. An action refused by an action wrapper (such as
a wrong shape), or by an environment that reports it unchanged, leaves a
wrapper stack usable without a reset. Discrete spaces offer masked or
probability sampling and `space::flat` provides
`flatdim`/`flatten`/`unflatten`/`flatten_space`, including Gymnasium's `Text`
encoding in sorted charset order. ActionRepeat aggregates rewards and nonzero integer
elapsed_steps, stopping at termination/truncation. Statistics wrappers preserve
raw episode returns when placed closest to the environment. Vector observation
normalization includes reset observations in shared statistics; final observations
are transform-only. Reward/statistics wrappers skip synthetic NextStep rows.
state()/set_state() support wrapper snapshots; set_update_running_mean(false)
freezes scalar/vector observation or reward statistics for evaluation. Frozen
reward normalization leaves finite rewards unchanged until statistics exist.
Changing reward-update mode clears discounted-return accumulators while retaining
statistics; repeated selection of the current mode is a no-op. Resume training at
an episode boundary, or use separate evaluation wrappers to retain a paused
training episode. Mode, underlying environment positioning and training checkpoint
envelopes remain caller-owned; existing snapshot fields are unchanged.
Restored observation statistics retain their declared width even at zero count;
empty or differently sized observations are rejected once that width is known.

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
FrameWidget provides codec-free RGB half-blocks. The interactive runner quits on
`q`, Esc or Ctrl-C; other Control/Alt chords are unbound. `view --count`,
`--width` and `--height` are each capped at 1,024. No production application opts
into terminal protocols; kitty/sixel/iTerm2 support is unclaimed. Detection is
explicit opt-in and stdout-only; stderr stays portable. Headless/PTY tests do not
prove real terminal protocol support.

```bash
cargo run --locked -p gymnasium_tui --features envs,runner --example dashboard
cargo run --locked -p gymnasium_cli --features ratatui,cubecl-wgpu -- view rs/classic_control/flappy --resident --count 4
```

Host batch environments (`HostBatchEnv`, built from a row id by
`NativeEnvCatalog::make_batch`) step every lane of a native row in one call into
contiguous outputs and match catalog vector workers bit for bit. They carry no
per-step infos, render through lane scenes, and drive the web demo.

Resident CartPole, Flappy, Pendulum, MountainCarContinuous and PointMass have
concrete device-aware constructors; Flappy's also has a typed catalog
constructor. Host Flappy steps like the kernel but draws pipe gaps from the
seeded host RNG, so the twins share dynamics, not levels. Resident view uses
portable frames/scenes with host readback for display. Host live RGB/opaque
rendering remains unsupported. WgpuHostCartPoleVectorEnv keeps host state and
transfers physics columns each step; it is distinct from resident environments.

Every resident environment is generic over its CubeCL runtime. `cubecl-wgpu`
runs the lanes on a GPU (`WgpuResident*` aliases); `cubecl-cpu` JIT-compiles the
same kernels through MLIR/LLVM and runs them on one worker thread per host core
(`CpuResident*` aliases, native only; the LLVM bundle is fetched at build time).
Both runtimes run the same resident suites, and `resident_cross_runtime` checks
that their trajectories agree: end flags exactly, state and rewards within a
1e-4 relative tolerance. A test binary linked by mold 1.0.3 crashes in the CPU
JIT with SIGSEGV; link CubeCL CPU builds with the default linker.

Default resident host helpers reject empty or overflowing layouts before provider
work. Observation and pixel readbacks require the exact documented shape, f32
dtype and environment device selector; equal element counts are insufficient.
Pixel conversion supports one, two or three channels and preserves lane order.
Resident Pendulum normalizes reset angles outside \[-pi, pi\] before storing them;
wide reset ranges produce costs consistent with the observed angle. In-range
reset draws and default trajectories retain their behavior.

CubeClBuffer leases (CubeClWgpuBuffer, CubeClCpuBuffer) retain device-selector,
shape and dtype metadata. Checked
`step_device` validates synchronously; `step_device_async(actions).await` awaits
the same validation before stepping. Both checked doors step on the validator's
private copy of the values it accepted, so a later write to the caller's buffer
cannot reach the step. Both resident traits provide the async door;
third-party implementations default to a typed unsupported-capability error.
Browser callers must use the async door; the host-action convenience door steps
through the blocking one and is native-only. Each resident environment queues its
own allocations and launches on the CubeCL stream of the thread that built it
(host-action uploads and host readbacks use the caller's), so driving it
from another thread (an async door resuming elsewhere, a worker pool) keeps its
queued steps ordered before any reuse of the memory they read. Its output leases
live on that stream too: work that reads one from another thread must be
submitted (a read, a flush, or a step whose action that thread allocated) before
the lease is dropped. Unsafe unchecked
doors require caller proof of device, shape, dtype, domain, alias and lifetime;
an action allocated on another thread must outlive the step's execution, not only
the call. Fresh outputs preserve
old leases. ProviderUnknown/Poisoned resident failures require reconstruction;
observed provider validation failures also gate reuse, including errors from
cancelled readback drains. Invalid actions and healthy cancellation remain
recoverable. Resident `disposition()` queries read runtime health. Process aborts, foreign panics
and unreported asynchronous device failures are not contained. `set_lanes_params` validates a
batch before replacing/uploading the full parameter buffer once.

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
The JSONL writer refuses, before writing the batch, any record its
`with_limits` budget (the reader defaults unless widened) would refuse, so an
episode within the recording caps but beyond the reader's per-record budget is
an error at write time, not an unreadable file. `gymnasium record` instead
admits what its recording caps admit (it keeps only the transition and nesting
depth bounds), so reading a large recording back needs matching `watch` limits.
Explicit format selection does not disable limits. Materialized completed
collections retain all trajectories; Arrow may retain both an immutable snapshot
and decoder buffers. None is a total-process-memory guarantee. Writers reject
unsupported metadata versions before emitting batch bytes; Arrow readers charge
one aggregate JSON element budget across each row's payload columns.
JSONL and Arrow's JSON payload columns reject non-finite floats during writing;
they cannot represent those values without data loss. Arrow's native reward
column preserves IEEE floating-point values. Recorders retain the original
environment values, and transactional writers preserve the destination on rejection.
Any JSONL stream-read error invalidates that reader. Further record or batch reads
reject without consuming input; changing limits does not resume it. Use
`into_inner` for inspection or explicit reconstruction after a failure.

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
gymnasium_core::telemetry owns the versioned field/privacy contract. Operational
metric export and trace propagation are not implemented.

Telemetry schema 2 records canonical native environment IDs only after lookup.
Subscribers must capture span updates; failed lookup leaves the ID unset.
Python construction IDs, dataset metadata IDs, registry entry points and provider
version strings are not structured fields. Custom Python render modes use
the category `other`; original provider arguments, dataset contents and mandatory
errors retain their values.

Dockerfile builds the locked checkout with digest-pinned bases and installs its
wheel. [Build](.docker/build.bash), [run](.docker/run.bash),
[development](.docker/dev.bash) and [Dev Container](.devcontainer/devcontainer.json)
helpers are for trusted development, with host/device access opt-in. The
[host installer](.docker/host/install_docker.bash) requires explicit
`DOCKER_INSTALL_ALLOW_SUDO=true` before elevated installation steps.

`ENABLE_GUI=true` requires `DISPLAY`, Python 3.10 or newer, and a local Linux
Docker daemon. Each launch uses its own Xauthority file inside a private host directory, mounted
read-only at `/tmp/.gymnasium.xauth`. The file is readable by explicitly selected
container users; the host directory stays accessible only to its owner.
The launcher removes its files after Docker returns, including failed setup
and handled termination signals. SIGKILL or host failure can leave the private
directory behind. Detached GUI containers retain their mounted credentials,
but must be recreated through the helper after stopping; restarting requires
the removed source. GUI mode therefore rejects `--restart` policies other than
`no`. GUI-off restart behavior is unchanged. These credentials grant access to
the selected X server, so only use GUI mode with trusted images and container users.
The GUI restart check understands current Docker option/value boundaries.
For a new long option it does not recognize, use `--option=value` or
`--switch=true`; unknown bare/short options are rejected before credential setup.

Container startup/PointMass/provider-boundary smoke is not positive physical-GPU
proof. CubeCL CPU results are host-CPU evidence, never GPU evidence.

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
- Classic control has no `rgb_array` render mode, so RecordVideo does not apply.
- Wheels are built for CPython 3.10 only.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE).
Unless explicitly stated otherwise, contributions intentionally submitted for
inclusion are dual-licensed under those terms without additional conditions.
