# gymnasium_rs

Run reinforcement-learning environments in Rust or Python. Version 0.1 is
pre-release. The [browser demo](https://andrejorsula.github.io/gymnasium_rs/) has 15 tasks.

## Python

Install from the checkout with Python 3.10+ and Rust 1.95+.

```bash
python3 -m pip install .
```

```python
import gymnasium_rs

env = gymnasium_rs.make(
    "rs/classic_control/cart_pole", action="discrete", render_mode="ansi"
)
observation, info = env.reset(seed=42)
observation, reward, terminated, truncated, info = env.step(0)
print(env.render())
env.close()
```

Importing `gymnasium_rs` registers `rs/ClassicControlCartPole-v0` with
Gymnasium. `gymnasium.make` applies registered time limits.
`gymnasium_rs.make` supports alternate limits or reward thresholds and returns
an unwrapped environment by default; `gymnasium_rs.make_vec` defaults to
synchronous batches.
[Python API](crates/gymnasium_py/python/gymnasium_rs/__init__.py)

## Rust and CLI

With Rust 1.95+, list environments and run ten CartPole steps:

```bash
cargo run --locked -p gymnasium_cli -- list
cargo run --locked -p gymnasium_cli -- rollout rs/classic_control/cart_pole --steps 10
```

Use `crates/gymnasium` as a path dependency until publication.
`gymnasium = "0.1"` provides the core API and `ndarray`. Enable `envs` for
native environments.

```toml
gymnasium = { version = "0.1", features = ["envs"] }
```

[Rust examples](crates/gymnasium/examples/)

List options and parameters with `params <id>`. Set options with
`--option NAME=VALUE` and `--param NAME=VALUE`.

```bash
cargo run --locked -p gymnasium_cli -- params rs/classic_control/cart_pole
cargo run --locked -p gymnasium_cli -- rollout rs/classic_control/cart_pole --option action=discrete
cargo run --locked -p gymnasium_cli -- rollout rs/classic_control/pendulum --param gravity=9.8
```

Enable CLI feature `dataset` for JSONL recording or `ratatui` for the terminal
viewer.

```bash
cargo run --locked -p gymnasium_cli --features dataset -- record rs/classic_control/cart_pole out.jsonl
cargo run --locked -p gymnasium_cli --features ratatui -- view rs/classic_control/cart_pole --interactive --count 4
```

Run `gymnasium <command> --help` for flags, defaults and limits.

<a id="catalog-rows-and-options"></a>

## Catalog and options

The catalog has 28 native environments. `rapier` adds nine; `rapier3d` adds Ant
and Humanoid, for 39 total. Six environments accept options. Recordings store each
variant's ID and resolved options, including defaults.
[Catalog](crates/gymnasium_envs/src/catalog.rs)

- CartPole, Acrobot, MountainCar and Lander default to continuous actions;
  `action=discrete` enables discrete controls. Acrobot's discrete and Lander's
  `dynamics=hidden` variants work without `rapier`. CartPole supports
  continuous `task=swingup`.
- Choose Maze tasks with `task=beacon|keys|recall` and GridWorld maps with
  `map=grid_world|frozen_lake|cliff_walking`. Parameters persist across resets.
- Browser tasks support random actions, editable heuristics, manual play and
  available trained policies. Policy edits stay local. Share setups up to
  24 KiB or export policy JSON up to 64 KiB.
- CartPole, PointMass, Flappy and others can keep state on WGPU or CubeCL CPU.
  Browser code reads results with `step_device_async`. Native `cubecl-cpu`
  downloads LLVM at build time.

## Workspace

| Package | Purpose |
| --- | --- |
| [gymnasium](crates/gymnasium) | Rust facade and feature flags |
| [gymnasium_core](crates/gymnasium_core) | Spaces, traits, vectors, wrappers, datasets, backends |
| [gymnasium_envs](crates/gymnasium_envs) | Native environments, rollouts |
| [gymnasium_cli](crates/gymnasium_cli) / [gymnasium_tui](crates/gymnasium_tui) | CLI, terminal viewer, widgets |
| [gymnasium_py](crates/gymnasium_py) / [gymnasium_sys](crates/gymnasium_sys/README.md) | Python package, registration bindings |

Features add upstream Gymnasium environments (`python`), NumPy tensors
(`numpy`), Burn tensor conversion (`burn`) or experimental Arrow IPC recordings
(`arrow`). [Feature definitions](crates/gymnasium/Cargo.toml)

## Known limits

- Reset before stepping. `terminated` ends a task; `truncated` marks a time
  limit. Most native tasks stay terminal until reset; reference tasks use their
  own rules. Native toy observations and seeded trajectories may differ from
  Gymnasium.
- PointMass has no terminal goal. Discrete CartPole uses explicit Euler;
  discrete Acrobot omits torque noise and `nips` mode. Native MuJoCo-style tasks
  use Rapier. Use the Python adapter for upstream Box2D, MuJoCo or Atari.
  [Physics tasks](crates/gymnasium_envs/src/physics/)
- Single native environments and optimized CPU batches clip finite continuous
  actions; `SyncVectorEnv` and batches that keep state on the device reject
  out-of-range ones.
  Rewards are `f32`; Rust discrete spaces have shape `[1]`. Tuple and Dict
  tensors must be homogeneous, text batches equal length; RGB uses the native
  scene renderer.
- Native Python objects stay on their creating thread. Conversions allow up to
  1,000,000 elements. Async CPU vectors use one thread per worker and require a
  native CPU target. Closing waits for workers and may block on a stalled
  provider.
- `watch` reads completed files. Dataset limits bound records and episodes.
  Files need an existing trusted parent without symlinks. Windows replacement
  is not crash-atomic; appends are non-transactional and take no interprocess
  lock.
  [Dataset API](crates/gymnasium_core/src/dataset/mod.rs)
- The Unix runner claims SIGHUP, SIGINT and SIGTERM until process exit, then
  restores the terminal and exits. Kitty, sixel and iTerm2 image output is disabled.

## Platform support

Releases publish an sdist and manylinux_2_28_x86_64 wheels for CPython 3.10
(`cp310-cp310`) and GIL-enabled CPython 3.11+ (`cp311-abi3`). CI tests CPython
3.10–3.14. It tests Rust, datasets and terminal sessions only on Linux.
Maintainers can run wheel checks manually on Windows x86_64, macOS x86_64 and
macOS arm64.
CubeCL CPU supports Linux x86_64/aarch64, macOS arm64 and Windows x86_64.

## License

[MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE). Contributions are
dual-licensed under the same terms unless explicitly stated otherwise.
