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

Importing `gymnasium_rs` registers names such as
`rs/ClassicControlCartPole-v0` with Gymnasium. `gymnasium.make` applies each
registered time limit. Use `gymnasium_rs.make` for variants with a different
registered time limit or reward threshold. It returns an unwrapped environment
by default. `gymnasium_rs.make_vec` creates synchronous batches by default.
[Python API](crates/gymnasium_py/python/gymnasium_rs/__init__.py)

## Rust and CLI

With Rust 1.95+, list environments and run ten CartPole steps.

```bash
cargo run --locked -p gymnasium_cli -- list
cargo run --locked -p gymnasium_cli -- rollout rs/classic_control/cart_pole --steps 10
```

Add a path dependency on `crates/gymnasium` with `envs`. After publication, use
`gymnasium = "0.1"`. See the [Rust examples](crates/gymnasium/examples/).

Use `params <id>` to list options and parameters. Set variants with
`--option NAME=VALUE` and parameters with `--param NAME=VALUE`.

```bash
cargo run --locked -p gymnasium_cli -- params rs/classic_control/cart_pole
cargo run --locked -p gymnasium_cli -- rollout rs/classic_control/cart_pole --option action=discrete
cargo run --locked -p gymnasium_cli -- rollout rs/classic_control/pendulum --param gravity=9.8
```

Enable CLI feature `dataset` to record JSONL, or `ratatui` for the terminal
viewer.

```bash
cargo run --locked -p gymnasium_cli --features dataset -- record rs/classic_control/cart_pole out.jsonl
cargo run --locked -p gymnasium_cli --features ratatui -- view rs/classic_control/cart_pole --interactive --count 4
```

Run `gymnasium <command> --help` for flags, defaults and limits.

## Catalog rows and options

The default catalog has 28 native environments. `rapier` adds nine.
`rapier3d` adds Ant and Humanoid, for 39 total. Six rows accept options.
Recordings store each variant's row ID and resolved options.
[Catalog](crates/gymnasium_envs/src/catalog.rs)

- CartPole, Acrobot, MountainCar and Lander default to continuous actions. Set
  `action=discrete` for discrete controls. Acrobot's discrete and Lander's
  `dynamics=hidden` variants work without `rapier`. CartPole also supports
  `task=swingup` with continuous actions.
- Choose Maze tasks with `task=beacon|keys|recall` and GridWorld maps with
  `map=grid_world|frozen_lake|cliff_walking`. Parameters persist across resets.
- The browser supports random actions, editable heuristics, manual play and
  trained policies where available. Policy edits stay local. Share setups up
  to 24 KiB or export policy JSON up to 64 KiB.
- Selected environments, including CartPole, PointMass and Flappy, can keep
  state on WGPU or CubeCL CPU. Browser code reads results with
  `step_device_async`. Native `cubecl-cpu` downloads LLVM at build time.

## Workspace

| Package | Purpose |
| --- | --- |
| [gymnasium](crates/gymnasium) | Rust facade and feature flags |
| [gymnasium_core](crates/gymnasium_core) | Spaces, traits, vectors, wrappers, datasets and backends |
| [gymnasium_envs](crates/gymnasium_envs) | Native environments and rollouts |
| [gymnasium_cli](crates/gymnasium_cli) / [gymnasium_tui](crates/gymnasium_tui) | Command-line tools, terminal viewer and widgets |
| [gymnasium_py](crates/gymnasium_py) / [gymnasium_sys](crates/gymnasium_sys/README.md) | Python package and registration bindings |

Features add upstream Gymnasium environments (`python`), NumPy tensors
(`numpy`), tensor conversion (`burn`) or experimental Arrow IPC recordings
(`arrow`). [Feature definitions](crates/gymnasium/Cargo.toml)

## Known limits

- Reset before stepping. `terminated` ends a task, and `truncated` marks a time
  limit. Most native tasks stay terminal until reset. Reference tasks follow
  their own terminal rules. Native toy observations and seeded trajectories
  can differ from Gymnasium.
- PointMass has no terminal goal. Discrete CartPole uses explicit Euler
  integration. Discrete Acrobot omits torque noise and `nips` mode. Native
  MuJoCo-style tasks use the Rapier solver. Use the Python adapter for upstream
  Box2D, MuJoCo or Atari. [Physics tasks](crates/gymnasium_envs/src/physics/)
- Native scalar environments and optimized host batches clip finite continuous
  actions. `SyncVectorEnv` and resident batches reject out-of-range actions.
  Rewards are `f32`. Rust discrete spaces have shape `[1]`. Tuple and Dict
  tensors must be homogeneous. Text batches must have equal lengths. RGB uses
  the native scene renderer.
- Native Python objects stay on the thread that created them. Each
  conversion allows up to 1,000,000 elements. Async host vectors use one thread per
  worker. Closing waits for workers and may block on a stalled provider. Async
  host vectors require a native CPU target.
- `watch` reads completed files. Dataset limits bound records and episodes.
  Files need an existing trusted parent without symlinks. The writer cannot
  guarantee crash-atomic replacement on Windows. Appends are non-transactional and take no
  interprocess lock.
  [Dataset API](crates/gymnasium_core/src/dataset/mod.rs)
- The Unix runner claims SIGHUP, SIGINT and SIGTERM for the process lifetime. They
  restore the terminal and end the process. Kitty, sixel and iTerm2 image output
  is disabled.

## Platform support

Releases publish an sdist and manylinux_2_28_x86_64 wheels for CPython 3.10
(`cp310-cp310`) and GIL-enabled CPython 3.11+ (`cp311-abi3`). CI tests CPython
3.10–3.14. It tests Rust, datasets and terminal sessions only on Linux. Maintainers
can run wheel checks manually on Windows x86_64, macOS x86_64 and macOS arm64.
CubeCL CPU supports Linux x86_64/aarch64, macOS arm64 and Windows x86_64.

## License

[MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE). Contributions are
dual-licensed under the same terms unless explicitly stated otherwise.
