# gymnasium_rs

Run reinforcement-learning environments in Rust or Python. **Version 0.1 is
pre-release.** Try 15 tasks in the [browser demo](https://andrejorsula.github.io/gymnasium_rs/).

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

`gymnasium_rs.make` returns an unwrapped environment by default. Importing the
package also registers names such as `rs/ClassicControlCartPole-v0` with
Gymnasium. Its `gymnasium.make` applies the registered time limit. Use the
direct constructor for variants with a different time limit or reward threshold.
For batches, use `gymnasium_rs.make_vec`. It runs synchronously by default.
[Python API](crates/gymnasium_py/python/gymnasium_rs/__init__.py)

## Rust and CLI

List the environments and run ten CartPole steps with Rust 1.95 or newer.

```bash
cargo run --locked -p gymnasium_cli -- list
cargo run --locked -p gymnasium_cli -- rollout rs/classic_control/cart_pole --steps 10
```

To use the library from another crate, add a path dependency on
`crates/gymnasium` with the `envs` feature. After publication, the base
dependency will be `gymnasium = "0.1"`. [Rust examples](crates/gymnasium/examples/)

| To | Use |
| --- | --- |
| List an environment's options and parameters | `gymnasium params <id>` |
| Choose a variant or set a parameter | `--option action=discrete` or `--param NAME=VALUE` |
| Record episodes to JSONL | `gymnasium record <id> out.jsonl` with `dataset` |
| View four environments in the terminal | `gymnasium view <id> --interactive --count 4` with `ratatui` |
| See flags, defaults and limits | `gymnasium <command> --help` |

## Catalog rows and options

The catalog lists 28 native environments by default. Enable `rapier` for nine
more, then `rapier3d` for Ant and Humanoid (39 total). Six rows have options.
Recordings identify each variant by its row ID and resolved options.
[Catalog](crates/gymnasium_envs/src/catalog.rs)

- CartPole, Acrobot, MountainCar and Lander default to continuous actions.
  Select `action=discrete` for discrete controls. Without `rapier`, Acrobot's
  discrete variant and Lander's `dynamics=hidden` variant still work.
  CartPole also accepts `task=swingup` with continuous actions.
- Select a Maze task with `task=beacon|keys|recall`, or a GridWorld map with
  `map=grid_world|frozen_lake|cliff_walking`. Parameters persist across resets.
- Browser controls include random actions, editable heuristics, manual play
  and trained policies where available. Policy edits apply locally. Share a
  setup up to 24 KiB or export policy JSON up to 64 KiB.
- Selected environments, including CartPole, PointMass and Flappy, can keep
  state on WGPU or CubeCL CPU. Browser code reads device results with
  `step_device_async`. Native `cubecl-cpu` downloads LLVM at build time.

## Workspace

| Package | Purpose |
| --- | --- |
| [gymnasium](crates/gymnasium) | Rust facade and feature flags |
| [gymnasium_core](crates/gymnasium_core) | Spaces, environments, vectors, wrappers, datasets and backends |
| [gymnasium_envs](crates/gymnasium_envs) | Native environments and rollouts |
| [gymnasium_cli](crates/gymnasium_cli) / [gymnasium_tui](crates/gymnasium_tui) | CLI, terminal viewer and widgets |
| [gymnasium_py](crates/gymnasium_py) / [gymnasium_sys](crates/gymnasium_sys/README.md) | Python package and generated registration bindings |

Enable `python` for upstream Gymnasium environments, `numpy` for NumPy-backed
tensors, `burn` for tensor conversion, or `arrow` for experimental Arrow IPC
recordings. [Feature definitions](crates/gymnasium/Cargo.toml)

## Known limits

- **Episodes.** Reset before stepping. `terminated` marks a task ending and
  `truncated` a time limit. Most native tasks stay in their terminal state
  until reset. Reference implementations follow their own post-terminal rules.
  Native toy observations and seeded trajectories can differ from Gymnasium's.
- **Reference tasks.** PointMass has no terminal goal. Discrete CartPole uses
  explicit Euler integration. Discrete Acrobot omits torque noise and `nips`
  mode. Native MuJoCo-style tasks use the Rapier solver. Use the Python
  adapter for upstream Box2D, MuJoCo or Atari. [Physics tasks](crates/gymnasium_envs/src/physics/)
- **Actions and observations.** Native scalar and optimized host batches clip
  finite continuous actions. `SyncVectorEnv` and resident batches reject
  out-of-range actions. Rewards use `f32`. Rust discrete spaces have shape
  `[1]`. Tuple and Dict tensors must be homogeneous, and Text batches must
  have equal lengths. RGB frames come from the native scene renderer.
- **Python and vectors.** Native Python objects stay on their creating thread.
  Each conversion allows up to 1,000,000 elements. Async host vectors use one
  thread per worker. Closing waits for workers and can block on a stalled
  provider. Async host vectors require a native CPU target.
- **Recordings.** `watch` reads completed files. Dataset limits bound records
  and episodes. Creating a file requires a trusted, existing parent directory
  without symlinks. Windows offers no crash-atomic replacement guarantee.
  Appends are non-transactional and take no interprocess lock.
  [Dataset API](crates/gymnasium_core/src/dataset/mod.rs)
- **Terminal.** The Unix runner claims SIGHUP, SIGINT and SIGTERM for the
  process lifetime. These signals restore the terminal and end the process.
  Kitty, sixel and iTerm2 image output is disabled.

## Platform support

Releases publish an sdist and manylinux_2_28_x86_64 wheels for CPython 3.10
(`cp310-cp310`) and GIL-enabled CPython 3.11+ (`cp311-abi3`). CI tests
CPython 3.10–3.14. Windows x86_64, macOS x86_64 and macOS arm64 wheel rows exist
but run only on manual opt-in. Rust/dataset/PTY evidence is Linux-only.
CubeCL CPU supports Linux x86_64 and aarch64, macOS arm64 and Windows x86_64.

## License

[MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE). Contributions are
dual-licensed under the same terms unless explicitly stated otherwise.
