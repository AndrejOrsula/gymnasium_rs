# gymnasium_rs

![Twelve gymnasium_rs environments; CartPole, Acrobot, PointMass, Pusher and Taxi are driven by agents trained with Oniro, the others by scripted controllers](.github/assets/showcase.svg)

Native reinforcement-learning environments with a
[Gymnasium](https://gymnasium.farama.org) API, for Python, Rust, WebAssembly
and the terminal. [Try them in the browser.](https://andrejorsula.github.io/gymnasium_rs/)

Until version 0.1 is on PyPI and crates.io, install it from this repository.

## Python

```bash
pip install .  # needs Rust 1.95+
```

```python
import gymnasium_rs

env = gymnasium_rs.make("rs/classic_control/cart_pole", action="discrete")
observation, info = env.reset(seed=42)
for _ in range(500):
    _, _, theta, theta_dot = observation
    action = int(theta + 0.5 * theta_dot > 0)
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
env.close()
```

Importing `gymnasium_rs` also registers the default variant of every
available environment with Gymnasium, so code written for Gymnasium can use
them unchanged:

```python
import gymnasium as gym
import gymnasium_rs  # registers the rs/* environments

env = gym.make("rs/ClassicControlCartPole-v0")
```

`gymnasium_rs.make_vec(env_id, num_envs=16)` steps many copies in one call.

| Platform | Package |
| --- | --- |
| Linux x86_64 | Wheels for CPython 3.10 and 3.11+ (abi3) |
| Linux aarch64, macOS, Windows | Source build with Rust 1.95+ |

## Rust

```toml
[dependencies]
gymnasium = "0.1"
ndarray = "0.17"
```

Until 0.1 is on crates.io, replace the `gymnasium` line with
`gymnasium = { git = "https://github.com/AndrejOrsula/gymnasium_rs" }`.

An environment implements `Env`:

```rust
use gymnasium::space::DiscreteSpace;
use gymnasium::{Env, EnvConfig, GymnasiumResult, ResetReturn, StepReturn};
use ndarray::{ArrayD, arr1};

/// Action 1 moves one cell right; the episode ends at cell 3.
struct Corridor {
    cell: usize,
    actions: DiscreteSpace,
    cells: DiscreteSpace,
}

struct CorridorConfig;
impl EnvConfig for CorridorConfig {}

impl Env for Corridor {
    type DType = usize;
    type TensorLike = ArrayD<usize>;
    type ActionDType = usize;
    type ActionTensorLike = ArrayD<usize>;
    type Config = CorridorConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = DiscreteSpace;
    type RewardType = f32;
    type InfoType = ();

    fn new(_: CorridorConfig) -> GymnasiumResult<Self> {
        let (actions, cells) = (DiscreteSpace::new(2)?, DiscreteSpace::new(4)?);
        Ok(Self {
            cell: 0,
            actions,
            cells,
        })
    }

    fn action_space(&self) -> &DiscreteSpace {
        &self.actions
    }

    fn observation_space(&self) -> &DiscreteSpace {
        &self.cells
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.cell = 0;
        Ok(ResetReturn {
            observation: arr1(&[0]).into_dyn(),
            info: (),
        })
    }

    fn step(&mut self, action: ArrayD<usize>) -> GymnasiumResult<StepReturn<Self>> {
        self.cell = (self.cell + action[[0]]).min(3);
        Ok(StepReturn {
            observation: arr1(&[self.cell]).into_dyn(),
            reward: -1.0,
            terminated: self.cell == 3,
            truncated: false,
            info: (),
        })
    }
}

fn main() -> GymnasiumResult<()> {
    let mut env = Corridor::new(CorridorConfig)?;
    env.reset()?;
    while !env.step(arr1(&[1]).into_dyn())?.terminated {}
    Ok(())
}
```

The `envs` feature adds the built-in environments under `gymnasium::envs`;
`rapier` and `rapier3d` add the physics ones.

## WebAssembly

```toml
[lib]
crate-type = ["cdylib"]

[dependencies]
gymnasium = { version = "0.1", default-features = false, features = ["envs"] }
wasm-bindgen = "0.2"
```

```rust
use gymnasium::Env;
use gymnasium::envs::{CartPoleConfig, CartPoleEnv};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct CartPole(CartPoleEnv);

#[wasm_bindgen]
impl CartPole {
    #[wasm_bindgen(constructor)]
    pub fn new(seed: u32) -> Result<CartPole, JsError> {
        let mut env = CartPoleEnv::new(CartPoleConfig::default().with_seed(seed.into()))?;
        env.reset()?;
        Ok(Self(env))
    }

    /// Pushes left (0) or right (1); returns whether the pole fell.
    pub fn step(&mut self, action: usize) -> Result<bool, JsError> {
        Ok(self.0.step(CartPoleEnv::action(action)?)?.terminated)
    }
}
```

For a crate named `cart_pole`:

```bash
cargo build --release --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir pkg target/wasm32-unknown-unknown/release/cart_pole.wasm
```

```js
import init, { CartPole } from "./pkg/cart_pole.js";

await init();
const env = new CartPole(42);
let steps = 1;
while (!env.step(Math.random() < 0.5 ? 0 : 1)) steps++;
console.log(`the pole fell after ${steps} steps`);
```

## Environments

| Family | `rs/<family>/<name>` |
| --- | --- |
| `classic_control` | `acrobot`, `ball_beam`, `cart_pole`, `flappy`, `furuta_pendulum`, `mountain_car`, `pendulum`, `point_mass`, `quadrotor_2d` |
| `physics` | `lander`, `hopper`, `half_cheetah`, `walker2d`, `swimmer`, `reacher`, `pusher`, `ant`, `humanoid` |
| `control_suite` | `finger_spin` |
| `toy_text` | `blackjack`, `grid_world`, `taxi` |
| `maze` | `maze` |
| `board_games` | `block_tower`, `four_in_a_row`, `reversi` |
| `combinatorial` | `knapsack`, `tsp` |
| `arcade` | `air_hockey`, `paddle_ball`, `volleyball` |
| `swarm` | `flocking`, `shepherd`, `target_tracking` |
| `fields` | `cell_garden`, `echo_locate`, `fluid_herding`, `pattern_sculpting`, `wildfire` |

Without the `rapier` feature, which the Python wheels leave out, `acrobot`
needs `action="discrete"`, `lander` needs `dynamics="hidden"`, and the other
`physics` environments and `finger_spin` are unavailable. `ant` and `humanoid`
also need `rapier3d`.

## Command line

The `gymnasium` command lists environments and views them live in the
terminal:

```bash
cargo install --locked --path crates/gymnasium_cli --features ratatui,rapier
gymnasium list
gymnasium view rs/physics/half_cheetah --interactive --count 2 --pixels octant
```

![gymnasium view rs/physics/half_cheetah --interactive --count 2 --pixels octant](.github/assets/terminal.svg)
