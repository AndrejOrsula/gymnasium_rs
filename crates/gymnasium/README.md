# Gymnasium RS

Reinforcement-learning environments for Rust and Python.

## Rust

With Rust 1.95 or newer, enable `envs` on the `gymnasium` crate.

```toml
[dependencies]
gymnasium = { version = "0.1", features = ["envs"] }
```

```rust
use gymnasium::{Env, envs::classic_control::cart_pole::{CartPoleConfig, CartPoleEnv}};

fn main() -> gymnasium::GymnasiumResult<()> {
    let mut env = CartPoleEnv::new(CartPoleConfig::default())?;
    env.reset()?;
    env.step(CartPoleEnv::action(0)?)?;
    env.close()
}
```

## Python

The `gymnasium_rs` package builds from the
[repository](https://github.com/AndrejOrsula/gymnasium_rs) with `pip install .`.
It requires Python 3.10+, Gymnasium `>=1.4.0,<2.0`, and NumPy `>=2.0`, and
includes the native environments.

```python
import gymnasium_rs

env = gymnasium_rs.make("rs/classic_control/cart_pole", action="discrete", seed=42)
observation, info = env.reset()
observation, reward, terminated, truncated, info = env.step(0)
env.close()
```

Optional Rust features add physics environments, tensors, datasets, and other
backends.
