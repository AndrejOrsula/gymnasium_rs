//! Drives a Python Gymnasium environment through the Rust [`PythonEnv`] adapter.
//!
//! The example uses `Pendulum-v1` with [`RenderMode::None`], so it runs with the plain `gymnasium`
//! installation used by this repository and needs no display. `LunarLanderContinuous-v3` needs
//! the `gymnasium[box2d]` extra and `swig`. [`RenderMode::Human`] needs pygame and a real display.
//! Set `env_id` to another environment installed in the Python interpreter to try it.

use gymnasium::{Env, GymnasiumResult, PythonEnv, PythonEnvConfig, RenderMode};
use rand::rngs::StdRng;

/// Runs 1,000 seeded Pendulum-v1 steps through the Python environment adapter.
///
/// # Errors
///
/// Returns the error from creating the environment, resetting it, sampling an action or
/// stepping it.
pub fn main() -> GymnasiumResult<()> {
    use gymnasium::space::SpaceSampleUniform;

    let mut env = PythonEnv::<f32>::new(PythonEnvConfig {
        env_id: "Pendulum-v1".to_string(),
        render_mode: RenderMode::None,
        seed: Some(0),
    })?;

    let mut rng = rand::make_rng::<StdRng>();

    let _reset_return = env.reset()?;
    let mut episodes = 0_usize;
    let mut steps = 0_usize;
    let mut return_sum = 0.0_f64;

    for _ in 0..1000 {
        let action = env.action_space().sample(&mut rng)?;
        let step_return = env.step(action)?;
        steps += 1;
        return_sum += f64::from(step_return.reward);
        if step_return.terminated || step_return.truncated {
            episodes += 1;
            let _reset_return = env.reset()?;
        }
    }
    env.close()?;

    println!("Pendulum-v1 via PythonEnv: {steps} steps, {episodes} episodes completed");
    println!("mean reward per step: {:.4}", return_sum / steps as f64);

    Ok(())
}
