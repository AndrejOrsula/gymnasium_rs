//! Drives a Python Gymnasium environment through the Rust [`PythonEnv`] adapter.
//!
//! Uses `Pendulum-v1` with [`RenderMode::None`] so the example runs against the plain
//! `gymnasium` install this repository documents and CI provisions, with no display. Both
//! choices are deliberate: a Box2D environment such as `LunarLanderContinuous-v3` needs the
//! `gymnasium[box2d]` extra (and `swig`) that the documented setup does not install, and
//! [`RenderMode::Human`] needs pygame plus a real display, so either would make this example
//! compile everywhere and run nowhere. Swap `env_id` for any environment your interpreter can
//! actually construct.

use gymnasium::{Env, GymnasiumResult, PythonEnv, PythonEnvConfig, RenderMode};

pub fn main() -> GymnasiumResult<()> {
    use gymnasium::space::SpaceSampleUniform;

    let mut env = PythonEnv::<f32>::new(PythonEnvConfig {
        env_id: "Pendulum-v1".to_string(),
        render_mode: RenderMode::None,
        seed: Some(0),
    })?;

    let mut rng = rand::make_rng::<rand::rngs::StdRng>();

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
