//! The unrecorded random-action rollout report shared by the native and Python providers.

use gymnasium::{Env, RenderMode, space::SpaceSampleUniform};

use crate::{
    CliResult,
    formatting::{escape_terminal_text, render_text_if_available, summarize_tensor},
    pacing::{Pacer, frame_interval},
};

/// Resets `env`, then takes up to `steps` uniformly sampled actions, printing one line per frame.
///
/// The printed lines are a stable CLI surface. `param_line` is the native provider's resolved
/// parameter overrides; it prints between the ID and reset lines only when present, so a run
/// without overrides prints the same report from either provider. Closing the environment stays
/// with the caller's cleanup guard.
pub(crate) fn print_random_rollout<E>(
    env: &mut E,
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: &RenderMode,
    param_line: Option<&str>,
) -> CliResult<()>
where
    E: Env<RewardType = f32>,
    E::DType: std::fmt::Debug,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    use rand::SeedableRng;

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let frame_interval = frame_interval(env.render_fps(), render_mode);
    let mut pacer = Pacer::new(frame_interval);

    let reset = env.reset()?;
    println!("env_id: {}", escape_terminal_text(env_id));
    if let Some(line) = param_line {
        println!("params: {}", escape_terminal_text(line));
    }
    println!(
        "reset: {}",
        summarize_tensor::<E::DType, E::TensorLike>(&reset.observation)
    );
    render_text_if_available(env)?;
    pacer.pace();

    for step_index in 1..=steps {
        let action = env.action_space().sample(&mut rng)?;
        let step = env.step(action)?;
        println!(
            "step={step_index} reward={} terminated={} truncated={} observation={}",
            step.reward,
            step.terminated,
            step.truncated,
            summarize_tensor::<E::DType, E::TensorLike>(&step.observation)
        );
        render_text_if_available(env)?;
        pacer.pace();

        if step.terminated || step.truncated {
            break;
        }
    }

    Ok(())
}
