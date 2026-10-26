//! The unrecorded random-action rollout and environment-check reports shared by the native and
//! Python providers.

use gymnasium::{CheckReport, Env, RenderMode};

use crate::CliResult;
use crate::formatting;
use crate::pacing::{self, Pacer};

/// Prints one environment-checker report.
///
/// The printed lines are a stable CLI surface. As in [`print_random_rollout`], `param_line` is
/// the native provider's resolved parameter overrides and prints after the ID only when present.
pub(crate) fn print_check_report(env_id: &str, param_line: Option<&str>, report: &CheckReport) {
    outln!("env_id: {}", formatting::escape_terminal_text(env_id));
    if let Some(line) = param_line {
        outln!("params: {}", formatting::escape_terminal_text(line));
    }
    outln!(
        "check: {}",
        if report.is_ok() { "ok" } else { "issues-found" }
    );
    outln!("issues: {}", report.issues().len());
    for issue in report.issues() {
        outln!(
            "issue: {}",
            formatting::escape_terminal_text(&issue.to_string())
        );
    }
}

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
    E::ActionSpace: gymnasium::space::SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    use gymnasium::space::SpaceSampleUniform;
    use rand::SeedableRng;

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let frame_interval = pacing::frame_interval(env.render_fps(), render_mode);
    let mut pacer = Pacer::new(frame_interval);

    let reset = env.reset()?;
    outln!("env_id: {}", formatting::escape_terminal_text(env_id));
    if let Some(line) = param_line {
        outln!("params: {}", formatting::escape_terminal_text(line));
    }
    outln!(
        "reset: {}",
        formatting::summarize_tensor::<E::DType, E::TensorLike>(&reset.observation)
    );
    formatting::render_text_if_available(env)?;
    pacer.pace();

    for step_index in 1..=steps {
        let action = env.action_space().sample(&mut rng)?;
        let step = env.step(action)?;
        outln!(
            "step={step_index} reward={} terminated={} truncated={} observation={}",
            step.reward,
            step.terminated,
            step.truncated,
            formatting::summarize_tensor::<E::DType, E::TensorLike>(&step.observation)
        );
        formatting::render_text_if_available(env)?;
        pacer.pace();

        if step.terminated || step.truncated {
            break;
        }
    }

    Ok(())
}
