//! [`check_vector_env`]: the vector lifecycle and return-contract conformance checker.

use rand::{SeedableRng, rngs::StdRng};

use super::{VectorEnv, VectorResetOptions, validation};
use crate::env::checker::{finish, sample_checked_action};
use crate::env::{CheckOptions, CheckReport};
use crate::{Result, Space, space::SpaceSampleUniform};

/// Exercise vector lifecycle and complete reset/step return contracts with sampled actions.
///
/// The initial reset requests every worker and must acknowledge each one. A failed or invalid
/// reset skips normal stepping/rendering; a failed or invalid step skips normal rendering.
/// Samples rejected by the action space are never passed to the environment. Close is attempted
/// before strict-mode failure, and post-close rejection is probed only after successful close.
/// These destructive probes do not recover provider state or contain arbitrary provider panics.
pub fn check_vector_env<V>(env: &mut V, options: CheckOptions) -> Result<CheckReport>
where
    V: VectorEnv,
    V::BatchedActionSpace: SpaceSampleUniform<V::ActionDType, V::BatchedActionTensorLike>,
{
    use validation::VectorReturnValidationError;

    let mut report = CheckReport::default();
    let mut rng = StdRng::seed_from_u64(options.seed);

    if env.num_envs() == 0 {
        report.push("num_envs", "vector environment has zero workers");
    }

    if env.batched_action_space().shape().first() != Some(&env.num_envs()) {
        report.push(
            "batched_action_space",
            "batched action space does not start with num_envs",
        );
    }

    if env.batched_observation_space().shape().first() != Some(&env.num_envs()) {
        report.push(
            "batched_observation_space",
            "batched observation space does not start with num_envs",
        );
    }

    if let Ok(action) = sample_vector_action(env, &mut rng, &mut report, "sample_before_reset")
        && env.step(action).is_ok()
    {
        report.push(
            "step_before_reset",
            "step succeeded before vector reset; call reset before the first step",
        );
    }

    let reset_valid = match env.reset(VectorResetOptions::new()) {
        Ok(reset) => match reset.validate_with_diagnostics(env, env.batched_observation_space()) {
            Ok(()) => {
                let full_reset = reset.reset_mask.iter().all(|reset| *reset);
                if !full_reset {
                    report.push("reset_mask", "full reset did not acknowledge every worker");
                }
                full_reset
            }
            Err(error) => {
                let check = match &error {
                    VectorReturnValidationError::Lengths(_) => "reset_lengths",
                    VectorReturnValidationError::Observations(_) => "reset_observation_space",
                    VectorReturnValidationError::Contract(_) => "reset_contract",
                };
                report.push(
                    check,
                    format!("invalid reset return: {}", error.into_error()),
                );
                false
            }
        },
        Err(err) => {
            report.push("reset", format!("reset failed: {err}"));
            false
        }
    };

    let mut can_render = reset_valid;
    if reset_valid
        && let Ok(action) = sample_vector_action(env, &mut rng, &mut report, "sample_after_reset")
    {
        match env.step(action) {
            Ok(step) => {
                if let Err(error) =
                    step.validate_with_diagnostics(env, env.batched_observation_space())
                {
                    let check = match &error {
                        VectorReturnValidationError::Lengths(_) => "step_lengths",
                        VectorReturnValidationError::Observations(_) => "step_observation_space",
                        VectorReturnValidationError::Contract(_) => "step_contract",
                    };
                    report.push(
                        check,
                        format!("invalid step return: {}", error.into_error()),
                    );
                    can_render = false;
                }
            }
            Err(err) => {
                report.push("step_after_reset", format!("step failed: {err}"));
                can_render = false;
            }
        }
    }

    if can_render && let Err(err) = env.render() {
        report.push("render", format!("render failed: {err}"));
    }

    let close_action = sample_vector_action(env, &mut rng, &mut report, "sample_before_close");
    match env.close() {
        Err(err) => {
            report.push("close", format!("close failed: {err}"));
        }
        Ok(()) => {
            if env.reset(VectorResetOptions::new()).is_ok() {
                report.push("reset_after_close", "reset succeeded after close");
            }
            if env.render().is_ok() {
                report.push("render_after_close", "render succeeded after close");
            }
            if let Ok(action) = close_action
                && env.step(action).is_ok()
            {
                report.push("step_after_close", "step succeeded after close");
            }
        }
    }

    finish(report, options)
}

fn sample_vector_action<V>(
    env: &V,
    rng: &mut StdRng,
    report: &mut CheckReport,
    check: &'static str,
) -> Result<V::BatchedActionTensorLike>
where
    V: VectorEnv,
    V::BatchedActionSpace: SpaceSampleUniform<V::ActionDType, V::BatchedActionTensorLike>,
{
    sample_checked_action(
        env.batched_action_space(),
        "batched_action_space",
        rng,
        report,
        check,
    )
}
