use rand::{rngs::StdRng, SeedableRng};

use super::Env;
use crate::{space::SpaceSampleUniform, GymnasiumError, Result, Space};

/// Controls whether [`check_env`] only reports issues or fails on the first completed report.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EnvCheckMode {
    /// Return a report containing all detected issues.
    #[default]
    Warn,
    /// Return [`GymnasiumError::EnvCheckError`] if any issue is detected.
    Strict,
}

/// Options for [`check_env`] and [`check_vector_env`](super::check_vector_env).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CheckOptions {
    pub mode: EnvCheckMode,
    pub seed: u64,
}

impl CheckOptions {
    #[must_use]
    pub const fn warning() -> Self {
        Self {
            mode: EnvCheckMode::Warn,
            seed: 0,
        }
    }

    #[must_use]
    pub const fn strict() -> Self {
        Self {
            mode: EnvCheckMode::Strict,
            seed: 0,
        }
    }

    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

impl Default for CheckOptions {
    fn default() -> Self {
        Self::warning()
    }
}

/// One issue found by [`check_env`] or [`check_vector_env`](super::check_vector_env).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckIssue {
    pub check: &'static str,
    pub message: String,
}

impl CheckIssue {
    fn new(check: &'static str, message: impl Into<String>) -> Self {
        Self {
            check,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for CheckIssue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.check, self.message)
    }
}

/// Report returned by [`check_env`] or [`check_vector_env`](super::check_vector_env) in warning
/// mode or after a clean strict check.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CheckReport {
    issues: Vec<CheckIssue>,
}

impl CheckReport {
    #[must_use]
    pub fn issues(&self) -> &[CheckIssue] {
        &self.issues
    }

    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.issues.is_empty()
    }

    #[must_use]
    pub fn has_issues(&self) -> bool {
        !self.is_ok()
    }

    pub(super) fn push(&mut self, check: &'static str, message: impl Into<String>) {
        self.issues.push(CheckIssue::new(check, message));
    }

    pub(super) fn summary(&self) -> String {
        match self.issues.as_slice() {
            [] => "no issues".to_string(),
            [issue] => issue.to_string(),
            [first, rest @ ..] => format!("{}; {} additional issue(s)", first, rest.len()),
        }
    }
}

/// Exercise the scalar environment contract with deterministic sampled actions.
///
/// This checker intentionally probes lifecycle misuse. Raw environments that do not enforce
/// reset-before-step, terminal-step reset, or use-after-close rules should either fail in strict
/// mode or be wrapped in [`crate::CheckedEnv`].
pub fn check_env<E>(env: &mut E, options: CheckOptions) -> Result<CheckReport>
where
    E: Env,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    let mut report = CheckReport::default();
    let mut rng = StdRng::seed_from_u64(options.seed);

    if let Ok(action) = sample_action(env, &mut rng, &mut report, "sample_action_before_reset") {
        if env.step(action).is_ok() {
            report.push(
                "step_before_reset",
                "step succeeded before reset; call reset before the first step",
            );
        }
    }

    let reset_succeeded = match env.reset() {
        Ok(reset) => {
            if let Some(issue) = env.observation_space().check(&reset.observation).issue() {
                report.push(
                    "reset_observation_space",
                    format!("reset observation rejected by observation_space: {issue}"),
                );
            }
            true
        }
        Err(err) => {
            report.push("reset", format!("reset failed: {err}"));
            false
        }
    };

    if reset_succeeded {
        let step_action = sample_action(env, &mut rng, &mut report, "sample_action_after_reset");
        if let Ok(action) = step_action {
            match env.step(action) {
                Ok(step) => {
                    if let Some(issue) = env.observation_space().check(&step.observation).issue() {
                        report.push(
                            "step_observation_space",
                            format!("step observation rejected by observation_space: {issue}"),
                        );
                    }

                    if step.terminated || step.truncated {
                        if let Ok(action_after_done) =
                            sample_action(env, &mut rng, &mut report, "sample_action_after_done")
                        {
                            if env.step(action_after_done).is_ok() {
                                report.push(
                                    "step_after_done",
                                    "step succeeded after terminated/truncated episode; call reset \
                                     first",
                                );
                            }
                        }
                    }
                }
                Err(err) => report.push("step_after_reset", format!("step failed: {err}")),
            }
        }
    }

    let close_action = sample_action(env, &mut rng, &mut report, "sample_action_before_close");
    if let Err(err) = env.close() {
        report.push("close", format!("close failed: {err}"));
    } else {
        if env.reset().is_ok() {
            report.push("reset_after_close", "reset succeeded after close");
        }

        if env.render().is_ok() {
            report.push("render_after_close", "render succeeded after close");
        }

        if let Ok(action) = close_action {
            if env.step(action).is_ok() {
                report.push("step_after_close", "step succeeded after close");
            }
        }
    }

    if options.mode == EnvCheckMode::Strict && report.has_issues() {
        Err(GymnasiumError::EnvCheckError(report.summary()))
    } else {
        Ok(report)
    }
}

fn sample_action<E>(
    env: &E,
    rng: &mut StdRng,
    report: &mut CheckReport,
    check: &'static str,
) -> Result<E::ActionTensorLike>
where
    E: Env,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    let action = env.action_space().sample(rng).map_err(|err| {
        report.push(check, format!("action_space.sample failed: {err}"));
        err
    })?;

    if let Some(issue) = env.action_space().check(&action).issue() {
        report.push(
            check,
            format!("sampled action rejected by action_space: {issue}"),
        );
    }

    Ok(action)
}
