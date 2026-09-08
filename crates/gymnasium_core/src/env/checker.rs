use rand::{rngs::StdRng, SeedableRng};

use super::{Env, EnvParams, ParamKind, ParameterizedEnv, ResetOptions};
use crate::{
    backend::TensorLike,
    space::{SpaceCompatibility, SpaceSampleUniform},
    GymnasiumError, Result, Space,
};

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

/// Check an environment's conformance to the parameter contract.
///
/// This is a separate entry point rather than a pass inside [`check_env`] because [`check_env`]
/// is bounded on [`Env`] alone and cannot detect whether a given environment also implements
/// [`ParameterizedEnv`].
///
/// The pass verifies the properties the rest of the parameter machinery relies on and that a
/// hand-written implementation can plausibly get wrong:
///
/// - the declared schema is well formed, and the defaults round-trip through the flat vector;
/// - every codec agrees with the flat vector, so a map write and a text write cannot diverge;
/// - writing the environment's own current parameters back is accepted and changes nothing;
/// - writing a `Static` field through the dynamic door is refused;
/// - writing a value outside a field's domain is refused, and the previous parameters survive;
/// - `set_params` does not disturb the observation the environment last produced, which is what
///   makes a between-step retarget safe for a trajectory an outer loop is scoring.
///
/// The environment must be reset before this is called, because the last check compares
/// observations.
pub fn check_parameterized_env<E>(env: &mut E, options: CheckOptions) -> Result<CheckReport>
where
    E: Env + ParameterizedEnv,
{
    let mut report = CheckReport::default();
    let schema = E::Params::schema();

    if let Err(error) = schema.validate_schema() {
        report.push("params_schema", format!("schema is malformed: {error}"));
        // Every later check reads the schema, so stop here rather than cascade.
        return finish(report, options);
    }

    let defaults = E::Params::defaults();
    let default_values = defaults.to_values();
    if default_values.len() != schema.len() {
        report.push(
            "params_schema",
            format!(
                "defaults produce {} values but the schema declares {} fields",
                default_values.len(),
                schema.len()
            ),
        );
        return finish(report, options);
    }
    if default_values != schema.default_values() {
        report.push(
            "params_defaults",
            "EnvParams::defaults() disagrees with the per-field defaults declared in the schema",
        );
    }
    if !defaults.is_default() {
        report.push(
            "params_defaults",
            "EnvParams::defaults() does not report itself as default",
        );
    }

    let current = env.params().clone();
    let current_values = current.to_values();
    match E::Params::from_values_checked(&current_values) {
        Ok(round_tripped) => {
            if round_tripped.to_values() != current_values {
                report.push(
                    "params_codec",
                    "the flat f64 vector does not round-trip through from_values",
                );
            }
        }
        Err(error) => report.push(
            "params_codec",
            format!("the environment's own parameters fail validation: {error}"),
        ),
    }

    let mut via_map = defaults.clone();
    match via_map.apply_map(&current.to_map(), false) {
        Ok(()) => {
            if via_map.to_values() != current_values {
                report.push(
                    "params_codec",
                    "the map codec disagrees with the flat vector",
                );
            }
        }
        Err(error) => report.push(
            "params_codec",
            format!("the map codec rejects itself: {error}"),
        ),
    }

    let mut via_text = defaults.clone();
    match via_text.apply_text(&current.to_text(), false) {
        Ok(()) => {
            if via_text.to_values() != current_values {
                report.push(
                    "params_codec",
                    "the text codec disagrees with the flat vector",
                );
            }
        }
        Err(error) => report.push(
            "params_codec",
            format!("the text codec rejects itself: {error}"),
        ),
    }

    let action_space_before = env.action_space().clone();
    let observation_space_before = env.observation_space().clone();
    if let Err(error) = env.set_params(current.clone()) {
        report.push(
            "params_identity_write",
            format!("writing the current parameters back was refused: {error}"),
        );
    } else if env.params().to_values() != current_values {
        report.push(
            "params_identity_write",
            "writing the current parameters back changed them",
        );
    }

    for field in schema.fields() {
        let mut probe = std::collections::BTreeMap::new();
        probe.insert(field.name.to_string(), field.encode(field.default));
        if !field.mutability.is_dynamic() && env.set_params_map(&probe).is_ok() {
            report.push(
                "params_static_write",
                format!(
                    "static parameter `{}` was accepted through the dynamic write door",
                    field.name
                ),
            );
        }

        // A `Bool` field's typed representation cannot hold an out-of-domain value: a bool is
        // either true or false, so `from_values` necessarily rounds the probe back into the
        // domain and the door has nothing to reject. The map codec is the only door that can
        // refuse such a value, and it is exercised above.
        if matches!(field.kind, ParamKind::Bool) {
            continue;
        }

        // Probe the typed door, not the map door. The map codec validates before the value ever
        // reaches the environment, so a `set_params` that clamps instead of rejecting would hide
        // behind the codec until a caller built a `Params` value directly and got a level it
        // never asked for.
        let index = schema
            .index_of(field.name)
            .expect("field came from this schema");
        let outside = if field.domain.1.is_finite() {
            field.domain.1 + 1.0
        } else {
            field.domain.0 - 1.0
        };
        let mut values = current_values.clone();
        values[index] = outside;
        if let Ok(candidate) = E::Params::from_values(&values) {
            if env.set_params(candidate).is_ok() {
                report.push(
                    "params_domain",
                    format!(
                        "parameter `{}` accepted {outside}, which is outside its domain",
                        field.name
                    ),
                );
            }
        }
    }

    if env.params().to_values() != current_values {
        report.push(
            "params_rejection",
            "a rejected parameter write still changed the environment's parameters",
        );
    }

    // The defining property of a `Dynamic` field: writing one leaves the published spaces alone.
    // A space change would invalidate every batched buffer and every policy head already built
    // against this environment, which is why such a field must be `Static` instead.
    if matches!(
        action_space_before.compatibility(env.action_space()),
        SpaceCompatibility::Incompatible { .. }
    ) {
        report.push(
            "params_space_stability",
            "a parameter write changed the action space",
        );
    }
    if matches!(
        observation_space_before.compatibility(env.observation_space()),
        SpaceCompatibility::Incompatible { .. }
    ) {
        report.push(
            "params_space_stability",
            "a parameter write changed the observation space",
        );
    }

    finish(report, options)
}

fn finish(report: CheckReport, options: CheckOptions) -> Result<CheckReport> {
    if options.mode == EnvCheckMode::Strict && report.has_issues() {
        Err(GymnasiumError::EnvCheckError(report.summary()))
    } else {
        Ok(report)
    }
}

/// Check that parameter writes disturb neither the environment's random number generator nor its
/// reset behavior.
///
/// This is separate from [`check_parameterized_env`] because it needs to compare observations,
/// which requires the observation element type to be comparable; the core contract deliberately
/// does not demand that of every environment.
///
/// The property under test is the one an outer design loop depends on. Retargeting an
/// environment between episodes must change what the next episode *is*, never where the random
/// stream stands. If `set_params` drew from the environment's generator, two runs that differ
/// only in how often an adversary rewrote a parameter would diverge, and every seeded replay of a
/// recorded level would be unreproducible.
///
/// The check performs a seeded reset, writes the environment's own parameters back, performs the
/// same seeded reset, and requires an identical observation. It then writes a different value and
/// restores the original, and requires the same seeded reset to still match.
pub fn check_params_reset_stability<E>(
    env: &mut E,
    options: CheckOptions,
    perturbation: E::Params,
) -> Result<CheckReport>
where
    E: Env + ParameterizedEnv,
    E::DType: PartialEq,
{
    let mut report = CheckReport::default();
    let seed = options.seed;
    let original = env.params().clone();

    let baseline = env
        .reset_with(ResetOptions::new().with_seed(seed))?
        .observation
        .to_vec()?;

    env.set_params(original.clone())?;
    let after_identity = env
        .reset_with(ResetOptions::new().with_seed(seed))?
        .observation
        .to_vec()?;
    if after_identity != baseline {
        report.push(
            "params_reset_stability",
            "writing the current parameters back changed the seeded reset observation, so \
             set_params consumed randomness or mutated state",
        );
    }

    env.set_params(perturbation)?;
    env.set_params(original)?;
    let after_round_trip = env
        .reset_with(ResetOptions::new().with_seed(seed))?
        .observation
        .to_vec()?;
    if after_round_trip != baseline {
        report.push(
            "params_reset_stability",
            "changing a parameter and restoring it changed the seeded reset observation",
        );
    }

    finish(report, options)
}
