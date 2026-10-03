use rand::{SeedableRng, rngs::StdRng};

use super::{Env, EnvParams, InfoValue, ParameterizedEnv, ResetOptions};
use crate::{
    GymnasiumError, Result, Space,
    backend::TensorLike,
    space::{SpaceSampleUniform, SpaceSemantics},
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
/// Samples rejected by the action space are reported without stepping. Close is attempted
/// before strict-mode failure; post-close rejection is probed only after successful close.
/// An invalid reset observation skips the normal step; an invalid step observation skips the
/// terminal-misuse step probe. Provider panics and arbitrary hidden state are not recovered.
pub fn check_env<E>(env: &mut E, options: CheckOptions) -> Result<CheckReport>
where
    E: Env,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    let mut report = CheckReport::default();
    let mut rng = StdRng::seed_from_u64(options.seed);

    if let Ok(action) = sample_action(env, &mut rng, &mut report, "sample_action_before_reset")
        && env.step(action).is_ok()
    {
        report.push(
            "step_before_reset",
            "step succeeded before reset; call reset before the first step",
        );
    }

    let reset_valid = match env.reset() {
        Ok(reset) => {
            if let Some(issue) = env.observation_space().check(&reset.observation).issue() {
                report.push(
                    "reset_observation_space",
                    format!("reset observation rejected by observation_space: {issue}"),
                );
                false
            } else {
                true
            }
        }
        Err(err) => {
            report.push("reset", format!("reset failed: {err}"));
            false
        }
    };

    if reset_valid {
        let step_action = sample_action(env, &mut rng, &mut report, "sample_action_after_reset");
        if let Ok(action) = step_action {
            match env.step(action) {
                Ok(step) => {
                    let observation_valid = if let Some(issue) =
                        env.observation_space().check(&step.observation).issue()
                    {
                        report.push(
                            "step_observation_space",
                            format!("step observation rejected by observation_space: {issue}"),
                        );
                        false
                    } else {
                        true
                    };

                    if observation_valid
                        && (step.terminated || step.truncated)
                        && let Ok(action_after_done) =
                            sample_action(env, &mut rng, &mut report, "sample_action_after_done")
                        && env.step(action_after_done).is_ok()
                    {
                        report.push(
                            "step_after_done",
                            "step succeeded after terminated/truncated episode; call reset \
                                     first",
                        );
                    }
                }
                Err(err) => report.push("step_after_reset", format!("step failed: {err}")),
            }
        }
    }

    let close_action = sample_action(env, &mut rng, &mut report, "sample_action_before_close");
    match env.close() {
        Err(err) => {
            report.push("close", format!("close failed: {err}"));
        }
        Ok(()) => {
            if env.reset().is_ok() {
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
    sample_checked_action(env.action_space(), "action_space", rng, report, check)
}

/// Sample one action from `space` and prove the space accepts it before it is passed to an
/// environment, reporting either failure under `check`. `space_label` names the space in the
/// report, so the scalar and vector checkers share one rule and one message shape.
pub(super) fn sample_checked_action<A, T, S>(
    space: &S,
    space_label: &str,
    rng: &mut StdRng,
    report: &mut CheckReport,
    check: &'static str,
) -> Result<T>
where
    A: crate::backend::DType,
    T: TensorLike<A>,
    S: SpaceSampleUniform<A, T>,
{
    let action = space.sample(rng).map_err(|err| {
        report.push(check, format!("{space_label}.sample failed: {err}"));
        err
    })?;

    if let Some(issue) = space.check(&action).issue() {
        report.push(
            check,
            format!("sampled action rejected by {space_label}: {issue}"),
        );
        return Err(GymnasiumError::SpaceError(issue.to_string()));
    }

    Ok(action)
}

/// Check an environment's conformance to the parameter contract.
///
/// This is a separate entry point rather than a pass inside [`check_env`] because [`check_env`]
/// is bounded on [`Env`] alone and cannot detect whether a given environment also implements
/// [`ParameterizedEnv`].
///
/// The pass performs representative checks of properties the parameter machinery
/// relies on and that a hand-written implementation can get wrong:
///
/// - the declared schema is well formed, and the defaults round-trip through the flat vector;
/// - the current values round-trip through the flat, map and text codecs;
/// - writing the environment's own current parameters back preserves their values;
/// - writing a `Static` field through the dynamic door is refused;
/// - invalid map/text values are refused, and the previous parameters survive;
/// - parameter writes preserve the published spaces and rendering frame rate.
///
/// The automatic probes never construct invalid typed parameters through
/// [`EnvParams::from_values`], whose input must already satisfy the schema. Use
/// [`check_parameterized_env_with_probes`] to exercise typed rejection with
/// invalid candidates that the caller can construct legitimately.
///
/// This pass does not step, reset or inspect hidden state. Use
/// [`check_params_reset_stability`] for observable reset-stream stability.
/// A faulty write may mutate the provider: restoration is attempted for changed
/// parameters, but hidden state cannot be rolled back by this checker.
pub fn check_parameterized_env<E>(env: &mut E, options: CheckOptions) -> Result<CheckReport>
where
    E: Env + ParameterizedEnv,
{
    check_parameterized_env_with_probes(env, options, &[])
}

/// Run the automatic parameter checks and test caller-supplied invalid typed candidates.
///
/// Each candidate must violate a schema domain/kind, a cross-field constraint,
/// or a Static-field constraint relative to the original parameters. A valid
/// candidate produces a `params_probe` issue and is not sent to the setter.
/// The caller owns candidate construction; this function never bypasses a
/// parameter type's construction invariants.
///
/// Rejected writes must preserve parameters. Changed parameters are restored
/// when possible; failed restoration stops further probes and remains in the
/// report alongside the original issue. Space/frame-rate changes are also
/// reported. Strict mode converts a nonempty report to an error.
pub fn check_parameterized_env_with_probes<E>(
    env: &mut E,
    options: CheckOptions,
    invalid_candidates: &[E::Params],
) -> Result<CheckReport>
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
    if let Err(error) = schema
        .check_values(&default_values)
        .and_then(|()| defaults.validate())
    {
        report.push(
            "params_defaults",
            format!("default parameters fail validation: {error}"),
        );
        return finish(report, options);
    }
    match E::Params::from_values_checked(&default_values) {
        Ok(round_tripped) if round_tripped.to_values() == default_values => {}
        Ok(_) => report.push(
            "params_defaults",
            "default parameters do not round-trip through from_values",
        ),
        Err(error) => report.push(
            "params_defaults",
            format!("default parameter round-trip failed: {error}"),
        ),
    }

    let current = env.params().clone();
    let current_values = current.to_values();
    if let Err(error) = schema
        .check_values(&current_values)
        .and_then(|()| current.validate())
    {
        report.push(
            "params_codec",
            format!("the environment's own parameters fail validation: {error}"),
        );
        return finish(report, options);
    }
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

    // Space clones may share mutable backing metadata. Keep owned witnesses.
    let snapshot = ParameterCheckSnapshot::<E> {
        original: &current,
        values: &current_values,
        action: (
            env.action_space().shape().to_vec(),
            env.action_space().semantics(),
        ),
        observation: (
            env.observation_space().shape().to_vec(),
            env.observation_space().semantics(),
        ),
        render_fps: env.render_fps(),
    };
    match env.set_params(current.clone()) {
        Err(error) => {
            report.push(
                "params_identity_write",
                format!("writing the current parameters back was refused: {error}"),
            );
        }
        Ok(()) => {
            if env.params().to_values() != current_values {
                report.push(
                    "params_identity_write",
                    "writing the current parameters back changed them",
                );
            }
        }
    }

    'probes: {
        if !snapshot.restore_changed_params(env, &mut report, None) {
            break 'probes;
        }
        for field in schema.fields() {
            if !field.mutability.is_dynamic() {
                let probe = std::collections::BTreeMap::from([(
                    field.name.to_owned(),
                    field.encode(field.default),
                )]);
                let result = env.set_params_map(&probe);
                if !check_parameter_rejection(
                    env,
                    result,
                    &snapshot,
                    &mut report,
                    "params_static_write",
                    format!(
                        "static parameter `{}` was accepted through the map door",
                        field.name
                    ),
                ) {
                    break 'probes;
                }
                let result =
                    env.set_params_text(&format!("{}={}", field.name, field.format(field.default)));
                if !check_parameter_rejection(
                    env,
                    result,
                    &snapshot,
                    &mut report,
                    "params_static_write",
                    format!(
                        "static parameter `{}` was accepted through the text door",
                        field.name
                    ),
                ) {
                    break 'probes;
                }
            }
            // Unlike high + 1, next_up is strictly outside even at huge bounds.
            // Infinity above f64::MAX is also invalid under the finite contract.
            let outside = field.domain.1.next_up();
            let probe = std::collections::BTreeMap::from([(
                field.name.to_owned(),
                InfoValue::F64(outside),
            )]);
            let result = env.set_params_map(&probe);
            if !check_parameter_rejection(
                env,
                result,
                &snapshot,
                &mut report,
                "params_domain",
                format!(
                    "parameter `{}` accepted invalid map value {outside}",
                    field.name
                ),
            ) {
                break 'probes;
            }
            let result = env.set_params_text(&format!("{}={outside}", field.name));
            if !check_parameter_rejection(
                env,
                result,
                &snapshot,
                &mut report,
                "params_domain",
                format!(
                    "parameter `{}` accepted invalid text value {outside}",
                    field.name
                ),
            ) {
                break 'probes;
            }
        }
        for (index, candidate) in invalid_candidates.iter().enumerate() {
            let values = candidate.to_values();
            let invalid = schema.check_values(&values).is_err()
                || candidate.validate().is_err()
                || schema
                    .fields()
                    .iter()
                    .zip(&values)
                    .zip(&current_values)
                    .any(|((field, value), original)| {
                        !field.mutability.is_dynamic() && value != original
                    });
            if !invalid {
                report.push(
                    "params_probe",
                    format!("typed probe {index} is valid; supply an invalid candidate"),
                );
                continue;
            }
            let result = env.set_params(candidate.clone());
            if !check_parameter_rejection(
                env,
                result,
                &snapshot,
                &mut report,
                "params_domain",
                format!("typed setter accepted invalid parameter probe {index}"),
            ) {
                break 'probes;
            }
        }
    }

    finish(report, options)
}

fn check_parameter_rejection<E: Env + ParameterizedEnv>(
    env: &mut E,
    result: Result<()>,
    snapshot: &ParameterCheckSnapshot<'_, E>,
    report: &mut CheckReport,
    check: &'static str,
    message: String,
) -> bool {
    if result.is_ok() {
        report.push(check, message);
    }
    snapshot.restore_changed_params(env, report, result.err())
}

struct ParameterCheckSnapshot<'a, E: Env + ParameterizedEnv> {
    original: &'a E::Params,
    values: &'a [f64],
    action: (Vec<usize>, SpaceSemantics<E::ActionDType>),
    observation: (Vec<usize>, SpaceSemantics<E::DType>),
    render_fps: Option<u32>,
}

impl<E: Env + ParameterizedEnv> ParameterCheckSnapshot<'_, E> {
    fn check_metadata(&self, env: &E, report: &mut CheckReport) {
        for (changed, check, message) in [
            (
                self.action.0 != env.action_space().shape()
                    || !env.action_space().matches_semantics(&self.action.1),
                "params_space_stability",
                "a parameter write changed the action space",
            ),
            (
                self.observation.0 != env.observation_space().shape()
                    || !env
                        .observation_space()
                        .matches_semantics(&self.observation.1),
                "params_space_stability",
                "a parameter write changed the observation space",
            ),
            (
                self.render_fps != env.render_fps(),
                "params_render_fps_stability",
                "a parameter write changed render_fps",
            ),
        ] {
            if changed
                && !report
                    .issues
                    .iter()
                    .any(|issue| issue.check == check && issue.message == message)
            {
                report.push(check, message);
            }
        }
    }

    fn restore_changed_params(
        &self,
        env: &mut E,
        report: &mut CheckReport,
        error: Option<GymnasiumError>,
    ) -> bool {
        self.check_metadata(env, report);
        if env.params().to_values() == self.values {
            return true;
        }
        report.push(
            "params_rejection",
            match error {
                Some(error) => format!("a rejected parameter write changed parameters: {error}"),
                None => "a parameter probe changed the environment's parameters".to_owned(),
            },
        );
        let restored = env.set_params(self.original.clone());
        self.check_metadata(env, report);
        if let Err(error) = restored {
            report.push(
                "params_restore",
                format!("restoring original parameters failed: {error}"),
            );
            return false;
        }
        if env.params().to_values() != self.values {
            report.push(
                "params_restore",
                "restoration succeeded without restoring the original parameters",
            );
            return false;
        }
        true
    }
}

/// Complete a report: strict mode turns any issue into an error, warning mode returns it.
pub(super) fn finish(report: CheckReport, options: CheckOptions) -> Result<CheckReport> {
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
/// The control run performs a seeded reset followed by an unseeded reset. Each
/// probe starts from the same seed, writes either the original parameters or a
/// perturbation followed by restoration, then observes the unseeded continuation.
/// Both seeded observations and continuations must match in shape and values.
/// No reseed occurs between a parameter write and its observed continuation.
///
/// This deliberately resets/advances the environment and leaves it at the last
/// observed reset. It tests observable reset behavior, not every hidden state
/// component or future random draw. Changed parameters are restored on error
/// when possible; a failed restoration is retained alongside the primary error.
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

    let original_values = original.to_values();
    let schema = E::Params::schema();
    schema.validate_schema()?;
    schema.check_values(&original_values)?;
    original.validate()?;
    schema.check_values(&perturbation.to_values())?;
    perturbation.validate()?;
    env.validate_params(&perturbation)?;

    let snapshot = |env: &mut E, options| {
        let observation = env.reset_with(options)?.observation;
        Ok::<_, GymnasiumError>((observation.shape().into_owned(), observation.to_vec()?))
    };
    let result = (|| {
        let baseline = snapshot(env, ResetOptions::new().with_seed(seed))?;
        let continuation = snapshot(env, ResetOptions::new())?;
        for identity_only in [true, false] {
            let seeded = snapshot(env, ResetOptions::new().with_seed(seed))?;
            if seeded != baseline {
                report.push(
                    "params_reset_stability",
                    "the seeded control reset is not repeatable",
                );
            }
            if !identity_only {
                env.set_params(perturbation.clone())?;
            }
            env.set_params(original.clone())?;
            if env.params().to_values() != original_values {
                report.push(
                    "params_reset_stability",
                    "a parameter write did not restore the original parameters",
                );
                return Ok(());
            }
            let observed = snapshot(env, ResetOptions::new())?;
            if observed != continuation {
                report.push("params_reset_stability", if identity_only {
                    "writing the current parameters changed the unseeded reset continuation"
                } else {
                    "changing parameters and restoring them changed the unseeded reset continuation"
                });
            }
        }
        Ok(())
    })();

    if env.params().to_values() == original_values {
        result?;
    } else {
        let cleanup = env.set_params(original).and_then(|()| {
            if env.params().to_values() == original_values {
                Ok(())
            } else {
                Err(GymnasiumError::ValueError(
                    "parameter restoration returned success without restoring original values"
                        .into(),
                ))
            }
        });
        match (result, cleanup) {
            (Err(primary), Err(cleanup)) => {
                return Err(GymnasiumError::PrimaryAndCleanupError {
                    primary: Box::new(primary),
                    cleanup: Box::new(cleanup),
                });
            }
            (Err(error), _) | (_, Err(error)) => return Err(error),
            (Ok(()), Ok(())) => {}
        }
    }

    finish(report, options)
}
