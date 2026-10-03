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

#[cfg(all(test, feature = "ndarray"))]
mod factory_determinism_tests {
    use super::*;
    use crate::{GymnasiumError, RenderOutput, ResetReturn, StepReturn, env::EnvConfig};
    use ndarray::{Array, IxDyn};
    use std::{
        cell::{Cell, RefCell},
        rc::Rc,
    };

    type ArrayF32 = Array<f32, IxDyn>;

    fn array(value: f32) -> ArrayF32 {
        Array::from_shape_vec(IxDyn(&[1]), vec![value]).expect("valid test array")
    }

    #[derive(Clone, Copy)]
    struct Config;

    impl EnvConfig for Config {}

    #[derive(Clone, Copy, Default)]
    struct Behavior {
        divergent: bool,
        /// Added to every step observation and reward.
        noise: f32,
        terminate_at: Option<usize>,
        fail_reset: bool,
        fail_step: bool,
        fail_close: bool,
    }

    struct ProbeEnv {
        behavior: Behavior,
        action_space: crate::space::BoxSpace<f32>,
        observation_space: crate::space::BoxSpace<f32>,
        steps: usize,
        active: bool,
        closed: bool,
        closes: Option<(usize, Rc<RefCell<Vec<usize>>>)>,
    }

    impl ProbeEnv {
        fn new(divergent: bool) -> Result<Self> {
            Self::with_behavior(Behavior {
                divergent,
                ..Behavior::default()
            })
        }

        fn with_behavior(behavior: Behavior) -> Result<Self> {
            Ok(Self {
                behavior,
                action_space: crate::space::BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
                observation_space: crate::space::BoxSpace::new_identical_bounds(
                    vec![1],
                    -10.0,
                    10.0,
                )?,
                steps: 0,
                active: false,
                closed: false,
                closes: None,
            })
        }

        /// Record every close call of instance `id` in the shared per-instance counters.
        fn tracked(mut self, id: usize, closes: &Rc<RefCell<Vec<usize>>>) -> Self {
            let mut counts = closes.borrow_mut();
            if counts.len() <= id {
                counts.resize(id + 1, 0);
            }
            drop(counts);
            self.closes = Some((id, Rc::clone(closes)));
            self
        }
    }

    impl Env for ProbeEnv {
        type DType = f32;
        type TensorLike = ArrayF32;
        type ActionDType = f32;
        type ActionTensorLike = ArrayF32;
        type Config = Config;
        type ActionSpace = crate::space::BoxSpace<f32>;
        type ObservationSpace = crate::space::BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = crate::env::Info;

        fn action_space(&self) -> &Self::ActionSpace {
            &self.action_space
        }

        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.observation_space
        }

        fn new(_config: Self::Config) -> Result<Self> {
            Self::new(false)
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> Result<StepReturn<Self>> {
            if !self.active || self.closed {
                return Err(GymnasiumError::EnvLifecycleError(
                    "probe step requires an active episode".into(),
                ));
            }
            if self.behavior.fail_step {
                return Err(GymnasiumError::EnvLifecycleError(
                    "probe step refused".into(),
                ));
            }
            self.steps += 1;
            let terminated = self.behavior.terminate_at == Some(self.steps);
            if terminated {
                self.active = false;
            }
            Ok(StepReturn {
                observation: array(self.steps as f32 + self.behavior.noise),
                reward: if self.behavior.divergent && self.steps == 1 {
                    2.0
                } else {
                    1.0
                } + self.behavior.noise,
                terminated,
                truncated: false,
                info: crate::env::Info::new(),
            })
        }

        fn reset(&mut self) -> Result<ResetReturn<Self>> {
            self.reset_with(ResetOptions::new())
        }

        fn reset_with(&mut self, _options: ResetOptions) -> Result<ResetReturn<Self>> {
            if self.closed {
                return Err(GymnasiumError::EnvLifecycleError(
                    "probe reset after close".into(),
                ));
            }
            if self.behavior.fail_reset {
                return Err(GymnasiumError::EnvLifecycleError(
                    "probe reset refused".into(),
                ));
            }
            self.steps = 0;
            self.active = true;
            Ok(ResetReturn {
                observation: array(0.0),
                info: crate::env::Info::new(),
            })
        }

        fn render(&mut self) -> Result<RenderOutput> {
            if self.closed {
                return Err(GymnasiumError::EnvLifecycleError(
                    "probe render after close".into(),
                ));
            }
            Ok(RenderOutput::None)
        }

        fn close(&mut self) -> Result<()> {
            if let Some((id, closes)) = &self.closes {
                closes.borrow_mut()[*id] += 1;
            }
            self.active = false;
            self.closed = true;
            if self.behavior.fail_close {
                return Err(GymnasiumError::EnvLifecycleError(
                    "probe close refused".into(),
                ));
            }
            Ok(())
        }
    }

    /// Run the factory checker with instance 0 well behaved and later instances built from
    /// `probe`, returning the result and every instance's close count.
    fn run_probe(
        options: CheckOptions,
        probe: impl Fn(usize) -> Result<Behavior>,
    ) -> (Result<CheckReport>, Vec<usize>) {
        let closes = Rc::new(RefCell::new(Vec::new()));
        let calls = Cell::new(0);
        let result = check_env_with_factory(
            || {
                let id = calls.get();
                calls.set(id + 1);
                let behavior = if id == 0 {
                    Behavior::default()
                } else {
                    probe(id)?
                };
                Ok(ProbeEnv::with_behavior(behavior)?.tracked(id, &closes))
            },
            options,
        );
        let closes = closes.borrow().clone();
        (result, closes)
    }

    #[test]
    fn plain_check_never_probes_and_the_factory_checker_always_probes_two_fresh_instances() {
        // `check_env` only checks conformance, so a nondeterministic environment still passes.
        let mut env = ProbeEnv::new(true).unwrap();
        assert!(check_env(&mut env, CheckOptions::strict()).unwrap().is_ok());

        let calls = Cell::new(0);
        let report = check_env_with_factory(
            || {
                let id = calls.get();
                calls.set(id + 1);
                ProbeEnv::new(false)
            },
            CheckOptions::warning(),
        )
        .unwrap();
        assert!(report.is_ok(), "{report:?}");
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn factory_probe_tolerates_float_noise_within_gymnasium_tolerance() {
        let (result, _) = run_probe(CheckOptions::strict(), |id| {
            Ok(Behavior {
                noise: if id == 2 { 5e-6 } else { 0.0 },
                ..Behavior::default()
            })
        });
        assert!(result.unwrap().is_ok());

        let (result, _) = run_probe(CheckOptions::warning(), |id| {
            Ok(Behavior {
                noise: if id == 2 { 1e-3 } else { 0.0 },
                ..Behavior::default()
            })
        });
        let report = result.unwrap();
        assert_eq!(report.issues().len(), 1);
        assert_eq!(report.issues()[0].message, "step 0 observations differ");
    }

    #[test]
    fn probe_comparison_follows_numpy_allclose_for_floats_only() {
        assert!(probe_floats_close(1.0, 1.0 + 1e-5));
        assert!(probe_floats_close(1000.0, 1000.0 + 1e-2));
        assert!(!probe_floats_close(1.0, 1.0 + 1e-4));
        assert!(probe_floats_close(f64::INFINITY, f64::INFINITY));
        assert!(!probe_floats_close(f64::INFINITY, f64::NEG_INFINITY));
        assert!(!probe_floats_close(f64::INFINITY, 1e300));
        assert!(!probe_floats_close(f64::NAN, f64::NAN));

        assert!(probe_elements_equal(&1.0_f32, &1.000_005_f32));
        assert!(probe_elements_equal(&1.0_f64, &1.000_005_f64));
        assert!(!probe_elements_equal(&f32::NAN, &f32::NAN));
        // np.allclose would accept these integers; the probe keeps non-float dtypes exact.
        assert!(!probe_elements_equal(&100_000_i64, &100_001_i64));
        assert!(probe_elements_equal(&7_u8, &7_u8));
        assert!(!probe_elements_equal(&true, &false));

        assert!(probe_rewards_equal(1.0_f32, 1.000_005));
        assert!(!probe_rewards_equal(1.0_f64, 1.1));
        assert!(!probe_rewards_equal(f32::NAN, f32::NAN));

        let left = Array::from_shape_vec(IxDyn(&[2]), vec![1.0_f32, 2.0]).unwrap();
        let close = Array::from_shape_vec(IxDyn(&[2]), vec![1.000_005_f32, 2.0]).unwrap();
        let reshaped = Array::from_shape_vec(IxDyn(&[1, 2]), vec![1.0_f32, 2.0]).unwrap();
        assert_eq!(probe_tensors_equal(&left, &close), Ok(true));
        assert_eq!(probe_tensors_equal(&left, &reshaped), Ok(false));
    }

    #[test]
    fn factory_probe_closes_every_instance_exactly_once() {
        let (result, closes) = run_probe(CheckOptions::strict(), |_| Ok(Behavior::default()));
        assert!(result.unwrap().is_ok());
        assert_eq!(closes, [1, 1, 1]);
    }

    #[test]
    fn factory_probe_reports_first_differing_step_field() {
        let calls = Cell::new(0);
        let report = check_env_with_factory(
            || {
                let id = calls.get();
                calls.set(id + 1);
                ProbeEnv::new(id == 2)
            },
            CheckOptions::warning().with_seed(17),
        )
        .unwrap();
        assert_eq!(report.issues().len(), 1);
        assert_eq!(report.issues()[0].check, "determinism");
        assert_eq!(report.issues()[0].message, "step 0 rewards differ");
        assert_eq!(calls.get(), 3);

        let calls = Cell::new(0);
        let error = check_env_with_factory(
            || {
                let id = calls.get();
                calls.set(id + 1);
                ProbeEnv::new(id == 2)
            },
            CheckOptions::strict().with_seed(17),
        )
        .unwrap_err();
        assert!(matches!(error, GymnasiumError::EnvCheckError(_)));
        assert_eq!(
            error.to_string(),
            "Environment check failed: determinism: step 0 rewards differ"
        );
    }

    #[test]
    fn factory_probe_stops_after_the_episode_ends() {
        let ends_on_first_step = Behavior {
            terminate_at: Some(1),
            ..Behavior::default()
        };
        let (result, closes) = run_probe(CheckOptions::strict(), |_| Ok(ends_on_first_step));
        assert!(result.unwrap().is_ok());
        assert_eq!(closes, [1, 1, 1]);
    }

    #[test]
    fn factory_probe_reset_and_step_failures_are_issues() {
        let (result, closes) = run_probe(CheckOptions::warning(), |id| {
            Ok(Behavior {
                fail_reset: id == 2,
                ..Behavior::default()
            })
        });
        let report = result.unwrap();
        assert_eq!(report.issues().len(), 1);
        assert_eq!(report.issues()[0].check, "determinism");
        assert_eq!(
            report.issues()[0].message,
            "probe second instance reset failed: Environment lifecycle error: probe reset refused"
        );
        assert_eq!(closes, [1, 1, 1]);

        let (result, closes) = run_probe(CheckOptions::warning(), |id| {
            Ok(Behavior {
                fail_step: id == 1,
                ..Behavior::default()
            })
        });
        let report = result.unwrap();
        assert_eq!(report.issues().len(), 1);
        assert_eq!(
            report.issues()[0].message,
            "probe first instance step failed: Environment lifecycle error: probe step refused"
        );
        assert_eq!(closes, [1, 1, 1]);

        let (result, closes) = run_probe(CheckOptions::strict(), |id| {
            Ok(Behavior {
                fail_step: id == 2,
                ..Behavior::default()
            })
        });
        assert!(matches!(
            result.unwrap_err(),
            GymnasiumError::EnvCheckError(message)
                if message.starts_with("determinism: probe second instance step failed")
        ));
        assert_eq!(closes, [1, 1, 1]);
    }

    #[test]
    fn factory_probe_construction_failure_closes_the_constructed_instance() {
        let (result, closes) = run_probe(CheckOptions::warning(), |id| {
            if id == 2 {
                Err(GymnasiumError::ValueError(
                    "second probe unavailable".into(),
                ))
            } else {
                Ok(Behavior::default())
            }
        });
        let report = result.unwrap();
        assert_eq!(report.issues().len(), 1);
        assert_eq!(report.issues()[0].check, "determinism");
        assert!(
            report.issues()[0]
                .message
                .starts_with("probe factory failed for the second instance: "),
            "{report:?}"
        );
        assert_eq!(closes, [1, 1]);

        let (result, closes) = run_probe(CheckOptions::warning(), |_| {
            Err(GymnasiumError::ValueError("probe unavailable".into()))
        });
        let report = result.unwrap();
        assert_eq!(report.issues().len(), 1);
        assert!(
            report.issues()[0]
                .message
                .starts_with("probe factory failed for the first instance: ")
        );
        assert_eq!(closes, [1]);

        let error = check_env_with_factory(
            || -> Result<ProbeEnv> { Err(GymnasiumError::ValueError("no env".into())) },
            CheckOptions::warning(),
        )
        .unwrap_err();
        assert!(matches!(error, GymnasiumError::ValueError(_)));
    }

    #[test]
    fn factory_probe_reports_every_close_failure_after_the_probe_outcome() {
        let (result, closes) = run_probe(CheckOptions::warning(), |id| {
            Ok(Behavior {
                divergent: id == 2,
                fail_close: true,
                ..Behavior::default()
            })
        });
        let report = result.unwrap();
        let messages = report
            .issues()
            .iter()
            .map(|issue| (issue.check, issue.message.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(
            messages,
            [
                ("determinism", "step 0 rewards differ"),
                (
                    "determinism",
                    "probe close failed for the first instance: Environment lifecycle error: \
                     probe close refused"
                ),
                (
                    "determinism",
                    "probe close failed for the second instance: Environment lifecycle error: \
                     probe close refused"
                ),
            ]
        );
        assert_eq!(closes, [1, 1, 1]);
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

/// Check a fresh scalar environment for conformance, then two more for repeatable resets and a
/// short fixed-action trajectory.
///
/// Calling this function opts into the determinism probe, which [`check_env`] never runs. The
/// factory is called up to three times. The first instance receives the normal [`check_env`]
/// conformance check; failure to construct it is returned as an error, as there is nothing to
/// check, and a strict conformance failure returns before the probe runs. The probe resets the
/// other two instances with the checker seed and compares reset observations and infos, then steps
/// both with identical actions sampled from the seeded checker RNG for up to three steps, stopping
/// after the episode terminates or truncates. It reports the first differing field as a
/// `determinism` issue.
///
/// Observations and rewards are compared like Gymnasium's `data_equivalence`: `f32` and `f64`
/// values with `np.allclose`'s rule `|left - right| <= 1e-5 + 1e-5 * |right|`, equal infinities
/// matching and NaN never matching anything (`equal_nan=False`); observation shapes and every
/// other observation dtype must match exactly. Infos, terminations, and truncations compare
/// exactly.
///
/// Probe construction, reset, step, sampling, and tensor-copy failures are also `determinism`
/// issues rather than errors, so [`EnvCheckMode::Warn`] still returns the report. Close is
/// attempted exactly once on every constructed probe instance, including when the second
/// construction fails; each close failure is reported as its own `determinism` issue after the
/// probe outcome, matching how [`check_env`] reports close failures. Provider panics are not
/// contained.
pub fn check_env_with_factory<E, F>(mut factory: F, options: CheckOptions) -> Result<CheckReport>
where
    E: Env,
    E::DType: PartialEq,
    E::InfoType: PartialEq,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
    F: FnMut() -> Result<E>,
{
    let mut env = factory()?;
    let mut report = check_env(&mut env, options)?;
    run_determinism_probe(
        &mut report,
        factory,
        |left, right| probe_env_determinism(left, right, options.seed),
        E::close,
    );
    finish(report, options)
}

/// The issue category shared by every scalar and vector determinism-probe finding.
pub(super) const DETERMINISM_CHECK: &str = "determinism";

/// Construct two probe instances, run `probe` on them, and attempt `close` exactly once on every
/// instance that was constructed. A construction failure or the probe outcome is reported first,
/// then each close failure, all as [`DETERMINISM_CHECK`] issues; nothing is returned as an error.
pub(super) fn run_determinism_probe<T, F, P, C>(
    report: &mut CheckReport,
    mut factory: F,
    probe: P,
    mut close: C,
) where
    F: FnMut() -> Result<T>,
    P: FnOnce(&mut T, &mut T) -> std::result::Result<(), String>,
    C: FnMut(&mut T) -> Result<()>,
{
    let mut first = match factory() {
        Ok(instance) => instance,
        Err(err) => {
            report.push(
                DETERMINISM_CHECK,
                format!("probe factory failed for the first instance: {err}"),
            );
            return;
        }
    };
    match factory() {
        Ok(mut second) => {
            if let Err(message) = probe(&mut first, &mut second) {
                report.push(DETERMINISM_CHECK, message);
            }
            close_probe_instance(report, &mut close, &mut first, "first");
            close_probe_instance(report, &mut close, &mut second, "second");
        }
        Err(err) => {
            report.push(
                DETERMINISM_CHECK,
                format!("probe factory failed for the second instance: {err}"),
            );
            close_probe_instance(report, &mut close, &mut first, "first");
        }
    }
}

fn close_probe_instance<T, C>(
    report: &mut CheckReport,
    close: &mut C,
    instance: &mut T,
    label: &str,
) where
    C: FnMut(&mut T) -> Result<()>,
{
    if let Err(err) = close(instance) {
        report.push(
            DETERMINISM_CHECK,
            format!("probe close failed for the {label} instance: {err}"),
        );
    }
}

/// Map one failed probe operation to its report message.
pub(super) fn probe_failed(operation: &'static str) -> impl FnOnce(GymnasiumError) -> String {
    move |err| format!("probe {operation} failed: {err}")
}

/// Relative tolerance of Gymnasium's `data_equivalence`, which compares float arrays with
/// `np.allclose(data_1, data_2, rtol=1e-5, atol=1e-5)`.
const PROBE_RTOL: f64 = 1e-5;
/// Absolute tolerance of Gymnasium's `data_equivalence`; see [`PROBE_RTOL`].
const PROBE_ATOL: f64 = 1e-5;

/// `np.allclose`'s element rule with `equal_nan=False`: equal values (including equal infinities)
/// match, NaN never matches, and finite values match within the absolute tolerance plus the
/// relative tolerance of `right`.
fn probe_floats_close(left: f64, right: f64) -> bool {
    left == right
        || (left.is_finite()
            && right.is_finite()
            && (left - right).abs() <= PROBE_ATOL + PROBE_RTOL * right.abs())
}

/// Compare two observation elements: `f32` and `f64` with [`probe_floats_close`], every other
/// dtype exactly. `DType` is externally implementable, so only the primitive float dtypes are
/// identified, by the same `dyn Any` probing the Box space uses.
fn probe_elements_equal<D>(left: &D, right: &D) -> bool
where
    D: crate::backend::DType + PartialEq,
{
    use std::any::Any;

    fn as_float<D: 'static>(value: &D) -> Option<f64> {
        let value = value as &dyn Any;
        value
            .downcast_ref::<f32>()
            .map(|&value| f64::from(value))
            .or_else(|| value.downcast_ref::<f64>().copied())
    }

    match (as_float(left), as_float(right)) {
        (Some(left), Some(right)) => probe_floats_close(left, right),
        _ => left == right,
    }
}

/// Compare two rewards with [`probe_floats_close`].
pub(super) fn probe_rewards_equal<R: num_traits::Float>(left: R, right: R) -> bool {
    match (left.to_f64(), right.to_f64()) {
        (Some(left), Some(right)) => probe_floats_close(left, right),
        _ => left == right,
    }
}

/// Compare two tensors by shape and contents, floats within Gymnasium's tolerance (see
/// [`probe_elements_equal`]), reporting copy failures as probe messages.
pub(super) fn probe_tensors_equal<D, T>(left: &T, right: &T) -> std::result::Result<bool, String>
where
    D: crate::backend::DType + PartialEq,
    T: TensorLike<D>,
{
    if left.shape() != right.shape() {
        return Ok(false);
    }
    let left = left.to_vec().map_err(probe_failed("tensor copy"))?;
    let right = right.to_vec().map_err(probe_failed("tensor copy"))?;
    Ok(left.len() == right.len()
        && left
            .iter()
            .zip(&right)
            .all(|(left, right)| probe_elements_equal(left, right)))
}

/// Copy one sampled action so both probe instances receive identical, independently owned
/// inputs.
pub(super) fn probe_copy_action<D, T>(action: &T) -> std::result::Result<T, String>
where
    D: crate::backend::DType,
    T: TensorLike<D>,
{
    let shape = action.shape().into_owned();
    let data = action.to_vec().map_err(probe_failed("action copy"))?;
    T::from_shape_vec(&shape, data).map_err(probe_failed("action copy"))
}

/// The number of fixed-action steps both probe instances take after their seeded reset.
pub(super) const PROBE_STEPS: usize = 3;

fn probe_env_determinism<E>(
    left: &mut E,
    right: &mut E,
    seed: u64,
) -> std::result::Result<(), String>
where
    E: Env,
    E::DType: PartialEq,
    E::InfoType: PartialEq,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    let left_reset = left
        .reset_with(ResetOptions::new().with_seed(seed))
        .map_err(probe_failed("first instance reset"))?;
    let right_reset = right
        .reset_with(ResetOptions::new().with_seed(seed))
        .map_err(probe_failed("second instance reset"))?;
    if !probe_tensors_equal(&left_reset.observation, &right_reset.observation)? {
        return Err("reset observations differ".to_owned());
    }
    if left_reset.info != right_reset.info {
        return Err("reset infos differ".to_owned());
    }

    let mut rng = StdRng::seed_from_u64(seed);
    for step_index in 0..PROBE_STEPS {
        let action = left
            .action_space()
            .sample(&mut rng)
            .map_err(probe_failed("action sample"))?;
        let right_action = probe_copy_action(&action)?;
        let left_step = left
            .step(action)
            .map_err(probe_failed("first instance step"))?;
        let right_step = right
            .step(right_action)
            .map_err(probe_failed("second instance step"))?;
        let differ = |field: &str| Err(format!("step {step_index} {field} differ"));
        if !probe_tensors_equal(&left_step.observation, &right_step.observation)? {
            return differ("observations");
        }
        if !probe_rewards_equal(left_step.reward, right_step.reward) {
            return differ("rewards");
        }
        if left_step.terminated != right_step.terminated {
            return differ("terminations");
        }
        if left_step.truncated != right_step.truncated {
            return differ("truncations");
        }
        if left_step.info != right_step.info {
            return differ("infos");
        }
        // A finished episode refuses further steps until reset; the trajectory ends here.
        if left_step.terminated || left_step.truncated {
            break;
        }
    }
    Ok(())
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
