use std::collections::BTreeMap;
use std::{fmt, result};

use num_traits::Float;
use rand::rngs::StdRng;

use super::{Env, EnvParams, InfoValue, ParameterizedEnv, ResetOptions};
use crate::backend::{DType, TensorLike};
use crate::space::{SpaceSampleUniform, SpaceSemantics};
use crate::{GymnasiumError, Result, Space};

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
    /// Determines whether detected issues are returned or raised as an error.
    pub mode: EnvCheckMode,
    /// Seed used for repeatable environment probes.
    pub seed: u64,
}

impl CheckOptions {
    /// Check the environment and return any issues in the report.
    #[must_use]
    pub const fn warning() -> Self {
        Self {
            mode: EnvCheckMode::Warn,
            seed: 0,
        }
    }

    /// Fail the check when the completed report contains issues.
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            mode: EnvCheckMode::Strict,
            seed: 0,
        }
    }

    /// Set the seed used by environment probes.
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
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    use ndarray::{Array, IxDyn};

    use super::*;
    use crate::env::{EnvConfig, Info};
    use crate::space::BoxSpace;
    use crate::{RenderOutput, ResetReturn, StepReturn};

    type ArrayF32 = Array<f32, IxDyn>;

    fn array(value: f32) -> ArrayF32 {
        Array::from_shape_vec(IxDyn(&[1]), vec![value]).expect("valid test array")
    }

    #[derive(Clone, Copy)]
    struct Config;

    impl EnvConfig for Config {}

    /// How a probe environment's reset uses a requested seed.
    #[derive(Clone, Copy, Default)]
    enum Reseed {
        /// Reseed the RNG that every reset observation is drawn from.
        #[default]
        Honored,
        /// Ignore the seed: the RNG is seeded once at construction.
        Ignored,
        /// Derive the seeded observation from the seed without reseeding the RNG that unseeded
        /// resets continue.
        FirstObservationOnly,
    }

    #[derive(Clone, Copy, Default)]
    struct Behavior {
        divergent: bool,
        /// Added to every step observation and reward.
        noise: f32,
        terminate_at: Option<usize>,
        fail_reset: bool,
        /// Refuse every reset after this many.
        fail_reset_after: Option<usize>,
        /// Return an observation outside the observation space from unseeded resets.
        unseeded_out_of_space: bool,
        reseed: Reseed,
        fail_step: bool,
        fail_close: bool,
    }

    struct ProbeEnv {
        behavior: Behavior,
        action_space: BoxSpace<f32>,
        observation_space: BoxSpace<f32>,
        steps: usize,
        active: bool,
        closed: bool,
        closes: Option<(usize, Rc<RefCell<Vec<usize>>>)>,
        /// Reset RNG state; every instance is constructed with the same seed.
        rng: u64,
        resets: usize,
    }

    /// Advance a linear congruential `state` and map it into `[0, 1)`.
    fn draw(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 40) as f32 / 16_777_216.0
    }

    impl ProbeEnv {
        fn try_new(divergent: bool) -> Result<Self> {
            Self::try_new_with_behavior(Behavior {
                divergent,
                ..Behavior::default()
            })
        }

        fn try_new_with_behavior(behavior: Behavior) -> Result<Self> {
            Ok(Self {
                behavior,
                action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
                observation_space: BoxSpace::new_identical_bounds(vec![1], -10.0, 10.0)?,
                steps: 0,
                active: false,
                closed: false,
                closes: None,
                rng: 0,
                resets: 0,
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
        type ActionSpace = BoxSpace<f32>;
        type ObservationSpace = BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = Info;

        fn action_space(&self) -> &Self::ActionSpace {
            &self.action_space
        }

        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.observation_space
        }

        fn new(_config: Self::Config) -> Result<Self> {
            Self::try_new(false)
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
                info: Info::new(),
            })
        }

        fn reset(&mut self) -> Result<ResetReturn<Self>> {
            self.reset_with(ResetOptions::new())
        }

        fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<Self>> {
            if self.closed {
                return Err(GymnasiumError::EnvLifecycleError(
                    "probe reset after close".into(),
                ));
            }
            self.resets += 1;
            if self.behavior.fail_reset
                || self
                    .behavior
                    .fail_reset_after
                    .is_some_and(|limit| self.resets > limit)
            {
                return Err(GymnasiumError::EnvLifecycleError(
                    "probe reset refused".into(),
                ));
            }
            let observation = match (options.seed(), self.behavior.reseed) {
                (Some(seed), Reseed::Honored) => {
                    self.rng = seed;
                    draw(&mut self.rng)
                }
                (Some(seed), Reseed::FirstObservationOnly) => draw(&mut { seed }),
                (None, _) if self.behavior.unseeded_out_of_space => 100.0,
                (Some(_), Reseed::Ignored) | (None, _) => draw(&mut self.rng),
            };
            self.steps = 0;
            self.active = true;
            Ok(ResetReturn {
                observation: array(observation),
                info: Info::new(),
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
                Ok(ProbeEnv::try_new_with_behavior(behavior)?.tracked(id, &closes))
            },
            options,
        );
        let closes = closes.borrow().clone();
        (result, closes)
    }

    #[test]
    fn plain_check_never_probes_and_the_factory_checker_always_probes_two_fresh_instances() {
        // `check_env` only checks conformance, so a nondeterministic environment still passes.
        let mut env = ProbeEnv::try_new(true).expect("valid probe environment constructs");
        assert!(
            check_env(&mut env, CheckOptions::strict())
                .expect("strict check accepts a conforming probe")
                .is_ok()
        );

        let calls = Cell::new(0);
        let report = check_env_with_factory(
            || {
                let id = calls.get();
                calls.set(id + 1);
                ProbeEnv::try_new(false)
            },
            CheckOptions::warning(),
        )
        .expect("factory checker returns its report");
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
        assert!(
            result
                .expect("strict probe succeeds without issues")
                .is_ok()
        );

        let (result, _) = run_probe(CheckOptions::warning(), |id| {
            Ok(Behavior {
                noise: if id == 2 { 1e-3 } else { 0.0 },
                ..Behavior::default()
            })
        });
        let report = result.expect("warning-mode probe returns its report");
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

        let left = Array::from_shape_vec(IxDyn(&[2]), vec![1.0_f32, 2.0])
            .expect("test values fit the probe tensor shape");
        let close = Array::from_shape_vec(IxDyn(&[2]), vec![1.000_005_f32, 2.0])
            .expect("test values fit the probe tensor shape");
        let reshaped = Array::from_shape_vec(IxDyn(&[1, 2]), vec![1.0_f32, 2.0])
            .expect("test values fit the probe tensor shape");
        assert_eq!(probe_tensors_equal(&left, &close), Ok(true));
        assert_eq!(probe_tensors_equal(&left, &reshaped), Ok(false));
    }

    #[test]
    fn factory_probe_closes_every_instance_exactly_once() {
        let (result, closes) = run_probe(CheckOptions::strict(), |_| Ok(Behavior::default()));
        assert!(
            result
                .expect("strict probe succeeds without issues")
                .is_ok()
        );
        assert_eq!(closes, [1, 1, 1]);
    }

    #[test]
    fn factory_probe_reports_first_differing_step_field() {
        let calls = Cell::new(0);
        let report = check_env_with_factory(
            || {
                let id = calls.get();
                calls.set(id + 1);
                ProbeEnv::try_new(id == 2)
            },
            CheckOptions::warning().with_seed(17),
        )
        .expect("factory checker returns its report");
        assert_eq!(report.issues().len(), 1);
        assert_eq!(report.issues()[0].check, "determinism");
        assert_eq!(report.issues()[0].message, "step 0 rewards differ");
        assert_eq!(calls.get(), 3);

        let calls = Cell::new(0);
        let error = check_env_with_factory(
            || {
                let id = calls.get();
                calls.set(id + 1);
                ProbeEnv::try_new(id == 2)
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
        assert!(
            result
                .expect("strict-mode probe succeeds without issues")
                .is_ok()
        );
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
        let report = result.expect("warning-mode probe returns its report");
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
        let report = result.expect("warning-mode probe returns its report");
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
        let report = result.expect("warning-mode probe returns its report");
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
        let report = result.expect("warning-mode probe returns its report");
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
        let report = result.expect("warning-mode probe returns its report");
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

    fn reseeding(reseed: Reseed) -> Behavior {
        Behavior {
            reseed,
            ..Behavior::default()
        }
    }

    #[test]
    fn plain_check_never_reseeds_and_a_reseeding_env_passes_the_factory_probe() {
        for reseed in [Reseed::Ignored, Reseed::FirstObservationOnly] {
            let mut env = ProbeEnv::try_new_with_behavior(reseeding(reseed))
                .expect("valid reseed probe environment constructs");
            assert!(
                check_env(&mut env, CheckOptions::strict())
                    .expect("strict check accepts a conforming reseed probe")
                    .is_ok()
            );
        }

        for seed in [0, 17, u64::MAX] {
            let (result, closes) = run_probe(CheckOptions::strict().with_seed(seed), |_| {
                Ok(Behavior::default())
            });
            assert!(result.expect("strict seeded probe succeeds").is_ok());
            assert_eq!(closes, [1, 1, 1]);
        }
    }

    #[test]
    fn reseed_probe_reports_a_seed_ignored_after_construction() {
        // Both fresh probe instances draw the same construction stream, so only reseeding one
        // instance exposes the ignored seed.
        let (result, closes) = run_probe(CheckOptions::warning().with_seed(17), |_| {
            Ok(reseeding(Reseed::Ignored))
        });
        let report = result.expect("warning-mode probe returns its report");
        assert_eq!(report.issues().len(), 1, "{report:?}");
        assert_eq!(report.issues()[0].check, "determinism_reseed");
        assert_eq!(
            report.issues()[0].message,
            "resetting the same instance twice with seed 17 returned different observations"
        );
        assert_eq!(closes, [1, 1, 1]);

        let (result, closes) = run_probe(CheckOptions::strict().with_seed(17), |_| {
            Ok(reseeding(Reseed::Ignored))
        });
        assert_eq!(
            result.unwrap_err().to_string(),
            "Environment check failed: determinism_reseed: resetting the same instance twice with \
             seed 17 returned different observations"
        );
        assert_eq!(closes, [1, 1, 1]);
    }

    #[test]
    fn reseed_probe_reports_an_unseeded_stream_the_seed_does_not_restore() {
        let (result, closes) = run_probe(CheckOptions::warning().with_seed(17), |_| {
            Ok(reseeding(Reseed::FirstObservationOnly))
        });
        let report = result.expect("warning-mode probe returns its report");
        assert_eq!(report.issues().len(), 1, "{report:?}");
        assert_eq!(report.issues()[0].check, "determinism_reseed");
        assert_eq!(
            report.issues()[0].message,
            "unseeded resets after resetting the same instance with seed 17 returned different \
             observations"
        );
        assert_eq!(closes, [1, 1, 1]);
    }

    #[test]
    fn reseed_probe_reset_failures_and_invalid_observations_are_issues() {
        // The first probe instance's trajectory reset succeeds; its second reseed reset fails.
        let (result, closes) = run_probe(CheckOptions::warning(), |id| {
            Ok(Behavior {
                fail_reset_after: (id == 1).then_some(2),
                ..Behavior::default()
            })
        });
        let report = result.expect("warning-mode probe returns its report");
        assert_eq!(report.issues().len(), 1, "{report:?}");
        assert_eq!(report.issues()[0].check, "determinism_reseed");
        assert_eq!(
            report.issues()[0].message,
            "probe first unseeded reset failed: Environment lifecycle error: probe reset refused"
        );
        assert_eq!(closes, [1, 1, 1]);

        // Only the first probe instance is reseeded.
        let (result, closes) = run_probe(CheckOptions::strict(), |id| {
            Ok(Behavior {
                fail_reset_after: (id == 2).then_some(1),
                ..Behavior::default()
            })
        });
        assert!(
            result
                .expect("strict probe succeeds without issues")
                .is_ok()
        );
        assert_eq!(closes, [1, 1, 1]);

        let (result, closes) = run_probe(CheckOptions::warning(), |_| {
            Ok(Behavior {
                unseeded_out_of_space: true,
                ..Behavior::default()
            })
        });
        let report = result.expect("warning-mode probe returns its report");
        assert_eq!(report.issues().len(), 1, "{report:?}");
        assert_eq!(report.issues()[0].check, "determinism_reseed");
        assert!(
            report.issues()[0].message.starts_with(
                "probe first unseeded reset observation rejected by observation_space: "
            ),
            "{report:?}"
        );
        assert_eq!(closes, [1, 1, 1]);
    }

    #[test]
    fn reseed_probe_runs_only_after_the_cross_instance_probe_passes() {
        let (result, closes) = run_probe(CheckOptions::warning(), |id| {
            Ok(Behavior {
                divergent: id == 2,
                ..reseeding(Reseed::Ignored)
            })
        });
        let report = result.expect("warning-mode probe returns its report");
        assert_eq!(report.issues().len(), 1, "{report:?}");
        assert_eq!(report.issues()[0].check, "determinism");
        assert_eq!(report.issues()[0].message, "step 0 rewards differ");
        assert_eq!(closes, [1, 1, 1]);

        // A second-instance construction failure skips both probes and still closes the first.
        let (result, closes) = run_probe(CheckOptions::warning(), |id| {
            if id == 2 {
                Err(GymnasiumError::ValueError(
                    "second probe unavailable".into(),
                ))
            } else {
                Ok(reseeding(Reseed::Ignored))
            }
        });
        let report = result.expect("warning-mode probe returns its report");
        assert_eq!(report.issues().len(), 1, "{report:?}");
        assert_eq!(report.issues()[0].check, "determinism");
        assert_eq!(closes, [1, 1]);
    }

    #[test]
    fn reseed_probe_outcome_precedes_close_failures() {
        let (result, closes) = run_probe(CheckOptions::warning().with_seed(3), |_| {
            Ok(Behavior {
                fail_close: true,
                ..reseeding(Reseed::Ignored)
            })
        });
        let report = result.expect("warning-mode probe returns its report");
        let checks = report
            .issues()
            .iter()
            .map(|issue| issue.check)
            .collect::<Vec<_>>();
        assert_eq!(
            checks,
            ["determinism_reseed", "determinism", "determinism"],
            "{report:?}"
        );
        assert!(
            report.issues()[1]
                .message
                .starts_with("probe close failed for the first instance: ")
        );
        assert_eq!(closes, [1, 1, 1]);
    }
}

/// One issue found by [`check_env`] or [`check_vector_env`](super::check_vector_env).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckIssue {
    /// Name of the validation performed.
    pub check: &'static str,
    /// Explanation of the detected issue.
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

impl fmt::Display for CheckIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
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
    /// Return all issues found by the check.
    #[must_use]
    pub fn issues(&self) -> &[CheckIssue] {
        &self.issues
    }

    /// Return whether the check found no issues.
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.issues.is_empty()
    }

    /// Return whether the check found any issues.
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
///
/// # Errors
///
/// Probe failures are recorded in the returned [`CheckReport`], not returned as errors. In
/// [`EnvCheckMode::Strict`] a report with any issue is returned as
/// [`GymnasiumError::EnvCheckError`] carrying its summary.
pub fn check_env<E>(env: &mut E, options: CheckOptions) -> Result<CheckReport>
where
    E: Env,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    use rand::SeedableRng;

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
    if let Err(err) = env.close() {
        report.push("close", format!("close failed: {err}"));
    } else {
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

    finish(report, options)
}

/// Check a fresh scalar environment for conformance, then two more for repeatable resets and a
/// short fixed-action trajectory, and one of those for same-instance reseeding.
///
/// Calling this function opts into the determinism probes, which [`check_env`] never runs. The
/// factory is called up to three times. The first instance receives the normal [`check_env`]
/// conformance check; failure to construct it is returned as an error, as there is nothing to
/// check, and a strict conformance failure returns before the probe runs. The probe resets the
/// other two instances with the checker seed and compares reset observations and infos, then steps
/// both with identical actions sampled from the seeded checker RNG for up to three steps, stopping
/// after the episode terminates or truncates. It reports the first differing field as a
/// `determinism` issue.
///
/// Only when that cross-instance probe passes, the reseed probe follows Gymnasium's
/// `check_reset_seed_determinism` on the first probe instance: it resets with the checker seed
/// (where Gymnasium uses 123), then without a seed, then with the checker seed again, then without
/// a seed, checks each reset observation against the observation space and copies it before the
/// next reset, and requires the two seeded observations and the two unseeded observations to match.
/// Infos are not compared, as in Gymnasium. Gymnasium's RNG-state comparisons and its second-seed
/// reset are not ported because an [`Env`] does not expose its RNG. Every reseed-probe finding,
/// including a failed reset, is one `determinism_reseed` issue, reported after the cross-instance
/// probe outcome and before close failures.
///
/// Observations and rewards are compared like Gymnasium's `data_equivalence`: `f32` and `f64`
/// values with `np.allclose`'s rule `|left - right| <= 1e-5 + 1e-5 * |right|`, equal infinities
/// matching and NaN never matching anything (`equal_nan=False`); observation shapes and every
/// other observation dtype must match exactly. Infos, terminations, and truncations compare
/// exactly.
///
/// Probe construction, reset, step, sampling, and tensor-copy failures are also `determinism`
/// issues (`determinism_reseed` within the reseed probe) rather than errors, so
/// [`EnvCheckMode::Warn`] still returns the report. Close is attempted exactly once on every
/// constructed probe instance, including when the second construction fails; each close failure is
/// reported as its own `determinism` issue after the probe outcomes, matching how [`check_env`]
/// reports close failures. Provider panics are not contained.
///
/// # Errors
///
/// Propagates the error from the first `factory()` call, which builds the instance
/// [`check_env`] inspects. In [`EnvCheckMode::Strict`], returns
/// [`GymnasiumError::EnvCheckError`] when the conformance pass reports any issue (before the
/// determinism probe runs) or when the combined report does.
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
        |first| probe_env_reseed(first, options.seed),
        E::close,
    );
    finish(report, options)
}

/// The issue category shared by every scalar and vector cross-instance determinism-probe finding
/// and probe construction or close failure.
pub(super) const DETERMINISM_CHECK: &str = "determinism";

/// The issue category of every scalar and vector same-instance reseed-probe finding.
pub(super) const DETERMINISM_RESEED_CHECK: &str = "determinism_reseed";

/// Construct two probe instances, run `probe` on them, run `reseed` on the first instance only if
/// `probe` passed, and attempt `close` exactly once on every instance that was constructed. A
/// construction failure or the probe outcome is reported first as a [`DETERMINISM_CHECK`] issue,
/// then a reseed failure as a [`DETERMINISM_RESEED_CHECK`] issue, then each close failure as a
/// [`DETERMINISM_CHECK`] issue; nothing is returned as an error.
pub(super) fn run_determinism_probe<T, F, P, R, C>(
    report: &mut CheckReport,
    mut factory: F,
    probe: P,
    reseed: R,
    mut close: C,
) where
    F: FnMut() -> Result<T>,
    P: FnOnce(&mut T, &mut T) -> result::Result<(), String>,
    R: FnOnce(&mut T) -> result::Result<(), String>,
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
            match probe(&mut first, &mut second) {
                // A cross-instance failure already marks the environment nondeterministic; the
                // reseed probe would mostly repeat it (for example a refused seeded reset).
                Ok(()) => {
                    if let Err(message) = reseed(&mut first) {
                        report.push(DETERMINISM_RESEED_CHECK, message);
                    }
                }
                Err(message) => report.push(DETERMINISM_CHECK, message),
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
    D: DType + PartialEq,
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
pub(super) fn probe_rewards_equal<R: Float>(left: R, right: R) -> bool {
    match (left.to_f64(), right.to_f64()) {
        (Some(left), Some(right)) => probe_floats_close(left, right),
        _ => left == right,
    }
}

/// Compare two tensors by shape and contents, floats within Gymnasium's tolerance (see
/// [`probe_elements_equal`]), reporting copy failures as probe messages.
pub(super) fn probe_tensors_equal<D, T>(left: &T, right: &T) -> result::Result<bool, String>
where
    D: DType + PartialEq,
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

/// A tensor's shape and contents, copied so a later call cannot change them through a reused
/// buffer.
pub(super) struct ProbeSnapshot<D> {
    shape: Vec<usize>,
    data: Vec<D>,
}

/// Copy `tensor` into a [`ProbeSnapshot`], reporting a copy failure as a probe message.
pub(super) fn probe_snapshot<D, T>(tensor: &T) -> result::Result<ProbeSnapshot<D>, String>
where
    D: DType,
    T: TensorLike<D>,
{
    Ok(ProbeSnapshot {
        shape: tensor.shape().into_owned(),
        data: tensor.to_vec().map_err(probe_failed("tensor copy"))?,
    })
}

/// Compare two snapshots by shape and contents with the rule of [`probe_tensors_equal`].
pub(super) fn probe_snapshots_equal<D>(left: &ProbeSnapshot<D>, right: &ProbeSnapshot<D>) -> bool
where
    D: DType + PartialEq,
{
    left.shape == right.shape
        && left.data.len() == right.data.len()
        && left
            .data
            .iter()
            .zip(&right.data)
            .all(|(left, right)| probe_elements_equal(left, right))
}

/// Compare the observations of Gymnasium's `check_reset_seed_determinism` reset sequence on one
/// instance: `seeded` and `reseeded` come from resets with `seed`, and `unseeded` and `continued`
/// from the unseeded reset after each of them.
pub(super) fn probe_reseed_outcome<D>(
    [seeded, unseeded, reseeded, continued]: [ProbeSnapshot<D>; 4],
    seed: u64,
) -> result::Result<(), String>
where
    D: DType + PartialEq,
{
    if !probe_snapshots_equal(&seeded, &reseeded) {
        return Err(format!(
            "resetting the same instance twice with seed {seed} returned different observations"
        ));
    }
    if !probe_snapshots_equal(&unseeded, &continued) {
        return Err(format!(
            "unseeded resets after resetting the same instance with seed {seed} returned \
             different observations"
        ));
    }
    Ok(())
}

/// Copy one sampled action so both probe instances receive identical, independently owned
/// inputs.
pub(super) fn probe_copy_action<D, T>(action: &T) -> result::Result<T, String>
where
    D: DType,
    T: TensorLike<D>,
{
    let shape = action.shape().into_owned();
    let data = action.to_vec().map_err(probe_failed("action copy"))?;
    T::from_shape_vec(&shape, data).map_err(probe_failed("action copy"))
}

/// The number of fixed-action steps both probe instances take after their seeded reset.
pub(super) const PROBE_STEPS: usize = 3;

fn probe_env_determinism<E>(left: &mut E, right: &mut E, seed: u64) -> result::Result<(), String>
where
    E: Env,
    E::DType: PartialEq,
    E::InfoType: PartialEq,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    use rand::SeedableRng;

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

fn probe_env_reseed<E>(env: &mut E, seed: u64) -> result::Result<(), String>
where
    E: Env,
    E::DType: PartialEq,
{
    let observations = [
        probe_env_reset_snapshot(env, "first seeded reset", Some(seed))?,
        probe_env_reset_snapshot(env, "first unseeded reset", None)?,
        probe_env_reset_snapshot(env, "second seeded reset", Some(seed))?,
        probe_env_reset_snapshot(env, "second unseeded reset", None)?,
    ];
    probe_reseed_outcome(observations, seed)
}

/// Reset `env` with `seed` (or plainly, continuing its RNG, without one), check the observation
/// against the observation space, and copy it.
fn probe_env_reset_snapshot<E>(
    env: &mut E,
    label: &str,
    seed: Option<u64>,
) -> result::Result<ProbeSnapshot<E::DType>, String>
where
    E: Env,
{
    let reset = match seed {
        Some(seed) => env.reset_with(ResetOptions::new().with_seed(seed)),
        None => env.reset(),
    }
    .map_err(|err| format!("probe {label} failed: {err}"))?;
    if let Some(issue) = env.observation_space().check(&reset.observation).issue() {
        return Err(format!(
            "probe {label} observation rejected by observation_space: {issue}"
        ));
    }
    probe_snapshot(&reset.observation)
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
    A: DType,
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
/// - the dynamic map and text setters refuse writes to a `Static` field;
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
///
/// # Errors
///
/// Every finding is recorded in the returned [`CheckReport`]. In [`EnvCheckMode::Strict`] a
/// report with any issue is returned as [`GymnasiumError::EnvCheckError`].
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
///
/// # Errors
///
/// Every finding, including a failed restoration, is recorded in the returned
/// [`CheckReport`]. In [`EnvCheckMode::Strict`] a report with any issue is returned as
/// [`GymnasiumError::EnvCheckError`].
pub fn check_parameterized_env_with_probes<E>(
    env: &mut E,
    options: CheckOptions,
    invalid_candidates: &[E::Params],
) -> Result<CheckReport>
where
    E: Env + ParameterizedEnv,
{
    use crate::ParamWritePolicy;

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
    match via_map.apply_map(&current.to_map(), ParamWritePolicy::AllowStatic) {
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

    let mut via_text = defaults;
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

    // Space clones may share mutable backing metadata. Save owned semantic data.
    let snapshot = ParameterCheckSnapshot::<E> {
        original: &current,
        values: &current_values,
        action_shape: env.action_space().shape().to_vec(),
        action_semantics: env.action_space().semantics(),
        observation_shape: env.observation_space().shape().to_vec(),
        observation_semantics: env.observation_space().semantics(),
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
                let probe = BTreeMap::from([(field.name.to_owned(), field.encode(field.default))]);
                let result = env.set_params_map(&probe);
                if !check_parameter_rejection(
                    env,
                    result,
                    &snapshot,
                    &mut report,
                    "params_static_write",
                    format!(
                        "map setter accepted a write to static parameter `{}`",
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
                        "text setter accepted a write to static parameter `{}`",
                        field.name
                    ),
                ) {
                    break 'probes;
                }
            }
            // Unlike high + 1, next_up is strictly outside even at huge bounds.
            // Infinity above f64::MAX is also invalid under the finite contract.
            let outside = field.domain.1.next_up();
            let probe = BTreeMap::from([(field.name.to_owned(), InfoValue::F64(outside))]);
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

struct ParameterCheckSnapshot<'snapshot, E: Env + ParameterizedEnv> {
    original: &'snapshot E::Params,
    values: &'snapshot [f64],
    action_shape: Vec<usize>,
    action_semantics: SpaceSemantics<E::ActionDType>,
    observation_shape: Vec<usize>,
    observation_semantics: SpaceSemantics<E::DType>,
    render_fps: Option<u32>,
}

impl<E: Env + ParameterizedEnv> ParameterCheckSnapshot<'_, E> {
    fn check_metadata(&self, env: &E, report: &mut CheckReport) {
        for (changed, check, message) in [
            (
                self.action_shape != env.action_space().shape()
                    || !env.action_space().matches_semantics(&self.action_semantics),
                "params_space_stability",
                "a parameter write changed the action space",
            ),
            (
                self.observation_shape != env.observation_space().shape()
                    || !env
                        .observation_space()
                        .matches_semantics(&self.observation_semantics),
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
///
/// # Errors
///
/// Before touching the environment, propagates errors from [`ParamSchema::validate_schema`],
/// [`ParamSchema::check_values`] and [`EnvParams::validate`] for both the current parameters and
/// `perturbation`, and from [`ParameterizedEnv::validate_params`] for `perturbation`. During the
/// probe, propagates errors from [`Env::reset_with`], [`TensorLike::to_vec`] and
/// [`ParameterizedEnv::set_params`]. If the parameters were left changed, restoration is
/// attempted: a restoration failure, or a restoring write that returns `Ok` without restoring the
/// original values ([`GymnasiumError::ValueError`]), is returned on its own or, when a probe
/// error also occurred, as [`GymnasiumError::PrimaryAndCleanupError`]. Observed instabilities
/// are report issues; in [`EnvCheckMode::Strict`] a report with any issue is returned as
/// [`GymnasiumError::EnvCheckError`].
///
/// [`ParamSchema::validate_schema`]: crate::ParamSchema::validate_schema
/// [`ParamSchema::check_values`]: crate::ParamSchema::check_values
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
