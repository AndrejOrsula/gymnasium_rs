//! [`check_vector_env`]: the vector lifecycle and return-contract conformance checker.

use rand::rngs::StdRng;

use super::{VectorAutoResetMode, VectorEnv, VectorResetOptions, validation};
use crate::env::checker as env_checker;
use crate::env::checker::{PROBE_STEPS, ProbeSnapshot};
use crate::env::{CheckOptions, CheckReport};
use crate::space::SpaceSampleUniform;
use crate::{Result, Space};

/// Exercise vector lifecycle and complete reset/step return contracts with sampled actions.
///
/// The initial reset requests every worker and must acknowledge each one. A failed or invalid
/// reset skips normal stepping/rendering; a failed or invalid step skips normal rendering.
/// Samples rejected by the action space are never passed to the environment. Close is attempted
/// before strict-mode failure, and post-close rejection is probed only after successful close.
/// These destructive probes do not recover provider state or contain arbitrary provider panics.
///
/// # Errors
///
/// Probe failures are recorded in the returned [`CheckReport`], not returned as errors. In
/// [`EnvCheckMode::Strict`](crate::env::EnvCheckMode::Strict) a report with any issue is returned
/// as [`GymnasiumError::EnvCheckError`](crate::GymnasiumError::EnvCheckError) carrying its summary.
pub fn check_vector_env<V>(env: &mut V, options: CheckOptions) -> Result<CheckReport>
where
    V: VectorEnv,
    V::BatchedActionSpace: SpaceSampleUniform<V::ActionDType, V::BatchedActionTensorLike>,
{
    use rand::SeedableRng;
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
    if let Err(err) = env.close() {
        report.push("close", format!("close failed: {err}"));
    } else {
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

    env_checker::finish(report, options)
}

/// Check a fresh vector environment for conformance, then two more for repeatable resets and a
/// short fixed-action trajectory, and one of those for same-instance reseeding.
///
/// Calling this function opts into the determinism probes, which [`check_vector_env`] never runs.
/// The factory is called up to three times. The first instance receives the normal
/// [`check_vector_env`] conformance check; failure to construct it is returned as an error, as
/// there is nothing to check, and a strict conformance failure returns before the probe runs. The
/// probe resets every worker of the other two instances with
/// [`VectorResetOptions::with_base_seed`] using the checker seed and compares reset observations,
/// infos, and masks, then steps both with identical batched actions sampled from the seeded
/// checker RNG for up to three steps. With [`VectorAutoResetMode::Disabled`] the trajectory stops
/// after any worker terminates or truncates; other modes continue through their autoreset. It
/// reports the first differing field as a `determinism` issue. Observations, final observations,
/// and rewards are compared within Gymnasium's float tolerance exactly as
/// [`check_env_with_factory`](crate::env::check_env_with_factory) documents; every other field
/// compares exactly.
///
/// Only when that cross-instance probe passes, the reseed probe runs the reset sequence of
/// Gymnasium's `check_reset_seed_determinism` on every worker of the first probe instance: a reset
/// with [`VectorResetOptions::with_base_seed`] using the checker seed, a full reset without seeds,
/// the seeded reset again, and another unseeded reset. Each reset return passes the return
/// validator [`check_vector_env`] applies to its reset (lengths, observations, and contract) and
/// its observations are copied before the next reset; the two seeded and the two unseeded batched
/// observations must match within the same tolerance. Infos and reset masks are not compared.
/// Every reseed-probe finding, including a failed or invalid reset, is one `determinism_reseed`
/// issue, reported after the cross-instance probe outcome and before close failures.
///
/// A checker seed whose per-worker seeds `seed..=seed + num_envs - 1` overflow `u64` for the
/// conformance instance's worker count cannot seed the probe; it is reported as a
/// `determinism_seed` issue and no probe instance is constructed.
///
/// Probe construction, reset, step, sampling, and tensor-copy failures are also `determinism`
/// issues (`determinism_reseed` within the reseed probe) rather than errors, so
/// [`EnvCheckMode::Warn`](crate::env::EnvCheckMode::Warn) still returns the report; an
/// implementation that rejects per-worker seeds is reported this way. Close is attempted exactly
/// once on every constructed probe instance, including when the second construction fails; each
/// close failure is reported as its own `determinism` issue after the probe outcomes, matching how
/// [`check_vector_env`] reports close failures. Provider panics are not contained.
///
/// # Errors
///
/// Propagates the error from the first `factory()` call, which builds the instance
/// [`check_vector_env`] inspects. In [`EnvCheckMode::Strict`](crate::env::EnvCheckMode::Strict),
/// returns [`GymnasiumError::EnvCheckError`](crate::GymnasiumError::EnvCheckError) when the
/// conformance pass reports any issue (before the determinism probe runs) or when the combined
/// report does.
pub fn check_vector_env_with_factory<V, F>(
    mut factory: F,
    options: CheckOptions,
) -> Result<CheckReport>
where
    V: VectorEnv,
    V::DType: PartialEq,
    V::BatchedActionSpace: SpaceSampleUniform<V::ActionDType, V::BatchedActionTensorLike>,
    F: FnMut() -> Result<V>,
{
    let mut env = factory()?;
    let num_envs = env.num_envs();
    let mut report = check_vector_env(&mut env, options)?;
    if let Some(message) = probe_seed_overflow(options.seed, num_envs) {
        report.push(DETERMINISM_SEED_CHECK, message);
    } else {
        env_checker::run_determinism_probe(
            &mut report,
            factory,
            |left, right| probe_vector_determinism(left, right, options.seed),
            |first| probe_vector_reseed(first, options.seed),
            V::close,
        );
    }
    env_checker::finish(report, options)
}

/// The issue category for a checker seed that cannot seed every probe worker.
const DETERMINISM_SEED_CHECK: &str = "determinism_seed";

/// Explain why `seed` cannot be broadcast as `seed + worker_index` across `num_envs` workers, or
/// `None` when every worker seed fits in `u64`.
fn probe_seed_overflow(seed: u64, num_envs: usize) -> Option<String> {
    let last_worker = num_envs.saturating_sub(1) as u64;
    seed.checked_add(last_worker).is_none().then(|| {
        format!(
            "checker seed {seed} overflows the per-worker probe seeds of {num_envs} workers; use a \
             seed of at most {}",
            u64::MAX - last_worker
        )
    })
}

fn probe_vector_determinism<V>(
    left: &mut V,
    right: &mut V,
    seed: u64,
) -> std::result::Result<(), String>
where
    V: VectorEnv,
    V::DType: PartialEq,
    V::BatchedActionSpace: SpaceSampleUniform<V::ActionDType, V::BatchedActionTensorLike>,
{
    use rand::SeedableRng;
    let left_reset = left
        .reset(VectorResetOptions::new().with_base_seed(seed))
        .map_err(env_checker::probe_failed("first instance reset"))?;
    let right_reset = right
        .reset(VectorResetOptions::new().with_base_seed(seed))
        .map_err(env_checker::probe_failed("second instance reset"))?;
    if !env_checker::probe_tensors_equal(&left_reset.observations, &right_reset.observations)? {
        return Err("reset observations differ".to_owned());
    }
    if left_reset.infos != right_reset.infos {
        return Err("reset infos differ".to_owned());
    }
    if left_reset.reset_mask != right_reset.reset_mask {
        return Err("reset masks differ".to_owned());
    }

    let stop_when_done = left.auto_reset_mode() == VectorAutoResetMode::Disabled;
    let mut rng = StdRng::seed_from_u64(seed);
    for step_index in 0..PROBE_STEPS {
        let action = left
            .batched_action_space()
            .sample(&mut rng)
            .map_err(env_checker::probe_failed("action sample"))?;
        let right_action = env_checker::probe_copy_action(&action)?;
        let left_step = left
            .step(action)
            .map_err(env_checker::probe_failed("first instance step"))?;
        let right_step = right
            .step(right_action)
            .map_err(env_checker::probe_failed("second instance step"))?;
        let differ = |field: &str| Err(format!("step {step_index} {field} differ"));
        if !env_checker::probe_tensors_equal(&left_step.observations, &right_step.observations)? {
            return differ("observations");
        }
        if left_step.rewards.len() != right_step.rewards.len()
            || !left_step
                .rewards
                .iter()
                .zip(&right_step.rewards)
                .all(|(&left, &right)| env_checker::probe_rewards_equal(left, right))
        {
            return differ("rewards");
        }
        if left_step.terminations != right_step.terminations {
            return differ("terminations");
        }
        if left_step.truncations != right_step.truncations {
            return differ("truncations");
        }
        if left_step.infos != right_step.infos {
            return differ("infos");
        }
        if left_step.auto_reset_mask != right_step.auto_reset_mask {
            return differ("auto_reset_mask");
        }
        if left_step.final_observation_mask != right_step.final_observation_mask {
            return differ("final_observation_mask");
        }
        if left_step.final_infos != right_step.final_infos {
            return differ("final_infos");
        }
        match (
            &left_step.final_observations,
            &right_step.final_observations,
        ) {
            (Some(left), Some(right)) if env_checker::probe_tensors_equal(left, right)? => {}
            (None, None) => {}
            _ => return differ("final_observations"),
        }
        // Without autoreset a finished worker refuses further steps until it is reset.
        if stop_when_done
            && left_step
                .terminations
                .iter()
                .zip(&left_step.truncations)
                .any(|(terminated, truncated)| *terminated || *truncated)
        {
            break;
        }
    }
    Ok(())
}

fn probe_vector_reseed<V>(env: &mut V, seed: u64) -> std::result::Result<(), String>
where
    V: VectorEnv,
    V::DType: PartialEq,
{
    let seeded = || VectorResetOptions::new().with_base_seed(seed);
    let observations = [
        probe_vector_reset_snapshot(env, "first seeded reset", seeded())?,
        probe_vector_reset_snapshot(env, "first unseeded reset", VectorResetOptions::new())?,
        probe_vector_reset_snapshot(env, "second seeded reset", seeded())?,
        probe_vector_reset_snapshot(env, "second unseeded reset", VectorResetOptions::new())?,
    ];
    env_checker::probe_reseed_outcome(observations, seed)
}

/// Reset every worker of `env` with `options`, validate the return with the validator
/// [`check_vector_env`] applies to its reset, and copy the batched observations.
fn probe_vector_reset_snapshot<V>(
    env: &mut V,
    label: &str,
    options: VectorResetOptions,
) -> std::result::Result<ProbeSnapshot<V::DType>, String>
where
    V: VectorEnv,
{
    let reset = env
        .reset(options)
        .map_err(|err| format!("probe {label} failed: {err}"))?;
    reset
        .validate_with_diagnostics(env, env.batched_observation_space())
        .map_err(|error| {
            format!(
                "probe {label} returned an invalid reset: {}",
                error.into_error()
            )
        })?;
    env_checker::probe_snapshot(&reset.observations)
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
    env_checker::sample_checked_action(
        env.batched_action_space(),
        "batched_action_space",
        rng,
        report,
        check,
    )
}

#[cfg(all(test, feature = "ndarray"))]
mod factory_determinism_tests {
    use super::*;
    use crate::env::EnvCheckMode;
    use crate::{
        Env, EnvConfig, GymnasiumError, Info, RenderOutput, ResetReturn, StepReturn, SyncVectorEnv,
    };
    use ndarray::{Array, IxDyn};
    use std::cell::Cell;
    use std::rc::Rc;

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
        terminate_at: Option<usize>,
        reject_seed: bool,
        /// Ignore reset seeds: the RNG is seeded once at construction.
        ignore_seed: bool,
    }

    struct Worker {
        behavior: Behavior,
        action_space: crate::space::BoxSpace<f32>,
        observation_space: crate::space::BoxSpace<f32>,
        steps: usize,
        active: bool,
        closed: bool,
        closes: Rc<Cell<usize>>,
        /// Reset RNG state; every worker is constructed with the same seed.
        rng: u64,
    }

    /// Advance a linear congruential `state` and map it into `[0, 1)`.
    fn draw(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 40) as f32 / 16_777_216.0
    }

    impl Worker {
        fn try_new() -> Result<Self> {
            Self::try_new_with_behavior(Behavior::default(), &Rc::new(Cell::new(0)))
        }

        fn try_new_with_behavior(behavior: Behavior, closes: &Rc<Cell<usize>>) -> Result<Self> {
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
                closes: Rc::clone(closes),
                rng: 0,
            })
        }
    }

    impl Env for Worker {
        type DType = f32;
        type TensorLike = ArrayF32;
        type ActionDType = f32;
        type ActionTensorLike = ArrayF32;
        type Config = Config;
        type ActionSpace = crate::space::BoxSpace<f32>;
        type ObservationSpace = crate::space::BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = Info;

        fn action_space(&self) -> &Self::ActionSpace {
            &self.action_space
        }

        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.observation_space
        }

        fn new(_config: Self::Config) -> Result<Self> {
            Self::try_new()
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> Result<StepReturn<Self>> {
            if !self.active || self.closed {
                return Err(GymnasiumError::EnvLifecycleError(
                    "vector probe step requires an active episode".into(),
                ));
            }
            self.steps += 1;
            let terminated = self.behavior.terminate_at == Some(self.steps);
            if terminated {
                self.active = false;
            }
            Ok(StepReturn {
                observation: array(self.steps as f32),
                reward: if self.behavior.divergent && self.steps == 1 {
                    2.0
                } else {
                    1.0
                },
                terminated,
                truncated: false,
                info: Info::new(),
            })
        }

        fn reset(&mut self) -> Result<ResetReturn<Self>> {
            self.reset_with(crate::ResetOptions::new())
        }

        fn reset_with(&mut self, options: crate::ResetOptions) -> Result<ResetReturn<Self>> {
            if self.closed {
                return Err(GymnasiumError::EnvLifecycleError(
                    "vector probe reset after close".into(),
                ));
            }
            if self.behavior.reject_seed && options.seed().is_some() {
                return Err(GymnasiumError::UnsupportedResetOptions {
                    seed_requested: true,
                    info_keys: Vec::new(),
                });
            }
            if let Some(seed) = options.seed()
                && !self.behavior.ignore_seed
            {
                self.rng = seed;
            }
            self.steps = 0;
            self.active = true;
            Ok(ResetReturn {
                observation: array(draw(&mut self.rng)),
                info: Info::new(),
            })
        }

        fn render(&mut self) -> Result<RenderOutput> {
            if self.closed {
                return Err(GymnasiumError::EnvLifecycleError(
                    "vector probe render after close".into(),
                ));
            }
            Ok(RenderOutput::None)
        }

        fn close(&mut self) -> Result<()> {
            self.closes.set(self.closes.get() + 1);
            self.active = false;
            self.closed = true;
            Ok(())
        }
    }

    fn vector() -> Result<SyncVectorEnv<Worker>> {
        SyncVectorEnv::from_envs(
            vec![Worker::try_new()?, Worker::try_new()?],
            VectorAutoResetMode::Disabled,
        )
    }

    /// Run the factory checker over two-worker vectors whose first worker uses `behavior(id)` for
    /// vector `id`, returning the result and the total number of worker closes.
    fn run_probe(
        options: CheckOptions,
        mode: VectorAutoResetMode,
        behavior: impl Fn(usize) -> Behavior,
    ) -> (Result<CheckReport>, usize) {
        let closes = Rc::new(Cell::new(0));
        let calls = Cell::new(0);
        let result = check_vector_env_with_factory(
            || {
                let id = calls.get();
                calls.set(id + 1);
                let first = behavior(id);
                let second = Behavior {
                    divergent: false,
                    ..first
                };
                SyncVectorEnv::from_envs(
                    vec![
                        Worker::try_new_with_behavior(first, &closes)?,
                        Worker::try_new_with_behavior(second, &closes)?,
                    ],
                    mode,
                )
            },
            options,
        );
        assert_eq!(calls.get(), 3);
        (result, closes.get())
    }

    #[test]
    fn factory_probe_compares_two_fresh_repeatable_vectors() {
        let calls = Cell::new(0);
        let report = check_vector_env_with_factory(
            || {
                calls.set(calls.get() + 1);
                vector()
            },
            CheckOptions::strict().with_seed(23),
        )
        .expect("factory probe should construct the vector");
        assert!(report.is_ok(), "{report:?}");
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn factory_probe_closes_every_vector_worker() {
        let (result, closes) = run_probe(
            CheckOptions::strict(),
            VectorAutoResetMode::Disabled,
            |_| Behavior::default(),
        );
        assert!(result.expect("factory probe should complete").is_ok());
        assert_eq!(closes, 6);
    }

    #[test]
    fn factory_probe_reports_a_vector_difference() {
        let (result, closes) = run_probe(
            CheckOptions::warning().with_seed(5),
            VectorAutoResetMode::Disabled,
            |id| Behavior {
                divergent: id == 2,
                ..Behavior::default()
            },
        );
        let report = result.expect("factory probe should return a report");
        assert_eq!(report.issues().len(), 1);
        assert_eq!(report.issues()[0].check, "determinism");
        assert_eq!(report.issues()[0].message, "step 0 rewards differ");
        assert_eq!(closes, 6);
    }

    #[test]
    fn factory_probe_stops_after_a_worker_ends_without_autoreset() {
        for mode in [
            VectorAutoResetMode::Disabled,
            VectorAutoResetMode::NextStep,
            VectorAutoResetMode::SameStep,
        ] {
            let (result, closes) = run_probe(CheckOptions::strict(), mode, |_| Behavior {
                terminate_at: Some(1),
                ..Behavior::default()
            });
            assert!(
                result.expect("factory probe should complete").is_ok(),
                "{}",
                mode.as_str()
            );
            assert_eq!(closes, 6);
        }
    }

    #[test]
    fn factory_probe_reports_refused_worker_seeds_as_an_issue() {
        let (result, closes) = run_probe(
            CheckOptions::warning(),
            VectorAutoResetMode::Disabled,
            |_| Behavior {
                reject_seed: true,
                ..Behavior::default()
            },
        );
        let report = result.expect("factory probe should return a report");
        assert_eq!(report.issues().len(), 1, "{report:?}");
        assert_eq!(report.issues()[0].check, "determinism");
        assert!(
            report.issues()[0]
                .message
                .starts_with("probe first instance reset failed: "),
            "{report:?}"
        );
        assert_eq!(closes, 6);

        let (result, _) = run_probe(
            CheckOptions::strict(),
            VectorAutoResetMode::Disabled,
            |_| Behavior {
                reject_seed: true,
                ..Behavior::default()
            },
        );
        assert!(matches!(
            result.unwrap_err(),
            GymnasiumError::EnvCheckError(message)
                if message.starts_with("determinism: probe first instance reset failed")
        ));
    }

    #[test]
    fn factory_probe_reports_an_overflowing_worker_seed_before_constructing_probes() {
        for mode in [EnvCheckMode::Warn, EnvCheckMode::Strict] {
            let calls = Cell::new(0);
            let result = check_vector_env_with_factory(
                || {
                    calls.set(calls.get() + 1);
                    vector()
                },
                CheckOptions {
                    mode,
                    seed: u64::MAX,
                },
            );
            let message = "checker seed 18446744073709551615 overflows the per-worker probe seeds \
                           of 2 workers; use a seed of at most 18446744073709551614";
            match mode {
                EnvCheckMode::Warn => {
                    let report = result.expect("warning-mode probe should return a report");
                    assert_eq!(report.issues().len(), 1, "{report:?}");
                    assert_eq!(report.issues()[0].check, "determinism_seed");
                    assert_eq!(report.issues()[0].message, message);
                }
                EnvCheckMode::Strict => assert_eq!(
                    result.unwrap_err().to_string(),
                    format!("Environment check failed: determinism_seed: {message}")
                ),
            }
            assert_eq!(calls.get(), 1);
        }

        // The largest seed whose last worker seed still fits runs the probe normally.
        let calls = Cell::new(0);
        let report = check_vector_env_with_factory(
            || {
                calls.set(calls.get() + 1);
                vector()
            },
            CheckOptions::strict().with_seed(u64::MAX - 1),
        )
        .expect("largest valid worker seed should complete the factory probe");
        assert!(report.is_ok(), "{report:?}");
        assert_eq!(calls.get(), 3);
        assert_eq!(probe_seed_overflow(u64::MAX, 1), None);
        assert_eq!(probe_seed_overflow(u64::MAX, 0), None);
    }

    #[test]
    fn reseed_probe_reports_vector_workers_that_ignore_reset_seeds() {
        let ignores_seed = |_: usize| Behavior {
            ignore_seed: true,
            ..Behavior::default()
        };
        let closes = Rc::new(Cell::new(0));
        let mut env = SyncVectorEnv::from_envs(
            vec![
                Worker::try_new_with_behavior(ignores_seed(0), &closes)
                    .expect("first worker should be constructed"),
                Worker::try_new_with_behavior(ignores_seed(0), &closes)
                    .expect("second worker should be constructed"),
            ],
            VectorAutoResetMode::Disabled,
        )
        .expect("vector should be constructed with two workers");
        assert!(
            check_vector_env(&mut env, CheckOptions::strict())
                .expect("strict vector check should return a report")
                .is_ok()
        );

        for mode in [
            VectorAutoResetMode::Disabled,
            VectorAutoResetMode::NextStep,
            VectorAutoResetMode::SameStep,
        ] {
            let (result, closes) =
                run_probe(CheckOptions::warning().with_seed(9), mode, ignores_seed);
            let report = result.expect("warning-mode reseed probe should return a report");
            assert_eq!(report.issues().len(), 1, "{report:?}");
            assert_eq!(report.issues()[0].check, "determinism_reseed");
            assert_eq!(
                report.issues()[0].message,
                "resetting the same instance twice with seed 9 returned different observations"
            );
            assert_eq!(closes, 6);
        }

        let (result, _) = run_probe(
            CheckOptions::strict().with_seed(9),
            VectorAutoResetMode::Disabled,
            ignores_seed,
        );
        assert_eq!(
            result.unwrap_err().to_string(),
            "Environment check failed: determinism_reseed: resetting the same instance twice with \
             seed 9 returned different observations"
        );
    }
}
