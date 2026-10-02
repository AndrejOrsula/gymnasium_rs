use std::num::NonZeroU64;

use crate::{
    ELAPSED_STEPS_KEY, Env, EnvironmentOperation, GymnasiumError, Info, InfoValue,
    MutationDisposition, RenderOutput, ResetOptions, ResetReturn, Result, StepReturn,
    utils::error::{catch_provider_call, reports_unchanged},
};

/// Time-aggregating [`Env`] adapter that repeats each action for up to `repeat` inner sub-steps
/// and reports the aggregate as ONE step — the intended emitter of [`ELAPSED_STEPS_KEY`].
///
/// This is a plain [`Env`] implementation rather than a [`crate::wrappers::Wrapper`], because the
/// scalar wrapper protocol drives the inner environment exactly once per step and cannot express
/// action repeat.
///
/// # Step semantics (the elapsed-steps contract)
///
/// `step(action)` executes the inner environment up to `repeat` times with the SAME action,
/// stopping EARLY the moment a sub-step reports `terminated || truncated`. The returned
/// [`StepReturn`] is composed as:
///
/// - `observation`, `terminated`, `truncated`: taken from the LAST executed sub-step.
/// - `reward`: the [`num_traits::Float`] SUM of every executed sub-step's reward. The sum keeps
///   the underlying floating-point semantics: finite `f32`/`f64` rewards may produce infinity on
///   overflow, and NaN/infinity inputs propagate. There is no adapter-specific reward threshold
///   or saturation, matching Gymnasium's `RepeatAction` wrapper.
/// - `info`: the last executed sub-step's info, with [`ELAPSED_STEPS_KEY`] set (OVERWRITING any
///   inner value, never adding to it in place) to the TOTAL executed sub-step count. Each inner
///   sub-step contributes ITS OWN elapsed count: the value of [`ELAPSED_STEPS_KEY`] in that
///   sub-step's info when present (validated as a nonzero [`InfoValue::U64`]; a zero or non-`U64`
///   inner value is an error), and exactly `1` when absent — the key's absent-means-1 contract.
///   This sum rule makes nested time aggregators compose: the outermost emitter always reports
///   true machine steps, e.g. `ActionRepeat(ActionRepeat(env, 2), 3)` reports `6` for a full
///   step.
///
/// `repeat = 1` is legal and still emits the key (its value is the single sub-step's own count).
/// `repeat = 0` is unrepresentable ([`NonZeroU64`]); [`ActionRepeat::try_new`] rejects it at
/// construction time.
///
/// The elapsed total uses checked `u64` addition. An elapsed-total overflow is a typed value error
/// with a poisoned disposition: an inner sub-step may already have committed, but no truthful
/// aggregate can be published, so a reset is required. There is no arbitrary elapsed cap.
/// A failed inner step/reset or another post-step aggregation error records a mutation disposition
/// and blocks further steps until a reset completes successfully. Close is attempted at most once;
/// a failed close is terminal. Recoverable Rust unwinds from synchronous provider calls and
/// action copies are converted to typed operation errors. A first-copy failure leaves the
/// environment unchanged; a later-copy failure is partially committed and requires reset.
/// This does not contain process aborts, foreign faults, or asynchronous failures.
pub struct ActionRepeat<E: Env> {
    /// Inner [`Env`] instance driven `repeat` times per outer step.
    inner: E,
    /// Maximum number of inner sub-steps executed per outer step.
    repeat: NonZeroU64,
    /// Last known mutation disposition. A non-unchanged value blocks steps until reset succeeds.
    disposition: MutationDisposition,
    close_attempted: bool,
    close_failed: bool,
}

impl<E: Env> ActionRepeat<E> {
    /// Creates a new [`ActionRepeat`] around the given [`Env`] instance.
    ///
    /// The [`NonZeroU64`] parameter makes an invalid repeat count of `0` unrepresentable; use
    /// [`ActionRepeat::try_new`] to validate a plain `u64` at construction time instead.
    #[must_use]
    pub const fn new(inner: E, repeat: NonZeroU64) -> Self {
        Self {
            inner,
            repeat,
            disposition: MutationDisposition::Unchanged,
            close_attempted: false,
            close_failed: false,
        }
    }

    /// Creates a new [`ActionRepeat`], rejecting `repeat == 0` immediately.
    ///
    /// A repeat count of zero would describe a step that spans no inner step, which the
    /// [`ELAPSED_STEPS_KEY`] contract forbids (`0` is invalid and consumers refuse it).
    pub fn try_new(inner: E, repeat: u64) -> Result<Self> {
        let repeat = NonZeroU64::new(repeat).ok_or_else(|| {
            GymnasiumError::ValueError(
                "ActionRepeat repeat count must be at least 1; a step that spans zero inner \
                 sub-steps never happened"
                    .to_string(),
            )
        })?;
        Ok(Self::new(inner, repeat))
    }

    /// The configured maximum number of inner sub-steps per outer step.
    #[must_use]
    pub const fn repeat(&self) -> NonZeroU64 {
        self.repeat
    }

    /// Borrows the inner environment.
    #[must_use]
    pub const fn inner(&self) -> &E {
        &self.inner
    }

    /// Consumes this adapter and returns the inner environment.
    #[must_use]
    pub fn into_inner(self) -> E {
        self.inner
    }

    /// Returns the last known mutation disposition of this adapter.
    #[must_use]
    pub const fn disposition(&self) -> MutationDisposition {
        self.disposition
    }

    fn ensure_step_allowed(&self) -> Result<()> {
        if self.close_attempted {
            return Err(environment_operation_error(
                EnvironmentOperation::Step,
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError("step called after close".to_string()),
            ));
        }
        if !matches!(self.disposition, MutationDisposition::Unchanged) {
            return Err(environment_operation_error(
                EnvironmentOperation::Step,
                self.disposition,
                GymnasiumError::EnvLifecycleError(
                    "step called while ActionRepeat is poisoned; call reset first".to_string(),
                ),
            ));
        }
        Ok(())
    }

    fn ensure_not_closed(&self, operation: EnvironmentOperation) -> Result<()> {
        if self.close_attempted {
            Err(environment_operation_error(
                operation,
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError(format!("{operation} called after close")),
            ))
        } else {
            Ok(())
        }
    }

    fn fail_step<T>(
        &mut self,
        disposition: MutationDisposition,
        source: GymnasiumError,
    ) -> Result<T> {
        self.disposition = disposition;
        Err(environment_operation_error(
            EnvironmentOperation::Step,
            disposition,
            source,
        ))
    }
}

fn environment_operation_error(
    operation: EnvironmentOperation,
    disposition: MutationDisposition,
    source: GymnasiumError,
) -> GymnasiumError {
    GymnasiumError::EnvironmentOperationError {
        operation,
        disposition,
        source: Box::new(source),
    }
}

/// The elapsed-step count ONE inner sub-step contributes to the outer total: its own
/// [`ELAPSED_STEPS_KEY`] value when present (a nonzero [`InfoValue::U64`], per the key's
/// contract), and exactly `1` when absent.
fn sub_step_elapsed(info: &Info) -> Result<u64> {
    match info.get(ELAPSED_STEPS_KEY) {
        None => Ok(1),
        Some(InfoValue::U64(count)) if *count > 0 => Ok(*count),
        Some(invalid) => Err(GymnasiumError::ValueError(format!(
            "ActionRepeat sub-step reported an invalid `{ELAPSED_STEPS_KEY}` value ({invalid:?}); \
             the contract requires a nonzero InfoValue::U64"
        ))),
    }
}

impl<E> Env for ActionRepeat<E>
where
    E: Env<InfoType = Info>,
    E::ActionTensorLike: Clone,
{
    type DType = E::DType;
    type TensorLike = E::TensorLike;
    type ActionDType = E::ActionDType;
    type ActionTensorLike = E::ActionTensorLike;
    type Config = E::Config;
    type ActionSpace = E::ActionSpace;
    type ObservationSpace = E::ObservationSpace;
    type RewardType = E::RewardType;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        self.inner.action_space()
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        self.inner.observation_space()
    }

    /// Constructs the inner environment from `cfg` and adapts it with `repeat = 1` (the
    /// configuration carries no repeat count). Use [`ActionRepeat::new`] or
    /// [`ActionRepeat::try_new`] to select an actual repeat count.
    fn new(cfg: Self::Config) -> Result<Self>
    where
        Self: Sized,
    {
        Ok(Self::new(E::new(cfg)?, NonZeroU64::MIN))
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
    where
        Self: Sized,
    {
        self.ensure_step_allowed()?;

        // The action is cloned only for substeps that still have a successor. The
        // final substep, including the only substep of the default repeat of one,
        // consumes the caller's value instead of copying it.
        let repeat = self.repeat.get();
        let mut pending = Some(action);
        let action_now = if repeat == 1 {
            pending.take().expect("the action is taken exactly once")
        } else {
            match catch_provider_call(EnvironmentOperation::Step, || {
                Ok(pending.as_ref().expect("the action is still owned").clone())
            }) {
                Ok(action) => action,
                Err(source) => return self.fail_step(MutationDisposition::Unchanged, source),
            }
        };

        let mut step =
            match catch_provider_call(EnvironmentOperation::Step, || self.inner.step(action_now)) {
                Ok(step) => step,
                // A first sub-step the environment refused without change leaves this wrapper
                // unchanged too.
                Err(source) if reports_unchanged(&source) => return Err(source),
                Err(source) => {
                    return self.fail_step(MutationDisposition::ProviderUnknown, source);
                }
            };
        let mut total_elapsed = match sub_step_elapsed(&step.info) {
            Ok(elapsed) => elapsed,
            Err(source) => return self.fail_step(MutationDisposition::Poisoned, source),
        };
        let mut total_reward = step.reward;
        let mut executed = 1;

        while executed < repeat && !step.terminated && !step.truncated {
            let next_step = match catch_provider_call(EnvironmentOperation::Step, || {
                let action_now = if executed + 1 == repeat {
                    pending.take().expect("the action is taken exactly once")
                } else {
                    pending.as_ref().expect("the action is still owned").clone()
                };
                self.inner.step(action_now)
            }) {
                Ok(step) => step,
                Err(source) => {
                    return self.fail_step(MutationDisposition::PartiallyCommitted, source);
                }
            };
            let next_elapsed = match sub_step_elapsed(&next_step.info) {
                Ok(elapsed) => elapsed,
                Err(source) => return self.fail_step(MutationDisposition::Poisoned, source),
            };
            total_elapsed = match total_elapsed.checked_add(next_elapsed) {
                Some(total) => total,
                None => {
                    return self.fail_step(
                        MutationDisposition::Poisoned,
                        GymnasiumError::ValueError(format!(
                            "ActionRepeat elapsed-step count overflow: {total_elapsed} + {next_elapsed}"
                        )),
                    );
                }
            };
            step = next_step;
            // Preserve Float/IEEE behavior: Gymnasium sums Python floats without a finite-value
            // guard, so overflow remains representable as infinity instead of being saturated or
            // turned into a wrapper-specific failure.
            total_reward = total_reward + step.reward;
            executed += 1;
        }

        let mut info = step.info;
        info.insert(ELAPSED_STEPS_KEY, total_elapsed);
        Ok(StepReturn {
            observation: step.observation,
            reward: total_reward,
            terminated: step.terminated,
            truncated: step.truncated,
            info,
        })
    }

    fn reset(&mut self) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.ensure_not_closed(EnvironmentOperation::Reset)?;
        let reset = match catch_provider_call(EnvironmentOperation::Reset, || self.inner.reset()) {
            Ok(reset) => reset,
            Err(source) if reports_unchanged(&source) => return Err(source),
            Err(source) => {
                self.disposition = MutationDisposition::ProviderUnknown;
                return Err(environment_operation_error(
                    EnvironmentOperation::Reset,
                    MutationDisposition::ProviderUnknown,
                    source,
                ));
            }
        };
        self.disposition = MutationDisposition::Unchanged;
        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.ensure_not_closed(EnvironmentOperation::Reset)?;
        let reset = match catch_provider_call(EnvironmentOperation::Reset, || {
            self.inner.reset_with(options)
        }) {
            Ok(reset) => reset,
            Err(source) if reports_unchanged(&source) => return Err(source),
            Err(source) => {
                self.disposition = MutationDisposition::ProviderUnknown;
                return Err(environment_operation_error(
                    EnvironmentOperation::Reset,
                    MutationDisposition::ProviderUnknown,
                    source,
                ));
            }
        };
        self.disposition = MutationDisposition::Unchanged;
        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn render(&mut self) -> Result<RenderOutput> {
        self.ensure_not_closed(EnvironmentOperation::Render)?;
        if !matches!(self.disposition, MutationDisposition::Unchanged) {
            return Err(environment_operation_error(
                EnvironmentOperation::Render,
                self.disposition,
                GymnasiumError::EnvLifecycleError(
                    "render called while ActionRepeat is poisoned; call reset first".to_string(),
                ),
            ));
        }
        match catch_provider_call(EnvironmentOperation::Render, || self.inner.render()) {
            Ok(render) => Ok(render),
            Err(source) => {
                self.disposition = MutationDisposition::ProviderUnknown;
                Err(environment_operation_error(
                    EnvironmentOperation::Render,
                    MutationDisposition::ProviderUnknown,
                    source,
                ))
            }
        }
    }

    fn render_fps(&self) -> Option<u32> {
        self.inner.render_fps()
    }

    fn close(&mut self) -> Result<()> {
        if self.close_attempted {
            if self.close_failed {
                return Err(environment_operation_error(
                    EnvironmentOperation::Close,
                    MutationDisposition::Closed,
                    GymnasiumError::EnvLifecycleError(
                        "close called after a failed close attempt".to_string(),
                    ),
                ));
            }
            return Ok(());
        }

        self.close_attempted = true;
        self.disposition = MutationDisposition::Closed;
        match catch_provider_call(EnvironmentOperation::Close, || self.inner.close()) {
            Ok(()) => Ok(()),
            Err(source) => {
                self.close_failed = true;
                Err(environment_operation_error(
                    EnvironmentOperation::Close,
                    MutationDisposition::ProviderUnknown,
                    source,
                ))
            }
        }
    }
}

#[cfg(all(test, feature = "ndarray"))]
mod tests {
    use super::*;
    use crate::env::EnvConfig;
    use crate::space::BoxSpace;

    type Obs = ndarray::Array<f32, ndarray::IxDyn>;

    /// Deterministic counter env: each step increments `state`, rewards `state as f32`, observes
    /// `[state as f32]`, and reports its state under `"state"`. It optionally ends at a configured
    /// state and optionally stamps a configured raw [`ELAPSED_STEPS_KEY`] value into every step's
    /// info (to exercise the adapter's inner-value validation without a real nested aggregator).
    #[derive(Clone, Copy, Default)]
    struct StepCounterConfig {
        terminal_at: Option<u64>,
        truncate_at: Option<u64>,
        raw_elapsed: Option<u64>,
        raw_reward: Option<f32>,
        signed_elapsed: bool,
    }

    impl EnvConfig for StepCounterConfig {}

    struct StepCounterEnv {
        cfg: StepCounterConfig,
        state: u64,
        action_space: BoxSpace<f32>,
        observation_space: BoxSpace<f32>,
    }

    impl Env for StepCounterEnv {
        type DType = f32;
        type TensorLike = Obs;
        type ActionDType = f32;
        type ActionTensorLike = Obs;
        type Config = StepCounterConfig;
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

        fn new(cfg: Self::Config) -> Result<Self>
        where
            Self: Sized,
        {
            Ok(Self {
                cfg,
                state: 0,
                action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
                observation_space: BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0)?,
            })
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
        where
            Self: Sized,
        {
            self.state += 1;
            let mut info = Info::new();
            info.insert("state", self.state);
            if let Some(raw) = self.cfg.raw_elapsed {
                info.insert(ELAPSED_STEPS_KEY, raw);
            }
            if self.cfg.signed_elapsed {
                info.insert(ELAPSED_STEPS_KEY, 1_i64);
            }
            Ok(StepReturn {
                observation: obs(self.state),
                reward: self.cfg.raw_reward.unwrap_or(self.state as f32),
                terminated: self.cfg.terminal_at == Some(self.state),
                truncated: self.cfg.truncate_at == Some(self.state),
                info,
            })
        }

        fn reset(&mut self) -> Result<ResetReturn<Self>>
        where
            Self: Sized,
        {
            self.state = 0;
            Ok(ResetReturn {
                observation: obs(0),
                info: Info::new(),
            })
        }
    }

    fn obs(state: u64) -> Obs {
        ndarray::Array::from_shape_vec(ndarray::IxDyn(&[1]), vec![state as f32])
            .expect("valid test array")
    }

    fn action() -> Obs {
        ndarray::Array::from_shape_vec(ndarray::IxDyn(&[1]), vec![0.0]).expect("valid test array")
    }

    fn repeat_over(cfg: StepCounterConfig, repeat: u64) -> ActionRepeat<StepCounterEnv> {
        let env = StepCounterEnv::new(cfg).expect("env construction");
        ActionRepeat::try_new(env, repeat).expect("nonzero repeat")
    }

    fn elapsed(info: &Info) -> Option<&InfoValue> {
        info.get(ELAPSED_STEPS_KEY)
    }

    #[test]
    fn full_repeat_sums_rewards_and_reports_total_sub_steps() {
        let mut env = repeat_over(StepCounterConfig::default(), 3);
        env.reset().expect("reset succeeds");

        let step = env.step(action()).expect("step succeeds");
        assert_eq!(step.reward, 1.0 + 2.0 + 3.0);
        assert_eq!(elapsed(&step.info), Some(&InfoValue::U64(3)));
        assert_eq!(
            step.observation,
            obs(3),
            "observation is the 3rd sub-step's"
        );
        assert!(!step.terminated);
        assert!(!step.truncated);
    }

    #[test]
    fn early_termination_stops_the_repeat_loop() {
        let mut env = repeat_over(
            StepCounterConfig {
                terminal_at: Some(2),
                ..StepCounterConfig::default()
            },
            3,
        );
        env.reset().expect("reset succeeds");

        let step = env.step(action()).expect("step succeeds");
        assert!(step.terminated);
        assert!(!step.truncated);
        assert_eq!(
            step.reward,
            1.0 + 2.0,
            "only the 2 executed sub-steps count"
        );
        assert_eq!(elapsed(&step.info), Some(&InfoValue::U64(2)));
        assert_eq!(step.observation, obs(2));
    }

    #[test]
    fn truncation_stops_the_repeat_loop_identically() {
        let mut env = repeat_over(
            StepCounterConfig {
                truncate_at: Some(2),
                ..StepCounterConfig::default()
            },
            3,
        );
        env.reset().expect("reset succeeds");

        let step = env.step(action()).expect("step succeeds");
        assert!(step.truncated);
        assert!(!step.terminated);
        assert_eq!(step.reward, 1.0 + 2.0);
        assert_eq!(elapsed(&step.info), Some(&InfoValue::U64(2)));
        assert_eq!(step.observation, obs(2));
    }

    #[test]
    fn nested_action_repeat_sums_inner_elapsed_counts() {
        let inner = repeat_over(StepCounterConfig::default(), 2);
        let mut env = ActionRepeat::try_new(inner, 3).expect("nonzero repeat");
        env.reset().expect("reset succeeds");

        let step = env.step(action()).expect("step succeeds");
        assert_eq!(
            elapsed(&step.info),
            Some(&InfoValue::U64(6)),
            "each outer sub-step contributes the inner emitter's own count of 2"
        );
        assert_eq!(step.reward, (1..=6).sum::<u64>() as f32);
        assert_eq!(step.observation, obs(6));
    }

    #[test]
    fn zero_or_non_u64_inner_elapsed_value_is_refused() {
        let mut zero = repeat_over(
            StepCounterConfig {
                raw_elapsed: Some(0),
                ..StepCounterConfig::default()
            },
            2,
        );
        zero.reset().expect("reset succeeds");
        let error = match zero.step(action()) {
            Ok(_) => panic!("zero inner count must be refused"),
            Err(error) => error,
        };
        assert!(error.to_string().contains(ELAPSED_STEPS_KEY));

        let mut signed = repeat_over(
            StepCounterConfig {
                signed_elapsed: true,
                ..StepCounterConfig::default()
            },
            2,
        );
        signed.reset().expect("reset succeeds");
        let error = match signed.step(action()) {
            Ok(_) => panic!("non-U64 inner value must be refused"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("nonzero InfoValue::U64"));
    }

    #[test]
    fn repeat_of_one_still_emits_the_key() {
        let mut env = repeat_over(StepCounterConfig::default(), 1);
        env.reset().expect("reset succeeds");
        let step = env.step(action()).expect("step succeeds");
        assert_eq!(elapsed(&step.info), Some(&InfoValue::U64(1)));

        // With an aggregating inner emitter, the single sub-step's OWN count passes through
        // (overwritten into the key, not added to it).
        let inner = repeat_over(StepCounterConfig::default(), 4);
        let mut env = ActionRepeat::try_new(inner, 1).expect("nonzero repeat");
        env.reset().expect("reset succeeds");
        let step = env.step(action()).expect("step succeeds");
        assert_eq!(elapsed(&step.info), Some(&InfoValue::U64(4)));
    }

    #[test]
    fn zero_repeat_is_rejected_at_construction() {
        let env = StepCounterEnv::new(StepCounterConfig::default()).expect("env construction");
        let error = match ActionRepeat::try_new(env, 0) {
            Ok(_) => panic!("repeat = 0 must be rejected"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("at least 1"));
    }

    #[test]
    fn finite_reward_overflow_keeps_float_semantics_and_elapsed_metadata() {
        let mut env = repeat_over(
            StepCounterConfig {
                raw_reward: Some(f32::MAX),
                ..StepCounterConfig::default()
            },
            2,
        );
        env.reset().expect("reset succeeds");

        let step = env
            .step(action())
            .expect("Gymnasium-compatible float overflow stays representable");
        assert_eq!(step.reward, f32::INFINITY);
        assert_eq!(elapsed(&step.info), Some(&InfoValue::U64(2)));
    }

    #[test]
    fn elapsed_overflow_is_explicit_and_requires_reset() {
        let mut env = repeat_over(
            StepCounterConfig {
                raw_elapsed: Some(u64::MAX),
                ..StepCounterConfig::default()
            },
            2,
        );
        env.reset().expect("reset succeeds");

        let error = match env.step(action()) {
            Ok(_) => panic!("elapsed overflow must not be silently wrapped or saturated"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("elapsed-step count overflow"));
        assert_eq!(env.disposition(), MutationDisposition::Poisoned);
        assert!(
            env.step(action()).is_err(),
            "poisoned repeat must reject stepping"
        );

        env.reset().expect("reset recovers the poisoned repeat");
        assert_eq!(env.disposition(), MutationDisposition::Unchanged);
        assert!(
            env.step(action()).is_err(),
            "overflow remains reproducible after reset"
        );
    }
}
