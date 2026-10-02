//! Reward-normalization [`Wrapper`].

use core::marker::PhantomData;

use num_traits::{Float, ToPrimitive};

use crate::{
    GymnasiumError, Result,
    env::Env,
    wrappers::Wrapper,
    wrappers::stats::{
        RunningMeanStd, checked_discounted_return, checked_next_count, checked_scale_value,
        checked_welford_update, validate_epsilon, validate_gamma,
    },
};

/// A [`Wrapper`] that rescales each reward by the running standard deviation of the
/// **discounted return**, not the raw reward. The analogue of Gymnasium's `NormalizeReward`.
///
/// Unlike [`super::normalize::NormalizeObservation`], which Welfords the raw observation
/// directly, this wrapper maintains a running discounted return
/// `discounted_return = discounted_return * gamma + reward` and folds that series into a
/// Welford mean/variance estimator. Each reward is then rescaled as
/// `reward / sqrt(Var(discounted_return) + epsilon)`.
///
/// The `mean`/`m2`/`count` statistics accumulate across episodes and are never reset, matching
/// Gymnasium; only the per-episode `discounted_return` accumulator is reset by
/// [`Wrapper::post_reset`]. Non-finite rewards are rejected before either the reward or running
/// state is changed.
///
/// The statistics start empty, whereas Gymnasium seeds its estimator with variance 1 at count
/// `1e-4`. The two agree once samples dominate that prior, but while the observed variance is
/// still zero (the first reward, or a run of identical returns) this wrapper divides by
/// `sqrt(epsilon)`: with the default epsilon the first reward is scaled by `1e4`, where
/// Gymnasium scales a unit reward by about 70.
///
/// The return also restarts at a different point. Gymnasium computes
/// `discounted_return * gamma * (1 - terminated) + reward` and never clears it on reset: a
/// terminating step contributes its reward alone, that value carries into the next episode's
/// first step, and a truncated episode's return carries over unchanged. This wrapper adds every
/// reward to the discounted running return, terminal steps included, and restarts the return
/// from zero at every reset, after a termination or a truncation. With a constant reward of 1,
/// `gamma = 0.99` and episodes that terminate after three steps, Gymnasium folds
/// `1, 1.99, 1, 1.99, 2.9701, 1, ...` into its variance, where this wrapper folds
/// `1, 1.99, 2.9701, 1, 1.99, 2.9701, ...`.
///
/// [`set_update_running_mean(false)`](NormalizeReward::set_update_running_mean) freezes statistics for evaluation.
/// Changing mode starts a new discounted-return segment; snapshot fields remain unchanged.
pub struct NormalizeReward<E: Env> {
    discounted_return: f64,
    mean: f64,
    m2: f64,
    count: u64,
    gamma: f64,
    epsilon: f64,
    update_running_mean: bool,
    marker: PhantomData<fn() -> E>,
}

/// A checkpointable snapshot of [`NormalizeReward`]'s running statistics.
///
/// Obtained via [`NormalizeReward::state`] and installed via [`NormalizeReward::set_state`] so a
/// training run can persist and resume the reward-normalization statistics — including the
/// in-flight per-episode discounted-return accumulator — across a process restart instead of
/// silently restarting them from scratch.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizeRewardState {
    /// Per-episode discounted return accumulator (the value [`Wrapper::post_reset`] zeroes).
    pub discounted_return: f64,
    /// Running mean of the discounted return.
    pub mean: f64,
    /// Welford `m2` (sum of squared differences from the running mean) of the discounted return.
    pub m2: f64,
    /// Number of discounted returns folded into the running statistics so far.
    pub count: u64,
}

impl<E: Env> NormalizeReward<E> {
    /// Create a normalizer with the default discount factor (`0.99`) and numerical-stability
    /// epsilon (`1e-8`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            discounted_return: 0.0,
            mean: 0.0,
            m2: 0.0,
            count: 0,
            gamma: 0.99,
            epsilon: 1e-8,
            update_running_mean: true,
            marker: PhantomData,
        }
    }

    /// Set the discount factor used to accumulate the running discounted return.
    ///
    /// This legacy fluent builder retains source compatibility. Use
    /// [`NormalizeReward::try_with_gamma`] when invalid configuration should be rejected at
    /// construction time; an invalid value supplied here is rejected by the next fallible
    /// wrapper operation.
    #[must_use]
    pub fn with_gamma(mut self, gamma: f64) -> Self {
        self.gamma = gamma;
        self
    }

    /// Set gamma while rejecting values outside the `[0, 1)` discount interval immediately.
    pub fn try_with_gamma(mut self, gamma: f64) -> Result<Self> {
        validate_gamma(gamma)?;
        self.gamma = gamma;
        Ok(self)
    }

    /// Set the numerical-stability epsilon added to the variance before the square root.
    ///
    /// This legacy fluent builder retains source compatibility. Use
    /// [`NormalizeReward::try_with_epsilon`] for immediate validation.
    #[must_use]
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Set epsilon while rejecting non-finite or non-positive values immediately.
    pub fn try_with_epsilon(mut self, epsilon: f64) -> Result<Self> {
        validate_epsilon(epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Number of discounted returns folded into the running statistics so far.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Whether rewards update the running statistics (`true`, the default).
    #[must_use]
    pub const fn update_running_mean(&self) -> bool {
        self.update_running_mean
    }

    /// Freeze (`false`) or resume (`true`) reward-statistic updates.
    ///
    /// Frozen rewards use `reward / sqrt(m2/count + epsilon)` without advancing statistics or
    /// accumulating evaluation returns. With no samples, finite rewards pass through unchanged.
    /// Input, configuration and output-dtype validation still apply. Reset still clears the
    /// discounted return; explicitly restored state otherwise remains untouched while frozen.
    ///
    /// **Changing mode clears the discounted return**, retaining mean, m2 and count. Calling
    /// this with the current mode is idempotent. Resume starts a fresh return segment, so an
    /// evaluation interval cannot silently join two pieces of a training episode. Switch at
    /// episode boundaries, or use separate evaluation/training instances to preserve a paused
    /// episode. To resume a saved training trajectory, enable updates before restoring its state
    /// and the corresponding environment position. To evaluate, restore and then freeze.
    ///
    /// Mode, gamma and epsilon remain caller-owned configuration, outside [`NormalizeRewardState`].
    /// [`Self::set_state`] does not change this mode.
    pub fn set_update_running_mean(&mut self, update_running_mean: bool) {
        if self.update_running_mean != update_running_mean {
            self.discounted_return = 0.0;
            self.update_running_mean = update_running_mean;
        }
    }

    fn validate_configuration(&self) -> Result<()> {
        validate_gamma(self.gamma)?;
        validate_epsilon(self.epsilon)
    }

    /// Snapshot the running statistics (including the in-flight per-episode discounted-return
    /// accumulator) for checkpointing.
    #[must_use]
    pub fn state(&self) -> NormalizeRewardState {
        NormalizeRewardState {
            discounted_return: self.discounted_return,
            mean: self.mean,
            m2: self.m2,
            count: self.count,
        }
    }

    /// Restore previously snapshotted running statistics, e.g. when resuming training from a
    /// checkpoint.
    ///
    /// Every field of [`NormalizeRewardState`] is a scalar, so unlike
    /// [`super::normalize::NormalizeObservation::set_state`] there is no dimensionality to
    /// validate. Finite values, non-negative `m2`, and a coherent zero-count state are checked
    /// before any field is installed.
    pub fn set_state(&mut self, state: NormalizeRewardState) -> Result<()> {
        if !state.discounted_return.is_finite() {
            return Err(GymnasiumError::ValueError(
                "NormalizeReward discounted return must be finite".to_string(),
            ));
        }
        if state.count == 0 && state.discounted_return != 0.0 {
            return Err(GymnasiumError::ValueError(
                "NormalizeReward count is zero but discounted return is non-zero".to_string(),
            ));
        }
        let staged = RunningMeanStd::from_parts(vec![state.mean], vec![state.m2], state.count)?;
        self.discounted_return = state.discounted_return;
        self.mean = staged.mean()[0];
        self.m2 = staged.m2()[0];
        self.count = staged.count();
        Ok(())
    }
}

impl<E: Env> Default for NormalizeReward<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: Env> Wrapper<E> for NormalizeReward<E> {
    fn pre_step(&mut self, _env: &E) -> Result<()> {
        self.validate_configuration()
    }

    fn wrap_reward(&mut self, _env: &E, reward: &mut E::RewardType) -> Result<()> {
        self.validate_configuration()?;
        if !reward.is_finite() {
            return Err(GymnasiumError::ValueError(
                "NormalizeReward reward must be finite".to_string(),
            ));
        }
        let r = reward.to_f64().ok_or_else(|| {
            GymnasiumError::TypeError("NormalizeReward reward cannot be converted to f64".into())
        })?;
        if !r.is_finite() {
            return Err(GymnasiumError::ValueError(
                "NormalizeReward reward must be finite".to_string(),
            ));
        }
        // Fold the discounted return with the shared scalar Welford arithmetic. Keeping the
        // scalar fields in their native form avoids constructing one-element vectors on every
        // reward while retaining the same validation and commit ordering.
        let (discounted_return, next_mean, next_m2, next_count) = if self.update_running_mean {
            let discounted_return =
                checked_discounted_return(self.discounted_return, self.gamma, r)?;
            let next_count = checked_next_count(self.count)?;
            let (next_mean, next_m2) =
                checked_welford_update(self.mean, self.m2, next_count, discounted_return, 0)?;
            (discounted_return, next_mean, next_m2, next_count)
        } else {
            (self.discounted_return, self.mean, self.m2, self.count)
        };

        // Unlike `NormalizeObservation`, the reward itself (not the discounted return) is
        // rescaled, and only by the running standard deviation — no mean-centering — so this
        // does not go through `RunningMeanStd::normalize_in_place`.
        let normalized = checked_scale_value(r, next_m2, next_count, self.epsilon)?;
        let converted = num_traits::cast::<f64, E::RewardType>(normalized).ok_or_else(|| {
            GymnasiumError::TypeError(
                "NormalizeReward normalized value cannot be represented by the reward dtype"
                    .to_string(),
            )
        })?;
        if !converted.is_finite() {
            return Err(GymnasiumError::ValueError(
                "NormalizeReward normalized reward became non-finite".to_string(),
            ));
        }

        *reward = converted;
        self.discounted_return = discounted_return;
        self.mean = next_mean;
        self.m2 = next_m2;
        self.count = next_count;
        Ok(())
    }

    fn post_reset(&mut self, _env: &E) -> Result<()> {
        self.validate_configuration()?;
        self.discounted_return = 0.0;
        Ok(())
    }

    fn pre_reset(&mut self, _env: &E) -> Result<()> {
        self.validate_configuration()
    }
}

#[cfg(test)]
mod tests {
    #[cfg(any(feature = "ndarray", feature = "serde"))]
    use super::*;
    #[cfg(feature = "ndarray")]
    use crate::env::{EnvConfig, ResetReturn, StepReturn};
    #[cfg(feature = "ndarray")]
    use crate::space::BoxSpace;

    #[cfg(feature = "ndarray")]
    #[derive(Clone, Copy)]
    struct TestEnvConfig;

    #[cfg(feature = "ndarray")]
    impl EnvConfig for TestEnvConfig {}

    #[cfg(feature = "ndarray")]
    type Obs = ndarray::Array<f32, ndarray::IxDyn>;

    /// Minimal [`Env`] used to exercise [`NormalizeReward`] directly against hand-built rewards;
    /// its `step`/`reset` are never called.
    #[cfg(feature = "ndarray")]
    struct TestEnv {
        action_space: BoxSpace<f32>,
        observation_space: BoxSpace<f32>,
    }

    #[cfg(feature = "ndarray")]
    impl Env for TestEnv {
        type DType = f32;
        type TensorLike = Obs;
        type ActionDType = f32;
        type ActionTensorLike = Obs;
        type Config = TestEnvConfig;
        type ActionSpace = BoxSpace<f32>;
        type ObservationSpace = BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = ();

        fn action_space(&self) -> &Self::ActionSpace {
            &self.action_space
        }

        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.observation_space
        }

        fn new(_cfg: Self::Config) -> Result<Self>
        where
            Self: Sized,
        {
            Ok(Self {
                action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
                observation_space: BoxSpace::new_identical_bounds(vec![1], -10.0, 10.0)?,
            })
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
        where
            Self: Sized,
        {
            unimplemented!("not exercised by NormalizeReward tests")
        }

        fn reset(&mut self) -> Result<ResetReturn<Self>>
        where
            Self: Sized,
        {
            unimplemented!("not exercised by NormalizeReward tests")
        }
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn accumulates_discounted_return_across_steps() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeReward::<TestEnv>::new().with_gamma(0.5);

        let mut first = 2.0_f32;
        wrapper
            .wrap_reward(&env, &mut first)
            .expect("first reward normalizes");
        assert_eq!(
            wrapper.discounted_return, 2.0,
            "discounted_return = 0 * gamma + reward"
        );

        let mut second = 4.0_f32;
        wrapper
            .wrap_reward(&env, &mut second)
            .expect("second reward normalizes");
        assert_eq!(
            wrapper.discounted_return,
            2.0 * 0.5 + 4.0,
            "discounted_return = previous * gamma + reward"
        );
        assert_eq!(wrapper.count(), 2);
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn post_reset_zeros_discounted_return_but_keeps_running_stats() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeReward::<TestEnv>::new();

        let mut reward = 2.0_f32;
        wrapper
            .wrap_reward(&env, &mut reward)
            .expect("reward normalizes");
        assert_ne!(wrapper.discounted_return, 0.0);
        let count_before = wrapper.count();

        wrapper.post_reset(&env).expect("post_reset succeeds");

        assert_eq!(
            wrapper.discounted_return, 0.0,
            "discounted_return resets to 0 on post_reset"
        );
        assert_eq!(
            wrapper.count(),
            count_before,
            "running statistics must persist across episodes"
        );
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn post_reset_rejects_invalid_configuration_before_mutation() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");

        for mut wrapper in [
            NormalizeReward::<TestEnv>::new().with_gamma(f64::NAN),
            NormalizeReward::<TestEnv>::new().with_epsilon(0.0),
        ] {
            wrapper.discounted_return = 3.5;
            let before = wrapper.state();
            let error = wrapper
                .post_reset(&env)
                .expect_err("invalid configuration must reject reset");

            assert!(matches!(error, GymnasiumError::ValueError(_)));
            assert_eq!(wrapper.state(), before);
        }
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn non_finite_reward_is_rejected_before_mutation() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeReward::<TestEnv>::new();

        // Seed the running mean/variance with a couple of ordinary rewards.
        let mut first = 1.0_f32;
        wrapper
            .wrap_reward(&env, &mut first)
            .expect("normal reward must normalize successfully");
        let mut second = 2.0_f32;
        wrapper
            .wrap_reward(&env, &mut second)
            .expect("normal reward must normalize successfully");

        let state_before = wrapper.state();
        let mut nan_reward = f32::NAN;
        let error = wrapper
            .wrap_reward(&env, &mut nan_reward)
            .expect_err("a NaN reward must be rejected");
        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert!(nan_reward.is_nan(), "the rejected value is unchanged");
        assert_eq!(wrapper.state(), state_before);

        let mut infinite_reward = f32::INFINITY;
        let error = wrapper
            .wrap_reward(&env, &mut infinite_reward)
            .expect_err("an infinite reward must be rejected");
        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert!(infinite_reward.is_infinite());
        assert_eq!(wrapper.state(), state_before);
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn state_round_trip_reproduces_bit_identical_normalization() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        let mut original = NormalizeReward::<TestEnv>::new().with_gamma(0.9);

        // Fold a handful of rewards into the running statistics, across an episode boundary.
        for reward in [1.0_f32, 2.0, -0.5] {
            let mut r = reward;
            original
                .wrap_reward(&env, &mut r)
                .expect("reward must normalize successfully");
        }
        original.post_reset(&env).expect("post_reset succeeds");
        original
            .wrap_reward(&env, &mut 0.75_f32)
            .expect("reward must normalize successfully");

        // Snapshot mid-training, then restore onto a completely fresh wrapper.
        let snapshot = original.state();
        let mut restored = NormalizeReward::<TestEnv>::new().with_gamma(0.9);
        restored
            .set_state(snapshot.clone())
            .expect("restoring a freshly snapshotted state must succeed");
        assert_eq!(
            restored.state(),
            snapshot,
            "state() immediately after set_state() must equal the snapshot"
        );

        // Drive both wrappers with an identical subsequent reward and compare bit-for-bit.
        let mut original_next = 3.0_f32;
        let mut restored_next = 3.0_f32;
        original
            .wrap_reward(&env, &mut original_next)
            .expect("original wrapper must normalize successfully");
        restored
            .wrap_reward(&env, &mut restored_next)
            .expect("restored wrapper must normalize successfully");

        assert_eq!(
            original_next.to_bits(),
            restored_next.to_bits(),
            "restored wrapper must reproduce bit-identical output"
        );
        assert_eq!(
            original.state(),
            restored.state(),
            "running statistics must stay in lockstep after the restore"
        );
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn set_state_rejects_non_finite_statistics_without_mutation() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeReward::<TestEnv>::new();
        let mut reward = 1.0_f32;
        wrapper
            .wrap_reward(&env, &mut reward)
            .expect("reward must normalize successfully");
        let before = wrapper.state();

        let error = wrapper
            .set_state(NormalizeRewardState {
                discounted_return: 0.0,
                mean: f64::NAN,
                m2: 0.0,
                count: 1,
            })
            .expect_err("non-finite restored statistics must be rejected");

        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert_eq!(wrapper.state(), before);
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn set_state_rejects_non_finite_discounted_return_without_mutation() {
        let mut wrapper = NormalizeReward::<TestEnv>::new();
        let valid = NormalizeRewardState {
            discounted_return: 2.5,
            mean: 1.0,
            m2: 3.0,
            count: 2,
        };
        wrapper
            .set_state(valid.clone())
            .expect("a finite restored state must be accepted");

        for discounted_return in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = wrapper
                .set_state(NormalizeRewardState {
                    discounted_return,
                    ..valid.clone()
                })
                .expect_err("a non-finite restored discounted return must be rejected");

            assert!(matches!(error, GymnasiumError::ValueError(_)));
            assert_eq!(
                wrapper.state(),
                valid,
                "rejected discounted return must preserve the prior valid state"
            );
        }
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn try_builders_reject_non_finite_configuration() {
        assert!(matches!(
            NormalizeReward::<TestEnv>::new().try_with_gamma(f64::INFINITY),
            Err(GymnasiumError::ValueError(_))
        ));
        assert!(matches!(
            NormalizeReward::<TestEnv>::new().try_with_epsilon(f64::NAN),
            Err(GymnasiumError::ValueError(_))
        ));
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn gamma_outside_the_unit_interval_is_rejected_before_mutation() {
        // A discount factor is only meaningful within [0, 1): gamma >= 1 makes the
        // running discounted return diverge and a negative gamma flips its sign.
        for gamma in [1.0, 1.5, -0.1] {
            assert!(
                matches!(
                    NormalizeReward::<TestEnv>::new().try_with_gamma(gamma),
                    Err(GymnasiumError::ValueError(_))
                ),
                "gamma {gamma} must be rejected by try_with_gamma"
            );
        }
        assert!(
            NormalizeReward::<TestEnv>::new()
                .try_with_gamma(0.0)
                .is_ok()
        );
        assert!(
            NormalizeReward::<TestEnv>::new()
                .try_with_gamma(0.99)
                .is_ok()
        );

        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeReward::<TestEnv>::new().with_gamma(1.0);
        let before = wrapper.state();
        let mut reward = 1.0_f32;
        let error = wrapper
            .wrap_reward(&env, &mut reward)
            .expect_err("gamma = 1.0 must be rejected before any mutation");
        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert_eq!(reward, 1.0, "the rejected reward is unchanged");
        assert_eq!(wrapper.state(), before, "wrapper state is unchanged");
    }

    #[cfg(feature = "serde")]
    #[test]
    fn state_serde_round_trip() {
        let state = NormalizeRewardState {
            discounted_return: 1.25,
            mean: 0.5,
            m2: 3.75,
            count: 9,
        };

        let json = serde_json::to_string(&state).expect("state must serialize");
        assert_eq!(
            json,
            r#"{"discounted_return":1.25,"mean":0.5,"m2":3.75,"count":9}"#
        );
        let restored: NormalizeRewardState =
            serde_json::from_str(&json).expect("state must deserialize");

        assert_eq!(state, restored, "serde round-trip must be lossless");
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn frozen_reward_keeps_fixed_scale_and_starts_a_new_training_segment() {
        let env = TestEnv::new(TestEnvConfig).unwrap();
        let mut wrapper = NormalizeReward::<TestEnv>::new().with_gamma(0.5);
        assert!(wrapper.update_running_mean());
        for mut reward in [2.0, 4.0] {
            wrapper.wrap_reward(&env, &mut reward).unwrap();
        }
        let training = wrapper.state();
        assert_eq!(training.discounted_return, 5.0);
        wrapper.set_update_running_mean(true);
        assert_eq!(
            wrapper.state(),
            training,
            "same mode keeps an in-flight return"
        );
        wrapper.set_update_running_mean(false);
        assert!(!wrapper.update_running_mean());
        let frozen = NormalizeRewardState {
            discounted_return: 0.0,
            ..training
        };
        assert_eq!(wrapper.state(), frozen);
        for raw in [2.0_f32, 4.0, -3.0] {
            let mut reward = raw;
            wrapper.wrap_reward(&env, &mut reward).unwrap();
            let expected = (f64::from(raw) / (2.25_f64 + 1e-8).sqrt()) as f32;
            assert_eq!(reward.to_bits(), expected.to_bits());
            assert_eq!(wrapper.state(), frozen);
        }
        wrapper.set_update_running_mean(true);
        let mut reward = 10.0;
        wrapper.wrap_reward(&env, &mut reward).unwrap();
        assert_eq!(
            wrapper.state().discounted_return,
            10.0,
            "evaluation rewards must not seed training returns"
        );
        assert_eq!(wrapper.count(), 3);
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn frozen_reward_fresh_identity_and_restore_keep_zero_count_coherent() {
        let env = TestEnv::new(TestEnvConfig).unwrap();
        let mut wrapper = NormalizeReward::<TestEnv>::new();
        wrapper.set_update_running_mean(false);
        let before = wrapper.state();
        for raw in [0.0_f32, -0.0, -2.0, f32::MAX] {
            let mut reward = raw;
            wrapper.wrap_reward(&env, &mut reward).unwrap();
            assert_eq!(reward.to_bits(), raw.to_bits());
            assert_eq!(wrapper.state(), before);
        }
        wrapper.set_state(before).unwrap();
        assert!(
            !wrapper.update_running_mean(),
            "restore must not enable updates"
        );
        wrapper
            .set_state(NormalizeRewardState {
                discounted_return: 9.0,
                mean: 3.0,
                m2: 4.0,
                count: 2,
            })
            .unwrap();
        let restored = wrapper.state();
        wrapper.set_update_running_mean(false);
        assert_eq!(
            wrapper.state(),
            restored,
            "repeated mode selection is idempotent"
        );
        let mut reward = 2.0;
        wrapper.wrap_reward(&env, &mut reward).unwrap();
        assert_eq!(wrapper.state(), restored);
        wrapper.post_reset(&env).unwrap();
        assert_eq!(
            wrapper.state(),
            NormalizeRewardState {
                discounted_return: 0.0,
                ..restored
            }
        );
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn frozen_reward_rejections_preserve_input_and_statistics() {
        let env = TestEnv::new(TestEnvConfig).unwrap();
        let mut wrapper = NormalizeReward::<TestEnv>::new().with_epsilon(1e-12);
        wrapper
            .set_state(NormalizeRewardState {
                discounted_return: 0.0,
                mean: 0.0,
                m2: 0.0,
                count: 2,
            })
            .unwrap();
        wrapper.set_update_running_mean(false);
        let before = wrapper.state();
        for raw in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            let mut reward = raw;
            assert!(wrapper.wrap_reward(&env, &mut reward).is_err());
            assert_eq!(reward.to_bits(), raw.to_bits());
            assert_eq!(wrapper.state(), before);
        }
        for mut invalid in [
            NormalizeReward::<TestEnv>::new().with_gamma(f64::NAN),
            NormalizeReward::<TestEnv>::new().with_epsilon(0.0),
        ] {
            invalid.set_update_running_mean(false);
            let before = invalid.state();
            let mut reward = 1.0;
            assert!(invalid.wrap_reward(&env, &mut reward).is_err());
            assert_eq!(reward, 1.0);
            assert_eq!(invalid.state(), before);
        }
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn frozen_reward_does_not_advance_saturated_counts() {
        let env = TestEnv::new(TestEnvConfig).unwrap();
        let mut wrapper = NormalizeReward::<TestEnv>::new();
        wrapper
            .set_state(NormalizeRewardState {
                discounted_return: 1.0,
                mean: 0.0,
                m2: 0.0,
                count: u64::MAX,
            })
            .unwrap();
        wrapper.set_update_running_mean(false);
        let before = wrapper.state();
        let mut reward = 1.0;
        wrapper.wrap_reward(&env, &mut reward).unwrap();
        assert_eq!(reward, 10_000.0);
        assert_eq!(wrapper.state(), before);
        wrapper.set_update_running_mean(true);
        let mut reward = 1.0;
        assert!(wrapper.wrap_reward(&env, &mut reward).is_err());
        assert_eq!(reward, 1.0);
        assert_eq!(wrapper.state(), before);
    }
}
