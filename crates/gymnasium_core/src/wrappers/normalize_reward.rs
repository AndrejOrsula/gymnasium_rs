//! Reward-normalization [`Wrapper`].

use core::marker::PhantomData;

use num_traits::ToPrimitive;

use crate::{env::Env, wrappers::stats::RunningMeanStd, wrappers::Wrapper, Result};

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
/// [`Wrapper::post_reset`].
pub struct NormalizeReward<E: Env> {
    discounted_return: f64,
    mean: f64,
    m2: f64,
    count: u64,
    gamma: f64,
    epsilon: f64,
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
            marker: PhantomData,
        }
    }

    /// Set the discount factor used to accumulate the running discounted return.
    #[must_use]
    pub fn with_gamma(mut self, gamma: f64) -> Self {
        self.gamma = gamma;
        self
    }

    /// Set the numerical-stability epsilon added to the variance before the square root.
    #[must_use]
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Number of discounted returns folded into the running statistics so far.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.count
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
    /// validate; this always succeeds. It returns `Result` rather than `()` to keep the two
    /// wrappers' checkpointing APIs uniform.
    pub fn set_state(&mut self, state: NormalizeRewardState) -> Result<()> {
        self.discounted_return = state.discounted_return;
        self.mean = state.mean;
        self.m2 = state.m2;
        self.count = state.count;
        Ok(())
    }
}

impl<E: Env> Default for NormalizeReward<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: Env> Wrapper<E> for NormalizeReward<E> {
    fn wrap_reward(&mut self, _env: &E, reward: &mut E::RewardType) -> Result<()> {
        let r = reward.to_f64().unwrap_or(0.0);
        if r.is_nan() {
            // Skip folding a NaN reward into `discounted_return`/the Welford estimator:
            // `discounted_return` carries state across steps (`* gamma + reward`), so a NaN
            // reward would otherwise poison every subsequent step's discounted return forever.
            // Leave the already-NaN reward as-is rather than trying to "fix" upstream NaN.
            return Ok(());
        }
        let discounted_return = self.discounted_return * self.gamma + r;

        // Fold the discounted return (a single scalar, i.e. a dim-1 sample) into the shared
        // Welford estimator; `mean[0]`/`m2[0]` map directly onto this wrapper's scalar
        // `mean`/`m2` fields.
        let mut staged = RunningMeanStd::from_parts(vec![self.mean], vec![self.m2], self.count)?;
        staged.update(&[discounted_return])?;

        // Unlike `NormalizeObservation`, the reward itself (not the discounted return) is
        // rescaled, and only by the running standard deviation — no mean-centering — so this
        // does not go through `RunningMeanStd::normalize_in_place`.
        let variance = staged.m2()[0] / staged.count() as f64;
        let normalized = r / (variance + self.epsilon).sqrt();
        if let Some(converted) = num_traits::cast(normalized) {
            *reward = converted;
        }

        self.discounted_return = discounted_return;
        self.mean = staged.mean()[0];
        self.m2 = staged.m2()[0];
        self.count = staged.count();
        Ok(())
    }

    fn post_reset(&mut self, _env: &E) -> Result<()> {
        self.discounted_return = 0.0;
        Ok(())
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
    fn nan_reward_does_not_poison_running_statistics() {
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

        // A NaN reward must be skipped rather than folded into `discounted_return`/the Welford
        // estimator.
        let mut nan_reward = f32::NAN;
        wrapper
            .wrap_reward(&env, &mut nan_reward)
            .expect("a NaN reward must not cause an error");
        assert!(nan_reward.is_nan(), "NaN value is left as-is");

        assert!(
            wrapper.discounted_return.is_finite(),
            "discounted_return must remain finite after a NaN reward, got {}",
            wrapper.discounted_return
        );
        assert!(
            wrapper.mean.is_finite(),
            "mean must remain finite after a NaN reward, got {}",
            wrapper.mean
        );
        assert!(
            wrapper.m2.is_finite(),
            "m2 must remain finite after a NaN reward, got {}",
            wrapper.m2
        );

        // Normalizing a subsequent, ordinary reward must still produce a finite value — if the
        // NaN had poisoned `discounted_return`/`mean`/`m2`, this would now be NaN forever.
        let mut next_reward = 1.5_f32;
        wrapper
            .wrap_reward(&env, &mut next_reward)
            .expect("normal reward must normalize successfully");
        assert!(
            next_reward.is_finite(),
            "subsequent normalization must not be poisoned by the earlier NaN"
        );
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
        let restored: NormalizeRewardState =
            serde_json::from_str(&json).expect("state must deserialize");

        assert_eq!(state, restored, "serde round-trip must be lossless");
    }
}
