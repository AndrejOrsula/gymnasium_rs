//! Reward-normalization [`VectorWrapper`], the batched analogue of
//! [`super::normalize_reward::NormalizeReward`].

use core::marker::PhantomData;

use num_traits::ToPrimitive;

use crate::{
    env::{VectorEnv, VectorResetReturn, VectorStepReturn},
    wrappers::{stats::RunningMeanStd, vector::VectorWrapper},
    GymnasiumError, Result,
};

/// A [`VectorWrapper`] that rescales every worker's reward by the running standard deviation of
/// the **discounted return**, using statistics shared across all `num_envs` workers.
///
/// This is the batched analogue of [`super::normalize_reward::NormalizeReward`]. The motivating
/// difference is statistical, not ergonomic: running the scalar wrapper independently inside each
/// worker of a [`crate::env::SyncVectorEnv`] would give every worker its own estimator fed by only
/// `1/num_envs` of the trajectory stream. This wrapper instead keeps
///
/// - one *per-lane* discounted-return accumulator (`discounted_return[i] = discounted_return[i] *
///   gamma + reward[i]`), because the discounted return is a property of an individual worker's
///   episode, and
/// - exactly **one** dim-1 running mean/variance estimator shared by every lane, into which each
///   lane's updated discounted return is folded in worker order.
///
/// Each reward is then rescaled by the shared running standard deviation,
/// `reward[i] / sqrt(Var(discounted_return) + epsilon)`, evaluated *after* that lane's own update
/// so a single-worker vector env reproduces the scalar wrapper exactly. As in the scalar wrapper
/// the rescaling is scale-only: the running mean is **not** subtracted (reward normalization
/// rescales, it does not center).
///
/// The `mean`/`m2`/`count` statistics accumulate across episodes and are never reset; only the
/// per-lane discounted-return accumulators are zeroed.
///
/// # Lane policy
///
/// Under [`VectorAutoResetMode::NextStep`](crate::env::VectorAutoResetMode::NextStep) a worker
/// that ended on the *previous* step contributes a synthetic reset entry to this step, carrying a
/// placeholder reward that never existed in the environment. Such lanes
/// ([`VectorWorkerStepKind::NextStepAutoReset`](crate::env::VectorWorkerStepKind::NextStepAutoReset),
/// i.e. `!VectorWorkerStep::records_transition()`) are skipped entirely: their reward is left
/// untouched and folded into neither the accumulator nor the shared estimator. This is exactly the
/// set of entries a scalar [`Wrapper`](crate::wrappers::Wrapper) would never observe, so scalar
/// equivalence is preserved. Lanes classified as
/// [`SameStepAutoReset`](crate::env::VectorWorkerStepKind::SameStepAutoReset) carry a *real*
/// terminal reward and are processed normally.
///
/// # Divergence from Gymnasium
///
/// Gymnasium's vector `NormalizeReward` zeroes a lane's discounted-return accumulator on
/// `terminated[i]` only. This wrapper zeroes it on `terminated[i] || truncated[i]`, matching the
/// scalar [`super::normalize_reward::NormalizeReward`], whose accumulator is zeroed by
/// [`Wrapper::post_reset`](crate::wrappers::Wrapper::post_reset) and therefore restarts after a
/// truncation just as it does after a termination. Zeroing happens *after* the lane's reward has
/// been normalized, so the ending step is still scaled by statistics that include its own return.
pub struct VectorNormalizeReward<V: VectorEnv> {
    /// One discounted-return accumulator per lane, lazily sized to `num_envs` on first use.
    discounted_returns: Vec<f64>,
    /// The single dim-1 running mean/variance estimator shared by every lane.
    stats: RunningMeanStd,
    gamma: f64,
    epsilon: f64,
    marker: PhantomData<fn() -> V>,
}

/// A checkpointable snapshot of [`VectorNormalizeReward`]'s running statistics.
///
/// Obtained via [`VectorNormalizeReward::state`] and installed via
/// [`VectorNormalizeReward::set_state`] so a training run can persist and resume vector
/// reward-normalization statistics — including every lane's in-flight discounted-return
/// accumulator — across a process restart instead of silently restarting them from scratch.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub struct VectorNormalizeRewardState {
    /// Per-lane discounted-return accumulators, one per vector worker. Empty while no
    /// dimensionality has been established yet.
    pub discounted_returns: Vec<f64>,
    /// Running mean of the discounted return, shared across every lane.
    pub mean: f64,
    /// Welford `m2` (sum of squared differences from the running mean) of the discounted return,
    /// shared across every lane.
    pub m2: f64,
    /// Number of discounted returns folded into the shared running statistics so far, counting
    /// every lane's contribution separately.
    pub count: u64,
}

impl<V: VectorEnv> VectorNormalizeReward<V> {
    /// Create a normalizer with the default discount factor (`0.99`) and numerical-stability
    /// epsilon (`1e-8`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            discounted_returns: Vec::new(),
            stats: RunningMeanStd::new(),
            gamma: 0.99,
            epsilon: 1e-8,
            marker: PhantomData,
        }
    }

    /// Set the discount factor used to accumulate each lane's running discounted return.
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

    /// Number of discounted returns folded into the shared running statistics so far. Every lane
    /// contributes separately, so a single step of an `N`-worker vector env with no skipped lanes
    /// advances this by `N`.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.stats.count()
    }

    /// Per-lane in-flight discounted-return accumulators. Empty until the first step/reset
    /// establishes `num_envs`.
    #[must_use]
    pub fn discounted_returns(&self) -> &[f64] {
        &self.discounted_returns
    }

    /// Snapshot the shared running statistics (including every lane's in-flight discounted-return
    /// accumulator) for checkpointing.
    #[must_use]
    pub fn state(&self) -> VectorNormalizeRewardState {
        VectorNormalizeRewardState {
            discounted_returns: self.discounted_returns.clone(),
            mean: self.stats.mean().first().copied().unwrap_or(0.0),
            m2: self.stats.m2().first().copied().unwrap_or(0.0),
            count: self.stats.count(),
        }
    }

    /// Restore previously snapshotted running statistics, e.g. when resuming training from a
    /// checkpoint.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when this wrapper has already established a
    /// `num_envs` (i.e. it has seen at least one step or reset) and
    /// `state.discounted_returns.len()` disagrees with it — restoring a checkpoint taken with a
    /// different vector width would silently mis-attribute every lane's accumulator.
    pub fn set_state(&mut self, state: VectorNormalizeRewardState) -> Result<()> {
        if !self.discounted_returns.is_empty()
            && self.discounted_returns.len() != state.discounted_returns.len()
        {
            return Err(GymnasiumError::ValueError(format!(
                "VectorNormalizeReward state has {} discounted return(s) but this wrapper is \
                 established for {} vector worker(s)",
                state.discounted_returns.len(),
                self.discounted_returns.len()
            )));
        }
        // Rebuild the shared estimator through the validated constructor so `mean`/`m2` stay a
        // consistent dim-1 pair rather than being poked in field by field.
        self.stats = RunningMeanStd::from_parts(vec![state.mean], vec![state.m2], state.count)?;
        self.discounted_returns = state.discounted_returns;
        Ok(())
    }

    /// Lazily size the per-lane accumulators to `num_envs` on first use, rejecting a later width
    /// change instead of silently reinterpreting which accumulator belongs to which worker.
    fn ensure_sized(&mut self, num_envs: usize) -> Result<()> {
        if self.discounted_returns.is_empty() && num_envs > 0 {
            self.discounted_returns = vec![0.0; num_envs];
        } else if self.discounted_returns.len() != num_envs {
            return Err(GymnasiumError::ValueError(format!(
                "VectorNormalizeReward is established for {} vector worker(s), got {}",
                self.discounted_returns.len(),
                num_envs
            )));
        }
        Ok(())
    }
}

impl<V: VectorEnv> Default for VectorNormalizeReward<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: VectorEnv> VectorWrapper<V> for VectorNormalizeReward<V> {
    /// Hooks the whole step return rather than
    /// [`VectorWrapper::wrap_rewards`] because normalization needs `terminations`/`truncations`/`auto_reset_mask` alongside the
    /// rewards: the reward vector alone cannot tell a real transition from a `NextStep` synthetic
    /// reset entry, nor say when a lane's accumulator must restart.
    fn wrap_step_return(&mut self, _env: &V, step_return: &mut VectorStepReturn<V>) -> Result<()> {
        let num_envs = step_return.rewards.len();
        self.ensure_sized(num_envs)?;

        for index in 0..num_envs {
            // `worker_step` validates every per-worker vector length in one place and classifies
            // the entry, so this loop never indexes a short mask.
            let worker = step_return.worker_step(index)?;
            if !worker.records_transition() {
                // `NextStepAutoReset`: a synthetic reset entry for a worker that ended on an
                // earlier step. A scalar wrapper never sees such a transition, so neither the
                // accumulator nor the shared estimator may advance, and the placeholder reward is
                // left untouched.
                continue;
            }

            let reward = step_return.rewards[index].to_f64().unwrap_or(0.0);
            if reward.is_nan() {
                // Skip folding a NaN reward into this lane's accumulator or the shared estimator:
                // the accumulator carries state across steps (`* gamma + reward`) and the
                // estimator is shared by every lane, so one NaN reward would otherwise poison the
                // entire vector env forever. The already-NaN reward is left as-is rather than
                // trying to "fix" upstream NaN. Matches the scalar wrapper.
            } else {
                let discounted_return = self.discounted_returns[index] * self.gamma + reward;
                self.stats.update(&[discounted_return])?;
                self.discounted_returns[index] = discounted_return;

                // Scale-only: unlike `NormalizeObservation` this rescales the reward (not the
                // discounted return) by the running standard deviation with no mean-centering, so
                // it deliberately does not go through `RunningMeanStd::normalize_in_place`.
                let variance = self.stats.m2()[0] / self.stats.count() as f64;
                let normalized = reward / (variance + self.epsilon).sqrt();
                if let Some(converted) = num_traits::cast(normalized) {
                    step_return.rewards[index] = converted;
                }
            }

            if worker.done() {
                // Restart this lane's episode accumulator *after* the ending reward was scaled.
                self.discounted_returns[index] = 0.0;
            }
        }

        Ok(())
    }

    /// Zeroes the discounted-return accumulator of every lane the reset actually touched. A full
    /// reset therefore clears all accumulators, while a partial (masked) reset leaves unmasked
    /// lanes mid-episode. The shared `mean`/`m2`/`count` statistics are never reset.
    fn wrap_reset_return(
        &mut self,
        _env: &V,
        reset_return: &mut VectorResetReturn<V>,
    ) -> Result<()> {
        let num_envs = reset_return.reset_mask.len();
        self.ensure_sized(num_envs)?;

        for (accumulator, &was_reset) in self
            .discounted_returns
            .iter_mut()
            .zip(reset_return.reset_mask.iter())
        {
            if was_reset {
                *accumulator = 0.0;
            }
        }

        Ok(())
    }
}

#[cfg(all(test, feature = "serde"))]
mod tests {
    use super::*;

    #[test]
    fn state_serde_round_trip() {
        let state = VectorNormalizeRewardState {
            discounted_returns: vec![1.25, -0.5],
            mean: 0.5,
            m2: 3.75,
            count: 9,
        };

        let json = serde_json::to_string(&state).expect("state must serialize");
        let restored: VectorNormalizeRewardState =
            serde_json::from_str(&json).expect("state must deserialize");

        assert_eq!(state, restored, "serde round-trip must be lossless");
    }
}
