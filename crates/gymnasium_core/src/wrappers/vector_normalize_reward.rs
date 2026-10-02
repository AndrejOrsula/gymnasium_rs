//! Reward-normalization [`VectorWrapper`], the batched analogue of
//! [`super::normalize_reward::NormalizeReward`].

use core::marker::PhantomData;

use num_traits::Float;

use crate::{
    GymnasiumError, Result,
    env::{VectorEnv, VectorResetReturn, VectorStepReturn},
    wrappers::{
        stats::{
            RunningMeanStd, checked_discounted_return, checked_next_count, checked_scale_value,
            checked_welford_update, validate_epsilon, validate_gamma,
        },
        vector::VectorWrapper,
    },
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
/// The shared statistics start empty, without Gymnasium's variance-1 prior; see
/// [`super::normalize_reward::NormalizeReward`] for what that means for the first rewards.
///
/// The `mean`/`m2`/`count` statistics accumulate across episodes and are never reset; only the
/// per-lane discounted-return accumulators are zeroed. Non-finite rewards are rejected before the
/// step return or running state is changed.
/// [`set_update_running_mean(false)`](VectorNormalizeReward::set_update_running_mean) freezes statistics for evaluation;
/// changing mode clears all lane accumulators without discarding their established width.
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
/// equivalence is preserved. Their reset clears any retained accumulator after the whole batch
/// has passed validation. Lanes classified as
/// [`SameStepAutoReset`](crate::env::VectorWorkerStepKind::SameStepAutoReset) carry a *real*
/// terminal reward and are processed normally.
///
/// # Divergence from Gymnasium
///
/// Gymnasium's vector `NormalizeReward` zeroes a lane's discounted-return accumulator on
/// `terminated[i]` only, and before adding that step's reward, so the terminal reward starts the
/// next episode's return. This wrapper zeroes it on `terminated[i] || truncated[i]`, after the
/// ending step, matching the scalar [`super::normalize_reward::NormalizeReward`], whose
/// accumulator is zeroed by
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
    update_running_mean: bool,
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
            update_running_mean: true,
            marker: PhantomData,
        }
    }

    /// Set the discount factor used to accumulate each lane's running discounted return.
    ///
    /// This legacy fluent builder retains source compatibility. Use
    /// [`VectorNormalizeReward::try_with_gamma`] when invalid configuration should be rejected at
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
    /// [`VectorNormalizeReward::try_with_epsilon`] for immediate validation.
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

    /// Number of discounted returns folded into the shared running statistics so far. Every lane
    /// contributes separately, so a single step of an `N`-worker vector env with no skipped lanes
    /// advances this by `N`.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.stats.count()
    }

    /// Whether actual transition rewards update shared statistics (`true`, the default).
    #[must_use]
    pub const fn update_running_mean(&self) -> bool {
        self.update_running_mean
    }

    /// Freeze (`false`) or resume (`true`) reward-statistic updates.
    ///
    /// Frozen real rewards use the fixed shared variance, with identity scaling when count is
    /// zero. Statistics and evaluation returns do not accumulate. NextStep synthetic entries
    /// remain unscaled, but all inputs and casts still undergo atomic batch validation. Resets
    /// and final transitions still clear the corresponding lane's return accumulator.
    ///
    /// **Changing mode clears every lane's accumulator**, keeping shared mean, m2, count and
    /// established width. Repeating the current mode changes nothing. Training therefore resumes
    /// a fresh return segment. Switch at episode boundaries, or use separate instances to retain
    /// a paused training trajectory; see [`super::normalize_reward::NormalizeReward::set_update_running_mean`].
    /// Mode, gamma and epsilon remain caller-owned configuration outside the existing snapshot
    /// format. State restoration does not change mode; enable updates before restoring a training
    /// snapshot if its in-flight returns must be retained.
    pub fn set_update_running_mean(&mut self, update_running_mean: bool) {
        if self.update_running_mean != update_running_mean {
            self.discounted_returns.fill(0.0);
            self.update_running_mean = update_running_mean;
        }
    }

    fn validate_configuration(&self) -> Result<()> {
        validate_gamma(self.gamma)?;
        validate_epsilon(self.epsilon)
    }

    /// Reject a provider whose declared worker count drifted after this wrapper established
    /// per-lane state. This check belongs in the pre-operation hooks so the provider cannot mutate
    /// before the mismatch is reported.
    fn validate_num_envs(&self, num_envs: usize) -> Result<()> {
        if !self.discounted_returns.is_empty() && self.discounted_returns.len() != num_envs {
            return Err(GymnasiumError::ValueError(format!(
                "VectorNormalizeReward is established for {} vector worker(s), got {}",
                self.discounted_returns.len(),
                num_envs
            )));
        }
        Ok(())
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
        if let Some(index) = state
            .discounted_returns
            .iter()
            .position(|value| !value.is_finite())
        {
            return Err(GymnasiumError::ValueError(format!(
                "VectorNormalizeReward discounted return at index {index} must be finite"
            )));
        }
        if state.count == 0 && state.discounted_returns.iter().any(|value| *value != 0.0) {
            return Err(GymnasiumError::ValueError(
                "VectorNormalizeReward count is zero but a discounted return is non-zero"
                    .to_string(),
            ));
        }
        // Rebuild the shared estimator through the validated constructor so `mean`/`m2` stay a
        // consistent dim-1 pair rather than being poked in field by field.
        let staged = RunningMeanStd::from_parts(vec![state.mean], vec![state.m2], state.count)?;
        self.discounted_returns = state.discounted_returns;
        self.stats = staged;
        Ok(())
    }

    /// [`VectorNormalizeReward::set_state`], additionally proving the state against a
    /// caller-declared worker count.
    ///
    /// [`VectorNormalizeReward::set_state`]'s own width guard is vacuous on a fresh wrapper (no
    /// `num_envs` established yet, so any internally consistent state is adopted) — exactly the
    /// checkpoint-restore situation. This variant lets the caller declare the `num_envs` it knows
    /// from its vector environment, so restoring a checkpoint taken with a different vector width
    /// is refused up front instead of silently mis-attributing every lane's accumulator. An empty
    /// state (no accumulators established) declares no width and is accepted against any
    /// `expected_num_envs`.
    pub fn set_state_checked(
        &mut self,
        state: VectorNormalizeRewardState,
        expected_num_envs: usize,
    ) -> Result<()> {
        if expected_num_envs == 0 {
            return Err(GymnasiumError::ValueError(
                "VectorNormalizeReward set_state_checked expects a non-zero worker count"
                    .to_string(),
            ));
        }
        if !state.discounted_returns.is_empty()
            && state.discounted_returns.len() != expected_num_envs
        {
            return Err(GymnasiumError::ValueError(format!(
                "VectorNormalizeRewardState width mismatch: caller declared {expected_num_envs} \
                 vector worker(s), state has {} discounted return(s)",
                state.discounted_returns.len()
            )));
        }
        self.set_state(state)
    }
}

impl<V: VectorEnv> Default for VectorNormalizeReward<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: VectorEnv> VectorWrapper<V> for VectorNormalizeReward<V> {
    fn pre_step(&mut self, env: &V) -> Result<()> {
        self.validate_configuration()?;
        self.validate_num_envs(env.num_envs())
    }

    /// Hooks the whole step return rather than
    /// [`VectorWrapper::wrap_rewards`] because normalization needs `terminations`/`truncations`/`auto_reset_mask` alongside the
    /// rewards: the reward vector alone cannot tell a real transition from a `NextStep` synthetic
    /// reset entry, nor say when a lane's accumulator must restart.
    fn wrap_step_return(&mut self, env: &V, step_return: &mut VectorStepReturn<V>) -> Result<()> {
        self.validate_configuration()?;
        let num_envs = env.num_envs();
        self.validate_num_envs(num_envs)?;

        let needs_returns = self.discounted_returns.is_empty() && num_envs > 0;
        let mut mean = self.stats.mean().first().copied().unwrap_or(0.0);
        let mut m2 = self.stats.m2().first().copied().unwrap_or(0.0);
        let mut count = self.stats.count();

        // First pass proves every conversion, discounted-return update, variance scale, and
        // reward cast before either the step return or wrapper state is touched. The scalar
        // statistics are carried in locals, so this all-or-nothing pass needs no cloned vectors
        // or per-step worker-classification allocation.
        step_return.for_each_worker_step_in_mode(num_envs, env.auto_reset_mode(), |index, worker| {
            let reward = checked_reward_to_f64(step_return.rewards[index], index)?;
            if !worker.records_transition() {
                // `NextStepAutoReset`: a synthetic reset entry for a worker that ended on an
                // earlier step. A scalar wrapper never sees such a transition, so neither the
                // accumulator nor the shared estimator may advance, and the placeholder reward is
                // left untouched.
                return Ok(());
            }

            if self.update_running_mean {
                let previous_return = if needs_returns {
                    0.0
                } else {
                    self.discounted_returns[index]
                };
                let discounted_return = checked_discounted_return(previous_return, self.gamma, reward)?;
                let next_count = checked_next_count(count)?;
                (mean, m2) = checked_welford_update(mean, m2, next_count, discounted_return, 0)?;
                count = next_count;
            }

            // Scale-only: unlike `NormalizeObservation` this rescales the reward (not the
            // discounted return) by the running standard deviation with no mean-centering, so
            // it deliberately does not go through `RunningMeanStd::normalize_in_place`.
            let normalized = checked_scale_value(reward, m2, count, self.epsilon)?;
            let converted = num_traits::cast::<f64, V::RewardType>(normalized).ok_or_else(|| {
                GymnasiumError::TypeError(format!(
                    "VectorNormalizeReward normalized value at index {index} cannot be represented by the reward dtype"
                ))
            })?;
            if !converted.is_finite() {
                return Err(GymnasiumError::ValueError(format!(
                    "VectorNormalizeReward normalized reward at index {index} became non-finite"
                )));
            }
            Ok(())
        })?;

        if needs_returns {
            self.discounted_returns = vec![0.0; num_envs];
        }

        // The same pure operations are now infallible by construction. Recompute them directly in
        // the owned reward/accumulator storage, then install the already-proven scalar statistics.
        mean = self.stats.mean().first().copied().unwrap_or(0.0);
        m2 = self.stats.m2().first().copied().unwrap_or(0.0);
        count = self.stats.count();
        step_return.for_each_worker_step_mut(num_envs, |index, worker, step_return| {
            if !worker.records_transition() {
                // An observed reset also clears an explicitly restored in-flight accumulator.
                // No reward or shared-statistic update belongs to this synthetic row.
                self.discounted_returns[index] = 0.0;
                return Ok(());
            }
            let reward = checked_reward_to_f64(step_return.rewards[index], index)
                .expect("reward conversion was validated in the preceding pass");
            let discounted_return = if self.update_running_mean {
                let discounted_return =
                    checked_discounted_return(self.discounted_returns[index], self.gamma, reward)
                        .expect("discounted return was validated in the preceding pass");
                let next_count = checked_next_count(count)
                    .expect("sample count was validated in the preceding pass");
                let (next_mean, next_m2) =
                    checked_welford_update(mean, m2, next_count, discounted_return, 0)
                        .expect("Welford update was validated in the preceding pass");
                mean = next_mean;
                m2 = next_m2;
                count = next_count;
                discounted_return
            } else {
                self.discounted_returns[index]
            };
            let normalized = checked_scale_value(reward, m2, count, self.epsilon)
                .expect("reward scale was validated in the preceding pass");
            let converted = num_traits::cast::<f64, V::RewardType>(normalized)
                .expect("reward cast was validated in the preceding pass");
            step_return.rewards[index] = converted;
            self.discounted_returns[index] = if worker.done() {
                // Restart this lane's episode accumulator *after* the ending reward was scaled.
                0.0
            } else {
                discounted_return
            };
            Ok(())
        })?;
        if self.update_running_mean && (count != 0 || !self.stats.mean().is_empty()) {
            self.stats.commit_scalar(mean, m2, count);
        }
        Ok(())
    }

    /// Zeroes the discounted-return accumulator of every lane the reset actually touched. A full
    /// reset therefore clears all accumulators, while a partial (masked) reset leaves unmasked
    /// lanes mid-episode. The shared `mean`/`m2`/`count` statistics are never reset.
    fn wrap_reset_return(
        &mut self,
        env: &V,
        reset_return: &mut VectorResetReturn<V>,
    ) -> Result<()> {
        self.validate_configuration()?;
        let num_envs = env.num_envs();
        self.validate_num_envs(num_envs)?;
        reset_return.validate_structure(num_envs)?;
        if self.discounted_returns.is_empty() && num_envs > 0 {
            self.discounted_returns = vec![0.0; num_envs];
            return Ok(());
        }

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

    fn pre_reset(&mut self, env: &V) -> Result<()> {
        self.validate_configuration()?;
        self.validate_num_envs(env.num_envs())
    }
}

fn checked_reward_to_f64<R: Float>(reward: R, index: usize) -> Result<f64> {
    if !reward.is_finite() {
        return Err(GymnasiumError::ValueError(format!(
            "VectorNormalizeReward reward at index {index} must be finite"
        )));
    }
    let converted = reward.to_f64().ok_or_else(|| {
        GymnasiumError::TypeError(format!(
            "VectorNormalizeReward reward at index {index} cannot be converted to f64"
        ))
    })?;
    if !converted.is_finite() {
        return Err(GymnasiumError::ValueError(format!(
            "VectorNormalizeReward reward at index {index} must be finite"
        )));
    }
    Ok(converted)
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
        assert_eq!(
            json,
            r#"{"discounted_returns":[1.25,-0.5],"mean":0.5,"m2":3.75,"count":9}"#
        );
        let restored: VectorNormalizeRewardState =
            serde_json::from_str(&json).expect("state must deserialize");

        assert_eq!(state, restored, "serde round-trip must be lossless");
    }
}
