//! The reward normalizer shared by the scalar
//! [`NormalizeReward`](super::normalize_reward::NormalizeReward) and the vector
//! [`VectorNormalizeReward`](super::vector_normalize_reward::VectorNormalizeReward).
//!
//! Both wrappers are one discounted-return scaler over a different number of accumulators: the
//! scalar keeps one, the vector one per lane. [`RewardNormalizer`] owns everything they share:
//! configuration, the update mode and its clear-on-change rule, the shared statistics and their
//! restore validation, and the per-lane step that widens, scales and narrows a reward. Each
//! wrapper keeps its accumulators, its state type and, for the vector one, the choice of lanes.

use num_traits::Float;

use crate::{
    Result,
    wrappers::stats::{
        ReturnScaler, ReturnStep, RewardSite, checked_reward_from_f64, checked_reward_to_f64,
        validate_epsilon, validate_gamma,
    },
};

/// Configuration and shared statistics of one reward normalizer.
#[derive(Debug)]
pub(super) struct RewardNormalizer {
    site: RewardSite,
    scaler: ReturnScaler,
    gamma: f64,
    epsilon: f64,
    update_running_mean: bool,
}

impl RewardNormalizer {
    /// An updating normalizer with empty statistics, the default discount factor (`0.99`) and
    /// epsilon (`1e-8`).
    pub(super) fn new(site: RewardSite) -> Self {
        Self {
            site,
            scaler: ReturnScaler::default(),
            gamma: 0.99,
            epsilon: 1e-8,
            update_running_mean: true,
        }
    }

    /// Store `gamma` unvalidated; the next fallible operation rejects an invalid value.
    pub(super) fn set_gamma(&mut self, gamma: f64) {
        self.gamma = gamma;
    }

    /// Store `gamma` after validating it.
    pub(super) fn try_set_gamma(&mut self, gamma: f64) -> Result<()> {
        validate_gamma(gamma)?;
        self.gamma = gamma;
        Ok(())
    }

    /// Store `epsilon` unvalidated; the next fallible operation rejects an invalid value.
    pub(super) fn set_epsilon(&mut self, epsilon: f64) {
        self.epsilon = epsilon;
    }

    /// Store `epsilon` after validating it.
    pub(super) fn try_set_epsilon(&mut self, epsilon: f64) -> Result<()> {
        validate_epsilon(epsilon)?;
        self.epsilon = epsilon;
        Ok(())
    }

    pub(super) fn validate_configuration(&self) -> Result<()> {
        validate_gamma(self.gamma)?;
        validate_epsilon(self.epsilon)
    }

    /// The shared statistics, for a state snapshot.
    pub(super) fn statistics(&self) -> ReturnScaler {
        self.scaler
    }

    pub(super) const fn update_running_mean(&self) -> bool {
        self.update_running_mean
    }

    /// Changing mode starts a new return segment, so it clears `returns`, every accumulator the
    /// wrapper keeps, while the statistics stay. Repeating the current mode changes nothing.
    pub(super) fn set_update_running_mean(
        &mut self,
        update_running_mean: bool,
        returns: &mut [f64],
    ) {
        if self.update_running_mean != update_running_mean {
            returns.fill(0.0);
            self.update_running_mean = update_running_mean;
        }
    }

    /// Validate restored accumulators and statistics together, then install the statistics. The
    /// caller installs `returns` only on success, so an error leaves the wrapper unchanged.
    pub(super) fn restore(
        &mut self,
        returns: &[f64],
        mean: f64,
        m2: f64,
        count: u64,
    ) -> Result<()> {
        self.scaler = ReturnScaler::validate_state(returns, mean, m2, count, self.site)?;
        Ok(())
    }

    /// Prove one lane's step from `scaler` without committing anything: the reward's widening,
    /// the discounted-return update (unless frozen), the variance scale and the narrowing cast,
    /// in that order. `lane` locates an error and is ignored by the scalar normalizer.
    pub(super) fn prove<R: Float>(
        &self,
        scaler: ReturnScaler,
        previous_return: f64,
        reward: R,
        lane: usize,
    ) -> Result<(ReturnStep, R)> {
        let widened = checked_reward_to_f64(reward, lane, self.site)?;
        let step = scaler.step(
            previous_return,
            widened,
            self.gamma,
            self.epsilon,
            self.update_running_mean,
        )?;
        let narrowed = checked_reward_from_f64(step.normalized, lane, self.site)?;
        Ok((step, narrowed))
    }

    /// Normalize one lane's reward in place from the live statistics, committing the reward, the
    /// lane's discounted return and the statistics only once the whole step is proven.
    pub(super) fn normalize<R: Float>(
        &mut self,
        discounted_return: &mut f64,
        reward: &mut R,
        lane: usize,
    ) -> Result<()> {
        let (step, normalized) = self.prove(self.scaler, *discounted_return, *reward, lane)?;
        *reward = normalized;
        *discounted_return = step.discounted_return;
        self.scaler = step.scaler;
        Ok(())
    }
}
