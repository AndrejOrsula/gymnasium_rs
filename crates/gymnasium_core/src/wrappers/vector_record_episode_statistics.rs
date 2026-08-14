//! Episode-statistics-recording [`VectorWrapper`], the batched analogue of
//! [`super::record_episode_statistics::RecordEpisodeStatistics`].

use core::marker::PhantomData;

use num_traits::ToPrimitive;

use crate::{
    env::{Info, VectorEnv, VectorResetReturn, VectorStepReturn, VectorWorkerStepKind},
    wrappers::vector::VectorWrapper,
    GymnasiumError, Result,
};

/// A [`VectorWrapper`] that accumulates each lane's episode return and length, injecting them into
/// [`VectorStepReturn::infos`] as a nested `"episode"` entry with `"r"`/`"l"` for the worker whose
/// episode ended on that step (`terminations[i] || truncations[i]`).
///
/// This is the batched analogue of
/// [`RecordEpisodeStatistics`](super::record_episode_statistics::RecordEpisodeStatistics), and
/// unlike the reward/observation normalizers it keeps **no** shared statistics: an episode return
/// and length belong to one worker's episode, so every lane gets its own pair of counters. The
/// motivation for a vector-level wrapper is instead structural — running the scalar wrapper inside
/// each worker of a [`SyncVectorEnv`](crate::env::SyncVectorEnv) would inject `"episode"` into the
/// *scalar* infos before vectorization, where the per-worker autoreset semantics below are no
/// longer observable.
///
/// The emitted payload is the same nested [`Info`] the scalar wrapper produces, so a one-lane
/// vector env reproduces the scalar wrapper exactly.
///
/// # Lane policy
///
/// Under [`VectorAutoResetMode::NextStep`](crate::env::VectorAutoResetMode::NextStep) a worker that
/// ended on the *previous* step contributes a synthetic reset entry to this step, carrying a
/// placeholder reward that never existed in the environment. Such lanes
/// ([`VectorWorkerStepKind::NextStepAutoReset`], i.e. `!VectorWorkerStep::records_transition()`)
/// are not counted — neither the return nor the length advances — but their counters *are* zeroed,
/// because that entry is exactly where the lane's new episode begins. This mirrors the scalar
/// wrapper, which never observes such a transition and zeroes its counters in
/// [`Wrapper::post_reset`](crate::wrappers::Wrapper::post_reset).
///
/// Lanes classified as [`VectorWorkerStepKind::SameStepAutoReset`] carry a *real* terminal step:
/// they are counted and reported, and only then are their counters zeroed, within the same call —
/// the reset that starts their next episode already happened inside this step.
///
/// The `"episode"` entry is always written to [`VectorStepReturn::infos`], never to
/// [`VectorStepReturn::final_infos`] — including for a [`VectorWorkerStepKind::SameStepAutoReset`]
/// lane, whose *environment* info is carried in `final_infos` instead
/// ([`VectorWorkerStep::transition_info_source`](crate::env::VectorWorkerStep::transition_info_source)
/// reports [`VectorStepInfoSource::FinalInfos`](crate::env::VectorStepInfoSource::FinalInfos) for
/// it). This matches Python Gymnasium, which places `RecordEpisodeStatistics`' payload in the
/// primary infos regardless of autoreset mode. Consumers that route per-worker info by
/// `transition_info_source()` must therefore also check `infos` for episode statistics.
///
/// A lane that ends without an autoreset ([`VectorWorkerStepKind::Transition`] with
/// `terminated || truncated`) reports and keeps its counters; they are zeroed by the explicit
/// [`VectorEnv::reset`] that must follow, through [`VectorWrapper::wrap_reset_return`], which
/// zeroes exactly the lanes the (possibly partial) reset touched.
///
/// # Reward source
///
/// Statistics are recorded from the rewards *this wrapper* observes. Because
/// [`VectorWrapper::wrap_step_return`] runs before
/// [`VectorWrapper::wrap_rewards`] and before any outer wrapper's
/// hooks, stacking this wrapper closest to the environment records raw environment rewards, while
/// stacking it outside e.g.
/// [`VectorNormalizeReward`](super::vector_normalize_reward::VectorNormalizeReward) records
/// normalized ones. Neither is more correct; the stack order chooses.
pub struct VectorRecordEpisodeStatistics<V: VectorEnv> {
    /// One episode-return accumulator per lane, lazily sized to `num_envs` on first use.
    episode_returns: Vec<f64>,
    /// One episode-length counter per lane, lazily sized to `num_envs` on first use.
    episode_lengths: Vec<u64>,
    marker: PhantomData<fn() -> V>,
}

impl<V: VectorEnv> VectorRecordEpisodeStatistics<V> {
    /// Create a new [`VectorRecordEpisodeStatistics`] wrapper with no established vector width.
    #[must_use]
    pub fn new() -> Self {
        Self {
            episode_returns: Vec::new(),
            episode_lengths: Vec::new(),
            marker: PhantomData,
        }
    }

    /// Per-lane return accumulated so far in each lane's current episode. Empty until the first
    /// step/reset establishes `num_envs`.
    #[must_use]
    pub fn episode_returns(&self) -> &[f64] {
        &self.episode_returns
    }

    /// Per-lane number of steps taken so far in each lane's current episode. Empty until the first
    /// step/reset establishes `num_envs`.
    #[must_use]
    pub fn episode_lengths(&self) -> &[u64] {
        &self.episode_lengths
    }

    /// Reject a provider whose declared worker count drifted after this wrapper established
    /// per-lane counters. Pre-operation hooks call this before the provider can mutate.
    fn validate_num_envs(&self, num_envs: usize) -> Result<()> {
        if !self.episode_returns.is_empty() && self.episode_returns.len() != num_envs {
            return Err(GymnasiumError::ValueError(format!(
                "VectorRecordEpisodeStatistics is established for {} vector worker(s), got {}",
                self.episode_returns.len(),
                num_envs
            )));
        }
        Ok(())
    }

    /// Lazily size the per-lane counters to `num_envs` on first use, rejecting a later width change
    /// instead of silently reinterpreting which counter belongs to which worker.
    fn ensure_sized(&mut self, num_envs: usize) -> Result<()> {
        if self.episode_returns.is_empty() && num_envs > 0 {
            self.episode_returns = vec![0.0; num_envs];
            self.episode_lengths = vec![0; num_envs];
        } else {
            self.validate_num_envs(num_envs)?;
        }
        Ok(())
    }

    /// Restart one lane's episode counters.
    fn restart(&mut self, index: usize) {
        self.episode_returns[index] = 0.0;
        self.episode_lengths[index] = 0;
    }
}

impl<V: VectorEnv> Default for VectorRecordEpisodeStatistics<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: VectorEnv> VectorWrapper<V> for VectorRecordEpisodeStatistics<V> {
    fn pre_step(&mut self, env: &V) -> Result<()> {
        self.validate_num_envs(env.num_envs())
    }

    /// Hooks the whole step return rather than
    /// [`VectorWrapper::wrap_rewards`]/[`VectorWrapper::wrap_infos`] because recording needs the
    /// rewards, `terminations`/`truncations`/`auto_reset_mask` *and* the info map in one place: the
    /// reward vector alone cannot tell a real transition from a `NextStep` synthetic reset entry,
    /// nor say which lane's episode just ended.
    fn wrap_step_return(&mut self, _env: &V, step_return: &mut VectorStepReturn<V>) -> Result<()> {
        let num_envs = step_return.rewards.len();
        self.ensure_sized(num_envs)?;
        let workers = step_return.worker_steps(num_envs)?;

        for (index, worker) in workers.into_iter().enumerate() {
            // The whole return is validated once before this loop, so no lane can index a short
            // mask and validation cost does not grow quadratically with vector width.
            if !worker.records_transition() {
                // `NextStepAutoReset`: a synthetic reset entry for a worker that ended on an
                // earlier step. A scalar wrapper never sees such a transition, so the placeholder
                // reward and the step itself must not be counted — but this *is* where the lane's
                // new episode begins, so its counters restart here.
                self.restart(index);
                continue;
            }

            // Mirrors the scalar wrapper's `to_f64().unwrap_or(0.0)`, including its treatment of a
            // NaN reward: it is folded in as-is rather than skipped, so a NaN reward surfaces in
            // the reported return instead of being silently dropped.
            self.episode_returns[index] += step_return.rewards[index].to_f64().unwrap_or(0.0);
            self.episode_lengths[index] += 1;

            if worker.done() {
                // Exactly the nested-`Info` shape the scalar wrapper builds: `"r"` as `f64`,
                // `"l"` as `u64`, both under a single `"episode"` key.
                let mut episode = Info::new();
                episode.insert("r", self.episode_returns[index]);
                episode.insert("l", self.episode_lengths[index]);
                let mut worker_info = Info::new();
                worker_info.insert("episode", episode);
                step_return.infos.insert_worker_info(index, worker_info)?;

                if matches!(worker.kind(), VectorWorkerStepKind::SameStepAutoReset) {
                    // The reset that starts this lane's next episode already happened inside this
                    // step, so the counters restart now, after the ending episode was reported.
                    self.restart(index);
                }
            }
        }

        Ok(())
    }

    /// Zeroes the episode counters of every lane the reset actually touched. A full reset therefore
    /// clears all counters, while a partial (masked) reset leaves unmasked lanes mid-episode.
    fn wrap_reset_return(
        &mut self,
        _env: &V,
        reset_return: &mut VectorResetReturn<V>,
    ) -> Result<()> {
        let num_envs = reset_return.reset_mask.len();
        self.ensure_sized(num_envs)?;

        for index in 0..num_envs {
            if reset_return.reset_mask[index] {
                self.restart(index);
            }
        }

        Ok(())
    }

    fn pre_reset(&mut self, env: &V) -> Result<()> {
        self.validate_num_envs(env.num_envs())
    }
}
