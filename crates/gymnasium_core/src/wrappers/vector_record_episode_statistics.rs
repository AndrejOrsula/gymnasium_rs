//! Episode-statistics-recording [`VectorWrapper`], the batched analogue of
//! [`super::record_episode_statistics::RecordEpisodeStatistics`].

use core::marker::PhantomData;

use crate::{
    GymnasiumError, Result,
    env::{Info, VectorEnv, VectorResetReturn, VectorStepReturn, VectorWorkerStepKind},
    wrappers::{
        record_episode_statistics_shared::{add_reward, checked_next_length, episode_info},
        vector::VectorWrapper,
    },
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
/// Exhausted lengths on real transitions reject the batch before any statistics or info
/// mutation. The underlying provider has already stepped; this hook cannot roll it back.
/// Synthetic NextStep resets can still clear exhausted counters without incrementing them.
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
/// Rewards that cannot be converted to `f64` contribute `0.0`; a floating-point NaN or infinite
/// reward propagates to the reported return and to the
/// [`VectorRecordEpisodeStatistics::state`] snapshot, which
/// [`VectorRecordEpisodeStatistics::set_state`] restores like any other.
#[derive(Debug)]
pub struct VectorRecordEpisodeStatistics<V: VectorEnv> {
    /// One episode-return accumulator per lane, lazily sized to `num_envs` on first use.
    episode_returns: Vec<f64>,
    /// One episode-length counter per lane, lazily sized to `num_envs` on first use.
    episode_lengths: Vec<u64>,
    marker: PhantomData<fn() -> V>,
}

/// A checkpointable snapshot of [`VectorRecordEpisodeStatistics`]'s per-lane episode counters.
///
/// Obtained via [`VectorRecordEpisodeStatistics::state`] and installed via
/// [`VectorRecordEpisodeStatistics::set_state`] so a training run can persist and resume every
/// lane's mid-episode return/length bookkeeping across a process restart instead of silently
/// reporting truncated `"episode"` payloads at each lane's next episode end.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub struct VectorRecordEpisodeStatisticsState {
    /// Per-lane return accumulated so far in each lane's current episode. Empty while no
    /// vector width has been established yet. A lane's return is non-finite once a NaN or
    /// infinite reward was accumulated; human-readable serde formats such as JSON then carry
    /// that lane's return as `"NaN"`, `"inf"` or `"-inf"`.
    #[cfg_attr(
        feature = "serde",
        serde(
            with = "crate::wrappers::record_episode_statistics_shared::episode_return_serde::lanes"
        )
    )]
    pub episode_returns: Vec<f64>,
    /// Per-lane number of steps taken so far in each lane's current episode. Empty while no
    /// vector width has been established yet.
    pub episode_lengths: Vec<u64>,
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

    /// Snapshot the per-lane episode counters for checkpointing.
    #[must_use]
    pub fn state(&self) -> VectorRecordEpisodeStatisticsState {
        VectorRecordEpisodeStatisticsState {
            episode_returns: self.episode_returns.clone(),
            episode_lengths: self.episode_lengths.clone(),
        }
    }

    /// Restore previously snapshotted per-lane episode counters, e.g. when resuming training from
    /// a mid-episode checkpoint. A [`Self::state`] snapshot whose lane returns are non-finite
    /// because NaN or infinite rewards were accumulated restores like any other.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] instead of panicking when `state` cannot be
    /// installed, leaving this wrapper unchanged:
    /// - `state.episode_returns` and `state.episode_lengths` disagree in length (an internally
    ///   inconsistent state),
    /// - a lane's episode length is zero while its episode return is non-zero or NaN (such a
    ///   return can only have been accumulated across at least one counted step), or
    /// - this wrapper has already established a vector width (from a prior step/reset) that
    ///   differs from the state's lane count — restoring a checkpoint taken with a different
    ///   vector width would silently mis-attribute every lane's counters.
    ///
    /// A wrapper that has not yet observed anything has no established width, so it accepts any
    /// internally consistent state and adopts its width.
    pub fn set_state(&mut self, state: VectorRecordEpisodeStatisticsState) -> Result<()> {
        if state.episode_returns.len() != state.episode_lengths.len() {
            return Err(GymnasiumError::ValueError(format!(
                "VectorRecordEpisodeStatistics state is internally inconsistent: {} episode \
                 return(s) but {} episode length(s)",
                state.episode_returns.len(),
                state.episode_lengths.len()
            )));
        }
        if !self.episode_returns.is_empty()
            && self.episode_returns.len() != state.episode_returns.len()
        {
            return Err(GymnasiumError::ValueError(format!(
                "VectorRecordEpisodeStatistics state has {} lane(s) but this wrapper is \
                 established for {} vector worker(s)",
                state.episode_returns.len(),
                self.episode_returns.len()
            )));
        }
        for (index, (episode_return, episode_length)) in state
            .episode_returns
            .iter()
            .zip(state.episode_lengths.iter())
            .enumerate()
        {
            if *episode_length == 0 && *episode_return != 0.0 {
                return Err(GymnasiumError::ValueError(format!(
                    "VectorRecordEpisodeStatistics lane {index} episode length is zero but its \
                     episode return is non-zero"
                )));
            }
        }
        self.episode_returns = state.episode_returns;
        self.episode_lengths = state.episode_lengths;
        Ok(())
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
    fn wrap_step_return(&mut self, env: &V, step_return: &mut VectorStepReturn<V>) -> Result<()> {
        let num_envs = env.num_envs();
        self.validate_num_envs(num_envs)?;

        // Complete the read-only classification before mutating counters or infos. The commit
        // pass below reclassifies through the same seam without allocating a worker vector.
        let mut any_episode_ends = false;
        step_return.for_each_worker_step_in_mode(
            num_envs,
            env.auto_reset_mode(),
            |index, worker| {
                any_episode_ends |= worker.records_transition() && worker.done();
                if worker.records_transition() {
                    let length = self.episode_lengths.get(index).copied().unwrap_or(0);
                    checked_next_length(length, || {
                        GymnasiumError::ValueError(format!(
                            "VectorRecordEpisodeStatistics episode length exhausted at lane {index}"
                        ))
                    })?;
                }
                Ok(())
            },
        )?;
        // Gymnasium refuses rather than replace a provider's own `episode` entry.
        if any_episode_ends && step_return.infos.get("episode").is_some() {
            return Err(GymnasiumError::ValueError(
                "VectorRecordEpisodeStatistics cannot add `episode`: the step infos already have it"
                    .to_string(),
            ));
        }
        self.ensure_sized(num_envs)?;
        step_return.for_each_worker_step_mut(num_envs, |index, worker, step_return| {
            // The whole return is validated once before this loop, so no lane can index a short
            // mask and validation cost does not grow quadratically with vector width.
            if !worker.records_transition() {
                // `NextStepAutoReset`: a synthetic reset entry for a worker that ended on an
                // earlier step. A scalar wrapper never sees such a transition, so the placeholder
                // reward and the step itself must not be counted — but this *is* where the lane's
                // new episode begins, so its counters restart here.
                self.restart(index);
                return Ok(());
            }

            // Mirrors the scalar wrapper's `to_f64().unwrap_or(0.0)`, including its treatment of a
            // NaN reward: it is folded in as-is rather than skipped, so a NaN reward surfaces in
            // the reported return instead of being silently dropped.
            add_reward(
                &mut self.episode_returns[index],
                &step_return.rewards[index],
            );
            self.episode_lengths[index] = checked_next_length(self.episode_lengths[index], || {
                GymnasiumError::ValueError(format!(
                    "VectorRecordEpisodeStatistics episode length exhausted at lane {index}"
                ))
            })?;

            if worker.done() {
                // Exactly the nested-`Info` shape the scalar wrapper builds: `"r"` as `f64`,
                // `"l"` as `u64`, both under a single `"episode"` key.
                let episode_info =
                    episode_info(self.episode_returns[index], self.episode_lengths[index]);
                let mut worker_info = Info::new();
                worker_info.insert("episode", episode_info);
                step_return.infos.insert_worker_info(index, worker_info)?;

                if matches!(worker.kind(), VectorWorkerStepKind::SameStepAutoReset) {
                    // The reset that starts this lane's next episode already happened inside this
                    // step, so the counters restart now, after the ending episode was reported.
                    self.restart(index);
                }
            }
            Ok(())
        })?;

        Ok(())
    }

    /// Zeroes the episode counters of every lane the reset actually touched. A full reset therefore
    /// clears all counters, while a partial (masked) reset leaves unmasked lanes mid-episode.
    fn wrap_reset_return(
        &mut self,
        env: &V,
        reset_return: &mut VectorResetReturn<V>,
    ) -> Result<()> {
        let num_envs = env.num_envs();
        reset_return.validate_structure(num_envs)?;
        self.ensure_sized(num_envs)?;

        for (index, &reset) in reset_return.reset_mask.iter().enumerate().take(num_envs) {
            if reset {
                self.restart(index);
            }
        }

        Ok(())
    }

    fn pre_reset(&mut self, env: &V) -> Result<()> {
        self.validate_num_envs(env.num_envs())
    }
}
