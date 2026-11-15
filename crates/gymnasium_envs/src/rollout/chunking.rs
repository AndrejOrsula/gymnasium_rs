//! The streamed-recording chunk policy and the report a streamed rollout returns.

use gymnasium_core::{EnvSpec, GymnasiumError, GymnasiumResult, RecorderOptions};

#[cfg(doc)]
use super::NativeRolloutRecorder;
#[cfg(doc)]
use gymnasium_core::{TrajectoryBatch, TrajectoryWriter};

/// Chunk-boundary policy for streamed rollout recording.
///
/// A rollout streamed through [`NativeRolloutRecorder::record_rollout_to`] or
/// [`NativeRolloutRecorder::record_vector_rollout_to`] buffers completed
/// episodes only until they reach `completed_episodes_per_chunk`, then writes
/// them as one [`TrajectoryBatch`] chunk. Each active episode is bounded by
/// `max_active_episode_transitions` and the deterministic logical byte budget
/// `max_active_episode_bytes`; exceeding either bound returns an error without
/// truncating the episode. Because every worker can complete an episode on the
/// same step, a written chunk may exceed the episode threshold by at most
/// `num_envs - 1` episodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeRolloutChunking {
    completed_episodes_per_chunk: usize,
    max_active_episode_transitions: usize,
    max_active_episode_bytes: usize,
}

impl NativeRolloutChunking {
    /// Default number of completed episodes collected before a chunk write.
    pub const DEFAULT_COMPLETED_EPISODES_PER_CHUNK: usize = 64;
    /// Default finite transition bound for each active episode.
    pub const DEFAULT_MAX_ACTIVE_EPISODE_TRANSITIONS: usize =
        RecorderOptions::DEFAULT_MAX_ACTIVE_EPISODE_TRANSITIONS;
    /// Default finite logical retained-byte bound for each active episode.
    pub const DEFAULT_MAX_ACTIVE_EPISODE_BYTES: usize =
        RecorderOptions::DEFAULT_MAX_ACTIVE_EPISODE_BYTES;

    /// Validated constructor: rejects zero-episode chunks before any
    /// environment or buffer exists.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::InvalidConfigError`] if `completed_episodes_per_chunk` is zero.
    pub fn new(completed_episodes_per_chunk: usize) -> GymnasiumResult<Self> {
        if completed_episodes_per_chunk == 0 {
            return Err(GymnasiumError::InvalidConfigError(
                "Streamed rollout chunking requires at least one completed episode per chunk; \
                 no chunking policy was constructed and nothing was recorded"
                    .to_string(),
            ));
        }
        Ok(Self {
            completed_episodes_per_chunk,
            max_active_episode_transitions: Self::DEFAULT_MAX_ACTIVE_EPISODE_TRANSITIONS,
            max_active_episode_bytes: Self::DEFAULT_MAX_ACTIVE_EPISODE_BYTES,
        })
    }

    /// Sets the maximum number of transitions retained by one active episode.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::InvalidConfigError`] if `limit` is zero.
    pub fn with_max_active_episode_transitions(mut self, limit: usize) -> GymnasiumResult<Self> {
        if limit == 0 {
            return Err(GymnasiumError::InvalidConfigError(
                "Streamed rollout active episodes require at least one transition".to_string(),
            ));
        }
        self.max_active_episode_transitions = limit;
        Ok(self)
    }

    /// Alias matching dataset reader terminology.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::InvalidConfigError`] if `limit` is zero, as
    /// [`Self::with_max_active_episode_transitions`] does.
    pub fn with_max_transitions_per_episode(self, limit: usize) -> GymnasiumResult<Self> {
        self.with_max_active_episode_transitions(limit)
    }

    /// Sets the maximum deterministic logical bytes retained by one active episode.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::InvalidConfigError`] if `limit` is zero.
    pub fn with_max_active_episode_bytes(mut self, limit: usize) -> GymnasiumResult<Self> {
        if limit == 0 {
            return Err(GymnasiumError::InvalidConfigError(
                "Streamed rollout active episodes require positive logical retained bytes"
                    .to_string(),
            ));
        }
        self.max_active_episode_bytes = limit;
        Ok(self)
    }

    /// Alias using the shorter episode-byte terminology.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::InvalidConfigError`] if `limit` is zero, as
    /// [`Self::with_max_active_episode_bytes`] does.
    pub fn with_max_bytes_per_episode(self, limit: usize) -> GymnasiumResult<Self> {
        self.with_max_active_episode_bytes(limit)
    }

    /// Returns the completed-episode threshold for writing a chunk.
    #[must_use]
    pub const fn completed_episodes_per_chunk(&self) -> usize {
        self.completed_episodes_per_chunk
    }

    /// Returns the maximum retained transitions for one active episode.
    #[must_use]
    pub const fn max_active_episode_transitions(&self) -> usize {
        self.max_active_episode_transitions
    }

    /// Returns the transition limit using dataset-reader terminology.
    #[must_use]
    pub const fn max_transitions_per_episode(&self) -> usize {
        self.max_active_episode_transitions()
    }

    /// Returns the maximum logical retained bytes for one active episode.
    #[must_use]
    pub const fn max_active_episode_bytes(&self) -> usize {
        self.max_active_episode_bytes
    }

    /// Returns the logical byte limit using the shorter episode terminology.
    #[must_use]
    pub const fn max_bytes_per_episode(&self) -> usize {
        self.max_active_episode_bytes()
    }
}

/// Report of a rollout streamed through an existing [`TrajectoryWriter`].
///
/// Active-episode payload policy: the streamed operations retain at most
/// [`max_live_episodes`](Self::max_live_episodes) active episodes (one per
/// worker), each within the configured transition and logical-byte bounds,
/// plus at most one chunk of completed episodes. The final write may also
/// contain active episodes that were still incomplete; they are not retained
/// after the write. The streamed path never materializes per-step summaries or
/// the full batch in its retained state. Logical-byte accounting excludes
/// allocator capacity and temporary staging allocations.
/// [`peak_buffered_completed_episodes`](Self::peak_buffered_completed_episodes)
/// is the deterministic proxy for the completed-episode buffer's peak size.
#[derive(Clone, Debug)]
pub struct NativeStreamedRolloutReport {
    pub(super) spec: EnvSpec,
    pub(super) recorded_steps: u64,
    pub(super) chunks_written: usize,
    pub(super) episodes_written: usize,
    pub(super) peak_buffered_completed_episodes: usize,
    pub(super) max_live_episodes: usize,
    pub(super) peak_active_episode_transitions: usize,
    pub(super) peak_active_episode_bytes: usize,
    pub(super) max_active_episode_transitions: usize,
    pub(super) max_active_episode_bytes: usize,
}

impl NativeStreamedRolloutReport {
    /// Returns the specification of the recorded environment.
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    /// Returns the number of environment transitions written.
    #[must_use]
    pub const fn recorded_steps(&self) -> u64 {
        self.recorded_steps
    }

    /// Returns the number of chunks written to the trajectory writer.
    #[must_use]
    pub const fn chunks_written(&self) -> usize {
        self.chunks_written
    }

    /// Returns the number of episodes written to the trajectory writer.
    #[must_use]
    pub const fn episodes_written(&self) -> usize {
        self.episodes_written
    }

    /// Largest number of completed episodes buffered before a chunk write
    /// drained them. Active episodes included only in the final batch are not
    /// counted as completed buffered episodes.
    #[must_use]
    pub const fn peak_buffered_completed_episodes(&self) -> usize {
        self.peak_buffered_completed_episodes
    }

    /// Upper bound on concurrently active (incomplete) episodes: the worker
    /// count.
    #[must_use]
    pub const fn max_live_episodes(&self) -> usize {
        self.max_live_episodes
    }

    /// Largest transition count accepted for any active episode. This includes
    /// a terminal transition committed just before that episode was moved to
    /// the completed buffer.
    #[must_use]
    pub const fn peak_active_episode_transitions(&self) -> usize {
        self.peak_active_episode_transitions
    }

    /// Largest logical byte count accepted for any active episode. This includes
    /// a terminal transition committed just before that episode was moved to
    /// the completed buffer.
    #[must_use]
    pub const fn peak_active_episode_bytes(&self) -> usize {
        self.peak_active_episode_bytes
    }

    /// Configured transition bound for each active episode.
    #[must_use]
    pub const fn max_active_episode_transitions(&self) -> usize {
        self.max_active_episode_transitions
    }

    /// Configured logical retained-byte bound for each active episode.
    #[must_use]
    pub const fn max_active_episode_bytes(&self) -> usize {
        self.max_active_episode_bytes
    }
}
