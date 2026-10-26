//! Buffer accounting and chunk publication for the streamed rollout paths.

use gymnasium_core::{
    DType, DatasetMetadata, EnvSpec, Episode, GymnasiumError, GymnasiumResult,
    ScalarTrajectoryRecorder, TrajectoryBatch, TrajectoryWriter, VectorTrajectoryRecorder,
};

use super::{NativeStreamedRolloutReport, RecordableScalarEnv};

/// How much of each transition a rollout sink consumes: nothing beyond the recorder (`None`),
/// the worker-step classification (`Step`, vector only), or complete summaries (`Full`). The
/// driver builds no summary and renders no frame a sink would discard.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum StreamObserverMode {
    None,
    Step,
    Full,
}

pub(super) struct StreamProgress {
    episodes_per_chunk: usize,
    max_live_episodes: usize,
    max_active_episode_transitions: usize,
    max_active_episode_bytes: usize,
    chunks_written: usize,
    episodes_written: usize,
    peak_buffered_completed_episodes: usize,
    peak_active_episode_transitions: usize,
    peak_active_episode_bytes: usize,
}

impl StreamProgress {
    #[must_use]
    pub(super) const fn new(
        episodes_per_chunk: usize,
        max_live_episodes: usize,
        max_active_episode_transitions: usize,
        max_active_episode_bytes: usize,
    ) -> Self {
        Self {
            episodes_per_chunk,
            max_live_episodes,
            max_active_episode_transitions,
            max_active_episode_bytes,
            chunks_written: 0,
            episodes_written: 0,
            peak_buffered_completed_episodes: 0,
            peak_active_episode_transitions: 0,
            peak_active_episode_bytes: 0,
        }
    }

    fn observe_buffered(&mut self, buffered: usize) {
        self.peak_buffered_completed_episodes = self.peak_buffered_completed_episodes.max(buffered);
    }

    fn observe_active(&mut self, transitions: usize, bytes: usize) {
        self.peak_active_episode_transitions =
            self.peak_active_episode_transitions.max(transitions);
        self.peak_active_episode_bytes = self.peak_active_episode_bytes.max(bytes);
    }

    fn write_chunk<A, W>(
        &mut self,
        writer: &mut W,
        metadata: &DatasetMetadata,
        episodes: Vec<Episode<f32, A, f32>>,
    ) -> GymnasiumResult<()>
    where
        A: DType,
        W: TrajectoryWriter<f32, A, f32>,
    {
        if episodes.is_empty() {
            return Ok(());
        }
        let episode_count = episodes.len();
        let batch = TrajectoryBatch::new(metadata.clone(), episodes);
        writer.write_batch(&batch)?;
        self.chunks_written += 1;
        self.episodes_written += episode_count;
        Ok(())
    }

    /// Records the recorder's active-episode peaks.
    pub(super) fn observe_recorder<R: ChunkSource>(&mut self, recorder: &R) {
        let (transitions, bytes) = recorder.peak_active_episode();
        self.observe_active(transitions, bytes);
    }

    /// After one recorded step: record the peaks, then write the completed episodes as one chunk
    /// once they reach the chunk threshold.
    pub(super) fn publish_ready_chunk<R, W>(
        &mut self,
        recorder: &mut R,
        writer: &mut W,
        metadata: &DatasetMetadata,
    ) -> GymnasiumResult<()>
    where
        R: ChunkSource,
        W: TrajectoryWriter<f32, R::Action, f32>,
    {
        self.observe_recorder(recorder);
        let buffered = recorder.completed_episode_count();
        self.observe_buffered(buffered);
        if buffered >= self.episodes_per_chunk {
            let episodes = recorder.take_completed_episodes();
            self.write_chunk(writer, metadata, episodes)?;
        }
        Ok(())
    }

    #[must_use]
    pub(super) const fn chunks_written(&self) -> usize {
        self.chunks_written
    }

    #[must_use]
    pub(super) const fn episodes_written(&self) -> usize {
        self.episodes_written
    }

    /// Writes the final batch (including any still-active episode). At least
    /// one batch is always written so empty rollouts remain readable. The
    /// active count is supplied separately so final active episodes do not
    /// inflate completed-buffer metrics.
    pub(super) fn finish<A, W>(
        &mut self,
        writer: &mut W,
        final_batch: &TrajectoryBatch<f32, A, f32>,
        final_active_episodes: usize,
    ) -> GymnasiumResult<()>
    where
        A: DType,
        W: TrajectoryWriter<f32, A, f32>,
    {
        let completed_in_final_batch = final_batch.len().saturating_sub(final_active_episodes);
        self.observe_buffered(completed_in_final_batch);
        if final_batch.is_empty() && self.chunks_written > 0 {
            return Ok(());
        }
        writer.write_batch(final_batch)?;
        self.chunks_written += 1;
        self.episodes_written += final_batch.len();
        Ok(())
    }

    pub(super) fn abort_error(&self, error: GymnasiumError) -> GymnasiumError {
        GymnasiumError::StreamedRolloutError {
            chunks_written: self.chunks_written,
            source: Box::new(error),
        }
    }

    #[must_use]
    pub(super) fn into_report(
        self,
        spec: EnvSpec,
        recorded_steps: u64,
    ) -> NativeStreamedRolloutReport {
        NativeStreamedRolloutReport {
            spec,
            recorded_steps,
            chunks_written: self.chunks_written,
            episodes_written: self.episodes_written,
            peak_buffered_completed_episodes: self.peak_buffered_completed_episodes,
            max_live_episodes: self.max_live_episodes,
            peak_active_episode_transitions: self.peak_active_episode_transitions,
            peak_active_episode_bytes: self.peak_active_episode_bytes,
            max_active_episode_transitions: self.max_active_episode_transitions,
            max_active_episode_bytes: self.max_active_episode_bytes,
        }
    }
}

/// The completed-episode buffer of either trajectory recorder, as chunk publication reads it.
pub(super) trait ChunkSource {
    type Action: DType;

    /// Largest accepted active-episode `(transitions, logical bytes)`.
    #[must_use]
    fn peak_active_episode(&self) -> (usize, usize);

    #[must_use]
    fn completed_episode_count(&self) -> usize;

    #[must_use]
    fn take_completed_episodes(&mut self) -> Vec<Episode<f32, Self::Action, f32>>;
}

impl<E: RecordableScalarEnv> ChunkSource for ScalarTrajectoryRecorder<E> {
    type Action = E::ActionDType;

    fn peak_active_episode(&self) -> (usize, usize) {
        (
            self.peak_active_episode_transitions(),
            self.peak_active_episode_bytes(),
        )
    }

    fn completed_episode_count(&self) -> usize {
        self.completed_episodes().len()
    }

    fn take_completed_episodes(&mut self) -> Vec<Episode<f32, Self::Action, f32>> {
        self.take_completed()
    }
}

impl<A: DType> ChunkSource for VectorTrajectoryRecorder<f32, A, f32> {
    type Action = A;

    fn peak_active_episode(&self) -> (usize, usize) {
        (
            self.peak_active_episode_transitions(),
            self.peak_active_episode_bytes(),
        )
    }

    fn completed_episode_count(&self) -> usize {
        self.completed_episodes().count()
    }

    fn take_completed_episodes(&mut self) -> Vec<Episode<f32, Self::Action, f32>> {
        self.take_completed()
    }
}
