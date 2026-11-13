//! The streamed doors: completed-episode chunks written through a caller's writer, summaries
//! only as transient observer views.

use gymnasium_core::space::SpaceSampleUniform;
use gymnasium_core::telemetry::{RunId, TELEMETRY_SCHEMA_VERSION};
use gymnasium_core::{
    DType, DatasetMetadata, GymnasiumError, GymnasiumResult, RecorderOptions,
    ScalarTrajectoryRecorder, TensorRecord, TrajectoryWriter, VectorTrajectoryRecorder,
    VectorWorkerStep,
};

use super::driver::{self, RolloutSink};
use super::family::RecordableInstanceMetadata;
use super::metadata;
use super::progress::{ChunkSource, StreamObserverMode, StreamProgress};
use super::{
    NativeRecordedStep, NativeRecordedVectorStep, NativeRolloutChunking, NativeRolloutConfig,
    NativeRolloutRecorder, NativeStreamedRolloutReport, NativeVectorRolloutConfig,
    RecordableScalarEnv, RecordableVectorEnv,
};
use crate::catalog::{
    AnyNativeContinuousEnv, AnyNativeContinuousVectorEnv, AnyNativeEnv, AnyNativeVectorEnv,
    NativeCapability,
};
use crate::cleanup;

/// Admits a streamed door by its declared capability; `execution` is `scalar` or `vector`.
fn require_streaming(
    capability: NativeCapability,
    environment_id: &str,
    execution: &str,
) -> GymnasiumResult<()> {
    match capability {
        NativeCapability::Supported => Ok(()),
        NativeCapability::Unsupported { reason } => {
            Err(GymnasiumError::UnsupportedEnvironmentCapability {
                environment_id: environment_id.to_string(),
                capability: reason,
            })
        }
        NativeCapability::RequiresFeature { feature } => {
            Err(GymnasiumError::DependencyError(format!(
                "Native {execution} streaming trajectory recording requires Cargo feature '{feature}'"
            )))
        }
    }
}

/// Forwards transient summaries to caller observers and publishes completed-episode chunks
/// after every recorded step.
struct StreamSink<'stream, W, Reset, Step, WorkerStep> {
    mode: StreamObserverMode,
    progress: &'stream mut StreamProgress,
    writer: &'stream mut W,
    metadata: &'stream DatasetMetadata,
    on_reset: Reset,
    on_step: Step,
    on_worker_steps: WorkerStep,
}

impl<W, Reset, Step, WorkerStep> StreamSink<'_, W, Reset, Step, WorkerStep> {
    fn observe<R: ChunkSource>(&mut self, recorder: &R) {
        self.progress.observe_recorder(recorder);
    }

    fn publish<R>(&mut self, recorder: &mut R) -> GymnasiumResult<()>
    where
        R: ChunkSource,
        W: TrajectoryWriter<f32, R::Action, f32>,
    {
        self.progress
            .publish_ready_chunk(recorder, self.writer, self.metadata)
    }
}

impl<E, W, Reset, Step, WorkerStep>
    RolloutSink<ScalarTrajectoryRecorder<E>, String, NativeRecordedStep<E::ActionDType>>
    for StreamSink<'_, W, Reset, Step, WorkerStep>
where
    E: RecordableScalarEnv,
    W: TrajectoryWriter<f32, E::ActionDType, f32>,
    Reset: FnMut(&TensorRecord<f32>, &str) -> GymnasiumResult<()>,
    Step: FnMut(&NativeRecordedStep<E::ActionDType>) -> GymnasiumResult<()>,
{
    fn mode(&self) -> StreamObserverMode {
        self.mode
    }

    fn on_reset(&mut self, observation: TensorRecord<f32>, frame: String) -> GymnasiumResult<()> {
        (self.on_reset)(&observation, frame.as_str())
    }

    fn on_step(&mut self, step: NativeRecordedStep<E::ActionDType>) -> GymnasiumResult<()> {
        (self.on_step)(&step)
    }

    fn after_reset(&mut self, recorder: &ScalarTrajectoryRecorder<E>) {
        self.observe(recorder);
    }

    fn after_step(&mut self, recorder: &mut ScalarTrajectoryRecorder<E>) -> GymnasiumResult<()> {
        self.publish(recorder)
    }
}

impl<A, W, Reset, Step, WorkerStep>
    RolloutSink<VectorTrajectoryRecorder<f32, A, f32>, Vec<String>, NativeRecordedVectorStep<A>>
    for StreamSink<'_, W, Reset, Step, WorkerStep>
where
    A: DType,
    W: TrajectoryWriter<f32, A, f32>,
    Reset: FnMut(&TensorRecord<f32>, &[String]) -> GymnasiumResult<()>,
    Step: FnMut(&NativeRecordedVectorStep<A>) -> GymnasiumResult<()>,
    WorkerStep: FnMut(u64, &[VectorWorkerStep]) -> GymnasiumResult<()>,
{
    fn mode(&self) -> StreamObserverMode {
        self.mode
    }

    fn on_reset(
        &mut self,
        observations: TensorRecord<f32>,
        frames: Vec<String>,
    ) -> GymnasiumResult<()> {
        (self.on_reset)(&observations, &frames)
    }

    fn on_step(&mut self, step: NativeRecordedVectorStep<A>) -> GymnasiumResult<()> {
        (self.on_step)(&step)
    }

    fn on_worker_steps(
        &mut self,
        step_index: u64,
        worker_steps: &[VectorWorkerStep],
    ) -> GymnasiumResult<()> {
        (self.on_worker_steps)(step_index, worker_steps)
    }

    fn after_reset(&mut self, recorder: &VectorTrajectoryRecorder<f32, A, f32>) {
        self.observe(recorder);
    }

    fn after_step(
        &mut self,
        recorder: &mut VectorTrajectoryRecorder<f32, A, f32>,
    ) -> GymnasiumResult<()> {
        self.publish(recorder)
    }
}

impl NativeRolloutRecorder<'_> {
    /// Streams a scalar rollout through an existing [`TrajectoryWriter`] in
    /// completed-episode chunks instead of materializing it.
    ///
    /// Active-episode payload stays bounded by the chunking policy: at most one
    /// active episode, within its configured transition and logical-byte bounds,
    /// plus one chunk of completed episodes is buffered, and no per-step summaries or render
    /// output are retained. Small rollouts produce the same episodes as
    /// [`Self::record_rollout`] under the same configuration. This operation does not call
    /// [`TrajectoryWriter::finish`]; the caller owns finalization, and for
    /// transactional writers no destination is published until the caller
    /// finishes the writer. On error, writer finalization is not attempted;
    /// successfully written chunks have writer-defined visibility/publication,
    /// and the error states exactly how many chunk writes completed.
    ///
    /// # Errors
    ///
    /// Every error is a [`GymnasiumError::StreamedRolloutError`] that records how many chunk writes
    /// completed before the failure. Its source is any error [`Self::record_rollout`] can return
    /// for the same configuration, [`GymnasiumError::UnsupportedEnvironmentCapability`] if the row
    /// does not support streamed scalar recording, [`GymnasiumError::DependencyError`] if that
    /// support needs a disabled Cargo feature, an active-episode bound violation under `chunking`,
    /// or an error from `writer`'s [`TrajectoryWriter::write_batch`].
    pub fn record_rollout_to<W>(
        &self,
        cfg: NativeRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        W: TrajectoryWriter<f32, usize, f32>,
    {
        self.record_rollout_to_with_observer_inner::<AnyNativeEnv, _, _, _>(
            cfg,
            chunking,
            writer,
            |_observation, _render_text| Ok(()),
            |_step| Ok(()),
            StreamObserverMode::None,
        )
    }

    /// Streams a scalar rollout and invokes observers for the reset and each
    /// accepted step. Observer values are transient views; the route does not
    /// retain summaries or render output after the callback returns.
    ///
    /// # Errors
    ///
    /// Every error is a [`GymnasiumError::StreamedRolloutError`] that records how many chunk writes
    /// completed before the failure. Its source is any error [`Self::record_rollout`] can return
    /// for the same configuration, [`GymnasiumError::UnsupportedEnvironmentCapability`] if the row
    /// does not support streamed scalar recording, [`GymnasiumError::DependencyError`] if that
    /// support needs a disabled Cargo feature, an active-episode bound violation under `chunking`,
    /// an error from `writer`'s [`TrajectoryWriter::write_batch`], or an error returned by an
    /// observer callback.
    pub fn record_rollout_to_with_observer<W, Reset, Step>(
        &self,
        cfg: NativeRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
        observe_reset: Reset,
        observe_step: Step,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        W: TrajectoryWriter<f32, usize, f32>,
        Reset: FnMut(&TensorRecord<f32>, &str) -> GymnasiumResult<()>,
        Step: FnMut(&NativeRecordedStep) -> GymnasiumResult<()>,
    {
        self.record_rollout_to_with_observer_inner::<AnyNativeEnv, _, _, _>(
            cfg,
            chunking,
            writer,
            observe_reset,
            observe_step,
            StreamObserverMode::Full,
        )
    }

    /// Streams a continuous-action scalar rollout, with observers, to a writer.
    ///
    /// # Errors
    ///
    /// Every error is a [`GymnasiumError::StreamedRolloutError`] that records how many chunk writes
    /// completed before the failure. Its source is any error [`Self::record_continuous_rollout`]
    /// can return for the same configuration, [`GymnasiumError::UnsupportedEnvironmentCapability`]
    /// if the row does not support streamed scalar recording, [`GymnasiumError::DependencyError`]
    /// if that support needs a disabled Cargo feature, an active-episode bound violation under
    /// `chunking`, an error from `writer`'s [`TrajectoryWriter::write_batch`], or an error returned
    /// by an observer callback.
    pub fn record_continuous_rollout_to_with_observer<W, Reset, Step>(
        &self,
        cfg: NativeRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
        observe_reset: Reset,
        observe_step: Step,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        W: TrajectoryWriter<f32, f32, f32>,
        Reset: FnMut(&TensorRecord<f32>, &str) -> GymnasiumResult<()>,
        Step: FnMut(&NativeRecordedStep<f32>) -> GymnasiumResult<()>,
    {
        self.record_rollout_to_with_observer_inner::<AnyNativeContinuousEnv, _, _, _>(
            cfg,
            chunking,
            writer,
            observe_reset,
            observe_step,
            StreamObserverMode::Full,
        )
    }

    fn record_rollout_to_with_observer_inner<E, W, Reset, Step>(
        &self,
        cfg: NativeRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
        observe_reset: Reset,
        observe_step: Step,
        observer_mode: StreamObserverMode,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        E: RecordableScalarEnv + RecordableInstanceMetadata,
        E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
        E::ActionTensorLike: Clone,
        W: TrajectoryWriter<f32, E::ActionDType, f32>,
        Reset: FnMut(&TensorRecord<f32>, &str) -> GymnasiumResult<()>,
        Step: FnMut(&NativeRecordedStep<E::ActionDType>) -> GymnasiumResult<()>,
    {
        let span = tracing::info_span!(
            "gymnasium.rollout.record_to",
            environment_id = tracing::field::Empty,
            environment_options = tracing::field::Empty,
            execution = "scalar",
            requested_steps = cfg.steps(),
            seed = cfg.seed(),
            episodes_per_chunk = chunking.completed_episodes_per_chunk(),
            run_id = %RunId::generate(),
            telemetry_schema = TELEMETRY_SCHEMA_VERSION,
        );
        let _entered = span.enter();
        let mut progress = StreamProgress::new(
            chunking.completed_episodes_per_chunk(),
            1,
            chunking.max_active_episode_transitions(),
            chunking.max_active_episode_bytes(),
        );
        let descriptor = self
            .catalog
            .descriptor_with_options(cfg.env_id(), cfg.options())
            .map_err(|error| progress.abort_error(error))?;
        let registered_spec = descriptor.spec().clone();
        span.record("environment_id", registered_spec.id());
        span.record(
            "environment_options",
            tracing::field::debug(registered_spec.options()),
        );
        require_streaming(
            descriptor.capabilities().streaming_recording_scalar(),
            registered_spec.id(),
            "scalar",
        )
        .map_err(|error| progress.abort_error(error))?;
        let params_tag = metadata::recorded_params_tag(&cfg, &descriptor.params_schema())
            .map_err(|error| progress.abort_error(error))?;
        let env = E::make_from_catalog(self.catalog, cfg.env_config())
            .map_err(|error| progress.abort_error(error))?;
        let spec = env.instance_spec().clone();
        let metadata = cfg.metadata(&spec, &params_tag);
        let result = cleanup::run_with_cleanup(
            env,
            |env| {
                let mut recorder = ScalarTrajectoryRecorder::<E>::new(
                    RecorderOptions::default()
                        .with_max_active_episode_transitions(
                            chunking.max_active_episode_transitions(),
                        )
                        .with_max_active_episode_bytes(chunking.max_active_episode_bytes()),
                );
                let mut sink = StreamSink {
                    mode: observer_mode,
                    progress: &mut progress,
                    writer: &mut *writer,
                    metadata: &metadata,
                    on_reset: observe_reset,
                    on_step: observe_step,
                    on_worker_steps: (),
                };
                let recorded_steps = driver::drive_scalar(env, &cfg, &mut recorder, &mut sink)?;

                let final_active_episodes = recorder.active_episode_count();
                let final_batch = recorder.into_trajectory_batch(metadata.clone());
                progress.finish(writer, &final_batch, final_active_episodes)?;
                Ok(recorded_steps)
            },
            |env: &mut E| env.close(),
        );
        let recorded_steps = result.map_err(|error| progress.abort_error(error))?;

        tracing::info!(
            recorded_steps,
            chunks_written = progress.chunks_written(),
            episodes_written = progress.episodes_written(),
            "streamed native rollout"
        );

        Ok(progress.into_report(spec, recorded_steps))
    }

    /// Streams a vector rollout through an existing [`TrajectoryWriter`] in
    /// completed-episode chunks instead of materializing it.
    ///
    /// Active-episode payload stays bounded by the chunking policy and the worker
    /// count: at most `num_envs` active episodes, each within its configured
    /// transition and logical-byte bounds, plus one chunk of completed episodes
    /// buffered, and no per-step summaries or render output are retained. The
    /// logical-byte accounting excludes allocator capacity and temporary staging
    /// allocations.
    /// Small rollouts produce the same episodes as
    /// [`Self::record_vector_rollout`] under the same configuration; chunked
    /// outputs preserve each worker's episode order. This operation does not
    /// call [`TrajectoryWriter::finish`]; the caller owns finalization, and
    /// for transactional writers no destination is published until the caller
    /// finishes the writer. On error, writer finalization is not attempted;
    /// successfully written chunks have writer-defined visibility/publication,
    /// and the error states exactly how many chunk writes completed.
    ///
    /// # Errors
    ///
    /// Every error is a [`GymnasiumError::StreamedRolloutError`] that records how many chunk writes
    /// completed before the failure. Its source is any error [`Self::record_vector_rollout`] can
    /// return for the same configuration, [`GymnasiumError::UnsupportedEnvironmentCapability`] if
    /// the row does not support streamed vector recording, [`GymnasiumError::DependencyError`] if
    /// that support needs a disabled Cargo feature, an active-episode bound violation under
    /// `chunking`, or an error from `writer`'s [`TrajectoryWriter::write_batch`].
    pub fn record_vector_rollout_to<W>(
        &self,
        cfg: NativeVectorRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        W: TrajectoryWriter<f32, usize, f32>,
    {
        self.record_vector_rollout_to_with_observer_inner::<AnyNativeVectorEnv, _, _, _, _>(
            cfg,
            chunking,
            writer,
            |_observations, _render_texts| Ok(()),
            |_step| Ok(()),
            |_step_index, _worker_steps| Ok(()),
            StreamObserverMode::None,
        )
    }

    /// Streams a vector rollout while invoking `observe` after each accepted
    /// step. The observer receives the one-based step index and worker-step
    /// classifications without retaining rollout summaries.
    ///
    /// # Errors
    ///
    /// Every error is a [`GymnasiumError::StreamedRolloutError`] that records how many chunk writes
    /// completed before the failure. Its source is any error [`Self::record_vector_rollout`] can
    /// return for the same configuration, [`GymnasiumError::UnsupportedEnvironmentCapability`] if
    /// the row does not support streamed vector recording, [`GymnasiumError::DependencyError`] if
    /// that support needs a disabled Cargo feature, an active-episode bound violation under
    /// `chunking`, an error from `writer`'s [`TrajectoryWriter::write_batch`], or an error returned
    /// by an observer callback.
    pub fn record_vector_rollout_to_with_step_observer<W, F>(
        &self,
        cfg: NativeVectorRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
        mut observe: F,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        W: TrajectoryWriter<f32, usize, f32>,
        F: FnMut(u64, &[VectorWorkerStep]) -> GymnasiumResult<()>,
    {
        self.record_vector_rollout_to_with_observer_inner::<AnyNativeVectorEnv, _, _, _, _>(
            cfg,
            chunking,
            writer,
            |_observations, _render_texts| Ok(()),
            |_step| Ok(()),
            move |step_index, worker_steps| observe(step_index, worker_steps),
            StreamObserverMode::Step,
        )
    }

    /// Streams a vector rollout and invokes observers for the reset and each
    /// accepted step. Observer values are transient views; the route does not
    /// retain summaries or render output after the callback returns.
    ///
    /// # Errors
    ///
    /// Every error is a [`GymnasiumError::StreamedRolloutError`] that records how many chunk writes
    /// completed before the failure. Its source is any error [`Self::record_vector_rollout`] can
    /// return for the same configuration, [`GymnasiumError::UnsupportedEnvironmentCapability`] if
    /// the row does not support streamed vector recording, [`GymnasiumError::DependencyError`] if
    /// that support needs a disabled Cargo feature, an active-episode bound violation under
    /// `chunking`, an error from `writer`'s [`TrajectoryWriter::write_batch`], or an error returned
    /// by an observer callback.
    pub fn record_vector_rollout_to_with_observer<W, Reset, Step>(
        &self,
        cfg: NativeVectorRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
        observe_reset: Reset,
        observe_step: Step,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        W: TrajectoryWriter<f32, usize, f32>,
        Reset: FnMut(&TensorRecord<f32>, &[String]) -> GymnasiumResult<()>,
        Step: FnMut(&NativeRecordedVectorStep) -> GymnasiumResult<()>,
    {
        self.record_vector_rollout_to_with_observer_inner::<AnyNativeVectorEnv, _, _, _, _>(
            cfg,
            chunking,
            writer,
            observe_reset,
            observe_step,
            |_step_index, _worker_steps| Ok(()),
            StreamObserverMode::Full,
        )
    }

    /// Streams a continuous-action vector rollout, with observers, to a writer.
    ///
    /// # Errors
    ///
    /// Every error is a [`GymnasiumError::StreamedRolloutError`] that records how many chunk writes
    /// completed before the failure. Its source is any error
    /// [`Self::record_continuous_vector_rollout`] can return for the same configuration,
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`] if the row does not support streamed
    /// vector recording, [`GymnasiumError::DependencyError`] if that support needs a disabled Cargo
    /// feature, an active-episode bound violation under `chunking`, an error from `writer`'s
    /// [`TrajectoryWriter::write_batch`], or an error returned by an observer callback.
    pub fn record_continuous_vector_rollout_to_with_observer<W, Reset, Step>(
        &self,
        cfg: NativeVectorRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
        observe_reset: Reset,
        observe_step: Step,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        W: TrajectoryWriter<f32, f32, f32>,
        Reset: FnMut(&TensorRecord<f32>, &[String]) -> GymnasiumResult<()>,
        Step: FnMut(&NativeRecordedVectorStep<f32>) -> GymnasiumResult<()>,
    {
        self.record_vector_rollout_to_with_observer_inner::<AnyNativeContinuousVectorEnv, _, _, _, _>(
            cfg,
            chunking,
            writer,
            observe_reset,
            observe_step,
            |_step_index, _worker_steps| Ok(()),
            StreamObserverMode::Full,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the shared recorder threads every public entry point's options"
    )]
    fn record_vector_rollout_to_with_observer_inner<E, W, Reset, Step, WorkerStep>(
        &self,
        cfg: NativeVectorRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
        observe_reset: Reset,
        observe_full_step: Step,
        observe_step: WorkerStep,
        observer_mode: StreamObserverMode,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        E: RecordableVectorEnv + RecordableInstanceMetadata,
        E::BatchedActionSpace: SpaceSampleUniform<E::ActionDType, E::BatchedActionTensorLike>,
        E::BatchedActionTensorLike: Clone,
        W: TrajectoryWriter<f32, E::ActionDType, f32>,
        Reset: FnMut(&TensorRecord<f32>, &[String]) -> GymnasiumResult<()>,
        Step: FnMut(&NativeRecordedVectorStep<E::ActionDType>) -> GymnasiumResult<()>,
        WorkerStep: FnMut(u64, &[VectorWorkerStep]) -> GymnasiumResult<()>,
    {
        let span = tracing::info_span!(
            "gymnasium.rollout.record_to",
            environment_id = tracing::field::Empty,
            environment_options = tracing::field::Empty,
            execution = "vector",
            requested_steps = cfg.steps(),
            num_envs = cfg.num_envs(),
            seed = cfg.seed(),
            auto_reset_mode = cfg.auto_reset_mode().as_str(),
            episodes_per_chunk = chunking.completed_episodes_per_chunk(),
            run_id = %RunId::generate(),
            telemetry_schema = TELEMETRY_SCHEMA_VERSION,
        );
        let _entered = span.enter();
        let mut progress = StreamProgress::new(
            chunking.completed_episodes_per_chunk(),
            cfg.num_envs(),
            chunking.max_active_episode_transitions(),
            chunking.max_active_episode_bytes(),
        );
        // Constructor order, as in the materialized door: host/size admission precedes ID
        // resolution and parameter provenance.
        self.catalog
            .validate_host_vector_size(cfg.env_id(), cfg.num_envs())
            .map_err(|error| progress.abort_error(error))?;
        let descriptor = self
            .catalog
            .descriptor_with_options(cfg.env_id(), cfg.options())
            .map_err(|error| progress.abort_error(error))?;
        let registered_spec = descriptor.spec().clone();
        span.record("environment_id", registered_spec.id());
        span.record(
            "environment_options",
            tracing::field::debug(registered_spec.options()),
        );
        require_streaming(
            descriptor.capabilities().streaming_recording_vector(),
            registered_spec.id(),
            "vector",
        )
        .map_err(|error| progress.abort_error(error))?;
        let params_tag = metadata::recorded_params_tag(&cfg, &descriptor.params_schema())
            .map_err(|error| progress.abort_error(error))?;
        let env = E::make_from_catalog(self.catalog, cfg.vector_env_config())
            .map_err(|error| progress.abort_error(error))?;
        let spec = env.instance_spec().clone();
        let metadata = cfg.metadata(&spec, &params_tag);
        let result = cleanup::run_with_cleanup(
            env,
            |env| {
                let recorder_options = RecorderOptions::default()
                    .with_auto_reset_mode(metadata::dataset_auto_reset_mode(cfg.auto_reset_mode()))
                    .with_max_active_episode_transitions(chunking.max_active_episode_transitions())
                    .with_max_active_episode_bytes(chunking.max_active_episode_bytes());
                let mut recorder = VectorTrajectoryRecorder::<f32, E::ActionDType, f32>::new(
                    cfg.num_envs(),
                    recorder_options,
                );
                let mut sink = StreamSink {
                    mode: observer_mode,
                    progress: &mut progress,
                    writer: &mut *writer,
                    metadata: &metadata,
                    on_reset: observe_reset,
                    on_step: observe_full_step,
                    on_worker_steps: observe_step,
                };
                let recorded_steps = driver::drive_vector(env, &cfg, &mut recorder, &mut sink)?;

                let final_active_episodes = recorder.active_episode_count();
                let final_batch = recorder.into_trajectory_batch(metadata.clone());
                progress.finish(writer, &final_batch, final_active_episodes)?;
                Ok(recorded_steps)
            },
            |env: &mut E| env.close(),
        );
        let recorded_steps = result.map_err(|error| progress.abort_error(error))?;

        tracing::info!(
            recorded_steps,
            chunks_written = progress.chunks_written(),
            episodes_written = progress.episodes_written(),
            "streamed native vector rollout"
        );

        Ok(progress.into_report(spec, recorded_steps))
    }
}
