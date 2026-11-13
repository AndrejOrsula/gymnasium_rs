//! The materialized doors: every summary and the whole trajectory batch retained in memory.

use gymnasium_core::space::SpaceSampleUniform;
use gymnasium_core::telemetry::{RunId, TELEMETRY_SCHEMA_VERSION};
use gymnasium_core::{
    GymnasiumResult, RecorderOptions, ScalarTrajectoryRecorder, TensorRecord,
    VectorTrajectoryRecorder,
};

use super::driver::{RolloutSink, drive_scalar, drive_vector};
use super::family::RecordableInstanceMetadata;
use super::metadata::{dataset_auto_reset_mode, recorded_params_tag, step_capacity_hint};
use super::progress::StreamObserverMode;
use super::{
    NativeRecordedRollout, NativeRecordedVectorRollout, NativeRecordedVectorStep,
    NativeRolloutConfig, NativeRolloutRecorder, NativeVectorRolloutConfig, RecordableScalarEnv,
    RecordableVectorEnv,
};
use crate::catalog::{
    AnyNativeContinuousEnv, AnyNativeContinuousVectorEnv, AnyNativeEnv, AnyNativeVectorEnv,
};
use crate::cleanup::run_with_cleanup;

/// Collects the staged reset and every step summary.
struct MaterializedSink<Frames, Step> {
    reset: Option<(TensorRecord<f32>, Frames)>,
    steps: Vec<Step>,
}

impl<Frames, Step> MaterializedSink<Frames, Step> {
    fn new(requested_steps: u64) -> Self {
        Self {
            reset: None,
            steps: Vec::with_capacity(step_capacity_hint(requested_steps)),
        }
    }

    #[must_use]
    fn into_parts(self) -> (TensorRecord<f32>, Frames, Vec<Step>) {
        let (observation, frames) = self
            .reset
            .expect("the driver stages the reset in full observer mode");
        (observation, frames, self.steps)
    }
}

impl<Recorder, Frames, Step> RolloutSink<Recorder, Frames, Step>
    for MaterializedSink<Frames, Step>
{
    fn mode(&self) -> StreamObserverMode {
        StreamObserverMode::Full
    }

    fn on_reset(&mut self, observation: TensorRecord<f32>, frames: Frames) -> GymnasiumResult<()> {
        self.reset = Some((observation, frames));
        Ok(())
    }

    fn on_step(&mut self, step: Step) -> GymnasiumResult<()> {
        self.steps.push(step);
        Ok(())
    }
}

impl NativeRolloutRecorder<'_> {
    /// Records a scalar rollout and materializes it completely in memory.
    ///
    /// The returned [`NativeRecordedRollout`] holds all per-step summaries and
    /// the full trajectory batch. Total retained materialized data grows with
    /// the recorded step and episode counts; the active episode itself still
    /// uses the finite [`RecorderOptions`] bounds, while completed episodes and
    /// summaries are not bounded. Use [`Self::record_rollout_to`] for bounded
    /// completed-episode buffering and no retained summaries.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `cfg.env_id()` is not a known ID or alias or a
    /// parameter override has an unknown name, a wrong kind or an out-of-domain value (a set that
    /// fails a cross-field rule returns that validation error),
    /// [`GymnasiumError::InvalidConfigError`] if a supplied
    /// `env_params` tag disagrees with the canonical overrides. Construction errors propagate from
    /// [`NativeEnvCatalog::make_discrete`], including
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`] for a resident-only or
    /// continuous-action row. While recording, errors propagate from the environment's reset, step,
    /// and text render, from action sampling, and from the trajectory recorder (such as
    /// [`GymnasiumError::ActiveEpisodeLimitExceeded`] when an episode outgrows the default
    /// [`RecorderOptions`] bounds). The environment is always closed; a close failure is a
    /// [`GymnasiumError::EnvironmentOperationError`], or a
    /// [`GymnasiumError::PrimaryAndCleanupError`] if recording had also failed.
    ///
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`]: gymnasium_core::GymnasiumError::UnsupportedEnvironmentCapability
    /// [`GymnasiumError::ActiveEpisodeLimitExceeded`]: gymnasium_core::GymnasiumError::ActiveEpisodeLimitExceeded
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`GymnasiumError::PrimaryAndCleanupError`]: gymnasium_core::GymnasiumError::PrimaryAndCleanupError
    /// [`NativeEnvCatalog::make_discrete`]: crate::NativeEnvCatalog::make_discrete
    pub fn record_rollout(
        &self,
        cfg: NativeRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedRollout> {
        self.record_rollout_for::<AnyNativeEnv>(cfg)
    }

    /// Records a scalar continuous-action rollout and materializes it in memory.
    ///
    /// The continuous twin of [`Self::record_rollout`], separate only because the recorded action
    /// dtype is part of the returned type.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `cfg.env_id()` is not a known ID or alias or a
    /// parameter override has an unknown name, a wrong kind or an out-of-domain value (a set that
    /// fails a cross-field rule returns that validation error),
    /// [`GymnasiumError::InvalidConfigError`] if a supplied
    /// `env_params` tag disagrees with the canonical overrides. Construction errors propagate from
    /// [`NativeEnvCatalog::make_continuous`], including
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`] for a resident-only or discrete-action
    /// row. While recording, errors propagate from the environment's reset, step, and text render,
    /// from action sampling, and from the trajectory recorder (such as
    /// [`GymnasiumError::ActiveEpisodeLimitExceeded`] when an episode outgrows the default
    /// [`RecorderOptions`] bounds). The environment is always closed; a close failure is a
    /// [`GymnasiumError::EnvironmentOperationError`], or a
    /// [`GymnasiumError::PrimaryAndCleanupError`] if recording had also failed.
    ///
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`]: gymnasium_core::GymnasiumError::UnsupportedEnvironmentCapability
    /// [`GymnasiumError::ActiveEpisodeLimitExceeded`]: gymnasium_core::GymnasiumError::ActiveEpisodeLimitExceeded
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`GymnasiumError::PrimaryAndCleanupError`]: gymnasium_core::GymnasiumError::PrimaryAndCleanupError
    /// [`NativeEnvCatalog::make_continuous`]: crate::NativeEnvCatalog::make_continuous
    pub fn record_continuous_rollout(
        &self,
        cfg: NativeRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedRollout<f32>> {
        self.record_rollout_for::<AnyNativeContinuousEnv>(cfg)
    }

    fn record_rollout_for<E>(
        &self,
        cfg: NativeRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedRollout<E::ActionDType>>
    where
        E: RecordableScalarEnv + RecordableInstanceMetadata,
        E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
        E::ActionTensorLike: Clone,
    {
        // Lifecycle span per the `gymnasium_core::telemetry` contract: each
        // recorded-rollout operation is one lifecycle unit with its own run ID.
        let span = tracing::info_span!(
            "gymnasium.rollout.record",
            environment_id = tracing::field::Empty,
            environment_options = tracing::field::Empty,
            execution = "scalar",
            requested_steps = cfg.steps(),
            seed = cfg.seed(),
            run_id = %RunId::generate(),
            telemetry_schema = TELEMETRY_SCHEMA_VERSION,
        );
        let _entered = span.enter();
        let descriptor = self
            .catalog
            .descriptor_with_options(cfg.env_id(), cfg.options())?;
        span.record("environment_id", descriptor.spec().id());
        span.record(
            "environment_options",
            tracing::field::debug(descriptor.options()),
        );
        let params_tag = recorded_params_tag(&cfg, &descriptor.params_schema())?;
        let env = E::make_from_catalog(self.catalog, cfg.env_config())?;
        let spec = env.instance_spec().clone();
        let (reset_observation, reset_render_text, steps, batch) = run_with_cleanup(
            env,
            |env| {
                let mut recorder = ScalarTrajectoryRecorder::<E>::new(RecorderOptions::default());
                let mut sink = MaterializedSink::new(cfg.steps());
                drive_scalar(env, &cfg, &mut recorder, &mut sink)?;
                let (reset_observation, reset_render_text, steps) = sink.into_parts();
                let batch = recorder.into_trajectory_batch(cfg.metadata(&spec, &params_tag));
                Ok((reset_observation, reset_render_text, steps, batch))
            },
            |env: &mut E| env.close(),
        )?;

        tracing::info!(
            recorded_steps = steps.len(),
            episode_count = batch.len(),
            "recorded native rollout"
        );

        Ok(NativeRecordedRollout {
            spec,
            reset_observation,
            reset_render_text,
            steps,
            batch,
        })
    }

    /// Records a vector rollout and materializes it completely in memory.
    ///
    /// The returned [`NativeRecordedVectorRollout`] holds all per-step
    /// summaries and the full trajectory batch. Total retained materialized
    /// data grows with the recorded step and episode counts; each active worker
    /// episode still uses the finite [`RecorderOptions`] bounds, while completed
    /// episodes and summaries are not bounded. Use
    /// [`Self::record_vector_rollout_to`] for bounded completed-episode buffering
    /// and no retained summaries.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `cfg.env_id()` is not a known ID or alias or a
    /// parameter override has an unknown name, a wrong kind or an out-of-domain value (a set that
    /// fails a cross-field rule returns that validation error),
    /// [`GymnasiumError::InvalidConfigError`] if a supplied
    /// `env_params` tag disagrees with the canonical overrides, and
    /// [`GymnasiumError::InvalidConfigError`] if `cfg.num_envs()` is zero. Construction errors
    /// propagate from [`NativeEnvCatalog::make_discrete_vector`], including
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`] for a resident-only or
    /// continuous-action row. While recording, errors propagate from the vector's reset, step, and
    /// text render, from action sampling, and from the trajectory recorder (such as
    /// [`GymnasiumError::ActiveEpisodeLimitExceeded`] when an episode outgrows the default
    /// [`RecorderOptions`] bounds). The vector is always closed; a close failure is a
    /// [`GymnasiumError::EnvironmentOperationError`], or a
    /// [`GymnasiumError::PrimaryAndCleanupError`] if recording had also failed.
    ///
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`]: gymnasium_core::GymnasiumError::UnsupportedEnvironmentCapability
    /// [`GymnasiumError::ActiveEpisodeLimitExceeded`]: gymnasium_core::GymnasiumError::ActiveEpisodeLimitExceeded
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`GymnasiumError::PrimaryAndCleanupError`]: gymnasium_core::GymnasiumError::PrimaryAndCleanupError
    /// [`NativeEnvCatalog::make_discrete_vector`]: crate::NativeEnvCatalog::make_discrete_vector
    pub fn record_vector_rollout(
        &self,
        cfg: NativeVectorRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedVectorRollout> {
        self.record_vector_rollout_for::<AnyNativeVectorEnv>(cfg)
    }

    /// Records a continuous-action vector rollout and materializes it in memory.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `cfg.env_id()` is not a known ID or alias or a
    /// parameter override has an unknown name, a wrong kind or an out-of-domain value (a set that
    /// fails a cross-field rule returns that validation error),
    /// [`GymnasiumError::InvalidConfigError`] if a supplied
    /// `env_params` tag disagrees with the canonical overrides, and
    /// [`GymnasiumError::InvalidConfigError`] if `cfg.num_envs()` is zero. Construction errors
    /// propagate from [`NativeEnvCatalog::make_continuous_vector`], including
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`] for a resident-only or discrete-action
    /// row. While recording, errors propagate from the vector's reset, step, and text render, from
    /// action sampling, and from the trajectory recorder (such as
    /// [`GymnasiumError::ActiveEpisodeLimitExceeded`] when an episode outgrows the default
    /// [`RecorderOptions`] bounds). The vector is always closed; a close failure is a
    /// [`GymnasiumError::EnvironmentOperationError`], or a
    /// [`GymnasiumError::PrimaryAndCleanupError`] if recording had also failed.
    ///
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`]: gymnasium_core::GymnasiumError::UnsupportedEnvironmentCapability
    /// [`GymnasiumError::ActiveEpisodeLimitExceeded`]: gymnasium_core::GymnasiumError::ActiveEpisodeLimitExceeded
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`GymnasiumError::PrimaryAndCleanupError`]: gymnasium_core::GymnasiumError::PrimaryAndCleanupError
    /// [`NativeEnvCatalog::make_continuous_vector`]: crate::NativeEnvCatalog::make_continuous_vector
    pub fn record_continuous_vector_rollout(
        &self,
        cfg: NativeVectorRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedVectorRollout<f32>> {
        self.record_vector_rollout_for::<AnyNativeContinuousVectorEnv>(cfg)
    }

    fn record_vector_rollout_for<E>(
        &self,
        cfg: NativeVectorRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedVectorRollout<E::ActionDType>>
    where
        E: RecordableVectorEnv + RecordableInstanceMetadata,
        E::BatchedActionSpace: SpaceSampleUniform<E::ActionDType, E::BatchedActionTensorLike>,
        E::BatchedActionTensorLike: Clone,
    {
        let span = tracing::info_span!(
            "gymnasium.rollout.record",
            environment_id = tracing::field::Empty,
            environment_options = tracing::field::Empty,
            execution = "vector",
            requested_steps = cfg.steps(),
            num_envs = cfg.num_envs(),
            seed = cfg.seed(),
            auto_reset_mode = cfg.auto_reset_mode().as_str(),
            run_id = %RunId::generate(),
            telemetry_schema = TELEMETRY_SCHEMA_VERSION,
        );
        let _entered = span.enter();
        self.catalog
            .validate_host_vector_size(cfg.env_id(), cfg.num_envs())?;
        let descriptor = self
            .catalog
            .descriptor_with_options(cfg.env_id(), cfg.options())?;
        span.record("environment_id", descriptor.spec().id());
        span.record(
            "environment_options",
            tracing::field::debug(descriptor.options()),
        );
        let params_tag = recorded_params_tag(&cfg, &descriptor.params_schema())?;
        let env = E::make_from_catalog(self.catalog, cfg.vector_env_config())?;
        let spec = env.instance_spec().clone();
        let (reset_observations, reset_render_texts, steps, batch) = run_with_cleanup(
            env,
            |env| {
                let mut recorder = VectorTrajectoryRecorder::<f32, E::ActionDType, f32>::new(
                    cfg.num_envs(),
                    RecorderOptions::default()
                        .with_auto_reset_mode(dataset_auto_reset_mode(cfg.auto_reset_mode())),
                );
                let mut sink =
                    MaterializedSink::<Vec<String>, NativeRecordedVectorStep<_>>::new(cfg.steps());
                drive_vector(env, &cfg, &mut recorder, &mut sink)?;
                let (reset_observations, reset_render_texts, steps) = sink.into_parts();
                let batch = recorder.into_trajectory_batch(cfg.metadata(&spec, &params_tag));
                Ok((reset_observations, reset_render_texts, steps, batch))
            },
            |env: &mut E| env.close(),
        )?;

        tracing::info!(
            recorded_steps = steps.len(),
            episode_count = batch.len(),
            "recorded native vector rollout"
        );

        Ok(NativeRecordedVectorRollout {
            spec,
            num_envs: cfg.num_envs(),
            auto_reset_mode: cfg.auto_reset_mode(),
            reset_observations,
            reset_render_texts,
            steps,
            batch,
        })
    }
}
