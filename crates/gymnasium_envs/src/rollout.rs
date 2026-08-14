//! Rollout capture for Rust-native environments.

use gymnasium_core::{
    space::SpaceSampleUniform,
    telemetry::{RunId, TELEMETRY_SCHEMA_VERSION},
    AutoResetMode, DatasetMetadata, Env, EnvSpec, Episode, GymnasiumError, GymnasiumResult, Info,
    RecorderOptions, ScalarTrajectoryRecorder, TensorRecord, TrajectoryBatch, TrajectoryWriter,
    VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorTrajectoryRecorder, VectorWorkerStep,
};
use rand::SeedableRng;

use crate::{
    catalog::{
        AnyNativeEnv, AnyNativeVectorEnv, NativeEnvCatalog, NativeEnvConfig, NativeVectorEnvConfig,
    },
    classic_control::{render_mode_produces_text, DiscreteAction},
    preview::run_with_cleanup,
};

/// Construction config for a recorded scalar rollout over a Rust-native environment.
#[derive(Clone, Debug)]
pub struct NativeRolloutConfig {
    env_id: String,
    steps: u64,
    seed: u64,
    render_mode: gymnasium_core::RenderMode,
    metadata_name: String,
    tags: Vec<(String, String)>,
}

impl NativeRolloutConfig {
    #[must_use]
    pub fn new(env_id: impl Into<String>, steps: u64) -> Self {
        Self {
            env_id: env_id.into(),
            steps,
            seed: 0,
            render_mode: gymnasium_core::RenderMode::None,
            metadata_name: "gymnasium_native_rollout".to_string(),
            tags: vec![
                ("schema".to_string(), "experimental".to_string()),
                ("env_source".to_string(), "rust".to_string()),
            ],
        }
    }

    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    #[must_use]
    pub fn with_render_mode(mut self, render_mode: gymnasium_core::RenderMode) -> Self {
        self.render_mode = render_mode;
        self
    }

    #[must_use]
    pub fn with_metadata_name(mut self, metadata_name: impl Into<String>) -> Self {
        self.metadata_name = metadata_name.into();
        self
    }

    #[must_use]
    pub fn with_tag(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.tags.push((key.into(), value.into()));
        self
    }

    #[must_use]
    pub fn with_tags<I, K, V>(mut self, tags: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.tags.extend(
            tags.into_iter()
                .map(|(key, value)| (key.into(), value.into())),
        );
        self
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    #[must_use]
    pub const fn render_mode(&self) -> &gymnasium_core::RenderMode {
        &self.render_mode
    }

    #[must_use]
    pub fn metadata_name(&self) -> &str {
        &self.metadata_name
    }

    #[must_use]
    pub fn tags(&self) -> &[(String, String)] {
        &self.tags
    }
}

/// Construction config for a recorded vector rollout over Rust-native environments.
#[derive(Clone, Debug)]
pub struct NativeVectorRolloutConfig {
    env_id: String,
    num_envs: usize,
    steps: u64,
    seed: u64,
    render_mode: gymnasium_core::RenderMode,
    auto_reset_mode: VectorAutoResetMode,
    metadata_name: String,
    tags: Vec<(String, String)>,
}

impl NativeVectorRolloutConfig {
    #[must_use]
    pub fn new(env_id: impl Into<String>, num_envs: usize, steps: u64) -> Self {
        Self {
            env_id: env_id.into(),
            num_envs,
            steps,
            seed: 0,
            render_mode: gymnasium_core::RenderMode::None,
            auto_reset_mode: VectorAutoResetMode::NextStep,
            metadata_name: "gymnasium_native_vector_rollout".to_string(),
            tags: vec![
                ("schema".to_string(), "experimental".to_string()),
                ("env_source".to_string(), "rust".to_string()),
                ("rollout_kind".to_string(), "vector".to_string()),
            ],
        }
    }

    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    #[must_use]
    pub fn with_render_mode(mut self, render_mode: gymnasium_core::RenderMode) -> Self {
        self.render_mode = render_mode;
        self
    }

    #[must_use]
    pub const fn with_auto_reset_mode(mut self, auto_reset_mode: VectorAutoResetMode) -> Self {
        self.auto_reset_mode = auto_reset_mode;
        self
    }

    #[must_use]
    pub fn with_metadata_name(mut self, metadata_name: impl Into<String>) -> Self {
        self.metadata_name = metadata_name.into();
        self
    }

    #[must_use]
    pub fn with_tag(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.tags.push((key.into(), value.into()));
        self
    }

    #[must_use]
    pub fn with_tags<I, K, V>(mut self, tags: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.tags.extend(
            tags.into_iter()
                .map(|(key, value)| (key.into(), value.into())),
        );
        self
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    #[must_use]
    pub const fn render_mode(&self) -> &gymnasium_core::RenderMode {
        &self.render_mode
    }

    #[must_use]
    pub const fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.auto_reset_mode
    }

    #[must_use]
    pub fn metadata_name(&self) -> &str {
        &self.metadata_name
    }

    #[must_use]
    pub fn tags(&self) -> &[(String, String)] {
        &self.tags
    }
}

/// A recorded scalar rollout over a Rust-native environment.
///
/// This is the materialized interface: it holds every per-step summary plus
/// the complete trajectory batch in memory, so its footprint grows with the
/// recorded step and episode counts and it makes no bounded-memory claim. Use
/// [`NativeRolloutRecorder::record_rollout_to`] to stream completed episodes
/// through a [`TrajectoryWriter`] with bounded buffering instead.
#[derive(Clone, Debug)]
pub struct NativeRecordedRollout {
    spec: EnvSpec,
    reset_observation: TensorRecord<f32>,
    reset_render_text: String,
    steps: Vec<NativeRecordedStep>,
    batch: TrajectoryBatch<f32, usize, f32>,
}

impl NativeRecordedRollout {
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub const fn reset_observation(&self) -> &TensorRecord<f32> {
        &self.reset_observation
    }

    /// Text frame captured after the initial reset. Frames are captured only
    /// when the configured render mode produces text (`text`/`ansi` or
    /// `human`); other modes record an empty string.
    #[must_use]
    pub fn reset_render_text(&self) -> &str {
        &self.reset_render_text
    }

    #[must_use]
    pub fn steps(&self) -> &[NativeRecordedStep] {
        &self.steps
    }

    #[must_use]
    pub const fn trajectory_batch(&self) -> &TrajectoryBatch<f32, usize, f32> {
        &self.batch
    }

    #[must_use]
    pub fn into_trajectory_batch(self) -> TrajectoryBatch<f32, usize, f32> {
        self.batch
    }
}

/// Per-step summary captured while recording a native rollout.
///
/// The summary retains the same transition facts as the trajectory batch:
/// action, observation, reward, terminal flags, and the environment's
/// unfiltered step info.
#[derive(Clone, Debug)]
pub struct NativeRecordedStep {
    step_index: u64,
    action: TensorRecord<usize>,
    observation: TensorRecord<f32>,
    reward: f32,
    terminated: bool,
    truncated: bool,
    info: Info,
    render_text: String,
}

impl NativeRecordedStep {
    #[must_use]
    pub const fn step_index(&self) -> u64 {
        self.step_index
    }

    #[must_use]
    pub const fn action(&self) -> &TensorRecord<usize> {
        &self.action
    }

    #[must_use]
    pub const fn observation(&self) -> &TensorRecord<f32> {
        &self.observation
    }

    #[must_use]
    pub const fn reward(&self) -> f32 {
        self.reward
    }

    #[must_use]
    pub const fn terminated(&self) -> bool {
        self.terminated
    }

    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }

    /// Unfiltered step info returned by the environment for this transition.
    #[must_use]
    pub const fn info(&self) -> &Info {
        &self.info
    }

    /// Text frame captured after this step. Frames are captured only when the
    /// configured render mode produces text (`text`/`ansi` or `human`); other
    /// modes record an empty string.
    #[must_use]
    pub fn render_text(&self) -> &str {
        &self.render_text
    }
}

/// A recorded vector rollout over Rust-native environments.
///
/// This is the materialized interface: it holds every per-step summary plus
/// the complete trajectory batch in memory, so its footprint grows with the
/// recorded step and episode counts and it makes no bounded-memory claim. Use
/// [`NativeRolloutRecorder::record_vector_rollout_to`] to stream completed
/// episodes through a [`TrajectoryWriter`] with bounded buffering instead.
#[derive(Clone, Debug)]
pub struct NativeRecordedVectorRollout {
    spec: EnvSpec,
    num_envs: usize,
    auto_reset_mode: VectorAutoResetMode,
    reset_observations: TensorRecord<f32>,
    reset_render_texts: Vec<String>,
    steps: Vec<NativeRecordedVectorStep>,
    batch: TrajectoryBatch<f32, usize, f32>,
}

impl NativeRecordedVectorRollout {
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[must_use]
    pub const fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.auto_reset_mode
    }

    #[must_use]
    pub const fn reset_observations(&self) -> &TensorRecord<f32> {
        &self.reset_observations
    }

    /// One text frame per worker captured after the initial reset. Frames are
    /// captured only when the configured render mode produces text
    /// (`text`/`ansi` or `human`); other modes record one empty string per
    /// worker.
    #[must_use]
    pub fn reset_render_texts(&self) -> &[String] {
        &self.reset_render_texts
    }

    #[must_use]
    pub fn steps(&self) -> &[NativeRecordedVectorStep] {
        &self.steps
    }

    #[must_use]
    pub const fn trajectory_batch(&self) -> &TrajectoryBatch<f32, usize, f32> {
        &self.batch
    }

    #[must_use]
    pub fn into_trajectory_batch(self) -> TrajectoryBatch<f32, usize, f32> {
        self.batch
    }
}

/// Per-step summary captured while recording a native vector rollout.
///
/// The summary is complete with respect to the trajectory batch: alongside the
/// batched actions/observations and per-worker flags it carries the per-worker
/// primary infos, the terminal payloads (`final_observations` plus
/// `final_infos`), and the worker-step classification, so no transition fact
/// retained by [`TrajectoryBatch`] is dropped here.
#[derive(Clone, Debug)]
pub struct NativeRecordedVectorStep {
    step_index: u64,
    actions: TensorRecord<usize>,
    observations: TensorRecord<f32>,
    rewards: Vec<f32>,
    terminations: Vec<bool>,
    truncations: Vec<bool>,
    auto_reset_mask: Vec<bool>,
    final_observation_mask: Vec<bool>,
    infos: Vec<Info>,
    final_observations: Option<TensorRecord<f32>>,
    final_infos: Vec<Info>,
    worker_steps: Vec<VectorWorkerStep>,
    render_texts: Vec<String>,
}

impl NativeRecordedVectorStep {
    #[must_use]
    pub const fn step_index(&self) -> u64 {
        self.step_index
    }

    #[must_use]
    pub const fn actions(&self) -> &TensorRecord<usize> {
        &self.actions
    }

    #[must_use]
    pub const fn observations(&self) -> &TensorRecord<f32> {
        &self.observations
    }

    #[must_use]
    pub fn rewards(&self) -> &[f32] {
        &self.rewards
    }

    #[must_use]
    pub fn terminations(&self) -> &[bool] {
        &self.terminations
    }

    #[must_use]
    pub fn truncations(&self) -> &[bool] {
        &self.truncations
    }

    #[must_use]
    pub fn auto_reset_mask(&self) -> &[bool] {
        &self.auto_reset_mask
    }

    #[must_use]
    pub fn final_observation_mask(&self) -> &[bool] {
        &self.final_observation_mask
    }

    /// Unfiltered per-worker primary infos for this step.
    #[must_use]
    pub fn infos(&self) -> &[Info] {
        &self.infos
    }

    /// Batched terminal observations, recorded whenever
    /// [`final_observation_mask`](Self::final_observation_mask) marks any
    /// worker. Only masked worker lanes carry meaningful values.
    #[must_use]
    pub const fn final_observations(&self) -> Option<&TensorRecord<f32>> {
        self.final_observations.as_ref()
    }

    /// Unfiltered per-worker terminal infos for this step. Entries are empty
    /// for workers without terminal payloads.
    #[must_use]
    pub fn final_infos(&self) -> &[Info] {
        &self.final_infos
    }

    #[must_use]
    pub fn worker_steps(&self) -> &[VectorWorkerStep] {
        &self.worker_steps
    }

    /// One text frame per worker captured after this step. Frames are captured
    /// only when the configured render mode produces text (`text`/`ansi` or
    /// `human`); other modes record one empty string per worker.
    #[must_use]
    pub fn render_texts(&self) -> &[String] {
        &self.render_texts
    }
}

/// Chunk-boundary policy for streamed rollout recording.
///
/// A rollout streamed through [`NativeRolloutRecorder::record_rollout_to`] or
/// [`NativeRolloutRecorder::record_vector_rollout_to`] buffers completed
/// episodes only until they reach `completed_episodes_per_chunk`, then writes
/// them as one [`TrajectoryBatch`] chunk. Because every worker can complete an
/// episode on the same step, a written chunk may exceed the limit by at most
/// `num_envs - 1` episodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeRolloutChunking {
    completed_episodes_per_chunk: usize,
}

impl NativeRolloutChunking {
    /// Validated constructor: rejects zero-episode chunks before any
    /// environment or buffer exists.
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
        })
    }

    #[must_use]
    pub const fn completed_episodes_per_chunk(&self) -> usize {
        self.completed_episodes_per_chunk
    }
}

/// Report of a rollout streamed through an existing [`TrajectoryWriter`].
///
/// Active-episode memory policy: the streamed operations retain at most
/// [`max_live_episodes`](Self::max_live_episodes) active episodes (one per
/// worker) plus at most one chunk of completed episodes; they never
/// materialize per-step summaries or the full batch.
/// [`peak_buffered_completed_episodes`](Self::peak_buffered_completed_episodes)
/// is the deterministic proxy for the completed-episode buffer's peak size.
#[derive(Clone, Debug)]
pub struct NativeStreamedRolloutReport {
    spec: EnvSpec,
    recorded_steps: u64,
    chunks_written: usize,
    episodes_written: usize,
    peak_buffered_completed_episodes: usize,
    max_live_episodes: usize,
}

impl NativeStreamedRolloutReport {
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub const fn recorded_steps(&self) -> u64 {
        self.recorded_steps
    }

    #[must_use]
    pub const fn chunks_written(&self) -> usize {
        self.chunks_written
    }

    #[must_use]
    pub const fn episodes_written(&self) -> usize {
        self.episodes_written
    }

    /// Largest number of completed episodes that were buffered before a chunk
    /// write drained them.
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
}

/// Buffer accounting and chunk publication for the streamed rollout paths.
struct StreamProgress {
    episodes_per_chunk: usize,
    max_live_episodes: usize,
    chunks_written: usize,
    episodes_written: usize,
    peak_buffered_completed_episodes: usize,
}

impl StreamProgress {
    const fn new(episodes_per_chunk: usize, max_live_episodes: usize) -> Self {
        Self {
            episodes_per_chunk,
            max_live_episodes,
            chunks_written: 0,
            episodes_written: 0,
            peak_buffered_completed_episodes: 0,
        }
    }

    fn observe_buffered(&mut self, buffered: usize) {
        self.peak_buffered_completed_episodes = self.peak_buffered_completed_episodes.max(buffered);
    }

    fn write_chunk<W>(
        &mut self,
        writer: &mut W,
        metadata: &DatasetMetadata,
        episodes: Vec<Episode<f32, usize, f32>>,
    ) -> GymnasiumResult<()>
    where
        W: TrajectoryWriter<f32, usize, f32>,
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

    /// Writes the final batch (including any still-active episode). At least
    /// one batch is always written so empty rollouts remain readable.
    fn finish<W>(
        &mut self,
        writer: &mut W,
        final_batch: &TrajectoryBatch<f32, usize, f32>,
    ) -> GymnasiumResult<()>
    where
        W: TrajectoryWriter<f32, usize, f32>,
    {
        self.observe_buffered(final_batch.len());
        if final_batch.is_empty() && self.chunks_written > 0 {
            return Ok(());
        }
        writer.write_batch(final_batch)?;
        self.chunks_written += 1;
        self.episodes_written += final_batch.len();
        Ok(())
    }

    fn abort_error(&self, error: GymnasiumError) -> GymnasiumError {
        GymnasiumError::StreamedRolloutError {
            chunks_written: self.chunks_written,
            source: Box::new(error),
        }
    }

    fn into_report(self, spec: EnvSpec, recorded_steps: u64) -> NativeStreamedRolloutReport {
        NativeStreamedRolloutReport {
            spec,
            recorded_steps,
            chunks_written: self.chunks_written,
            episodes_written: self.episodes_written,
            peak_buffered_completed_episodes: self.peak_buffered_completed_episodes,
            max_live_episodes: self.max_live_episodes,
        }
    }
}

/// Captures scalar and vector rollouts for Rust-native environments.
pub struct NativeRolloutRecorder<'catalog> {
    catalog: &'catalog NativeEnvCatalog,
}

impl<'catalog> NativeRolloutRecorder<'catalog> {
    #[must_use]
    pub const fn new(catalog: &'catalog NativeEnvCatalog) -> Self {
        Self { catalog }
    }

    #[must_use]
    pub const fn catalog(&self) -> &NativeEnvCatalog {
        self.catalog
    }

    /// Records a scalar rollout and materializes it completely in memory.
    ///
    /// The returned [`NativeRecordedRollout`] holds all per-step summaries and
    /// the full trajectory batch; memory grows with the recorded step count.
    /// Use [`Self::record_rollout_to`] for bounded buffering.
    pub fn record_rollout(
        &self,
        cfg: NativeRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedRollout> {
        // Lifecycle span per the `gymnasium_core::telemetry` contract: each
        // recorded-rollout operation is one lifecycle unit with its own run ID.
        let span = tracing::info_span!(
            "gymnasium.rollout.record",
            environment_id = cfg.env_id(),
            execution = "scalar",
            requested_steps = cfg.steps(),
            seed = cfg.seed(),
            run_id = %RunId::generate(),
            telemetry_schema = TELEMETRY_SCHEMA_VERSION,
        );
        let _entered = span.enter();
        let spec = self.catalog.spec(cfg.env_id())?.clone();
        // Summaries capture text frames only when the requested render mode
        // produces them; other modes record empty frames instead of coercing
        // typed output (or no output) into text.
        let capture_render_text = render_mode_produces_text(cfg.render_mode());
        let env = self.catalog.make(
            NativeEnvConfig::new(cfg.env_id())
                .with_seed(cfg.seed())
                .with_render_mode(cfg.render_mode().clone()),
        )?;
        let (reset_observation, reset_render_text, steps, batch) = run_with_cleanup(
            env,
            |env| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed());
                let mut recorder =
                    ScalarTrajectoryRecorder::<AnyNativeEnv>::new(RecorderOptions::default());

                let reset = env.reset()?;
                let reset_observation = TensorRecord::from_tensor(&reset.observation)?;
                recorder.record_reset(&reset.observation, &reset.info)?;
                let reset_render_text = if capture_render_text {
                    env.render_text()?
                } else {
                    String::new()
                };

                let mut steps = Vec::new();
                for step_index in 1..=cfg.steps() {
                    let action: DiscreteAction = env.action_space().sample(&mut rng)?;
                    let step = env.step(action.clone())?;
                    let action_record = TensorRecord::from_tensor(&action)?;
                    let observation_record = TensorRecord::from_tensor(&step.observation)?;
                    recorder.record_step(
                        &action,
                        &step.observation,
                        step.reward,
                        step.terminated,
                        step.truncated,
                        &step.info,
                    )?;
                    let render_text = if capture_render_text {
                        env.render_text()?
                    } else {
                        String::new()
                    };
                    let terminated = step.terminated;
                    let truncated = step.truncated;

                    steps.push(NativeRecordedStep {
                        step_index,
                        action: action_record,
                        observation: observation_record,
                        reward: step.reward,
                        terminated,
                        truncated,
                        info: step.info,
                        render_text,
                    });

                    if terminated || truncated {
                        break;
                    }
                }

                let batch = recorder.into_trajectory_batch(metadata_from_spec(&cfg, &spec));
                Ok((reset_observation, reset_render_text, steps, batch))
            },
            |env: &mut AnyNativeEnv| env.close(),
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
    /// summaries and the full trajectory batch; memory grows with the recorded
    /// step and episode counts. Use [`Self::record_vector_rollout_to`] for
    /// bounded buffering.
    pub fn record_vector_rollout(
        &self,
        cfg: NativeVectorRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedVectorRollout> {
        let span = tracing::info_span!(
            "gymnasium.rollout.record",
            environment_id = cfg.env_id(),
            execution = "vector",
            requested_steps = cfg.steps(),
            num_envs = cfg.num_envs(),
            seed = cfg.seed(),
            auto_reset_mode = cfg.auto_reset_mode().as_str(),
            run_id = %RunId::generate(),
            telemetry_schema = TELEMETRY_SCHEMA_VERSION,
        );
        let _entered = span.enter();
        let spec = self.catalog.spec(cfg.env_id())?.clone();
        // Summaries capture text frames only when the requested render mode
        // produces them; other modes record empty per-worker frames instead of
        // coercing typed output (or no output) into text.
        let capture_render_text = render_mode_produces_text(cfg.render_mode());
        let env = self.catalog.make_vector(
            NativeVectorEnvConfig::new(cfg.env_id(), cfg.num_envs())
                .with_seed(cfg.seed())
                .with_render_mode(cfg.render_mode().clone())
                .with_auto_reset_mode(cfg.auto_reset_mode()),
        )?;
        let (reset_observations, reset_render_texts, steps, batch) = run_with_cleanup(
            env,
            |env| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed());
                let mut recorder = VectorTrajectoryRecorder::<f32, usize, f32>::new(
                    cfg.num_envs(),
                    RecorderOptions::default()
                        .with_auto_reset_mode(dataset_auto_reset_mode(cfg.auto_reset_mode())),
                );

                let reset = env.reset(VectorResetOptions::new())?;
                let reset_observations = TensorRecord::from_tensor(&reset.observations)?;
                recorder.record_reset(env, &reset)?;
                let reset_render_texts = if capture_render_text {
                    env.render_texts()?
                } else {
                    vec![String::new(); cfg.num_envs()]
                };

                let mut steps = Vec::new();
                for step_index in 1..=cfg.steps() {
                    let actions: DiscreteAction = env.batched_action_space().sample(&mut rng)?;
                    let step = env.step(actions.clone())?;
                    let action_record = TensorRecord::from_tensor(&actions)?;
                    let observation_record = TensorRecord::from_tensor(&step.observations)?;
                    recorder.record_step(env, &actions, &step)?;
                    let worker_steps = step.worker_steps(cfg.num_envs())?;
                    let render_texts = if capture_render_text {
                        env.render_texts()?
                    } else {
                        vec![String::new(); cfg.num_envs()]
                    };
                    let infos = step.infos.to_infos();
                    let final_infos = step.final_infos.to_infos();
                    let final_observations = step
                        .final_observations
                        .as_ref()
                        .map(TensorRecord::from_tensor)
                        .transpose()?;
                    let stop_after_step = cfg.auto_reset_mode() == VectorAutoResetMode::Disabled
                        && step
                            .terminations
                            .iter()
                            .zip(step.truncations.iter())
                            .any(|(terminated, truncated)| *terminated || *truncated);

                    steps.push(NativeRecordedVectorStep {
                        step_index,
                        actions: action_record,
                        observations: observation_record,
                        rewards: step.rewards,
                        terminations: step.terminations,
                        truncations: step.truncations,
                        auto_reset_mask: step.auto_reset_mask,
                        final_observation_mask: step.final_observation_mask,
                        infos,
                        final_observations,
                        final_infos,
                        worker_steps,
                        render_texts,
                    });

                    if stop_after_step {
                        break;
                    }
                }

                let mut metadata = metadata_from_spec(&cfg, &spec);
                metadata = metadata
                    .with_tag("num_envs", cfg.num_envs().to_string())
                    .with_tag("auto_reset_mode", cfg.auto_reset_mode().as_str());
                let batch = recorder.into_trajectory_batch(metadata);
                Ok((reset_observations, reset_render_texts, steps, batch))
            },
            |env: &mut AnyNativeVectorEnv| env.close(),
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

    /// Streams a scalar rollout through an existing [`TrajectoryWriter`] in
    /// completed-episode chunks instead of materializing it.
    ///
    /// Memory stays bounded by the chunking policy: at most one active episode
    /// plus up to one chunk of completed episodes are buffered, and no
    /// per-step summaries or render output are captured. Small rollouts
    /// produce the same episodes as [`Self::record_rollout`] under the same
    /// configuration. This operation does not call
    /// [`TrajectoryWriter::finish`]; the caller owns finalization, and for
    /// transactional writers no destination is published until the caller
    /// finishes the writer. On error, writer finalization is not attempted;
    /// successfully written chunks have writer-defined visibility/publication,
    /// and the error states exactly how many chunk writes completed.
    pub fn record_rollout_to<W>(
        &self,
        cfg: NativeRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        W: TrajectoryWriter<f32, usize, f32>,
    {
        let span = tracing::info_span!(
            "gymnasium.rollout.record_to",
            environment_id = cfg.env_id(),
            execution = "scalar",
            requested_steps = cfg.steps(),
            seed = cfg.seed(),
            episodes_per_chunk = chunking.completed_episodes_per_chunk(),
            run_id = %RunId::generate(),
            telemetry_schema = TELEMETRY_SCHEMA_VERSION,
        );
        let _entered = span.enter();
        let mut progress = StreamProgress::new(chunking.completed_episodes_per_chunk(), 1);
        let spec = self
            .catalog
            .spec(cfg.env_id())
            .map_err(|error| progress.abort_error(error))?
            .clone();
        let metadata = metadata_from_spec(&cfg, &spec);
        let env = self
            .catalog
            .make(
                NativeEnvConfig::new(cfg.env_id())
                    .with_seed(cfg.seed())
                    .with_render_mode(cfg.render_mode().clone()),
            )
            .map_err(|error| progress.abort_error(error))?;
        let result = run_with_cleanup(
            env,
            |env| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed());
                let mut recorder =
                    ScalarTrajectoryRecorder::<AnyNativeEnv>::new(RecorderOptions::default());

                let reset = env.reset()?;
                recorder.record_reset(&reset.observation, &reset.info)?;

                let mut recorded_steps = 0_u64;
                for _ in 1..=cfg.steps() {
                    let action: DiscreteAction = env.action_space().sample(&mut rng)?;
                    let step = env.step(action.clone())?;
                    recorder.record_step(
                        &action,
                        &step.observation,
                        step.reward,
                        step.terminated,
                        step.truncated,
                        &step.info,
                    )?;
                    recorded_steps += 1;

                    let buffered = recorder.completed_episodes().len();
                    progress.observe_buffered(buffered);
                    if buffered >= progress.episodes_per_chunk {
                        let episodes = recorder.take_completed();
                        progress.write_chunk(writer, &metadata, episodes)?;
                    }

                    if step.terminated || step.truncated {
                        break;
                    }
                }

                let final_batch = recorder.into_trajectory_batch(metadata.clone());
                progress.finish(writer, &final_batch)?;
                Ok(recorded_steps)
            },
            |env: &mut AnyNativeEnv| env.close(),
        );
        let recorded_steps = result.map_err(|error| progress.abort_error(error))?;

        tracing::info!(
            recorded_steps,
            chunks_written = progress.chunks_written,
            episodes_written = progress.episodes_written,
            "streamed native rollout"
        );

        Ok(progress.into_report(spec, recorded_steps))
    }

    /// Streams a vector rollout through an existing [`TrajectoryWriter`] in
    /// completed-episode chunks instead of materializing it.
    ///
    /// Memory stays bounded by the chunking policy and the worker count: at
    /// most `num_envs` active episodes plus up to one chunk of completed
    /// episodes are buffered, and no per-step summaries or render output are
    /// captured. Small rollouts produce the same episodes as
    /// [`Self::record_vector_rollout`] under the same configuration; chunked
    /// outputs preserve each worker's episode order. This operation does not
    /// call [`TrajectoryWriter::finish`]; the caller owns finalization, and
    /// for transactional writers no destination is published until the caller
    /// finishes the writer. On error, writer finalization is not attempted;
    /// successfully written chunks have writer-defined visibility/publication,
    /// and the error states exactly how many chunk writes completed.
    pub fn record_vector_rollout_to<W>(
        &self,
        cfg: NativeVectorRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        W: TrajectoryWriter<f32, usize, f32>,
    {
        let span = tracing::info_span!(
            "gymnasium.rollout.record_to",
            environment_id = cfg.env_id(),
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
        let mut progress =
            StreamProgress::new(chunking.completed_episodes_per_chunk(), cfg.num_envs());
        let spec = self
            .catalog
            .spec(cfg.env_id())
            .map_err(|error| progress.abort_error(error))?
            .clone();
        let metadata = metadata_from_spec(&cfg, &spec)
            .with_tag("num_envs", cfg.num_envs().to_string())
            .with_tag("auto_reset_mode", cfg.auto_reset_mode().as_str());
        let env = self
            .catalog
            .make_vector(
                NativeVectorEnvConfig::new(cfg.env_id(), cfg.num_envs())
                    .with_seed(cfg.seed())
                    .with_render_mode(cfg.render_mode().clone())
                    .with_auto_reset_mode(cfg.auto_reset_mode()),
            )
            .map_err(|error| progress.abort_error(error))?;
        let result = run_with_cleanup(
            env,
            |env| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed());
                let mut recorder = VectorTrajectoryRecorder::<f32, usize, f32>::new(
                    cfg.num_envs(),
                    RecorderOptions::default()
                        .with_auto_reset_mode(dataset_auto_reset_mode(cfg.auto_reset_mode())),
                );

                let reset = env.reset(VectorResetOptions::new())?;
                recorder.record_reset(env, &reset)?;

                let mut recorded_steps = 0_u64;
                for _ in 1..=cfg.steps() {
                    let actions: DiscreteAction = env.batched_action_space().sample(&mut rng)?;
                    let step = env.step(actions.clone())?;
                    recorder.record_step(env, &actions, &step)?;
                    recorded_steps += 1;

                    let buffered = recorder.completed_episodes().count();
                    progress.observe_buffered(buffered);
                    if buffered >= progress.episodes_per_chunk {
                        let episodes = recorder.take_completed();
                        progress.write_chunk(writer, &metadata, episodes)?;
                    }

                    let stop_after_step = cfg.auto_reset_mode() == VectorAutoResetMode::Disabled
                        && step
                            .terminations
                            .iter()
                            .zip(step.truncations.iter())
                            .any(|(terminated, truncated)| *terminated || *truncated);
                    if stop_after_step {
                        break;
                    }
                }

                let final_batch = recorder.into_trajectory_batch(metadata.clone());
                progress.finish(writer, &final_batch)?;
                Ok(recorded_steps)
            },
            |env: &mut AnyNativeVectorEnv| env.close(),
        );
        let recorded_steps = result.map_err(|error| progress.abort_error(error))?;

        tracing::info!(
            recorded_steps,
            chunks_written = progress.chunks_written,
            episodes_written = progress.episodes_written,
            "streamed native vector rollout"
        );

        Ok(progress.into_report(spec, recorded_steps))
    }
}

trait NativeRolloutMetadata {
    fn metadata_name(&self) -> &str;
    fn tags(&self) -> &[(String, String)];
}

impl NativeRolloutMetadata for NativeRolloutConfig {
    fn metadata_name(&self) -> &str {
        self.metadata_name()
    }

    fn tags(&self) -> &[(String, String)] {
        self.tags()
    }
}

impl NativeRolloutMetadata for NativeVectorRolloutConfig {
    fn metadata_name(&self) -> &str {
        self.metadata_name()
    }

    fn tags(&self) -> &[(String, String)] {
        self.tags()
    }
}

fn metadata_from_spec<C>(cfg: &C, spec: &EnvSpec) -> DatasetMetadata
where
    C: NativeRolloutMetadata,
{
    let mut metadata =
        DatasetMetadata::new(cfg.metadata_name(), spec.id()).with_tags(cfg.tags().to_vec());
    if let Some(version) = spec.package_version() {
        metadata = metadata.with_package_version(version);
    }
    metadata
}

const fn dataset_auto_reset_mode(mode: VectorAutoResetMode) -> AutoResetMode {
    match mode {
        VectorAutoResetMode::NextStep => AutoResetMode::NextStep,
        VectorAutoResetMode::SameStep => AutoResetMode::SameStep,
        VectorAutoResetMode::Disabled => AutoResetMode::None,
    }
}
