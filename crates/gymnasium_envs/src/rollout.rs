//! Rollout capture for Rust-native environments.

use gymnasium_core::{
    space::SpaceSampleUniform,
    telemetry::{RunId, TELEMETRY_SCHEMA_VERSION},
    AutoResetMode, DType, DatasetMetadata, Env, EnvSpec, Episode, GymnasiumError, GymnasiumResult,
    Info, ParamSchema, RecorderOptions, ScalarTrajectoryRecorder, TensorRecord, TrajectoryBatch,
    TrajectoryWriter, VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorTrajectoryRecorder,
    VectorWorkerStep,
};
use rand::SeedableRng;

use crate::{
    catalog::{
        AnyNativeContinuousEnv, AnyNativeContinuousVectorEnv, AnyNativeEnv, AnyNativeVectorEnv,
        NativeCapability, NativeEnvCatalog, NativeEnvConfig, NativeVectorEnvConfig,
    },
    classic_control::{render_mode_produces_text, Observation},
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
    params: std::collections::BTreeMap<String, gymnasium_core::InfoValue>,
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
            params: std::collections::BTreeMap::new(),
        }
    }

    /// Construction-time parameter overrides applied before the environment exists.
    ///
    /// The recorder writes nonempty overrides to the `env_params` metadata tag using canonical
    /// field names and schema order. Explicit defaults are included; aliases use the schema's
    /// map assignment order. A caller-supplied final `env_params` tag must match that summary,
    /// or recording fails before constructing the environment or invoking observers/writers.
    /// This replaces the previous map, including when `params` is empty.
    #[must_use]
    pub fn with_params_map(
        mut self,
        params: std::collections::BTreeMap<String, gymnasium_core::InfoValue>,
    ) -> Self {
        self.params = params;
        self
    }

    /// Construction-time parameter overrides carried by this config.
    #[must_use]
    pub const fn params(&self) -> &std::collections::BTreeMap<String, gymnasium_core::InfoValue> {
        &self.params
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
    params: std::collections::BTreeMap<String, gymnasium_core::InfoValue>,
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
            params: std::collections::BTreeMap::new(),
        }
    }

    /// Construction-time parameter overrides applied to every lane before it exists.
    ///
    /// The recorder writes nonempty overrides to the `env_params` metadata tag using canonical
    /// field names and schema order. Explicit defaults are included; aliases use the schema's
    /// map assignment order. A caller-supplied final `env_params` tag must match that summary,
    /// or recording fails before constructing any lane or invoking observers/writers.
    /// This replaces the previous map, including when `params` is empty.
    #[must_use]
    pub fn with_params_map(
        mut self,
        params: std::collections::BTreeMap<String, gymnasium_core::InfoValue>,
    ) -> Self {
        self.params = params;
        self
    }

    /// Construction-time parameter overrides carried by this config.
    #[must_use]
    pub const fn params(&self) -> &std::collections::BTreeMap<String, gymnasium_core::InfoValue> {
        &self.params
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
/// the complete trajectory batch in memory, so total retained materialized data
/// grows with the recorded step and episode counts. Its active episode uses the
/// finite [`RecorderOptions`] bounds, but the completed episodes and summaries
/// are not bounded. Use [`NativeRolloutRecorder::record_rollout_to`] to stream
/// completed episodes through a [`TrajectoryWriter`] with bounded buffering.
#[derive(Clone, Debug)]
pub struct NativeRecordedRollout<A = usize> {
    spec: EnvSpec,
    reset_observation: TensorRecord<f32>,
    reset_render_text: String,
    steps: Vec<NativeRecordedStep<A>>,
    batch: TrajectoryBatch<f32, A, f32>,
}

impl<A: DType> NativeRecordedRollout<A> {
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
    pub fn steps(&self) -> &[NativeRecordedStep<A>] {
        &self.steps
    }

    #[must_use]
    pub const fn trajectory_batch(&self) -> &TrajectoryBatch<f32, A, f32> {
        &self.batch
    }

    #[must_use]
    pub fn into_trajectory_batch(self) -> TrajectoryBatch<f32, A, f32> {
        self.batch
    }
}

/// Per-step summary captured while recording a native rollout.
///
/// The summary retains the same transition facts as the trajectory batch:
/// action, observation, reward, terminal flags, and the environment's
/// unfiltered step info.
#[derive(Clone, Debug)]
pub struct NativeRecordedStep<A = usize> {
    step_index: u64,
    action: TensorRecord<A>,
    observation: TensorRecord<f32>,
    reward: f32,
    terminated: bool,
    truncated: bool,
    info: Info,
    render_text: String,
}

impl<A: DType> NativeRecordedStep<A> {
    #[must_use]
    pub const fn step_index(&self) -> u64 {
        self.step_index
    }

    #[must_use]
    pub const fn action(&self) -> &TensorRecord<A> {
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
/// the complete trajectory batch in memory, so total retained materialized data
/// grows with the recorded step and episode counts. Each active worker episode
/// uses the finite [`RecorderOptions`] bounds, but completed episodes and
/// summaries are not bounded. Use
/// [`NativeRolloutRecorder::record_vector_rollout_to`] to stream completed
/// episodes through a [`TrajectoryWriter`] with bounded buffering.
#[derive(Clone, Debug)]
pub struct NativeRecordedVectorRollout<A = usize> {
    spec: EnvSpec,
    num_envs: usize,
    auto_reset_mode: VectorAutoResetMode,
    reset_observations: TensorRecord<f32>,
    reset_render_texts: Vec<String>,
    steps: Vec<NativeRecordedVectorStep<A>>,
    batch: TrajectoryBatch<f32, A, f32>,
}

impl<A: DType> NativeRecordedVectorRollout<A> {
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
    pub fn steps(&self) -> &[NativeRecordedVectorStep<A>] {
        &self.steps
    }

    #[must_use]
    pub const fn trajectory_batch(&self) -> &TrajectoryBatch<f32, A, f32> {
        &self.batch
    }

    #[must_use]
    pub fn into_trajectory_batch(self) -> TrajectoryBatch<f32, A, f32> {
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
pub struct NativeRecordedVectorStep<A = usize> {
    step_index: u64,
    actions: TensorRecord<A>,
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

impl<A: DType> NativeRecordedVectorStep<A> {
    #[must_use]
    pub const fn step_index(&self) -> u64 {
        self.step_index
    }

    #[must_use]
    pub const fn actions(&self) -> &TensorRecord<A> {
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
    pub fn with_max_transitions_per_episode(self, limit: usize) -> GymnasiumResult<Self> {
        self.with_max_active_episode_transitions(limit)
    }

    /// Sets the maximum deterministic logical bytes retained by one active episode.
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
    pub fn with_max_bytes_per_episode(self, limit: usize) -> GymnasiumResult<Self> {
        self.with_max_active_episode_bytes(limit)
    }

    #[must_use]
    pub const fn completed_episodes_per_chunk(&self) -> usize {
        self.completed_episodes_per_chunk
    }

    #[must_use]
    pub const fn max_active_episode_transitions(&self) -> usize {
        self.max_active_episode_transitions
    }

    #[must_use]
    pub const fn max_transitions_per_episode(&self) -> usize {
        self.max_active_episode_transitions()
    }

    #[must_use]
    pub const fn max_active_episode_bytes(&self) -> usize {
        self.max_active_episode_bytes
    }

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
    spec: EnvSpec,
    recorded_steps: u64,
    chunks_written: usize,
    episodes_written: usize,
    peak_buffered_completed_episodes: usize,
    max_live_episodes: usize,
    peak_active_episode_transitions: usize,
    peak_active_episode_bytes: usize,
    max_active_episode_transitions: usize,
    max_active_episode_bytes: usize,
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

/// Buffer accounting and chunk publication for the streamed rollout paths.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StreamObserverMode {
    None,
    Step,
    Full,
}

struct StreamProgress {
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
    const fn new(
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

    /// Writes the final batch (including any still-active episode). At least
    /// one batch is always written so empty rollouts remain readable. The
    /// active count is supplied separately so final active episodes do not
    /// inflate completed-buffer metrics.
    fn finish<A, W>(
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
            peak_active_episode_transitions: self.peak_active_episode_transitions,
            peak_active_episode_bytes: self.peak_active_episode_bytes,
            max_active_episode_transitions: self.max_active_episode_transitions,
            max_active_episode_bytes: self.max_active_episode_bytes,
        }
    }
}

/// A scalar catalog environment that the recorder can drive for either action family.
///
/// Both erased families already agree on observations, rewards, and info; they differ only in
/// action dtype and tensor type. Naming that agreement here lets one recording implementation
/// serve both, which is what removes the last "discrete-only" capability from the catalog.
pub trait RecordableScalarEnv:
    Env<DType = f32, TensorLike = Observation, RewardType = f32, InfoType = Info> + Sized
{
    /// Construct this family from the catalog, failing if the row is of the other family.
    fn make_from_catalog(catalog: &NativeEnvCatalog, cfg: NativeEnvConfig)
        -> GymnasiumResult<Self>;

    /// Render one frame as text, or an empty string when the mode produces none.
    fn render_text_frame(&mut self) -> GymnasiumResult<String>;
}

impl RecordableScalarEnv for AnyNativeEnv {
    fn make_from_catalog(
        catalog: &NativeEnvCatalog,
        cfg: NativeEnvConfig,
    ) -> GymnasiumResult<Self> {
        catalog.make_discrete(cfg)
    }

    fn render_text_frame(&mut self) -> GymnasiumResult<String> {
        self.render_text()
    }
}

impl RecordableScalarEnv for AnyNativeContinuousEnv {
    fn make_from_catalog(
        catalog: &NativeEnvCatalog,
        cfg: NativeEnvConfig,
    ) -> GymnasiumResult<Self> {
        catalog.make_continuous(cfg)
    }

    fn render_text_frame(&mut self) -> GymnasiumResult<String> {
        self.render_text()
    }
}

/// A vector catalog environment that the recorder can drive for either action family.
pub trait RecordableVectorEnv:
    VectorEnv<DType = f32, TensorLike = Observation, RewardType = f32> + Sized
{
    /// Construct this family from the catalog, failing if the row is of the other family.
    fn make_from_catalog(
        catalog: &NativeEnvCatalog,
        cfg: NativeVectorEnvConfig,
    ) -> GymnasiumResult<Self>;

    /// Render one frame per lane as text.
    fn render_text_frames(&mut self) -> GymnasiumResult<Vec<String>>;
}

impl RecordableVectorEnv for AnyNativeVectorEnv {
    fn make_from_catalog(
        catalog: &NativeEnvCatalog,
        cfg: NativeVectorEnvConfig,
    ) -> GymnasiumResult<Self> {
        catalog.make_discrete_vector(cfg)
    }

    fn render_text_frames(&mut self) -> GymnasiumResult<Vec<String>> {
        self.render_texts()
    }
}

impl RecordableVectorEnv for AnyNativeContinuousVectorEnv {
    fn make_from_catalog(
        catalog: &NativeEnvCatalog,
        cfg: NativeVectorEnvConfig,
    ) -> GymnasiumResult<Self> {
        catalog.make_continuous_vector(cfg)
    }

    fn render_text_frames(&mut self) -> GymnasiumResult<Vec<String>> {
        self.render_texts()
    }
}

trait RecordableInstanceMetadata {
    fn instance_spec(&self) -> &EnvSpec;
}

impl RecordableInstanceMetadata for AnyNativeEnv {
    fn instance_spec(&self) -> &EnvSpec {
        AnyNativeEnv::spec(self)
    }
}

impl RecordableInstanceMetadata for AnyNativeContinuousEnv {
    fn instance_spec(&self) -> &EnvSpec {
        AnyNativeContinuousEnv::spec(self)
    }
}

impl RecordableInstanceMetadata for AnyNativeVectorEnv {
    fn instance_spec(&self) -> &EnvSpec {
        AnyNativeVectorEnv::spec(self)
    }
}

impl RecordableInstanceMetadata for AnyNativeContinuousVectorEnv {
    fn instance_spec(&self) -> &EnvSpec {
        AnyNativeContinuousVectorEnv::spec(self)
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
    /// the full trajectory batch. Total retained materialized data grows with
    /// the recorded step and episode counts; the active episode itself still
    /// uses the finite [`RecorderOptions`] bounds, while completed episodes and
    /// summaries are not bounded. Use [`Self::record_rollout_to`] for bounded
    /// completed-episode buffering and no retained summaries.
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
            execution = "scalar",
            requested_steps = cfg.steps(),
            seed = cfg.seed(),
            run_id = %RunId::generate(),
            telemetry_schema = TELEMETRY_SCHEMA_VERSION,
        );
        let _entered = span.enter();
        // Summaries capture text frames only when the requested render mode
        // produces them; other modes record empty frames instead of coercing
        // typed output (or no output) into text.
        let capture_render_text = render_mode_produces_text(cfg.render_mode());
        let descriptor = self.catalog.descriptor(cfg.env_id())?;
        span.record("environment_id", descriptor.spec().id());
        let params_tag = recorded_params_tag(&cfg, &descriptor.params_schema())?;
        let env = E::make_from_catalog(
            self.catalog,
            NativeEnvConfig::new(cfg.env_id())
                .with_seed(cfg.seed())
                .with_render_mode(cfg.render_mode().clone())
                .with_params_map(cfg.params().clone()),
        )?;
        let spec = env.instance_spec().clone();
        let (reset_observation, reset_render_text, steps, batch) = run_with_cleanup(
            env,
            |env| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed());
                let mut recorder = ScalarTrajectoryRecorder::<E>::new(RecorderOptions::default());

                let reset = env.reset()?;
                let reset_observation = TensorRecord::from_tensor(&reset.observation)?;
                recorder.record_reset(&reset.observation, &reset.info)?;
                let reset_render_text = if capture_render_text {
                    env.render_text_frame()?
                } else {
                    String::new()
                };

                let mut steps = Vec::with_capacity(step_capacity_hint(cfg.steps()));
                for step_index in 1..=cfg.steps() {
                    let action = Env::action_space(env).sample(&mut rng)?;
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
                        env.render_text_frame()?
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

                let batch =
                    recorder.into_trajectory_batch(metadata_from_spec(&cfg, &spec, &params_tag));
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
    pub fn record_vector_rollout(
        &self,
        cfg: NativeVectorRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedVectorRollout> {
        self.record_vector_rollout_for::<AnyNativeVectorEnv>(cfg)
    }

    /// Records a continuous-action vector rollout and materializes it in memory.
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
            execution = "vector",
            requested_steps = cfg.steps(),
            num_envs = cfg.num_envs(),
            seed = cfg.seed(),
            auto_reset_mode = cfg.auto_reset_mode().as_str(),
            run_id = %RunId::generate(),
            telemetry_schema = TELEMETRY_SCHEMA_VERSION,
        );
        let _entered = span.enter();
        // Summaries capture text frames only when the requested render mode
        // produces them; other modes record empty per-worker frames instead of
        // coercing typed output (or no output) into text.
        let capture_render_text = render_mode_produces_text(cfg.render_mode());
        self.catalog
            .validate_host_vector_size(cfg.env_id(), cfg.num_envs())?;
        let descriptor = self.catalog.descriptor(cfg.env_id())?;
        span.record("environment_id", descriptor.spec().id());
        let params_tag = recorded_params_tag(&cfg, &descriptor.params_schema())?;
        let env = E::make_from_catalog(
            self.catalog,
            NativeVectorEnvConfig::new(cfg.env_id(), cfg.num_envs())
                .with_seed(cfg.seed())
                .with_render_mode(cfg.render_mode().clone())
                .with_auto_reset_mode(cfg.auto_reset_mode())
                .with_params_map(cfg.params().clone()),
        )?;
        let spec = env.instance_spec().clone();
        let (reset_observations, reset_render_texts, steps, batch) = run_with_cleanup(
            env,
            |env| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed());
                let mut recorder = VectorTrajectoryRecorder::<f32, E::ActionDType, f32>::new(
                    cfg.num_envs(),
                    RecorderOptions::default()
                        .with_auto_reset_mode(dataset_auto_reset_mode(cfg.auto_reset_mode())),
                );

                let reset = env.reset(VectorResetOptions::new())?;
                let reset_observations = TensorRecord::from_tensor(&reset.observations)?;
                recorder.record_reset(env, &reset)?;
                let reset_render_texts = if capture_render_text {
                    env.render_text_frames()?
                } else {
                    vec![String::new(); cfg.num_envs()]
                };

                let mut steps = Vec::with_capacity(step_capacity_hint(cfg.steps()));
                for step_index in 1..=cfg.steps() {
                    let actions = VectorEnv::batched_action_space(env).sample(&mut rng)?;
                    let step = env.step(actions.clone())?;
                    let action_record = TensorRecord::from_tensor(&actions)?;
                    let observation_record = TensorRecord::from_tensor(&step.observations)?;
                    recorder.record_step(env, &actions, &step)?;
                    let worker_steps = step.worker_steps(cfg.num_envs())?;
                    let render_texts = if capture_render_text {
                        env.render_text_frames()?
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

                let mut metadata = metadata_from_spec(&cfg, &spec, &params_tag);
                metadata = metadata
                    .with_tag("num_envs", cfg.num_envs().to_string())
                    .with_tag("auto_reset_mode", cfg.auto_reset_mode().as_str());
                let batch = recorder.into_trajectory_batch(metadata);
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
    pub fn record_rollout_to_with_observer<W, ResetObserver, StepObserver>(
        &self,
        cfg: NativeRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
        observe_reset: ResetObserver,
        observe_step: StepObserver,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        W: TrajectoryWriter<f32, usize, f32>,
        ResetObserver: FnMut(&TensorRecord<f32>, &str) -> GymnasiumResult<()>,
        StepObserver: FnMut(&NativeRecordedStep) -> GymnasiumResult<()>,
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
    pub fn record_continuous_rollout_to_with_observer<W, ResetObserver, StepObserver>(
        &self,
        cfg: NativeRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
        observe_reset: ResetObserver,
        observe_step: StepObserver,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        W: TrajectoryWriter<f32, f32, f32>,
        ResetObserver: FnMut(&TensorRecord<f32>, &str) -> GymnasiumResult<()>,
        StepObserver: FnMut(&NativeRecordedStep<f32>) -> GymnasiumResult<()>,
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

    fn record_rollout_to_with_observer_inner<E, W, ResetObserver, StepObserver>(
        &self,
        cfg: NativeRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
        mut observe_reset: ResetObserver,
        mut observe_step: StepObserver,
        observer_mode: StreamObserverMode,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        E: RecordableScalarEnv + RecordableInstanceMetadata,
        E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
        E::ActionTensorLike: Clone,
        W: TrajectoryWriter<f32, E::ActionDType, f32>,
        ResetObserver: FnMut(&TensorRecord<f32>, &str) -> GymnasiumResult<()>,
        StepObserver: FnMut(&NativeRecordedStep<E::ActionDType>) -> GymnasiumResult<()>,
    {
        let span = tracing::info_span!(
            "gymnasium.rollout.record_to",
            environment_id = tracing::field::Empty,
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
            .descriptor(cfg.env_id())
            .map_err(|error| progress.abort_error(error))?;
        let registered_spec = descriptor.spec().clone();
        span.record("environment_id", registered_spec.id());
        match descriptor.capabilities().streaming_recording_scalar() {
            NativeCapability::Supported => {}
            NativeCapability::Unsupported { reason } => {
                return Err(progress.abort_error(
                    GymnasiumError::UnsupportedEnvironmentCapability {
                        environment_id: registered_spec.id().to_string(),
                        capability: reason,
                    },
                ));
            }
            NativeCapability::RequiresFeature { feature } => {
                return Err(progress.abort_error(GymnasiumError::DependencyError(format!(
                    "Native scalar streaming trajectory recording requires Cargo feature '{feature}'"
                ))));
            }
        }
        let params_tag = recorded_params_tag(&cfg, &descriptor.params_schema())
            .map_err(|error| progress.abort_error(error))?;
        let env = E::make_from_catalog(
            self.catalog,
            NativeEnvConfig::new(cfg.env_id())
                .with_seed(cfg.seed())
                .with_render_mode(cfg.render_mode().clone())
                .with_params_map(cfg.params().clone()),
        )
        .map_err(|error| progress.abort_error(error))?;
        let spec = env.instance_spec().clone();
        let metadata = metadata_from_spec(&cfg, &spec, &params_tag);
        let result = run_with_cleanup(
            env,
            |env| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed());
                let mut recorder = ScalarTrajectoryRecorder::<E>::new(
                    RecorderOptions::default()
                        .with_max_active_episode_transitions(
                            chunking.max_active_episode_transitions(),
                        )
                        .with_max_active_episode_bytes(chunking.max_active_episode_bytes()),
                );

                let reset = env.reset()?;
                let reset_observation = if observer_mode == StreamObserverMode::Full {
                    Some(TensorRecord::from_tensor(&reset.observation)?)
                } else {
                    None
                };
                recorder.record_reset(&reset.observation, &reset.info)?;
                if observer_mode == StreamObserverMode::Full {
                    let reset_render_text = if render_mode_produces_text(cfg.render_mode()) {
                        env.render_text_frame()?
                    } else {
                        String::new()
                    };
                    observe_reset(
                        reset_observation
                            .as_ref()
                            .expect("full observer mode stages reset observation"),
                        &reset_render_text,
                    )?;
                }
                progress.observe_active(
                    recorder.peak_active_episode_transitions(),
                    recorder.peak_active_episode_bytes(),
                );

                let mut recorded_steps = 0_u64;
                for step_index in 1..=cfg.steps() {
                    let action = Env::action_space(env).sample(&mut rng)?;
                    let step = env.step(action.clone())?;
                    if observer_mode == StreamObserverMode::Full {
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
                        recorded_steps += 1;
                        let render_text = if render_mode_produces_text(cfg.render_mode()) {
                            env.render_text_frame()?
                        } else {
                            String::new()
                        };
                        let summary = NativeRecordedStep {
                            step_index,
                            action: action_record,
                            observation: observation_record,
                            reward: step.reward,
                            terminated: step.terminated,
                            truncated: step.truncated,
                            info: step.info,
                            render_text,
                        };
                        observe_step(&summary)?;
                    } else {
                        recorder.record_step(
                            &action,
                            &step.observation,
                            step.reward,
                            step.terminated,
                            step.truncated,
                            &step.info,
                        )?;
                        recorded_steps += 1;
                    }
                    progress.observe_active(
                        recorder.peak_active_episode_transitions(),
                        recorder.peak_active_episode_bytes(),
                    );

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
            chunks_written = progress.chunks_written,
            episodes_written = progress.episodes_written,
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
    pub fn record_vector_rollout_to_with_observer<W, ResetObserver, StepObserver>(
        &self,
        cfg: NativeVectorRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
        observe_reset: ResetObserver,
        observe_step: StepObserver,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        W: TrajectoryWriter<f32, usize, f32>,
        ResetObserver: FnMut(&TensorRecord<f32>, &[String]) -> GymnasiumResult<()>,
        StepObserver: FnMut(&NativeRecordedVectorStep) -> GymnasiumResult<()>,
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
    pub fn record_continuous_vector_rollout_to_with_observer<W, ResetObserver, StepObserver>(
        &self,
        cfg: NativeVectorRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
        observe_reset: ResetObserver,
        observe_step: StepObserver,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        W: TrajectoryWriter<f32, f32, f32>,
        ResetObserver: FnMut(&TensorRecord<f32>, &[String]) -> GymnasiumResult<()>,
        StepObserver: FnMut(&NativeRecordedVectorStep<f32>) -> GymnasiumResult<()>,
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

    #[allow(clippy::too_many_arguments)]
    fn record_vector_rollout_to_with_observer_inner<
        E,
        W,
        ResetObserver,
        FullStepObserver,
        StepObserver,
    >(
        &self,
        cfg: NativeVectorRolloutConfig,
        chunking: NativeRolloutChunking,
        writer: &mut W,
        mut observe_reset: ResetObserver,
        mut observe_full_step: FullStepObserver,
        mut observe_step: StepObserver,
        observer_mode: StreamObserverMode,
    ) -> GymnasiumResult<NativeStreamedRolloutReport>
    where
        E: RecordableVectorEnv + RecordableInstanceMetadata,
        E::BatchedActionSpace: SpaceSampleUniform<E::ActionDType, E::BatchedActionTensorLike>,
        E::BatchedActionTensorLike: Clone,
        W: TrajectoryWriter<f32, E::ActionDType, f32>,
        ResetObserver: FnMut(&TensorRecord<f32>, &[String]) -> GymnasiumResult<()>,
        FullStepObserver: FnMut(&NativeRecordedVectorStep<E::ActionDType>) -> GymnasiumResult<()>,
        StepObserver: FnMut(u64, &[VectorWorkerStep]) -> GymnasiumResult<()>,
    {
        let span = tracing::info_span!(
            "gymnasium.rollout.record_to",
            environment_id = tracing::field::Empty,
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
        let descriptor = self
            .catalog
            .descriptor(cfg.env_id())
            .map_err(|error| progress.abort_error(error))?;
        let registered_spec = descriptor.spec().clone();
        span.record("environment_id", registered_spec.id());
        match descriptor.capabilities().streaming_recording_vector() {
            NativeCapability::Supported => {}
            NativeCapability::Unsupported { reason } => {
                return Err(progress.abort_error(
                    GymnasiumError::UnsupportedEnvironmentCapability {
                        environment_id: registered_spec.id().to_string(),
                        capability: reason,
                    },
                ));
            }
            NativeCapability::RequiresFeature { feature } => {
                return Err(progress.abort_error(GymnasiumError::DependencyError(format!(
                    "Native vector streaming trajectory recording requires Cargo feature '{feature}'"
                ))));
            }
        }
        let params_tag = recorded_params_tag(&cfg, &descriptor.params_schema())
            .map_err(|error| progress.abort_error(error))?;
        let env = E::make_from_catalog(
            self.catalog,
            NativeVectorEnvConfig::new(cfg.env_id(), cfg.num_envs())
                .with_seed(cfg.seed())
                .with_render_mode(cfg.render_mode().clone())
                .with_auto_reset_mode(cfg.auto_reset_mode())
                .with_params_map(cfg.params().clone()),
        )
        .map_err(|error| progress.abort_error(error))?;
        let spec = env.instance_spec().clone();
        let metadata = metadata_from_spec(&cfg, &spec, &params_tag)
            .with_tag("num_envs", cfg.num_envs().to_string())
            .with_tag("auto_reset_mode", cfg.auto_reset_mode().as_str());
        let result = run_with_cleanup(
            env,
            |env| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed());
                let recorder_options = RecorderOptions::default()
                    .with_auto_reset_mode(dataset_auto_reset_mode(cfg.auto_reset_mode()))
                    .with_max_active_episode_transitions(chunking.max_active_episode_transitions())
                    .with_max_active_episode_bytes(chunking.max_active_episode_bytes());
                let mut recorder = VectorTrajectoryRecorder::<f32, E::ActionDType, f32>::new(
                    cfg.num_envs(),
                    recorder_options,
                );

                let reset = env.reset(VectorResetOptions::new())?;
                let reset_observations = if observer_mode == StreamObserverMode::Full {
                    Some(TensorRecord::from_tensor(&reset.observations)?)
                } else {
                    None
                };
                recorder.record_reset(env, &reset)?;
                if observer_mode == StreamObserverMode::Full {
                    let reset_render_texts = if render_mode_produces_text(cfg.render_mode()) {
                        env.render_text_frames()?
                    } else {
                        vec![String::new(); cfg.num_envs()]
                    };
                    observe_reset(
                        reset_observations
                            .as_ref()
                            .expect("full observer mode stages reset observations"),
                        &reset_render_texts,
                    )?;
                }
                progress.observe_active(
                    recorder.peak_active_episode_transitions(),
                    recorder.peak_active_episode_bytes(),
                );

                let mut recorded_steps = 0_u64;
                for step_index in 1..=cfg.steps() {
                    let actions = VectorEnv::batched_action_space(env).sample(&mut rng)?;
                    let step = env.step(actions.clone())?;
                    if observer_mode == StreamObserverMode::Full {
                        let action_record = TensorRecord::from_tensor(&actions)?;
                        let observation_record = TensorRecord::from_tensor(&step.observations)?;
                        recorder.record_step(env, &actions, &step)?;
                        recorded_steps += 1;
                        let worker_steps = step.worker_steps(cfg.num_envs())?;
                        let render_texts = if render_mode_produces_text(cfg.render_mode()) {
                            env.render_text_frames()?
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
                        let summary = NativeRecordedVectorStep {
                            step_index,
                            actions: action_record,
                            observations: observation_record,
                            rewards: step.rewards.clone(),
                            terminations: step.terminations.clone(),
                            truncations: step.truncations.clone(),
                            auto_reset_mask: step.auto_reset_mask,
                            final_observation_mask: step.final_observation_mask,
                            infos,
                            final_observations,
                            final_infos,
                            worker_steps,
                            render_texts,
                        };
                        observe_full_step(&summary)?;
                    } else if observer_mode == StreamObserverMode::Step {
                        recorder.record_step(env, &actions, &step)?;
                        recorded_steps += 1;
                        let worker_steps = step.worker_steps(cfg.num_envs())?;
                        observe_step(step_index, &worker_steps)?;
                    } else {
                        recorder.record_step(env, &actions, &step)?;
                        recorded_steps += 1;
                    }
                    progress.observe_active(
                        recorder.peak_active_episode_transitions(),
                        recorder.peak_active_episode_bytes(),
                    );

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
    fn params(&self) -> &std::collections::BTreeMap<String, gymnasium_core::InfoValue>;
}

impl NativeRolloutMetadata for NativeRolloutConfig {
    fn metadata_name(&self) -> &str {
        self.metadata_name()
    }

    fn tags(&self) -> &[(String, String)] {
        self.tags()
    }

    fn params(&self) -> &std::collections::BTreeMap<String, gymnasium_core::InfoValue> {
        self.params()
    }
}

impl NativeRolloutMetadata for NativeVectorRolloutConfig {
    fn metadata_name(&self) -> &str {
        self.metadata_name()
    }

    fn tags(&self) -> &[(String, String)] {
        self.tags()
    }

    fn params(&self) -> &std::collections::BTreeMap<String, gymnasium_core::InfoValue> {
        self.params()
    }
}

/// Admit provenance before constructing an environment or emitting any observations/chunks.
fn recorded_params_tag<C: NativeRolloutMetadata>(
    cfg: &C,
    schema: &ParamSchema,
) -> GymnasiumResult<String> {
    let mut values = schema.default_values();
    schema.apply_map(&mut values, cfg.params(), false)?;
    let summary = schema
        .fields()
        .iter()
        .zip(values)
        .filter(|(field, _)| cfg.params().keys().any(|name| field.matches(name)))
        .map(|(field, value)| format!("{}={}", field.name, field.format(value)))
        .collect::<Vec<_>>()
        .join(",");
    // DatasetMetadata gives duplicate tags their final value; preserve that behavior.
    if let Some((_, supplied)) = cfg.tags().iter().rev().find(|(key, _)| key == "env_params") {
        if supplied != &summary {
            return Err(GymnasiumError::InvalidConfigError(
                "Recorded env_params tag must match the canonical construction parameter overrides"
                    .to_string(),
            ));
        }
    }
    Ok(summary)
}

/// Starting capacity for a rollout's step buffer.
///
/// The requested step count is caller-supplied and unbounded, and an episode can
/// end early, so this is a bounded starting hint rather than an exact size. It
/// avoids the first handful of reallocations without letting a large request
/// reserve a large buffer up front.
fn step_capacity_hint(steps: u64) -> usize {
    const MAX_HINT: u64 = 1024;
    usize::try_from(steps.min(MAX_HINT)).unwrap_or(0)
}

fn metadata_from_spec<C>(cfg: &C, spec: &EnvSpec, params_tag: &str) -> DatasetMetadata
where
    C: NativeRolloutMetadata,
{
    let mut metadata =
        DatasetMetadata::new(cfg.metadata_name(), spec.id()).with_tags(cfg.tags().to_vec());
    if !params_tag.is_empty() {
        metadata = metadata.with_tag("env_params", params_tag);
    }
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
