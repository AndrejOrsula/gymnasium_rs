//! Rollout capture for Rust-native environments.

use gymnasium_core::{
    space::SpaceSampleUniform, AutoResetMode, DatasetMetadata, Env, EnvSpec, GymnasiumResult,
    RecorderOptions, ScalarTrajectoryRecorder, TensorRecord, TrajectoryBatch, VectorAutoResetMode,
    VectorEnv, VectorResetOptions, VectorTrajectoryRecorder, VectorWorkerStep,
};
use rand::SeedableRng;

use crate::{
    catalog::{
        AnyNativeEnv, AnyNativeVectorEnv, NativeEnvCatalog, NativeEnvConfig, NativeVectorEnvConfig,
    },
    classic_control::DiscreteAction,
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
#[derive(Clone, Debug)]
pub struct NativeRecordedStep {
    step_index: u64,
    action: TensorRecord<usize>,
    observation: TensorRecord<f32>,
    reward: f32,
    terminated: bool,
    truncated: bool,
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

    #[must_use]
    pub fn render_text(&self) -> &str {
        &self.render_text
    }
}

/// A recorded vector rollout over Rust-native environments.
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

    #[must_use]
    pub fn worker_steps(&self) -> &[VectorWorkerStep] {
        &self.worker_steps
    }

    #[must_use]
    pub fn render_texts(&self) -> &[String] {
        &self.render_texts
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

    pub fn record_rollout(
        &self,
        cfg: NativeRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedRollout> {
        let span = tracing::info_span!(
            "gymnasium.rollout.record",
            environment_id = cfg.env_id(),
            execution = "scalar",
            requested_steps = cfg.steps(),
            seed = cfg.seed(),
        );
        let _entered = span.enter();
        let spec = self.catalog.spec(cfg.env_id())?.clone();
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
                let reset_render_text = env.render_text()?;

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
                    let render_text = env.render_text()?;
                    let terminated = step.terminated;
                    let truncated = step.truncated;

                    steps.push(NativeRecordedStep {
                        step_index,
                        action: action_record,
                        observation: observation_record,
                        reward: step.reward,
                        terminated,
                        truncated,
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
        );
        let _entered = span.enter();
        let spec = self.catalog.spec(cfg.env_id())?.clone();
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
                let reset_render_texts = env.render_texts()?;

                let mut steps = Vec::new();
                for step_index in 1..=cfg.steps() {
                    let actions: DiscreteAction = env.batched_action_space().sample(&mut rng)?;
                    let step = env.step(actions.clone())?;
                    let action_record = TensorRecord::from_tensor(&actions)?;
                    let observation_record = TensorRecord::from_tensor(&step.observations)?;
                    recorder.record_step(env, &actions, &step)?;
                    let worker_steps = step.worker_steps(cfg.num_envs())?;
                    let render_texts = env.render_texts()?;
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
