use gymnasium_core::{
    space::{BoxSpace, DiscreteSpace, SpaceSampleUniform},
    Env, EnvConfig, EnvSpec, GymnasiumError, GymnasiumResult, Info, Registry, RenderMode,
    RenderOutput, ResetReturn, StepReturn, SyncVectorEnv, VectorAutoResetMode, VectorEnv,
    VectorResetOptions, VectorResetReturn, VectorStepReturn, WrappedEnv,
};
#[cfg(feature = "dataset")]
use gymnasium_core::{
    AutoResetMode, DatasetMetadata, RecorderOptions, ScalarTrajectoryRecorder, TensorRecord,
    TrajectoryBatch, VectorTrajectoryRecorder,
};
use rand::SeedableRng;

use crate::classic_control::{
    CartPoleConfig, CartPoleEnv, DiscreteAction, MountainCarConfig, MountainCarEnv, Observation,
    CART_POLE_ID, MOUNTAIN_CAR_ID,
};

/// Closed set of Rust-native environments shipped by `gymnasium_envs`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeEnvKind {
    CartPole,
    MountainCar,
}

impl NativeEnvKind {
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::CartPole => CART_POLE_ID,
            Self::MountainCar => MOUNTAIN_CAR_ID,
        }
    }

    fn from_canonical_id(id: &str) -> Option<Self> {
        match id {
            CART_POLE_ID => Some(Self::CartPole),
            MOUNTAIN_CAR_ID => Some(Self::MountainCar),
            _ => None,
        }
    }
}

/// Construction config for a scalar Rust-native environment.
#[derive(Clone, Debug)]
pub struct NativeEnvConfig {
    env_id: String,
    seed: Option<u64>,
    render_mode: RenderMode,
}

impl NativeEnvConfig {
    #[must_use]
    pub fn new(env_id: impl Into<String>) -> Self {
        Self {
            env_id: env_id.into(),
            seed: None,
            render_mode: RenderMode::None,
        }
    }

    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    #[must_use]
    pub fn with_optional_seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }

    #[must_use]
    pub fn with_render_mode(mut self, render_mode: RenderMode) -> Self {
        self.render_mode = render_mode;
        self
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    #[must_use]
    pub const fn seed(&self) -> Option<u64> {
        self.seed
    }

    #[must_use]
    pub const fn render_mode(&self) -> &RenderMode {
        &self.render_mode
    }
}

impl EnvConfig for NativeEnvConfig {
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    fn render_mode(&self) -> RenderMode {
        self.render_mode.clone()
    }
}

/// Construction config for a sync vector over Rust-native environments.
#[derive(Clone, Debug)]
pub struct NativeVectorEnvConfig {
    env_id: String,
    num_envs: usize,
    base_seed: Option<u64>,
    worker_seeds: Option<Vec<Option<u64>>>,
    render_mode: RenderMode,
    auto_reset_mode: VectorAutoResetMode,
}

impl NativeVectorEnvConfig {
    #[must_use]
    pub fn new(env_id: impl Into<String>, num_envs: usize) -> Self {
        Self {
            env_id: env_id.into(),
            num_envs,
            base_seed: None,
            worker_seeds: None,
            render_mode: RenderMode::None,
            auto_reset_mode: VectorAutoResetMode::NextStep,
        }
    }

    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.base_seed = Some(seed);
        self.worker_seeds = None;
        self
    }

    #[must_use]
    pub fn with_worker_seeds(mut self, seeds: impl Into<Vec<Option<u64>>>) -> Self {
        self.worker_seeds = Some(seeds.into());
        self.base_seed = None;
        self
    }

    #[must_use]
    pub fn with_render_mode(mut self, render_mode: RenderMode) -> Self {
        self.render_mode = render_mode;
        self
    }

    #[must_use]
    pub const fn with_auto_reset_mode(mut self, auto_reset_mode: VectorAutoResetMode) -> Self {
        self.auto_reset_mode = auto_reset_mode;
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
    pub const fn render_mode(&self) -> &RenderMode {
        &self.render_mode
    }

    #[must_use]
    pub const fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.auto_reset_mode
    }

    fn seeds(&self) -> GymnasiumResult<Vec<Option<u64>>> {
        if let Some(seeds) = &self.worker_seeds {
            if seeds.len() != self.num_envs {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Native vector env expected {} worker seed entries, got {}",
                    self.num_envs,
                    seeds.len()
                )));
            }
            return Ok(seeds.clone());
        }

        if let Some(base_seed) = self.base_seed {
            return (0..self.num_envs)
                .map(|worker_index| {
                    base_seed
                        .checked_add(worker_index as u64)
                        .map(Some)
                        .ok_or_else(|| {
                            GymnasiumError::InvalidConfigError(format!(
                                "Native vector env seed overflows u64 at worker {worker_index}",
                            ))
                        })
                })
                .collect();
        }

        Ok(vec![None; self.num_envs])
    }
}

/// Construction config for a recorded scalar rollout over a Rust-native environment.
#[cfg(feature = "dataset")]
#[derive(Clone, Debug)]
pub struct NativeRolloutConfig {
    env_id: String,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
    metadata_name: String,
    tags: Vec<(String, String)>,
}

#[cfg(feature = "dataset")]
impl NativeRolloutConfig {
    #[must_use]
    pub fn new(env_id: impl Into<String>, steps: u64) -> Self {
        Self {
            env_id: env_id.into(),
            steps,
            seed: 0,
            render_mode: RenderMode::None,
            metadata_name: "gymnasium_native_rollout".to_string(),
            tags: vec![
                ("schema".to_string(), "experimental".to_string()),
                ("env_source".to_string(), "rust".to_string()),
            ],
        }
    }

    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    #[must_use]
    pub fn with_render_mode(mut self, render_mode: RenderMode) -> Self {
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
    pub const fn render_mode(&self) -> &RenderMode {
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
#[cfg(feature = "dataset")]
#[derive(Clone, Debug)]
pub struct NativeVectorRolloutConfig {
    env_id: String,
    num_envs: usize,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
    auto_reset_mode: VectorAutoResetMode,
    metadata_name: String,
    tags: Vec<(String, String)>,
}

#[cfg(feature = "dataset")]
impl NativeVectorRolloutConfig {
    #[must_use]
    pub fn new(env_id: impl Into<String>, num_envs: usize, steps: u64) -> Self {
        Self {
            env_id: env_id.into(),
            num_envs,
            steps,
            seed: 0,
            render_mode: RenderMode::None,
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
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    #[must_use]
    pub fn with_render_mode(mut self, render_mode: RenderMode) -> Self {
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
    pub const fn render_mode(&self) -> &RenderMode {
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
#[cfg(feature = "dataset")]
#[derive(Clone, Debug)]
pub struct NativeRecordedRollout {
    spec: EnvSpec,
    reset_observation: TensorRecord<f32>,
    reset_render_text: String,
    steps: Vec<NativeRecordedStep>,
    batch: TrajectoryBatch<f32, usize, f32>,
}

#[cfg(feature = "dataset")]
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
#[cfg(feature = "dataset")]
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

#[cfg(feature = "dataset")]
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
#[cfg(feature = "dataset")]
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

#[cfg(feature = "dataset")]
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
#[cfg(feature = "dataset")]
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
    render_texts: Vec<String>,
}

#[cfg(feature = "dataset")]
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
    pub fn render_texts(&self) -> &[String] {
        &self.render_texts
    }
}

/// Catalog of Rust-native environments and their construction adapters.
#[derive(Clone, Default)]
pub struct NativeEnvCatalog {
    registry: Registry,
}

impl NativeEnvCatalog {
    pub fn new() -> GymnasiumResult<Self> {
        let mut registry = Registry::new();
        crate::register_all(&mut registry)?;
        Ok(Self { registry })
    }

    #[must_use]
    pub const fn registry(&self) -> &Registry {
        &self.registry
    }

    pub fn ids(&self) -> Vec<&str> {
        self.registry.ids()
    }

    pub fn aliases(&self) -> Vec<(&str, &str)> {
        self.registry.aliases()
    }

    pub fn spec(&self, id_or_alias: &str) -> GymnasiumResult<&EnvSpec> {
        self.registry.spec(id_or_alias)
    }

    pub fn canonical_id(&self, id_or_alias: &str) -> GymnasiumResult<String> {
        Ok(self.spec(id_or_alias)?.id().to_string())
    }

    pub fn kind(&self, id_or_alias: &str) -> GymnasiumResult<NativeEnvKind> {
        let spec = self.spec(id_or_alias)?;
        NativeEnvKind::from_canonical_id(spec.id()).ok_or_else(|| {
            GymnasiumError::RegistrationError(format!(
                "Native environment '{}' is registered but has no catalog adapter",
                spec.id()
            ))
        })
    }

    pub fn make(&self, cfg: NativeEnvConfig) -> GymnasiumResult<AnyNativeEnv> {
        let spec = self.spec(cfg.env_id())?.clone();
        let inner = match self.kind(cfg.env_id())? {
            NativeEnvKind::CartPole => {
                let mut env_cfg =
                    CartPoleConfig::default().with_render_mode(cfg.render_mode().clone());
                if let Some(seed) = cfg.seed() {
                    env_cfg = env_cfg.with_seed(seed);
                }
                AnyNativeEnvInner::CartPole(
                    self.registry.make::<CartPoleEnv>(cfg.env_id(), env_cfg)?,
                )
            }
            NativeEnvKind::MountainCar => {
                let mut env_cfg =
                    MountainCarConfig::default().with_render_mode(cfg.render_mode().clone());
                if let Some(seed) = cfg.seed() {
                    env_cfg = env_cfg.with_seed(seed);
                }
                AnyNativeEnvInner::MountainCar(
                    self.registry
                        .make::<MountainCarEnv>(cfg.env_id(), env_cfg)?,
                )
            }
        };
        Ok(AnyNativeEnv { spec, inner })
    }

    pub fn make_vector(&self, cfg: NativeVectorEnvConfig) -> GymnasiumResult<AnyNativeVectorEnv> {
        if cfg.num_envs() == 0 {
            return Err(GymnasiumError::InvalidConfigError(
                "Native vector env requires num_envs to be greater than zero".to_string(),
            ));
        }

        let spec = self.spec(cfg.env_id())?.clone();
        let seeds = cfg.seeds()?;
        let inner = match self.kind(cfg.env_id())? {
            NativeEnvKind::CartPole => {
                let envs = seeds
                    .into_iter()
                    .map(|seed| {
                        let mut env_cfg =
                            CartPoleConfig::default().with_render_mode(cfg.render_mode().clone());
                        if let Some(seed) = seed {
                            env_cfg = env_cfg.with_seed(seed);
                        }
                        self.registry.make::<CartPoleEnv>(cfg.env_id(), env_cfg)
                    })
                    .collect::<GymnasiumResult<Vec<_>>>()?;
                AnyNativeVectorEnvInner::CartPole(SyncVectorEnv::from_envs(
                    envs,
                    cfg.auto_reset_mode(),
                )?)
            }
            NativeEnvKind::MountainCar => {
                let envs = seeds
                    .into_iter()
                    .map(|seed| {
                        let mut env_cfg = MountainCarConfig::default()
                            .with_render_mode(cfg.render_mode().clone());
                        if let Some(seed) = seed {
                            env_cfg = env_cfg.with_seed(seed);
                        }
                        self.registry.make::<MountainCarEnv>(cfg.env_id(), env_cfg)
                    })
                    .collect::<GymnasiumResult<Vec<_>>>()?;
                AnyNativeVectorEnvInner::MountainCar(SyncVectorEnv::from_envs(
                    envs,
                    cfg.auto_reset_mode(),
                )?)
            }
        };
        Ok(AnyNativeVectorEnv { spec, inner })
    }

    pub fn text_frames(
        &self,
        id_or_alias: &str,
        count: usize,
        seed: u64,
    ) -> GymnasiumResult<Vec<String>> {
        if count == 0 {
            return Err(GymnasiumError::InvalidConfigError(
                "Native text frame rendering requires at least one environment".to_string(),
            ));
        }

        (0..count)
            .map(|index| {
                let env_seed = seed.checked_add(index as u64).ok_or_else(|| {
                    GymnasiumError::InvalidConfigError(format!(
                        "Native text frame seed overflows u64 at tile {index}",
                    ))
                })?;
                let mut env = self.make(
                    NativeEnvConfig::new(id_or_alias)
                        .with_seed(env_seed)
                        .with_render_mode(RenderMode::Text),
                )?;
                let mut rng = rand::rngs::SmallRng::seed_from_u64(env_seed);
                env.reset()?;
                let action: DiscreteAction = env.action_space().sample(&mut rng)?;
                let step = env.step(action)?;
                let mut text = env.render_text()?;
                if step.terminated || step.truncated {
                    text.push_str("\n(done)");
                }
                env.close()?;
                Ok(text)
            })
            .collect()
    }

    #[cfg(feature = "dataset")]
    pub fn record_rollout(
        &self,
        cfg: NativeRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedRollout> {
        let spec = self.spec(cfg.env_id())?.clone();
        let mut env = self.make(
            NativeEnvConfig::new(cfg.env_id())
                .with_seed(cfg.seed())
                .with_render_mode(cfg.render_mode().clone()),
        )?;
        let mut rng = rand::rngs::SmallRng::seed_from_u64(cfg.seed());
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

        env.close()?;

        let mut metadata =
            DatasetMetadata::new(cfg.metadata_name(), spec.id()).with_tags(cfg.tags().to_vec());
        if let Some(version) = spec.package_version() {
            metadata = metadata.with_package_version(version);
        }
        let batch = recorder.into_trajectory_batch(metadata);

        Ok(NativeRecordedRollout {
            spec,
            reset_observation,
            reset_render_text,
            steps,
            batch,
        })
    }

    #[cfg(feature = "dataset")]
    pub fn record_vector_rollout(
        &self,
        cfg: NativeVectorRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedVectorRollout> {
        let spec = self.spec(cfg.env_id())?.clone();
        let mut env = self.make_vector(
            NativeVectorEnvConfig::new(cfg.env_id(), cfg.num_envs())
                .with_seed(cfg.seed())
                .with_render_mode(cfg.render_mode().clone())
                .with_auto_reset_mode(cfg.auto_reset_mode()),
        )?;
        let mut rng = rand::rngs::SmallRng::seed_from_u64(cfg.seed());
        let mut recorder = VectorTrajectoryRecorder::<f32, usize, f32>::new(
            cfg.num_envs(),
            RecorderOptions::default()
                .with_auto_reset_mode(dataset_auto_reset_mode(cfg.auto_reset_mode())),
        );

        let reset = env.reset(VectorResetOptions::new())?;
        let reset_observations = TensorRecord::from_tensor(&reset.observations)?;
        recorder.record_reset(&reset)?;
        let reset_render_texts = env.render_texts()?;

        let mut steps = Vec::new();
        for step_index in 1..=cfg.steps() {
            let actions: DiscreteAction = env.batched_action_space().sample(&mut rng)?;
            let step = env.step(actions.clone())?;
            let action_record = TensorRecord::from_tensor(&actions)?;
            let observation_record = TensorRecord::from_tensor(&step.observations)?;
            recorder.record_step(&actions, &step)?;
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
                render_texts,
            });

            if stop_after_step {
                break;
            }
        }

        env.close()?;

        let mut metadata =
            DatasetMetadata::new(cfg.metadata_name(), spec.id()).with_tags(cfg.tags().to_vec());
        if let Some(version) = spec.package_version() {
            metadata = metadata.with_package_version(version);
        }
        metadata = metadata
            .with_tag("num_envs", cfg.num_envs().to_string())
            .with_tag("auto_reset_mode", cfg.auto_reset_mode().as_str());
        let batch = recorder.into_trajectory_batch(metadata);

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

#[cfg(feature = "dataset")]
const fn dataset_auto_reset_mode(mode: VectorAutoResetMode) -> AutoResetMode {
    match mode {
        VectorAutoResetMode::NextStep => AutoResetMode::NextStep,
        VectorAutoResetMode::SameStep => AutoResetMode::SameStep,
        VectorAutoResetMode::Disabled => AutoResetMode::None,
    }
}

enum AnyNativeEnvInner {
    CartPole(WrappedEnv<CartPoleEnv>),
    MountainCar(WrappedEnv<MountainCarEnv>),
}

/// Type-erased scalar Rust-native environment.
pub struct AnyNativeEnv {
    spec: EnvSpec,
    inner: AnyNativeEnvInner,
}

impl AnyNativeEnv {
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    #[must_use]
    pub fn kind(&self) -> NativeEnvKind {
        NativeEnvKind::from_canonical_id(self.spec.id())
            .expect("AnyNativeEnv is only constructed for catalog-supported env IDs")
    }

    pub fn discrete_action(&self, action: usize) -> GymnasiumResult<DiscreteAction> {
        match self.kind() {
            NativeEnvKind::CartPole => CartPoleEnv::action(action),
            NativeEnvKind::MountainCar => MountainCarEnv::action(action),
        }
    }

    pub fn render_text(&mut self) -> GymnasiumResult<String> {
        let output = self.render()?;
        Ok(output
            .as_ref()
            .as_any()
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default())
    }
}

impl Env for AnyNativeEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = NativeEnvConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        match &self.inner {
            AnyNativeEnvInner::CartPole(env) => env.action_space(),
            AnyNativeEnvInner::MountainCar(env) => env.action_space(),
        }
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        match &self.inner {
            AnyNativeEnvInner::CartPole(env) => env.observation_space(),
            AnyNativeEnvInner::MountainCar(env) => env.observation_space(),
        }
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        NativeEnvCatalog::new()?.make(cfg)
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => {
                let step = env.step(action)?;
                Ok(StepReturn {
                    observation: step.observation,
                    reward: step.reward,
                    terminated: step.terminated,
                    truncated: step.truncated,
                    info: step.info,
                })
            }
            AnyNativeEnvInner::MountainCar(env) => {
                let step = env.step(action)?;
                Ok(StepReturn {
                    observation: step.observation,
                    reward: step.reward,
                    terminated: step.terminated,
                    truncated: step.truncated,
                    info: step.info,
                })
            }
        }
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => {
                let reset = env.reset()?;
                Ok(ResetReturn {
                    observation: reset.observation,
                    info: reset.info,
                })
            }
            AnyNativeEnvInner::MountainCar(env) => {
                let reset = env.reset()?;
                Ok(ResetReturn {
                    observation: reset.observation,
                    info: reset.info,
                })
            }
        }
    }

    fn render(&mut self) -> GymnasiumResult<Box<dyn RenderOutput>> {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => env.render(),
            AnyNativeEnvInner::MountainCar(env) => env.render(),
        }
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => env.close(),
            AnyNativeEnvInner::MountainCar(env) => env.close(),
        }
    }
}

enum AnyNativeVectorEnvInner {
    CartPole(SyncVectorEnv<WrappedEnv<CartPoleEnv>>),
    MountainCar(SyncVectorEnv<WrappedEnv<MountainCarEnv>>),
}

/// Type-erased sync vector over Rust-native environments.
pub struct AnyNativeVectorEnv {
    spec: EnvSpec,
    inner: AnyNativeVectorEnvInner,
}

impl AnyNativeVectorEnv {
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    #[must_use]
    pub fn kind(&self) -> NativeEnvKind {
        NativeEnvKind::from_canonical_id(self.spec.id())
            .expect("AnyNativeVectorEnv is only constructed for catalog-supported env IDs")
    }

    pub fn render_texts(&mut self) -> GymnasiumResult<Vec<String>> {
        self.render().map(|outputs| {
            outputs
                .into_iter()
                .map(|output| {
                    output
                        .as_ref()
                        .as_any()
                        .downcast_ref::<String>()
                        .cloned()
                        .unwrap_or_default()
                })
                .collect()
        })
    }
}

impl VectorEnv for AnyNativeVectorEnv {
    type DType = f32;
    type TensorLike = Observation;
    type BatchedTensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type BatchedActionTensorLike = DiscreteAction;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type BatchedActionSpace = gymnasium_core::BatchSpace<DiscreteSpace>;
    type BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>;
    type RewardType = f32;

    fn num_envs(&self) -> usize {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.num_envs(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.num_envs(),
        }
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.auto_reset_mode(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.auto_reset_mode(),
        }
    }

    fn action_space(&self) -> &Self::ActionSpace {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.action_space(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.action_space(),
        }
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.observation_space(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.observation_space(),
        }
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.batched_action_space(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.batched_action_space(),
        }
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.batched_observation_space(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.batched_observation_space(),
        }
    }

    fn reset(&mut self, options: VectorResetOptions) -> GymnasiumResult<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => {
                let reset = env.reset(options)?;
                Ok(VectorResetReturn {
                    observations: reset.observations,
                    infos: reset.infos,
                    reset_mask: reset.reset_mask,
                })
            }
            AnyNativeVectorEnvInner::MountainCar(env) => {
                let reset = env.reset(options)?;
                Ok(VectorResetReturn {
                    observations: reset.observations,
                    infos: reset.infos,
                    reset_mask: reset.reset_mask,
                })
            }
        }
    }

    fn step(
        &mut self,
        actions: Self::BatchedActionTensorLike,
    ) -> GymnasiumResult<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => {
                let step = env.step(actions)?;
                Ok(vector_step_return(step))
            }
            AnyNativeVectorEnvInner::MountainCar(env) => {
                let step = env.step(actions)?;
                Ok(vector_step_return(step))
            }
        }
    }

    fn render(&mut self) -> GymnasiumResult<Vec<Box<dyn RenderOutput>>> {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.render(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.render(),
        }
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.close(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.close(),
        }
    }
}

fn vector_step_return<V>(step: VectorStepReturn<V>) -> VectorStepReturn<AnyNativeVectorEnv>
where
    V: VectorEnv<
        DType = f32,
        TensorLike = Observation,
        BatchedTensorLike = Observation,
        ActionDType = usize,
        ActionTensorLike = DiscreteAction,
        BatchedActionTensorLike = DiscreteAction,
        ActionSpace = DiscreteSpace,
        ObservationSpace = BoxSpace<f32>,
        BatchedActionSpace = gymnasium_core::BatchSpace<DiscreteSpace>,
        BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>,
        RewardType = f32,
    >,
{
    VectorStepReturn {
        observations: step.observations,
        rewards: step.rewards,
        terminations: step.terminations,
        truncations: step.truncations,
        infos: step.infos,
        auto_reset_mask: step.auto_reset_mask,
        final_observation_mask: step.final_observation_mask,
        final_observations: step.final_observations,
        final_infos: step.final_infos,
    }
}
