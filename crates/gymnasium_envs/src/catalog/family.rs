//! Private family-erasure owner of the native catalog (see the seam map in
//! [`super`]): the sampled-action [`AnyNativeFamilyEnv`] and
//! [`AnyNativeFamilyVectorEnv`] drivers that present both action families
//! behind one surface for consumers that never choose an action themselves —
//! text previews and live terminal views. The typed `Env`/`VectorEnv` families
//! stay in the sibling `erased` owner; this module only samples actions from
//! the wrapped family's own action space and forwards the observation-typed
//! results, so a consumer written against it works for every catalog row
//! without matching on the action family.

use std::collections::BTreeMap;

use gymnasium_core::{
    DynResetReturn, DynStepReturn, Env, EnvSpec, GymnasiumResult, InfoValue, ParamSchema,
    RenderOutput, VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorResetReturn,
    VectorStepReturn, VectorWorkerStep, space::SpaceSampleUniform,
};
use rand::rngs::StdRng;

use super::{
    AnyNativeContinuousEnv, AnyNativeContinuousVectorEnv, AnyNativeEnv, AnyNativeVectorEnv,
    NativeActionKind, NativeEnvCatalog, NativeEnvConfig, NativeVectorEnvConfig,
};
use crate::classic_control::Observation;

/// Scalar Rust-native environment of either action family, driven by actions
/// sampled from its own action space.
///
/// Observations, rewards, and render output are family-independent, so
/// consumers that only need to advance an environment (previews, live views)
/// hold this type instead of matching on [`NativeActionKind`]. Typed access
/// stays available through [`Self::as_discrete`]/[`Self::as_continuous`].
pub enum AnyNativeFamilyEnv {
    /// A discrete-action catalog environment.
    Discrete(AnyNativeEnv),
    /// A continuous-action catalog environment.
    Continuous(AnyNativeContinuousEnv),
}

impl AnyNativeFamilyEnv {
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        match self {
            Self::Discrete(env) => env.spec(),
            Self::Continuous(env) => env.spec(),
        }
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec().id()
    }

    #[must_use]
    pub const fn action_kind(&self) -> NativeActionKind {
        match self {
            Self::Discrete(_) => NativeActionKind::Discrete,
            Self::Continuous(_) => NativeActionKind::Continuous,
        }
    }

    #[must_use]
    pub const fn as_discrete(&self) -> Option<&AnyNativeEnv> {
        match self {
            Self::Discrete(env) => Some(env),
            Self::Continuous(_) => None,
        }
    }

    #[must_use]
    pub const fn as_continuous(&self) -> Option<&AnyNativeContinuousEnv> {
        match self {
            Self::Continuous(env) => Some(env),
            Self::Discrete(_) => None,
        }
    }

    /// Exact single-observation shape declared by the observation space.
    #[must_use]
    pub fn observation_shape(&self) -> &[usize] {
        match self {
            Self::Discrete(env) => Env::observation_space(env).shape(),
            Self::Continuous(env) => Env::observation_space(env).shape(),
        }
    }

    pub fn reset(&mut self) -> GymnasiumResult<DynResetReturn<Observation>> {
        match self {
            Self::Discrete(env) => env.reset().map(|reset| DynResetReturn {
                observation: reset.observation,
                info: reset.info,
            }),
            Self::Continuous(env) => env.reset().map(|reset| DynResetReturn {
                observation: reset.observation,
                info: reset.info,
            }),
        }
    }

    /// Sample one action from the wrapped environment's action space with
    /// `rng` and step with it.
    ///
    /// Discrete spaces draw a uniform index and continuous boxes draw a
    /// uniform in-bounds vector, so a fixed seed replays the same action stream
    /// as sampling the typed family directly.
    pub fn step_sampled(
        &mut self,
        rng: &mut StdRng,
    ) -> GymnasiumResult<DynStepReturn<Observation, f32>> {
        match self {
            Self::Discrete(env) => {
                let action = Env::action_space(env).sample(rng)?;
                env.step(action).map(|step| DynStepReturn {
                    observation: step.observation,
                    reward: step.reward,
                    terminated: step.terminated,
                    truncated: step.truncated,
                    info: step.info,
                })
            }
            Self::Continuous(env) => {
                let action = Env::action_space(env).sample(rng)?;
                env.step(action).map(|step| DynStepReturn {
                    observation: step.observation,
                    reward: step.reward,
                    terminated: step.terminated,
                    truncated: step.truncated,
                    info: step.info,
                })
            }
        }
    }

    pub fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        match self {
            Self::Discrete(env) => env.render(),
            Self::Continuous(env) => env.render(),
        }
    }

    /// Render one frame and convert it to text; see [`AnyNativeEnv::render_text`].
    pub fn render_text(&mut self) -> GymnasiumResult<String> {
        match self {
            Self::Discrete(env) => env.render_text(),
            Self::Continuous(env) => env.render_text(),
        }
    }

    /// The parameter schema this environment publishes.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        match self {
            Self::Discrete(env) => env.params_schema(),
            Self::Continuous(env) => env.params_schema(),
        }
    }

    /// Every parameter of this environment, by canonical name.
    #[must_use]
    pub fn params_map(&self) -> BTreeMap<String, InfoValue> {
        match self {
            Self::Discrete(env) => env.params_map(),
            Self::Continuous(env) => env.params_map(),
        }
    }

    /// Write the named parameters, leaving the rest alone.
    pub fn set_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        match self {
            Self::Discrete(env) => env.set_params_map(map),
            Self::Continuous(env) => env.set_params_map(map),
        }
    }

    /// Write parameters from the `name=value` text form a command line carries.
    pub fn set_params_text(&mut self, text: &str) -> GymnasiumResult<()> {
        match self {
            Self::Discrete(env) => env.set_params_text(text),
            Self::Continuous(env) => env.set_params_text(text),
        }
    }

    #[must_use]
    pub fn render_fps(&self) -> Option<u32> {
        match self {
            Self::Discrete(env) => env.render_fps(),
            Self::Continuous(env) => env.render_fps(),
        }
    }

    pub fn close(&mut self) -> GymnasiumResult<()> {
        match self {
            Self::Discrete(env) => env.close(),
            Self::Continuous(env) => env.close(),
        }
    }
}

/// Sync vector over Rust-native environments of either action family, driven
/// by per-worker sampled actions. The vector counterpart of
/// [`AnyNativeFamilyEnv`].
pub enum AnyNativeFamilyVectorEnv {
    /// A discrete-action catalog vector.
    Discrete(AnyNativeVectorEnv),
    /// A continuous-action catalog vector.
    Continuous(AnyNativeContinuousVectorEnv),
}

/// Reset result of an [`AnyNativeFamilyVectorEnv`], keeping the typed family
/// return so no field is copied.
pub enum NativeFamilyVectorReset {
    Discrete(VectorResetReturn<AnyNativeVectorEnv>),
    Continuous(VectorResetReturn<AnyNativeContinuousVectorEnv>),
}

impl NativeFamilyVectorReset {
    #[must_use]
    pub const fn observations(&self) -> &Observation {
        match self {
            Self::Discrete(reset) => &reset.observations,
            Self::Continuous(reset) => &reset.observations,
        }
    }

    #[must_use]
    pub fn reset_mask(&self) -> &[bool] {
        match self {
            Self::Discrete(reset) => &reset.reset_mask,
            Self::Continuous(reset) => &reset.reset_mask,
        }
    }
}

/// Step result of an [`AnyNativeFamilyVectorEnv`], keeping the typed family
/// return so no field is copied.
pub enum NativeFamilyVectorStep {
    Discrete(VectorStepReturn<AnyNativeVectorEnv>),
    Continuous(VectorStepReturn<AnyNativeContinuousVectorEnv>),
}

impl NativeFamilyVectorStep {
    #[must_use]
    pub const fn observations(&self) -> &Observation {
        match self {
            Self::Discrete(step) => &step.observations,
            Self::Continuous(step) => &step.observations,
        }
    }

    #[must_use]
    pub fn rewards(&self) -> &[f32] {
        match self {
            Self::Discrete(step) => &step.rewards,
            Self::Continuous(step) => &step.rewards,
        }
    }

    #[must_use]
    pub fn terminations(&self) -> &[bool] {
        match self {
            Self::Discrete(step) => &step.terminations,
            Self::Continuous(step) => &step.terminations,
        }
    }

    #[must_use]
    pub fn truncations(&self) -> &[bool] {
        match self {
            Self::Discrete(step) => &step.truncations,
            Self::Continuous(step) => &step.truncations,
        }
    }

    /// Classify every worker after one whole-return validation pass; see
    /// [`VectorStepReturn::worker_steps`].
    pub fn worker_steps(&self, expected: usize) -> GymnasiumResult<Vec<VectorWorkerStep>> {
        match self {
            Self::Discrete(step) => step.worker_steps(expected),
            Self::Continuous(step) => step.worker_steps(expected),
        }
    }
}

impl AnyNativeFamilyVectorEnv {
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        match self {
            Self::Discrete(env) => env.spec(),
            Self::Continuous(env) => env.spec(),
        }
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec().id()
    }

    #[must_use]
    pub const fn action_kind(&self) -> NativeActionKind {
        match self {
            Self::Discrete(_) => NativeActionKind::Discrete,
            Self::Continuous(_) => NativeActionKind::Continuous,
        }
    }

    #[must_use]
    pub const fn as_discrete(&self) -> Option<&AnyNativeVectorEnv> {
        match self {
            Self::Discrete(env) => Some(env),
            Self::Continuous(_) => None,
        }
    }

    #[must_use]
    pub const fn as_continuous(&self) -> Option<&AnyNativeContinuousVectorEnv> {
        match self {
            Self::Continuous(env) => Some(env),
            Self::Discrete(_) => None,
        }
    }

    #[must_use]
    pub fn num_envs(&self) -> usize {
        match self {
            Self::Discrete(env) => env.num_envs(),
            Self::Continuous(env) => env.num_envs(),
        }
    }

    #[must_use]
    pub fn auto_reset_mode(&self) -> VectorAutoResetMode {
        match self {
            Self::Discrete(env) => env.auto_reset_mode(),
            Self::Continuous(env) => env.auto_reset_mode(),
        }
    }

    /// Exact single-worker observation shape declared by the observation space.
    #[must_use]
    pub fn observation_shape(&self) -> &[usize] {
        match self {
            Self::Discrete(env) => env.observation_space().shape(),
            Self::Continuous(env) => env.observation_space().shape(),
        }
    }

    pub fn reset(
        &mut self,
        options: VectorResetOptions,
    ) -> GymnasiumResult<NativeFamilyVectorReset> {
        match self {
            Self::Discrete(env) => env.reset(options).map(NativeFamilyVectorReset::Discrete),
            Self::Continuous(env) => env.reset(options).map(NativeFamilyVectorReset::Continuous),
        }
    }

    /// Sample one action per worker, each from that worker's own `rngs` entry,
    /// batch them, and step the vector.
    ///
    /// `rngs` must yield exactly [`Self::num_envs`] generators; a mismatch is
    /// rejected before any sampling or stepping.
    pub fn step_sampled_per_worker<'rng>(
        &mut self,
        rngs: impl IntoIterator<Item = &'rng mut StdRng>,
    ) -> GymnasiumResult<NativeFamilyVectorStep> {
        let num_envs = self.num_envs();
        let rngs = rngs.into_iter().collect::<Vec<_>>();
        if rngs.len() != num_envs {
            return Err(gymnasium_core::GymnasiumError::ValueError(format!(
                "{} vector step expected one RNG per worker ({num_envs}), got {}",
                self.env_id(),
                rngs.len()
            )));
        }
        match self {
            Self::Discrete(env) => {
                let actions = sample_per_worker(env.action_space(), rngs)?;
                let actions = gymnasium_core::batch_tensors::<usize, _>(actions.iter())?;
                env.step(actions).map(NativeFamilyVectorStep::Discrete)
            }
            Self::Continuous(env) => {
                let actions = sample_per_worker(env.action_space(), rngs)?;
                let actions = gymnasium_core::batch_tensors::<f32, _>(actions.iter())?;
                env.step(actions).map(NativeFamilyVectorStep::Continuous)
            }
        }
    }

    pub fn render(&mut self) -> GymnasiumResult<Vec<RenderOutput>> {
        match self {
            Self::Discrete(env) => env.render(),
            Self::Continuous(env) => env.render(),
        }
    }

    /// Render one frame per worker and convert each to text; see
    /// [`AnyNativeVectorEnv::render_texts`].
    pub fn render_texts(&mut self) -> GymnasiumResult<Vec<String>> {
        match self {
            Self::Discrete(env) => env.render_texts(),
            Self::Continuous(env) => env.render_texts(),
        }
    }

    /// The parameter schema every lane of this vector environment publishes.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        match self {
            Self::Discrete(env) => env.params_schema(),
            Self::Continuous(env) => env.params_schema(),
        }
    }

    /// One lane's parameters, by canonical name.
    pub fn worker_params_map(
        &self,
        worker_index: usize,
    ) -> GymnasiumResult<BTreeMap<String, InfoValue>> {
        match self {
            Self::Discrete(env) => env.worker_params_map(worker_index),
            Self::Continuous(env) => env.worker_params_map(worker_index),
        }
    }

    /// Retarget one lane, leaving every other lane's level untouched.
    pub fn set_worker_params_map(
        &mut self,
        worker_index: usize,
        map: &BTreeMap<String, InfoValue>,
    ) -> GymnasiumResult<()> {
        match self {
            Self::Discrete(env) => env.set_worker_params_map(worker_index, map),
            Self::Continuous(env) => env.set_worker_params_map(worker_index, map),
        }
    }

    /// Give every lane the same parameters.
    pub fn set_all_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        match self {
            Self::Discrete(env) => env.set_all_params_map(map),
            Self::Continuous(env) => env.set_all_params_map(map),
        }
    }

    #[must_use]
    pub fn render_fps(&self) -> Option<u32> {
        match self {
            Self::Discrete(env) => env.render_fps(),
            Self::Continuous(env) => env.render_fps(),
        }
    }

    pub fn close(&mut self) -> GymnasiumResult<()> {
        match self {
            Self::Discrete(env) => env.close(),
            Self::Continuous(env) => env.close(),
        }
    }
}

fn sample_per_worker<A, T, S>(space: &S, rngs: Vec<&mut StdRng>) -> GymnasiumResult<Vec<T>>
where
    A: gymnasium_core::backend::DType,
    T: gymnasium_core::backend::TensorLike<A>,
    S: SpaceSampleUniform<A, T>,
{
    rngs.into_iter().map(|rng| space.sample(rng)).collect()
}

impl NativeEnvCatalog {
    /// Construct a scalar environment of whichever action family the ID
    /// registers, for consumers that drive it with sampled actions.
    pub fn make_family(&self, cfg: NativeEnvConfig) -> GymnasiumResult<AnyNativeFamilyEnv> {
        match self.host_action_kind(cfg.env_id())? {
            NativeActionKind::Discrete => self.make_discrete(cfg).map(AnyNativeFamilyEnv::Discrete),
            NativeActionKind::Continuous => self
                .make_continuous(cfg)
                .map(AnyNativeFamilyEnv::Continuous),
        }
    }

    /// Construct a sync vector of whichever action family the ID registers,
    /// for consumers that drive it with sampled actions.
    pub fn make_family_vector(
        &self,
        cfg: NativeVectorEnvConfig,
    ) -> GymnasiumResult<AnyNativeFamilyVectorEnv> {
        match self.host_action_kind(cfg.env_id())? {
            NativeActionKind::Discrete => self
                .make_discrete_vector(cfg)
                .map(AnyNativeFamilyVectorEnv::Discrete),
            NativeActionKind::Continuous => self
                .make_continuous_vector(cfg)
                .map(AnyNativeFamilyVectorEnv::Continuous),
        }
    }

    /// The family preflight both `make_family*` doors share: refuse a resident-only row with its
    /// truthful reason, then resolve which typed door the row's action family needs.
    fn host_action_kind(&self, env_id: &str) -> GymnasiumResult<NativeActionKind> {
        self.reject_resident_only(env_id)?;
        Ok(self.descriptor(env_id)?.action_kind())
    }
}
