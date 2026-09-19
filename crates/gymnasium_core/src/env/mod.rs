use std::collections::BTreeMap;

use crate::{
    backend::{DType, TensorLike},
    GymnasiumError, Result, Space,
};

mod checker;
mod r#dyn;
mod info;
mod lifecycle;
mod params;
mod render;
mod return_types;
mod vector;

pub use checker::{
    check_env, check_parameterized_env, check_params_reset_stability, CheckIssue, CheckOptions,
    CheckReport, EnvCheckMode,
};
pub use info::{Info, InfoValue, IntoInfo, ELAPSED_STEPS_KEY};
pub use lifecycle::{CheckedEnv, EnvExt, EnvLifecycleState};
pub use params::{
    EnvParams, NativeResetRequest, ParamField, ParamKind, ParamMutability, ParamSchema,
    ParameterizedEnv, Scale, SplitLevel, INITIAL_STATE_KEY, INIT_PREFIX, IS_SUCCESS_KEY,
    PARAMS_KEY, TAG_KEY,
};
pub use r#dyn::{BoxDynEnv, BoxDynEnvFor, DynEnv, DynEnvExt, DynResetReturn, DynStepReturn};
pub use render::{OpaqueRenderOutput, Primitive, RenderFrame, RenderMode, RenderOutput, Scene};
pub use return_types::{ResetReturn, StepReturn};
pub use vector::{
    batch_tensors, check_vector_env, split_batched_tensor, BatchSpace, SyncVectorEnv,
    VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions, VectorResetPlan,
    VectorResetReturn, VectorStepInfoSource, VectorStepObservationSource, VectorStepReturn,
    VectorWorkerStep, VectorWorkerStepKind,
};

/// The main trait for implementing Reinforcement Learning environments.
pub trait Env {
    /// Data type used for observations.
    type DType: DType;
    /// Tensor backend used for observations.
    type TensorLike: TensorLike<Self::DType>;

    /// Data type used for actions.
    type ActionDType: DType;
    /// Tensor backend used for actions.
    type ActionTensorLike: TensorLike<Self::ActionDType>;

    /// Configuration for the constructor of the environment.
    type Config: EnvConfig;

    /// Action space of the environment.
    type ActionSpace: Space<Self::ActionDType, Self::ActionTensorLike> + Clone;

    /// Observation space of the environment.
    type ObservationSpace: Space<Self::DType, Self::TensorLike> + Clone;

    /// Type for the reward (floating point).
    type RewardType: num_traits::Float;

    /// Type containing additional information from the environment.
    type InfoType;

    /// Get the action space of the environment.
    ///
    /// The returned space must remain semantically stable for the lifetime of
    /// this environment. Wrappers may cache it to provide authoritative generic
    /// metadata.
    fn action_space(&self) -> &Self::ActionSpace;

    /// Get the observation space of the environment.
    ///
    /// The returned space must remain semantically stable for the lifetime of
    /// this environment. Wrappers may cache it to provide authoritative generic
    /// metadata.
    fn observation_space(&self) -> &Self::ObservationSpace;

    /// Create a new [`Env`] instance with the given configuration.
    ///
    /// # Arguments
    ///
    /// * `cfg` - The configuration specific to the environment.
    ///
    /// # Returns
    ///
    /// * The [`Env`] instance encapsulated in a Gymnasium result.
    ///
    /// # Errors
    ///
    /// * `GymnasiumError::InvalidConfigError` - If the provided configuration is invalid.
    fn new(cfg: Self::Config) -> Result<Self>
    where
        Self: Sized;

    /// Take a single time step in the environment using the given action.
    ///
    /// # Arguments
    ///
    /// * `action` - The action to take in the environment.
    ///
    /// # Returns
    ///
    /// * The [`StepReturn`] specific to the environment for taking the action.
    ///
    /// # Errors
    ///
    /// Returns an error if the action is invalid or the underlying environment fails while
    /// advancing.
    fn step(&mut self, action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
    where
        Self: Sized;

    /// Reset the environment to its initial state. After the initial reset, the environment
    /// should be reset whenever [`StepReturn`] returned by [`Env::step()`] indicates that
    /// the episode was either `terminated` or `truncated`.
    ///
    /// # Returns
    ///
    /// * The [`ResetReturn`] specific to the environment after the reset.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying environment fails to reset.
    fn reset(&mut self) -> Result<ResetReturn<Self>>
    where
        Self: Sized;

    /// Reset the environment using explicit [`ResetOptions`] (e.g. a one-shot reseed).
    ///
    /// # Returns
    ///
    /// * The [`ResetReturn`] specific to the environment after the reset.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::UnsupportedResetOptions`] when the caller supplies non-empty
    /// options and the environment does not override this method. Otherwise, returns an error if
    /// the underlying environment fails to reset.
    ///
    /// # Notes
    ///
    /// The default implementation forwards empty options to [`Env::reset()`] and rejects
    /// non-empty options. Types that support reset options, or wrap an environment that may
    /// support them (e.g. [`CheckedEnv`], [`crate::wrappers::WrappedEnv`]), MUST override this
    /// method.
    fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        if options.is_empty() {
            self.reset()
        } else {
            Err(GymnasiumError::UnsupportedResetOptions {
                seed_requested: options.seed.is_some(),
                info_keys: options.info.keys().cloned().collect(),
            })
        }
    }

    /// Validate reset options without changing provider state.
    ///
    /// The default is a no-op so adding this seam does not narrow an existing
    /// provider's option vocabulary. Environments that can validate their
    /// options without mutation should override it alongside
    /// [`Env::reset_with`]. Randomization wrappers call it before sampling or
    /// writing a level; an unvalidated provider still owns the final reset
    /// decision and any later failure is reported at that boundary.
    fn preflight_reset_with(&self, options: &ResetOptions) -> Result<()> {
        let _ = options;
        Ok(())
    }

    /// Render the environment into various output formats.
    ///
    /// # Returns
    ///
    /// * A typed [`RenderOutput`] for the configured render mode.
    ///
    /// # Errors
    ///
    /// Returns an error if rendering fails.
    ///
    /// # Notes
    ///
    /// The default implementation assumes [`RenderMode::None`] and therefore returns
    /// [`RenderOutput::None`].
    fn render(&mut self) -> Result<RenderOutput> {
        Ok(RenderOutput::None)
    }

    /// The environment's natural rendering rate in frames per second, mirroring Python
    /// Gymnasium's `env.metadata["render_fps"]`. A caller driving an interactive render loop
    /// (e.g. [`RenderMode::Human`]) can use this to pace playback to real time.
    ///
    /// # Notes
    ///
    /// The default implementation returns `None` (no known rate). Types that wrap another
    /// [`Env`] (e.g. [`CheckedEnv`], [`crate::wrappers::WrappedEnv`]) MUST override this method
    /// to forward to the wrapped environment instead of relying on this default, which would
    /// otherwise silently report `None` regardless of the wrapped environment's rate.
    fn render_fps(&self) -> Option<u32> {
        None
    }

    /// (Optional) Cleanly close external resources used by the environment.
    ///
    /// # Errors
    ///
    /// Returns an error if cleanup fails.
    ///
    /// # Notes
    ///
    /// The default implementation does nothing.
    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Options accepted by [`Env::reset_with()`] for a single reset call, as opposed to
/// [`EnvConfig::seed()`] which only seeds the environment once at construction time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResetOptions {
    seed: Option<u64>,
    info: BTreeMap<String, InfoValue>,
}

impl ResetOptions {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            seed: None,
            info: BTreeMap::new(),
        }
    }

    /// Reseed the environment's RNG for this reset only, mirroring Python Gymnasium's
    /// `env.reset(seed=...)`.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Attach implementation-defined metadata for this reset, mirroring Python Gymnasium's
    /// `env.reset(options=...)`.
    #[must_use]
    pub fn with_info(mut self, info: BTreeMap<String, InfoValue>) -> Self {
        self.info = info;
        self
    }

    #[must_use]
    pub const fn seed(&self) -> Option<u64> {
        self.seed
    }

    #[must_use]
    pub const fn info(&self) -> &BTreeMap<String, InfoValue> {
        &self.info
    }

    /// Return the supported seed for a native scalar reset, rejecting ALL info first.
    ///
    /// This is the strict door, for environments that consume nothing but a seed. It rejects the
    /// reserved parameter keys as well; an environment that understands them calls
    /// [`ResetOptions::native_scalar_reset`] instead. Keeping both means adding parameter support
    /// to one environment never silently widens what its siblings accept.
    pub fn native_scalar_seed(&self) -> Result<Option<u64>> {
        if self.info.is_empty() {
            Ok(self.seed)
        } else {
            Err(GymnasiumError::UnsupportedResetOptions {
                seed_requested: self.seed.is_some(),
                info_keys: self.info.keys().cloned().collect(),
            })
        }
    }

    /// Decode the seed plus the reserved parameter keys for a native scalar reset.
    ///
    /// The vocabulary is exactly [`PARAMS_KEY`], [`INITIAL_STATE_KEY`], and [`TAG_KEY`]; any
    /// other info key is reported as unsupported rather than ignored.
    pub fn native_scalar_reset(&self) -> Result<params::NativeResetRequest<'_>> {
        params::NativeResetRequest::decode(self.seed, &self.info)
    }

    /// Decode reserved scalar-reset fields while preserving provider-specific options.
    ///
    /// Wrappers use this only after the wrapped provider's preflight hook has accepted the full
    /// map. Native environments should call [`Self::native_scalar_reset`] instead so unknown
    /// options remain errors at their owner.
    pub(crate) fn native_scalar_reset_reserved(&self) -> Result<params::NativeResetRequest<'_>> {
        params::NativeResetRequest::decode_reserved(self.seed, &self.info)
    }

    pub(crate) fn without_reserved_params(&self) -> Self {
        let mut info = self.info.clone();
        info.remove(params::PARAMS_KEY);
        Self {
            seed: self.seed,
            info,
        }
    }

    /// Return whether this value requests the ordinary no-options reset behavior.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.seed.is_none() && self.info.is_empty()
    }
}

/// Trait that abstracts the configuration of an environment.
pub trait EnvConfig {
    /// The seed for the pseudo-random number generator of the environment.
    fn seed(&self) -> Option<u64> {
        None
    }

    /// The render mode of the environment.
    fn render_mode(&self) -> RenderMode {
        RenderMode::None
    }
}
