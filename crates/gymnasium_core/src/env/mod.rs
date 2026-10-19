use std::collections::BTreeMap;

use crate::{
    GymnasiumError, Result, Space,
    backend::{DType, TensorLike},
};

mod checker;
mod r#dyn;
mod info;
mod lifecycle;
mod params;
mod raster;
mod render;
mod return_types;
mod vector;

pub use checker::{
    CheckIssue, CheckOptions, CheckReport, EnvCheckMode, check_env, check_env_with_factory,
    check_parameterized_env, check_parameterized_env_with_probes, check_params_reset_stability,
};
pub use r#dyn::{BoxDynEnv, BoxDynEnvFor, DynEnv, DynEnvExt, DynResetReturn, DynStepReturn};
pub use info::{ELAPSED_STEPS_KEY, Info, InfoValue, IntoInfo};
pub(crate) use info::{MAX_DIAGNOSTIC_NAME_BYTES, validate_diagnostic_name};
pub use lifecycle::{CheckedEnv, EnvExt, EnvLifecycleState};
pub use params::{
    EnvParams, INIT_PREFIX, INITIAL_STATE_KEY, IS_SUCCESS_KEY, NativeResetRequest, PARAMS_KEY,
    ParamField, ParamKind, ParamMutability, ParamSchema, ParameterizedEnv, Scale, SplitLevel,
    TAG_KEY,
};
pub use raster::{PixelSampling, RasterGrid};
pub use render::{OpaqueRenderOutput, Primitive, RenderFrame, RenderMode, RenderOutput, Scene};
pub use return_types::{ResetReturn, StepReturn};
pub use vector::{
    BatchSpace, SyncVectorEnv, VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions,
    VectorResetPlan, VectorResetReturn, VectorStepInfoSource, VectorStepObservationSource,
    VectorStepReturn, VectorWorkerStep, VectorWorkerStepKind, batch_tensors, check_vector_env,
    check_vector_env_with_factory, split_batched_tensor,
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
    ///
    /// # Errors
    ///
    /// Overrides return the error the matching [`Env::reset_with`] call would report for these
    /// options, typically [`GymnasiumError::UnsupportedResetOptions`] or
    /// [`GymnasiumError::ValueError`], without mutating the environment. The default accepts all
    /// options.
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
///
/// Reserved-field builders encode requests without validating an environment's parameter or
/// state domain. They preserve other keys, whereas [`Self::with_info`] replaces the entire map.
///
/// ```
/// use std::collections::BTreeMap;
/// use gymnasium_core::{InfoValue, ResetOptions};
/// let options = ResetOptions::new()
///     .with_params(BTreeMap::from([("gravity".to_owned(), InfoValue::F64(8.0))]))
///     .with_initial_state([0.25, 0.0])
///     .with_tag("evaluation/pendulum-1")
///     .with_seed(7);
/// let request = options.native_scalar_reset()?;
/// assert_eq!(request.initial_state, Some(vec![0.25, 0.0]));
/// assert_eq!(request.tag, Some("evaluation/pendulum-1"));
/// # Ok::<(), gymnasium_core::GymnasiumError>(())
/// ```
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

    /// Request partial parameter writes through the existing reserved [`PARAMS_KEY`].
    ///
    /// Replaces the complete parameter map, preserving the seed and other options. This only
    /// encodes a request: the receiving environment still owns supported keys, field types,
    /// domains, static-field restrictions and cross-field validation. Unspecified parameters
    /// retain the provider's current values, or sampled values under domain randomization.
    #[must_use]
    pub fn with_params(mut self, params: BTreeMap<String, InfoValue>) -> Self {
        self.info
            .insert(PARAMS_KEY.to_owned(), InfoValue::Map(params));
        self
    }

    /// Pin an initial state for this reset through the reserved [`INITIAL_STATE_KEY`].
    ///
    /// Replaces only that option. The provider validates the state length, finite values and
    /// bounds against the effective parameters before applying it. This does not establish a
    /// persistent reset distribution or make an unsupported provider accept initial states.
    #[must_use]
    pub fn with_initial_state(mut self, state: impl Into<Vec<f64>>) -> Self {
        self.info.insert(
            INITIAL_STATE_KEY.to_owned(),
            InfoValue::List(state.into().into_iter().map(InfoValue::F64).collect()),
        );
        self
    }

    /// Attach an opaque provenance tag through the reserved [`TAG_KEY`].
    ///
    /// Replaces only the tag. Parameter-aware native providers echo it into reset Info; it
    /// neither selects a level nor changes a random stream. Other providers may reject it.
    #[must_use]
    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        self.info
            .insert(TAG_KEY.to_owned(), InfoValue::String(tag.into()));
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
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::UnsupportedResetOptions`] listing every info key, reserved or
    /// not, when the info map is non-empty.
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
    ///
    /// # Errors
    ///
    /// Propagates errors from [`NativeResetRequest::decode`]: unsupported keys and wrongly typed
    /// reserved values.
    pub fn native_scalar_reset(&self) -> Result<NativeResetRequest<'_>> {
        NativeResetRequest::decode(self.seed, &self.info)
    }

    /// Decode reserved scalar-reset fields while preserving provider-specific options.
    ///
    /// Wrappers use this only after the wrapped provider's preflight hook has accepted the full
    /// map. Native environments should call [`Self::native_scalar_reset`] instead so unknown
    /// options remain errors at their owner.
    pub(crate) fn native_scalar_reset_reserved(&self) -> Result<NativeResetRequest<'_>> {
        NativeResetRequest::decode_reserved(self.seed, &self.info)
    }

    /// Drop the reserved parameter map once its level has been installed. Callers own the
    /// options they forward, so the map is edited in place rather than copied.
    pub(crate) fn without_reserved_params(mut self) -> Self {
        self.info.remove(PARAMS_KEY);
        self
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

#[cfg(not(target_arch = "wasm32"))]
pub use vector::AsyncVectorEnv;
