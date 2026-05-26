use crate::{
    backend::{DType, TensorLike},
    Result, Space,
};

mod checker;
mod r#dyn;
mod info;
mod lifecycle;
mod render;
mod return_types;
mod vector;

pub use checker::{check_env, EnvCheckIssue, EnvCheckMode, EnvCheckOptions, EnvCheckReport};
pub use info::{Info, InfoValue, IntoInfo};
pub use lifecycle::{CheckedEnv, EnvExt, EnvLifecycleState};
pub use r#dyn::{BoxDynEnv, BoxDynEnvFor, DynEnv, DynEnvExt, DynResetReturn, DynStepReturn};
pub use render::{RenderFrame, RenderMode, RenderOutput};
pub use return_types::{ResetReturn, StepReturn};
pub use vector::{
    batch_tensors, check_vector_env, split_batched_tensor, BatchSpace, SyncVectorEnv,
    VectorAutoResetMode, VectorEnv, VectorEnvCheckIssue, VectorEnvCheckOptions,
    VectorEnvCheckReport, VectorInfo, VectorResetOptions, VectorResetReturn, VectorStepInfoSource,
    VectorStepObservationSource, VectorStepReturn, VectorWorkerStep, VectorWorkerStepKind,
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
    type ActionSpace: Space<Self::ActionDType, Self::ActionTensorLike>;

    /// Observation space of the environment.
    type ObservationSpace: Space<Self::DType, Self::TensorLike>;

    /// Type for the reward (floating point).
    type RewardType: num_traits::Float;

    /// Type containing additional information from the environment.
    type InfoType;

    /// Get the action space of the environment.
    fn action_space(&self) -> &Self::ActionSpace;

    /// Get the observation space of the environment.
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

    /// Render the environment into various output formats.
    ///
    /// # Returns
    ///
    /// * [`Box`]-ed [`RenderOutput`] specific to the environment and render mode.
    ///
    /// # Errors
    ///
    /// Returns an error if rendering fails.
    ///
    /// # Notes
    ///
    /// The default implementation assumes [`RenderMode::None`] and therefore returns
    /// [`RenderFrame::None`].
    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        Ok(Box::new(RenderFrame::None))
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
