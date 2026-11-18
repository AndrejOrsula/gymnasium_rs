use num_traits::Float;

use super::{Env, Info, IntoInfo, RenderOutput, ResetOptions};
use crate::backend::{DType, TensorLike};
use crate::utils::error;
use crate::{EnvironmentOperation, Result, Space};

/// Object-safe return value for [`DynEnv::step`].
#[derive(Debug)]
pub struct DynStepReturn<T, R> {
    /// Observation produced by the step.
    pub observation: T,
    /// Reward produced by the step.
    pub reward: R,
    /// Whether the step ended the episode by termination.
    pub terminated: bool,
    /// Whether the step ended the episode by truncation.
    pub truncated: bool,
    /// Backend-neutral metadata produced by the step.
    pub info: Info,
}

/// Object-safe return value for [`DynEnv::reset`].
#[derive(Debug)]
pub struct DynResetReturn<T> {
    /// Initial observation produced by the reset.
    pub observation: T,
    /// Backend-neutral metadata produced by the reset.
    pub info: Info,
}

/// Object-safe typed-family scalar environment boundary.
///
/// `Env` remains the typed implementation trait. `DynEnv` erases the concrete action space,
/// observation space, and info type while keeping the scalar dtype, tensor backend, and reward
/// type explicit. It preserves the full runtime protocol, including reset options and render
/// metadata, without losing backend identity.
///
/// The blanket [`Env`] adapter calls each provider method once. Errors from mutating provider
/// methods and subsequent [`IntoInfo`] conversion errors carry
/// [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown), with
/// the original error retained as the source. [`DynEnv::preflight_reset_with`] is non-mutating
/// and preserves its provider error unchanged. Erasure does not add lifecycle state, automatic
/// cleanup, retries, rollback, or a panic boundary. Callers own recovery and close.
///
/// Wrapping a provider in [`super::CheckedEnv`] before erasure enforces its lifecycle. Info
/// conversion still occurs after that wrapper's successful call: a conversion failure does not
/// invalidate the wrapper's state. The caller must stop normal use and explicitly reset or close
/// after such an error rather than infer recovery from the wrapped provider's state.
pub trait DynEnv<OD, OT, AD, AT, R>
where
    OD: DType,
    OT: TensorLike<OD>,
    AD: DType,
    AT: TensorLike<AD>,
    R: Float,
{
    /// Returns the action space accepted by this environment.
    #[must_use]
    fn action_space(&self) -> &dyn Space<AD, AT>;

    /// Returns the observation space produced by this environment.
    #[must_use]
    fn observation_space(&self) -> &dyn Space<OD, OT>;

    /// Erased form of [`Env::step`].
    ///
    /// # Errors
    ///
    /// Implementations return the provider's step error. The blanket [`Env`] adapter wraps both
    /// that error and an [`IntoInfo`] conversion failure in
    /// [`GymnasiumError::EnvironmentOperationError`](crate::GymnasiumError::EnvironmentOperationError)
    /// with [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    fn step(&mut self, action: AT) -> Result<DynStepReturn<OT, R>>;

    /// Erased form of [`Env::reset`].
    ///
    /// # Errors
    ///
    /// Implementations return the provider's reset error. The blanket [`Env`] adapter wraps both
    /// that error and an [`IntoInfo`] conversion failure in
    /// [`GymnasiumError::EnvironmentOperationError`](crate::GymnasiumError::EnvironmentOperationError)
    /// with [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    fn reset(&mut self) -> Result<DynResetReturn<OT>>;

    /// Erased form of [`Env::reset_with`].
    ///
    /// # Errors
    ///
    /// Implementations return the provider's reset error, including unsupported options. The
    /// blanket [`Env`] adapter wraps both that error and an [`IntoInfo`] conversion failure in
    /// [`GymnasiumError::EnvironmentOperationError`](crate::GymnasiumError::EnvironmentOperationError)
    /// with [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    fn reset_with(&mut self, options: ResetOptions) -> Result<DynResetReturn<OT>>;

    /// Validate reset options without resetting or otherwise mutating the environment.
    ///
    /// Manual [`DynEnv`] implementations may keep this compatibility default when they do not
    /// need to validate options before reset. The blanket [`Env`] adapter forwards this call to
    /// the provider exactly once and preserves its error unchanged.
    ///
    /// # Errors
    ///
    /// Returns the error the matching reset would report for `options`; the blanket adapter
    /// returns [`Env::preflight_reset_with`]'s error unchanged. The default accepts all options.
    fn preflight_reset_with(&self, options: &ResetOptions) -> Result<()> {
        let _ = options;
        Ok(())
    }

    /// Erased form of [`Env::render`].
    ///
    /// # Errors
    ///
    /// Implementations return the provider's render error; the blanket [`Env`] adapter wraps it in
    /// [`GymnasiumError::EnvironmentOperationError`](crate::GymnasiumError::EnvironmentOperationError)
    /// with [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    fn render(&mut self) -> Result<RenderOutput>;

    /// Returns the nominal number of frames per second, when specified.
    #[must_use]
    fn render_fps(&self) -> Option<u32>;

    /// Erased form of [`Env::close`].
    ///
    /// # Errors
    ///
    /// Implementations return the provider's close error; the blanket [`Env`] adapter wraps it in
    /// [`GymnasiumError::EnvironmentOperationError`](crate::GymnasiumError::EnvironmentOperationError)
    /// with [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    fn close(&mut self) -> Result<()>;
}

impl<E> DynEnv<E::DType, E::TensorLike, E::ActionDType, E::ActionTensorLike, E::RewardType> for E
where
    E: Env,
    E::InfoType: IntoInfo,
{
    fn action_space(&self) -> &dyn Space<E::ActionDType, E::ActionTensorLike> {
        Env::action_space(self)
    }

    fn observation_space(&self) -> &dyn Space<E::DType, E::TensorLike> {
        Env::observation_space(self)
    }

    fn step(
        &mut self,
        action: E::ActionTensorLike,
    ) -> Result<DynStepReturn<E::TensorLike, E::RewardType>> {
        let step = Env::step(self, action)
            .map_err(|err| error::provider_unknown(EnvironmentOperation::Step, err))?;
        Ok(DynStepReturn {
            observation: step.observation,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
            info: step
                .info
                .into_info()
                .map_err(|err| error::provider_unknown(EnvironmentOperation::Step, err))?,
        })
    }

    fn reset(&mut self) -> Result<DynResetReturn<E::TensorLike>> {
        let reset = Env::reset(self)
            .map_err(|err| error::provider_unknown(EnvironmentOperation::Reset, err))?;
        Ok(DynResetReturn {
            observation: reset.observation,
            info: reset
                .info
                .into_info()
                .map_err(|err| error::provider_unknown(EnvironmentOperation::Reset, err))?,
        })
    }

    fn reset_with(&mut self, options: ResetOptions) -> Result<DynResetReturn<E::TensorLike>> {
        let reset = Env::reset_with(self, options)
            .map_err(|err| error::provider_unknown(EnvironmentOperation::Reset, err))?;
        Ok(DynResetReturn {
            observation: reset.observation,
            info: reset
                .info
                .into_info()
                .map_err(|err| error::provider_unknown(EnvironmentOperation::Reset, err))?,
        })
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> Result<()> {
        Env::preflight_reset_with(self, options)
    }

    fn render(&mut self) -> Result<RenderOutput> {
        Env::render(self).map_err(|err| error::provider_unknown(EnvironmentOperation::Render, err))
    }

    fn render_fps(&self) -> Option<u32> {
        Env::render_fps(self)
    }

    fn close(&mut self) -> Result<()> {
        Env::close(self).map_err(|err| error::provider_unknown(EnvironmentOperation::Close, err))
    }
}

/// Heap-owned dynamic environment with explicit observation, action, and reward types.
pub type BoxDynEnv<OD, OT, AD, AT, R> = Box<dyn DynEnv<OD, OT, AD, AT, R>>;

/// Heap-owned dynamic environment matching the associated types of `E`.
pub type BoxDynEnvFor<E> = BoxDynEnv<
    <E as Env>::DType,
    <E as Env>::TensorLike,
    <E as Env>::ActionDType,
    <E as Env>::ActionTensorLike,
    <E as Env>::RewardType,
>;

/// Convenience methods for converting typed environments to dynamic environments.
pub trait DynEnvExt: Env + Sized + 'static
where
    Self::InfoType: IntoInfo,
{
    /// Boxes this environment behind its object-safe dynamic interface.
    #[must_use]
    fn boxed_dyn(self) -> BoxDynEnvFor<Self> {
        Box::new(self)
    }
}

impl<E> DynEnvExt for E
where
    E: Env + Sized + 'static,
    E::InfoType: IntoInfo,
{
}
