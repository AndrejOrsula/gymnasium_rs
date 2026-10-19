use std::borrow::Cow;

use crate::{
    Result,
    backend::{DType, TensorLike},
    env::{Env, RenderOutput, ResetReturn, StepReturn},
};

pub mod action_repeat;
pub mod clip_action;
pub mod clipping;
pub mod delay_observation;
pub mod domain_randomization;
mod domain_randomization_shared;
pub mod frame_stack;
mod lifecycle;
pub mod normalize;
pub mod normalize_reward;
mod normalize_reward_shared;
mod normalize_shared;
pub mod param_sampler;
pub mod record_episode_statistics;
mod record_episode_statistics_shared;
pub mod rescale_action;
mod stats;
pub mod time_limit;
pub mod transform;
pub mod vector;
pub mod vector_domain_randomization;
pub mod vector_normalize;
pub mod vector_normalize_reward;
pub mod vector_record_episode_statistics;
pub use clip_action::ClipAction;
pub use clipping::{ClipObservation, ClipReward, VectorClipObservation, VectorClipReward};
pub use delay_observation::DelayObservation;
pub use frame_stack::{FrameStackObservation, FrameStackPadding};
pub use rescale_action::{RescaleAction, RescaleActionBound};
pub use transform::{
    TransformAction, TransformObservation, TransformReward, VectorTransformObservation,
    VectorTransformReward,
};
mod wrapped_env;

pub use wrapped_env::WrappedEnv;

/// Run `update` over `tensor`'s values in place: through the borrowed host view when the backend
/// offers one, otherwise (`Ok(None)`, no sound borrowed path) through an owned export and
/// re-import. An `Err` is a detected aliasing conflict and propagates rather than degrading into
/// a silent copy.
fn update_host<T, X>(tensor: &mut X, mut update: impl FnMut(&mut [T])) -> Result<()>
where
    T: DType,
    X: TensorLike<T>,
{
    if tensor.with_host_write(&mut update)?.is_some() {
        return Ok(());
    }
    let mut values = tensor.to_vec()?;
    update(&mut values);
    tensor.replace_from_vec(values)
}

/// Abstraction for wrapping [`Env`] instances with additional functionality.
pub trait Wrapper<E: Env> {
    /// In-place modification of the input [`Env::ActionSpace`] used by [`Env::step()`].
    /// This wrapper is applied before [`Wrapper::pre_step()`]. Actions pass through the wrapper
    /// sequence in reverse, from the last-added wrapper (whose action space is published) to the
    /// first, which hands the action to the environment.
    ///
    /// This hook borrows the wrapper and the environment immutably and must not change the
    /// provider (for example through interior mutability in the environment): [`WrappedEnv`]
    /// treats its error as a refusal of the step, returns it as a
    /// [`GymnasiumError::EnvironmentOperationError`](crate::GymnasiumError::EnvironmentOperationError)
    /// with [`MutationDisposition::Unchanged`](crate::MutationDisposition::Unchanged), and stays
    /// usable without a reset, as when the environment refuses a step. An error that already
    /// carries a disposition is returned with it.
    ///
    /// # Errors
    ///
    /// Return an error to refuse the action; [`WrappedEnv::step`] reports it as
    /// described above. The default implementation never fails.
    fn wrap_action(&self, _env: &E, _action: &mut E::ActionTensorLike) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`Env::step()`], made in the same reverse order as
    /// [`Wrapper::wrap_action()`].
    ///
    /// If the environment, or the [`Wrapper::wrap_action()`] of a wrapper visited after this one,
    /// then refuses the step and reports
    /// [`MutationDisposition::Unchanged`](crate::MutationDisposition::Unchanged), the refusal is
    /// returned as-is and the wrapped environment stays usable, so this hook must not commit state
    /// that assumes the step happened; the same holds for the reset hook.
    ///
    /// # Errors
    ///
    /// Return an error to abort the step before [`Env::step()`] runs.
    /// [`WrappedEnv::step`] returns an error reporting
    /// [`MutationDisposition::Unchanged`](crate::MutationDisposition::Unchanged)
    /// as-is and reports any other with
    /// [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    /// The default implementation never fails.
    fn pre_step(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`Env::step()`].
    ///
    /// # Errors
    ///
    /// Return an error to fail the step after [`Env::step()`] ran;
    /// [`WrappedEnv::step`] reports it with
    /// [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    /// The default implementation never fails.
    fn post_step(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the entire [`StepReturn`] returned by [`Env::step()`].
    /// This wrapper is applied after [`Wrapper::post_step()`].
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::post_step()`]. The default implementation never
    /// fails.
    fn wrap_step_return(&self, _env: &E, _step_return: &mut StepReturn<E>) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`Env::reset()`].
    ///
    /// # Errors
    ///
    /// Return an error to abort the reset before [`Env::reset()`] runs.
    /// [`WrappedEnv::reset`] returns an error reporting
    /// [`MutationDisposition::Unchanged`](crate::MutationDisposition::Unchanged)
    /// as-is and reports any other with
    /// [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    /// The default implementation never fails.
    fn pre_reset(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`Env::reset()`].
    ///
    /// # Errors
    ///
    /// Return an error to fail the reset after [`Env::reset()`] ran;
    /// [`WrappedEnv::reset`] reports it with
    /// [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    /// The default implementation never fails.
    fn post_reset(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the entire [`ResetReturn`] returned by [`Env::reset()`].
    /// This wrapper is applied after [`Wrapper::post_reset()`].
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::post_reset()`]. The default implementation
    /// never fails.
    fn wrap_reset_return(&self, _env: &E, _reset_return: &mut ResetReturn<E>) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the output observations contained in [`StepReturn`] and [`ResetReturn`].
    /// This wrapper is applied both after [`Wrapper::wrap_step_return()`] and [`Wrapper::wrap_reset_return()`].
    ///
    /// Takes `&mut self` so a wrapper can carry running state (e.g. the running mean/variance a
    /// normalizing wrapper updates from each observation). Applied in the wrapper sequence order.
    ///
    /// # Errors
    ///
    /// Return an error to fail the enclosing step or reset; [`WrappedEnv`] reports
    /// it with
    /// [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    /// The default implementation never fails.
    fn wrap_observation(&mut self, _env: &E, _observation: &mut E::TensorLike) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the output rewards contained in [`StepReturn`].
    /// This wrapper is applied after [`Wrapper::wrap_step_return()`]. Takes `&mut self` so a
    /// wrapper can carry running state.
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::post_step()`]. The default implementation never
    /// fails.
    fn wrap_reward(&mut self, _env: &E, _reward: &mut E::RewardType) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the output information contained in [`StepReturn`] and [`ResetReturn`].
    /// This wrapper is applied both after [`Wrapper::wrap_step_return()`] and [`Wrapper::wrap_reset_return()`].
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::wrap_observation()`]. The default
    /// implementation never fails.
    fn wrap_info(&self, _env: &E, _info: &mut E::InfoType) -> Result<()> {
        Ok(())
    }

    /// Override the observation space reported for the wrapped env. This wrapper is applied in
    /// wrapper-sequence order by [`WrappedEnv::observation_space()`], threading the space computed
    /// so far (`space`, starting from the inner env's actual [`Env::observation_space()`]) through
    /// each wrapper in turn.
    ///
    /// The default no-op returns `space` unchanged, so wrapper stacks made entirely of default
    /// implementers are unaffected, and non-overriding wrappers elsewhere in the stack do not
    /// discard an earlier wrapper's override. Override this when a wrapper changes the
    /// shape/bounds of observations it produces (e.g. a clipping or normalizing wrapper).
    fn observation_space<'a>(
        &self,
        _env: &'a E,
        space: Cow<'a, E::ObservationSpace>,
    ) -> Cow<'a, E::ObservationSpace>
    where
        E::ObservationSpace: Clone,
    {
        space
    }

    /// Override the action space reported for the wrapped env. This wrapper is applied in
    /// wrapper-sequence order by [`WrappedEnv::action_space()`], threading the space computed so
    /// far (`space`, starting from the inner env's actual [`Env::action_space()`]) through each
    /// wrapper in turn.
    ///
    /// The default no-op returns `space` unchanged, so wrapper stacks made entirely of default
    /// implementers are unaffected, and non-overriding wrappers elsewhere in the stack do not
    /// discard an earlier wrapper's override. Override this when a wrapper changes the
    /// shape/bounds of actions it accepts (e.g. a clipping wrapper).
    fn action_space<'a>(
        &self,
        _env: &'a E,
        space: Cow<'a, E::ActionSpace>,
    ) -> Cow<'a, E::ActionSpace>
    where
        E::ActionSpace: Clone,
    {
        space
    }

    /// Custom call before [`Env::render()`].
    ///
    /// # Errors
    ///
    /// Return an error to fail the render; [`WrappedEnv::render`] reports it with
    /// [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    /// The default implementation never fails.
    fn pre_render(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`Env::render()`].
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::pre_render()`]. The default implementation
    /// never fails.
    fn post_render(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the output render data.
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::pre_render()`]. The default implementation
    /// never fails.
    fn wrap_render_output(&self, _env: &E, _render_output: &mut RenderOutput) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`Env::close()`].
    ///
    /// # Errors
    ///
    /// An error is recorded as a failed close stage; [`WrappedEnv::close`] still
    /// runs every remaining stage and then reports all failures. The default
    /// implementation never fails.
    fn pre_close(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`Env::close()`].
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::pre_close()`]. The default implementation never
    /// fails.
    fn post_close(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }
}
