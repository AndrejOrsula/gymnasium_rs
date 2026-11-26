use std::borrow::Cow;

use crate::Result;
use crate::backend::{DType, TensorLike};
use crate::env::{Env, RenderOutput, ResetReturn, StepReturn};

/// Run `update` over `tensor`'s values in place: through the borrowed host view when the backend
/// offers one, otherwise (`Ok(None)`, no sound borrowed path) through an owned export and
/// re-import. An `Err` is a detected aliasing conflict and propagates rather than degrading into
/// a silent copy.
pub(super) fn update_host<T, X>(tensor: &mut X, mut update: impl FnMut(&mut [T])) -> Result<()>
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

/// Hooks for adding behavior around an [`Env`].
pub trait Wrapper<E: Env> {
    /// Modify the action before [`Env::step`]. This runs before [`Wrapper::pre_step`].
    /// Action hooks run in reverse wrapper order, from the last-added wrapper to the first.
    ///
    /// This hook borrows the wrapper and the environment immutably and must not change the
    /// provider (for example through interior mutability in the environment): [`crate::wrappers::WrappedEnv`]
    /// treats its error as a refusal of the step, returns it as a
    /// [`GymnasiumError::EnvironmentOperationError`](crate::GymnasiumError::EnvironmentOperationError)
    /// with [`MutationDisposition::Unchanged`](crate::MutationDisposition::Unchanged), and stays
    /// usable without a reset, as when the environment refuses a step. An error that already
    /// carries a disposition is returned with it.
    ///
    /// # Errors
    ///
    /// Return an error to refuse the action. [`crate::wrappers::WrappedEnv::step`] reports it as
    /// an [`EnvironmentOperationError`](crate::GymnasiumError::EnvironmentOperationError) with
    /// [`MutationDisposition::Unchanged`](crate::MutationDisposition::Unchanged), unless the error
    /// already carries a disposition. The default implementation succeeds.
    fn wrap_action(&self, _env: &E, _action: &mut E::ActionTensorLike) -> Result<()> {
        Ok(())
    }

    /// Run before [`Env::step`], in reverse wrapper order after the action hooks.
    ///
    /// The environment or a later action hook can refuse the step with
    /// [`MutationDisposition::Unchanged`](crate::MutationDisposition::Unchanged). In that case the
    /// environment remains usable without a reset. Do not commit state that assumes the step ran.
    ///
    /// # Errors
    ///
    /// Return an error to abort the step before [`Env::step`] runs.
    /// [`crate::wrappers::WrappedEnv::step`] reports
    /// [`MutationDisposition::Unchanged`](crate::MutationDisposition::Unchanged)
    /// as-is and reports any other with
    /// [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    /// The default implementation never fails.
    fn pre_step(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Run after [`Env::step`].
    ///
    /// # Errors
    ///
    /// Return an error to fail the step after [`Env::step`] ran.
    /// [`crate::wrappers::WrappedEnv::step`] reports it with
    /// [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    /// The default implementation never fails.
    fn post_step(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Modify the complete [`StepReturn`] after [`Wrapper::post_step`].
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::post_step()`]. The default implementation never
    /// fails.
    fn wrap_step_return(&self, _env: &E, _step_return: &mut StepReturn<E>) -> Result<()> {
        Ok(())
    }

    /// Run before [`Env::reset`].
    ///
    /// # Errors
    ///
    /// Return an error to abort the reset before [`Env::reset`] runs.
    /// [`crate::wrappers::WrappedEnv::reset`] reports
    /// [`MutationDisposition::Unchanged`](crate::MutationDisposition::Unchanged)
    /// as-is and reports any other with
    /// [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    /// The default implementation never fails.
    fn pre_reset(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Run after [`Env::reset`].
    ///
    /// # Errors
    ///
    /// Return an error to fail the reset after [`Env::reset`] ran.
    /// [`crate::wrappers::WrappedEnv::reset`] reports it with
    /// [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    /// The default implementation never fails.
    fn post_reset(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Modify the complete [`ResetReturn`] after [`Wrapper::post_reset`].
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::post_reset()`]. The default implementation
    /// never fails.
    fn wrap_reset_return(&self, _env: &E, _reset_return: &mut ResetReturn<E>) -> Result<()> {
        Ok(())
    }

    /// Modify the observations in [`StepReturn`] and [`ResetReturn`] after their return hooks.
    ///
    /// This hook takes `&mut self` for wrappers with running state, such as observation
    /// normalizers. It runs in wrapper order.
    ///
    /// # Errors
    ///
    /// Return an error to fail the enclosing step or reset; [`crate::wrappers::WrappedEnv`] reports
    /// it with
    /// [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    /// The default implementation never fails.
    fn wrap_observation(&mut self, _env: &E, _observation: &mut E::TensorLike) -> Result<()> {
        Ok(())
    }

    /// Modify the reward in [`StepReturn`] after [`Wrapper::wrap_step_return`]. The mutable
    /// receiver lets wrappers keep running state.
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::post_step()`]. The default implementation never
    /// fails.
    fn wrap_reward(&mut self, _env: &E, _reward: &mut E::RewardType) -> Result<()> {
        Ok(())
    }

    /// Modify the info in [`StepReturn`] and [`ResetReturn`] after their return hooks.
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::wrap_observation()`]. The default
    /// implementation never fails.
    fn wrap_info(&self, _env: &E, _info: &mut E::InfoType) -> Result<()> {
        Ok(())
    }

    /// Override the observation space reported by the wrapped environment. Hooks run in wrapper
    /// order, each receiving the space returned by the previous hook. The first receives the
    /// inner environment's [`Env::observation_space`].
    ///
    /// The default returns `space` unchanged. Override this when the wrapper changes observation
    /// shape or bounds, for example by clipping or normalizing observations.
    fn observation_space<'env>(
        &self,
        _env: &'env E,
        space: Cow<'env, E::ObservationSpace>,
    ) -> Cow<'env, E::ObservationSpace>
    where
        E::ObservationSpace: Clone,
    {
        space
    }

    /// Override the action space reported by the wrapped environment. Hooks run in wrapper order,
    /// each receiving the space returned by the previous hook. The first receives the inner
    /// environment's [`Env::action_space`].
    ///
    /// The default returns `space` unchanged. Override this when the wrapper changes action
    /// shape or bounds, for example by clipping actions.
    fn action_space<'env>(
        &self,
        _env: &'env E,
        space: Cow<'env, E::ActionSpace>,
    ) -> Cow<'env, E::ActionSpace>
    where
        E::ActionSpace: Clone,
    {
        space
    }

    /// Run before [`Env::render`].
    ///
    /// # Errors
    ///
    /// Return an error to fail the render; [`crate::wrappers::WrappedEnv::render`] reports it with
    /// [`MutationDisposition::ProviderUnknown`](crate::MutationDisposition::ProviderUnknown).
    /// The default implementation never fails.
    fn pre_render(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Run after [`Env::render`].
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::pre_render()`]. The default implementation
    /// never fails.
    fn post_render(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Modify the render output.
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::pre_render()`]. The default implementation
    /// never fails.
    fn wrap_render_output(&self, _env: &E, _render_output: &mut RenderOutput) -> Result<()> {
        Ok(())
    }

    /// Run before [`Env::close`].
    ///
    /// # Errors
    ///
    /// An error is recorded as a failed close stage; [`crate::wrappers::WrappedEnv::close`] still
    /// runs every remaining stage and then reports all failures. The default
    /// implementation never fails.
    fn pre_close(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Run after [`Env::close`].
    ///
    /// # Errors
    ///
    /// Same contract as [`Wrapper::pre_close()`]. The default implementation never
    /// fails.
    fn post_close(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }
}
