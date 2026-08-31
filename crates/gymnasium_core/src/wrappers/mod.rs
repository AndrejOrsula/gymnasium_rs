use std::borrow::Cow;

use crate::{
    env::{Env, RenderOutput, ResetOptions, ResetReturn, StepReturn},
    EnvironmentOperation, GymnasiumError, MutationDisposition, Result,
};

fn provider_unknown(operation: EnvironmentOperation, source: GymnasiumError) -> GymnasiumError {
    GymnasiumError::EnvironmentOperationError {
        operation,
        disposition: MutationDisposition::ProviderUnknown,
        source: Box::new(source),
    }
}

pub mod action_repeat;
pub mod clipping;
pub mod normalize;
pub mod normalize_reward;
pub mod record_episode_statistics;
mod stats;
pub mod time_limit;
pub mod vector;
pub mod vector_normalize;
pub mod vector_normalize_reward;
pub mod vector_record_episode_statistics;

/// Abstraction for wrapping [`Env`] instances with additional functionality.
pub trait Wrapper<E: Env> {
    /// In-place modification of the input [`Env::ActionSpace`] used by [`Env::step()`].
    /// This wrapper is applied before [`Wrapper::pre_step()`].
    fn wrap_action(&self, _env: &E, _action: &mut E::ActionTensorLike) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`Env::step()`].
    fn pre_step(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`Env::step()`].
    fn post_step(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the entire [`StepReturn`] returned by [`Env::step()`].
    /// This wrapper is applied after [`Wrapper::post_step()`].
    fn wrap_step_return(&self, _env: &E, _step_return: &mut StepReturn<E>) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`Env::reset()`].
    fn pre_reset(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`Env::reset()`].
    fn post_reset(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the entire [`ResetReturn`] returned by [`Env::reset()`].
    /// This wrapper is applied after [`Wrapper::post_reset()`].
    fn wrap_reset_return(&self, _env: &E, _reset_return: &mut ResetReturn<E>) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the output observations contained in [`StepReturn`] and [`ResetReturn`].
    /// This wrapper is applied both after [`Wrapper::wrap_step_return()`] and [`Wrapper::wrap_reset_return()`].
    ///
    /// Takes `&mut self` so a wrapper can carry running state (e.g. the running mean/variance a
    /// normalizing wrapper updates from each observation). Applied in the wrapper sequence order.
    fn wrap_observation(&mut self, _env: &E, _observation: &mut E::TensorLike) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the output rewards contained in [`StepReturn`].
    /// This wrapper is applied after [`Wrapper::wrap_step_return()`]. Takes `&mut self` so a
    /// wrapper can carry running state.
    fn wrap_reward(&mut self, _env: &E, _reward: &mut E::RewardType) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the output information contained in [`StepReturn`] and [`ResetReturn`].
    /// This wrapper is applied both after [`Wrapper::wrap_step_return()`] and [`Wrapper::wrap_reset_return()`].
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
    fn pre_render(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`Env::render()`].
    fn post_render(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the output render data.
    fn wrap_render_output(&self, _env: &E, _render_output: &mut RenderOutput) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`Env::close()`].
    fn pre_close(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`Env::close()`].
    fn post_close(&mut self, _env: &E) -> Result<()> {
        Ok(())
    }
}

/// Implementation of a wrapped [`Env`] with ordered sequence of [`Wrapper`] instances.
pub struct WrappedEnv<E: Env> {
    /// Inner [`Env`] instance.
    env: E,
    /// Ordered collection of [`Wrapper`] instances that are applied in sequence.
    wrappers: Vec<Box<dyn Wrapper<E>>>,
    action_space: E::ActionSpace,
    observation_space: E::ObservationSpace,
}

impl<E: Env> WrappedEnv<E> {
    /// Create a new [`WrappedEnv`] around the given [`Env`] instance. The [`WrappedEnv`] is
    /// initialized with no [`Wrapper`] instances.
    ///
    /// # Arguments
    ///
    /// * `env` - The [`Env`] instance to wrap.
    ///
    /// # Returns
    ///
    /// * The newly created [`WrappedEnv`] instance.
    pub fn new(env: E) -> Self {
        let action_space = env.action_space().clone();
        let observation_space = env.observation_space().clone();
        Self {
            env,
            wrappers: Vec::new(),
            action_space,
            observation_space,
        }
    }

    /// Borrows the inner environment without bypassing wrapper lifecycle calls.
    #[must_use]
    pub const fn inner(&self) -> &E {
        &self.env
    }

    /// Consumes this wrapper stack and returns the inner environment.
    #[must_use]
    pub fn into_inner(self) -> E {
        self.env
    }

    /// Add a single [`Wrapper`] instance to the end of the sequence of wrappers.
    ///
    /// Space overrides are evaluated once when the wrapper is added. Implementations
    /// must therefore derive them from immutable wrapper configuration, not runtime
    /// state changed by lifecycle hooks.
    pub fn add_wrapper(&mut self, wrapper: impl Wrapper<E> + 'static) {
        self.action_space = wrapper
            .action_space(&self.env, Cow::Borrowed(&self.action_space))
            .into_owned();
        self.observation_space = wrapper
            .observation_space(&self.env, Cow::Borrowed(&self.observation_space))
            .into_owned();
        self.wrappers.push(Box::new(wrapper));
    }

    /// Add multiple [`Wrapper`] instances to the end of the sequence of wrappers.
    pub fn add_wrappers(&mut self, wrappers: Vec<impl Wrapper<E> + 'static>) {
        for wrapper in wrappers {
            self.add_wrapper(wrapper);
        }
    }

    /// Add a single [`Wrapper`] instance to the end of the sequence of wrappers. Chainable.
    pub fn with_wrapper(mut self, wrapper: impl Wrapper<E> + 'static) -> Self {
        self.add_wrapper(wrapper);
        self
    }

    /// Add multiple [`Wrapper`] instances to the end of the sequence of wrappers. Chainable.
    pub fn with_wrappers(mut self, wrappers: Vec<impl Wrapper<E> + 'static>) -> Self {
        self.add_wrappers(wrappers);
        self
    }

    /// Returns the authoritative observation space after applying every wrapper override.
    pub fn observation_space(&self) -> &E::ObservationSpace {
        &self.observation_space
    }

    /// Returns the authoritative action space after applying every wrapper override.
    pub fn action_space(&self) -> &E::ActionSpace {
        &self.action_space
    }

    /// Wrapper for [`Env::step()`] that applies all [`Wrapper`] instances in sequence.
    pub fn step(&mut self, mut action: E::ActionTensorLike) -> Result<StepReturn<E>> {
        for wrapper in &mut self.wrappers {
            wrapper
                .wrap_action(&self.env, &mut action)
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?;
            wrapper
                .pre_step(&self.env)
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?;
        }

        let mut step_return = self
            .env
            .step(action)
            .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?;

        for wrapper in &mut self.wrappers {
            wrapper
                .post_step(&self.env)
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?;
            wrapper
                .wrap_step_return(&self.env, &mut step_return)
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?;
            wrapper
                .wrap_observation(&self.env, &mut step_return.observation)
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?;
            wrapper
                .wrap_reward(&self.env, &mut step_return.reward)
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?;
            wrapper
                .wrap_info(&self.env, &mut step_return.info)
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?;
        }

        Ok(step_return)
    }

    /// Wrapper for [`Env::reset()`] that applies all [`Wrapper`] instances in sequence.
    pub fn reset(&mut self) -> Result<ResetReturn<E>> {
        for wrapper in &mut self.wrappers {
            wrapper
                .pre_reset(&self.env)
                .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;
        }

        let mut reset_return = self
            .env
            .reset()
            .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;

        for wrapper in &mut self.wrappers {
            wrapper
                .post_reset(&self.env)
                .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;
            wrapper
                .wrap_reset_return(&self.env, &mut reset_return)
                .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;
            wrapper
                .wrap_observation(&self.env, &mut reset_return.observation)
                .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;
            wrapper
                .wrap_info(&self.env, &mut reset_return.info)
                .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;
        }

        Ok(reset_return)
    }

    /// Wrapper for [`Env::reset_with()`] that applies all [`Wrapper`] instances in sequence,
    /// forwarding `options` to the inner [`Env`] instead of dropping them.
    pub fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<E>> {
        for wrapper in &mut self.wrappers {
            wrapper
                .pre_reset(&self.env)
                .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;
        }

        let mut reset_return = self
            .env
            .reset_with(options)
            .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;

        for wrapper in &mut self.wrappers {
            wrapper
                .post_reset(&self.env)
                .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;
            wrapper
                .wrap_reset_return(&self.env, &mut reset_return)
                .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;
            wrapper
                .wrap_observation(&self.env, &mut reset_return.observation)
                .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;
            wrapper
                .wrap_info(&self.env, &mut reset_return.info)
                .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;
        }

        Ok(reset_return)
    }

    /// Wrapper for [`Env::render()`] that applies all [`Wrapper`] instances in sequence.
    pub fn render(&mut self) -> Result<RenderOutput> {
        for wrapper in &mut self.wrappers {
            wrapper
                .pre_render(&self.env)
                .map_err(|err| provider_unknown(EnvironmentOperation::Render, err))?;
        }

        let mut render_output = self
            .env
            .render()
            .map_err(|err| provider_unknown(EnvironmentOperation::Render, err))?;

        for wrapper in &mut self.wrappers {
            wrapper
                .post_render(&self.env)
                .map_err(|err| provider_unknown(EnvironmentOperation::Render, err))?;
            wrapper
                .wrap_render_output(&self.env, &mut render_output)
                .map_err(|err| provider_unknown(EnvironmentOperation::Render, err))?;
        }

        Ok(render_output)
    }

    /// Wrapper for [`Env::close()`] that applies all [`Wrapper`] instances in sequence.
    pub fn close(&mut self) -> Result<()> {
        for wrapper in &mut self.wrappers {
            wrapper
                .pre_close(&self.env)
                .map_err(|err| provider_unknown(EnvironmentOperation::Close, err))?;
        }

        self.env
            .close()
            .map_err(|err| provider_unknown(EnvironmentOperation::Close, err))?;

        for wrapper in &mut self.wrappers {
            wrapper
                .post_close(&self.env)
                .map_err(|err| provider_unknown(EnvironmentOperation::Close, err))?;
        }

        Ok(())
    }
}

impl<E: Env> Env for WrappedEnv<E> {
    type DType = E::DType;
    type TensorLike = E::TensorLike;
    type ActionDType = E::ActionDType;
    type ActionTensorLike = E::ActionTensorLike;
    type Config = E::Config;
    type ActionSpace = E::ActionSpace;
    type ObservationSpace = E::ObservationSpace;
    type RewardType = E::RewardType;
    type InfoType = E::InfoType;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(cfg: Self::Config) -> Result<Self>
    where
        Self: Sized,
    {
        Ok(Self::new(E::new(cfg)?))
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
    where
        Self: Sized,
    {
        let step = WrappedEnv::step(self, action)?;
        Ok(StepReturn {
            observation: step.observation,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
            info: step.info,
        })
    }

    fn reset(&mut self) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        let reset = WrappedEnv::reset(self)?;
        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        let reset = WrappedEnv::reset_with(self, options)?;
        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn render(&mut self) -> Result<RenderOutput> {
        WrappedEnv::render(self)
    }

    fn render_fps(&self) -> Option<u32> {
        self.env.render_fps()
    }

    fn close(&mut self) -> Result<()> {
        WrappedEnv::close(self)
    }
}
