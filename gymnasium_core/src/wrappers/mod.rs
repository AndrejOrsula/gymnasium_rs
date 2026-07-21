use std::borrow::Cow;

use crate::{
    env::{Env, RenderOutput, ResetOptions, ResetReturn, StepReturn},
    Result,
};

pub mod clipping;
pub mod normalize;
pub mod normalize_reward;
pub mod record_episode_statistics;
pub mod time_limit;
pub mod vector;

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
    /// implementors are unaffected, and non-overriding wrappers elsewhere in the stack do not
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
    /// implementors are unaffected, and non-overriding wrappers elsewhere in the stack do not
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
    fn wrap_render_output(
        &self,
        _env: &E,
        _render_output: &mut Box<dyn RenderOutput>,
    ) -> Result<()> {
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
    pub env: E,
    /// Ordered collection of [`Wrapper`] instances that are applied in sequence.
    pub wrappers: Vec<Box<dyn Wrapper<E>>>,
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
        Self {
            env,
            wrappers: Vec::new(),
        }
    }

    /// Add a single [`Wrapper`] instance to the end of the sequence of wrappers.
    pub fn add_wrapper(&mut self, wrapper: impl Wrapper<E> + 'static) {
        self.wrappers.push(Box::new(wrapper));
    }

    /// Add multiple [`Wrapper`] instances to the end of the sequence of wrappers.
    pub fn add_wrappers(&mut self, wrappers: Vec<impl Wrapper<E> + 'static>) {
        self.wrappers.extend(
            wrappers
                .into_iter()
                .map(|wrapper| Box::new(wrapper) as Box<dyn Wrapper<E>>),
        );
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

    /// Wrapper for [`Env::observation_space()`] that folds [`Wrapper::observation_space()`] over
    /// all [`Wrapper`] instances in sequence, threading the accumulated space through each
    /// wrapper in turn, starting from the inner env's actual space. A wrapper stack made entirely
    /// of default (no-op) implementors reports the inner env's own space, unchanged; an earlier
    /// wrapper's override survives later non-overriding wrappers since the default no-op passes
    /// the accumulated space through rather than re-deriving it from the raw inner env.
    pub fn observation_space(&self) -> Cow<'_, E::ObservationSpace>
    where
        E::ObservationSpace: Clone,
    {
        self.wrappers.iter().fold(
            Cow::Borrowed(self.env.observation_space()),
            |space, wrapper| wrapper.observation_space(&self.env, space),
        )
    }

    /// Wrapper for [`Env::action_space()`] that folds [`Wrapper::action_space()`] over all
    /// [`Wrapper`] instances in sequence, threading the accumulated space through each wrapper in
    /// turn, starting from the inner env's actual space. A wrapper stack made entirely of default
    /// (no-op) implementors reports the inner env's own space, unchanged; an earlier wrapper's
    /// override survives later non-overriding wrappers since the default no-op passes the
    /// accumulated space through rather than re-deriving it from the raw inner env.
    pub fn action_space(&self) -> Cow<'_, E::ActionSpace>
    where
        E::ActionSpace: Clone,
    {
        self.wrappers
            .iter()
            .fold(Cow::Borrowed(self.env.action_space()), |space, wrapper| {
                wrapper.action_space(&self.env, space)
            })
    }

    /// Wrapper for [`Env::step()`] that applies all [`Wrapper`] instances in sequence.
    pub fn step(&mut self, mut action: E::ActionTensorLike) -> Result<StepReturn<E>> {
        for wrapper in &mut self.wrappers {
            wrapper.wrap_action(&self.env, &mut action)?;
            wrapper.pre_step(&self.env)?;
        }

        let mut step_return = self.env.step(action)?;

        for wrapper in &mut self.wrappers {
            wrapper.post_step(&self.env)?;
            wrapper.wrap_step_return(&self.env, &mut step_return)?;
            wrapper.wrap_observation(&self.env, &mut step_return.observation)?;
            wrapper.wrap_reward(&self.env, &mut step_return.reward)?;
            wrapper.wrap_info(&self.env, &mut step_return.info)?;
        }

        Ok(step_return)
    }

    /// Wrapper for [`Env::reset()`] that applies all [`Wrapper`] instances in sequence.
    pub fn reset(&mut self) -> Result<ResetReturn<E>> {
        for wrapper in &mut self.wrappers {
            wrapper.pre_reset(&self.env)?;
        }

        let mut reset_return = self.env.reset()?;

        for wrapper in &mut self.wrappers {
            wrapper.post_reset(&self.env)?;
            wrapper.wrap_reset_return(&self.env, &mut reset_return)?;
            wrapper.wrap_observation(&self.env, &mut reset_return.observation)?;
            wrapper.wrap_info(&self.env, &mut reset_return.info)?;
        }

        Ok(reset_return)
    }

    /// Wrapper for [`Env::reset_with()`] that applies all [`Wrapper`] instances in sequence,
    /// forwarding `options` to the inner [`Env`] instead of dropping them.
    pub fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<E>> {
        for wrapper in &mut self.wrappers {
            wrapper.pre_reset(&self.env)?;
        }

        let mut reset_return = self.env.reset_with(options)?;

        for wrapper in &mut self.wrappers {
            wrapper.post_reset(&self.env)?;
            wrapper.wrap_reset_return(&self.env, &mut reset_return)?;
            wrapper.wrap_observation(&self.env, &mut reset_return.observation)?;
            wrapper.wrap_info(&self.env, &mut reset_return.info)?;
        }

        Ok(reset_return)
    }

    /// Wrapper for [`Env::render()`] that applies all [`Wrapper`] instances in sequence.
    pub fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        for wrapper in &mut self.wrappers {
            wrapper.pre_render(&self.env)?;
        }

        let mut render_output = self.env.render()?;

        for wrapper in &mut self.wrappers {
            wrapper.post_render(&self.env)?;
            wrapper.wrap_render_output(&self.env, &mut render_output)?;
        }

        Ok(render_output)
    }

    /// Wrapper for [`Env::close()`] that applies all [`Wrapper`] instances in sequence.
    pub fn close(&mut self) -> Result<()> {
        for wrapper in &mut self.wrappers {
            wrapper.pre_close(&self.env)?;
        }

        self.env.close()?;

        for wrapper in &mut self.wrappers {
            wrapper.post_close(&self.env)?;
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

    // `Env::{action,observation}_space()` must return a plain reference, so unlike `step()`/
    // `reset()`/`render()`/`close()` below they cannot delegate to the `Cow`-folding inherent
    // methods of the same name (a `Cow::Owned` produced by an overriding wrapper has nothing in
    // `&self` to borrow from). These keep delegating straight to the inner env; call the inherent
    // `WrappedEnv::action_space()`/`observation_space()` methods to see wrapper overrides.
    fn action_space(&self) -> &Self::ActionSpace {
        self.env.action_space()
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        self.env.observation_space()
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

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        WrappedEnv::render(self)
    }

    fn render_fps(&self) -> Option<u32> {
        self.env.render_fps()
    }

    fn close(&mut self) -> Result<()> {
        WrappedEnv::close(self)
    }
}
