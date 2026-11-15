//! The scalar wrapper stack: one inner [`Env`] threaded through an ordered list of [`Wrapper`]s.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::{Debug, Formatter, Result as FmtResult};

use super::Wrapper;
use super::lifecycle::{self, StackLifecycle};
use crate::env::{Env, ParameterizedEnv, RenderOutput, ResetOptions, ResetReturn, StepReturn};
use crate::utils::error;
use crate::{
    EnvironmentOperation, GymnasiumError, GymnasiumResult, InfoValue, MutationDisposition, Result,
};

/// Implementation of a wrapped [`Env`] with ordered sequence of [`Wrapper`] instances.
///
/// Stored wrappers must be `Send`; they need not be `Sync`.
pub struct WrappedEnv<E: Env> {
    /// Inner [`Env`] instance.
    env: E,
    /// Ordered collection of [`Wrapper`] instances that are applied in sequence.
    wrappers: Vec<Box<dyn Wrapper<E> + Send>>,
    action_space: E::ActionSpace,
    observation_space: E::ObservationSpace,
    lifecycle: StackLifecycle,
}

impl<E> Debug for WrappedEnv<E>
where
    E: Env + Debug,
    E::ActionSpace: Debug,
    E::ObservationSpace: Debug,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("WrappedEnv")
            .field("env", &self.env)
            .field("wrapper_count", &self.wrappers.len())
            .field("action_space", &self.action_space)
            .field("observation_space", &self.observation_space)
            .field("lifecycle", &self.lifecycle)
            .finish()
    }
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
            lifecycle: StackLifecycle::new(0),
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

    /// Returns the last known provider mutation disposition.
    ///
    /// A failed step/reset/render hook or inner call makes the provider state unknown until a
    /// reset succeeds. A close attempt is terminal and reports [`MutationDisposition::Closed`].
    #[must_use]
    pub const fn disposition(&self) -> MutationDisposition {
        self.lifecycle.disposition()
    }

    fn try_add_wrapper_inner(&mut self, wrapper: impl Wrapper<E> + Send + 'static) -> Result<()> {
        if self.lifecycle.close_started() {
            return Err(GymnasiumError::EnvLifecycleError(
                "add_wrapper called after close".to_string(),
            ));
        }
        if !matches!(self.lifecycle.disposition(), MutationDisposition::Unchanged) {
            return Err(GymnasiumError::EnvLifecycleError(
                "add_wrapper called while wrapped provider state is unknown; call reset first"
                    .to_string(),
            ));
        }
        // Compute both spaces before committing either, so a hook that panics (and is caught by
        // the caller) leaves no half-installed wrapper behind.
        let action_space = wrapper
            .action_space(&self.env, Cow::Borrowed(&self.action_space))
            .into_owned();
        let observation_space = wrapper
            .observation_space(&self.env, Cow::Borrowed(&self.observation_space))
            .into_owned();
        self.action_space = action_space;
        self.observation_space = observation_space;
        self.lifecycle.add_wrapper();
        self.wrappers.push(Box::new(wrapper));
        Ok(())
    }

    /// Fallibly add one wrapper, refusing mutation after close or an unknown provider failure.
    ///
    /// Both space hooks run before anything is committed, so a hook that panics leaves the stack
    /// exactly as it was.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvLifecycleError`] if close has started or a
    /// prior lifecycle operation left the provider state unknown (see
    /// [`Self::disposition`]).
    pub fn try_add_wrapper(&mut self, wrapper: impl Wrapper<E> + Send + 'static) -> Result<()> {
        self.try_add_wrapper_inner(wrapper)
    }

    /// Add a single [`Wrapper`] instance to the end of the sequence of wrappers.
    ///
    /// Space overrides are evaluated once when the wrapper is added. Implementations
    /// must therefore derive them from immutable wrapper configuration, not runtime
    /// state changed by lifecycle hooks.
    ///
    /// # Panics
    ///
    /// Panics if close has started or a prior lifecycle operation left the provider state
    /// unknown. Use [`Self::try_add_wrapper`] when the failure must be handled as a result.
    pub fn add_wrapper(&mut self, wrapper: impl Wrapper<E> + Send + 'static) {
        self.try_add_wrapper(wrapper)
            .expect("WrappedEnv::add_wrapper called on a closed or unknown provider");
    }

    /// Add multiple [`Wrapper`] instances to the end of the sequence of wrappers.
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`Self::add_wrapper`]; use
    /// [`Self::try_add_wrapper`] when the failure must be handled as a result.
    pub fn add_wrappers(&mut self, wrappers: Vec<impl Wrapper<E> + Send + 'static>) {
        for wrapper in wrappers {
            self.add_wrapper(wrapper);
        }
    }

    /// Add a single [`Wrapper`] instance to the end of the sequence of wrappers. Chainable.
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`Self::add_wrapper`]; use
    /// [`Self::try_add_wrapper`] when the failure must be handled as a result.
    #[must_use]
    pub fn with_wrapper(mut self, wrapper: impl Wrapper<E> + Send + 'static) -> Self {
        self.add_wrapper(wrapper);
        self
    }

    /// Add multiple [`Wrapper`] instances to the end of the sequence of wrappers. Chainable.
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`Self::add_wrapper`]; use
    /// [`Self::try_add_wrapper`] when the failure must be handled as a result.
    #[must_use]
    pub fn with_wrappers(mut self, wrappers: Vec<impl Wrapper<E> + Send + 'static>) -> Self {
        self.add_wrappers(wrappers);
        self
    }

    /// Returns the authoritative observation space after applying every wrapper override.
    #[must_use]
    pub fn observation_space(&self) -> &E::ObservationSpace {
        &self.observation_space
    }

    /// Returns the authoritative action space after applying every wrapper override.
    #[must_use]
    pub fn action_space(&self) -> &E::ActionSpace {
        &self.action_space
    }

    /// Wrapper for [`Env::step()`] that applies all [`Wrapper`] instances in sequence.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Step`] with [`MutationDisposition::Closed`] after
    /// close has started, or with the current disposition while the provider state
    /// is unknown. A refusal reporting [`MutationDisposition::Unchanged`] from the
    /// inner [`Env::step`], a [`Wrapper::pre_step`] hook, or a
    /// [`Wrapper::wrap_action`] hook (whose plain errors are classified as
    /// `Unchanged`) is returned as-is and leaves the stack usable. Any other hook
    /// or inner error, including a caught panic (reported as
    /// [`GymnasiumError::ValueError`]), is wrapped with
    /// [`MutationDisposition::ProviderUnknown`] and requires a reset.
    pub fn step(&mut self, action: E::ActionTensorLike) -> Result<StepReturn<E>> {
        let action = self.begin_step(action)?;
        let inner =
            error::catch_provider_call(EnvironmentOperation::Step, || self.env.step(action));
        self.finish_step(inner)
    }

    /// The part of [`Self::step`] before the inner call: the lifecycle check, then every
    /// wrapper's action and pre-step hooks. Returns the action the inner environment receives.
    ///
    /// [`Self::step`] is this, the inner [`Env::step`] under [`error::catch_provider_call`], then
    /// [`Self::finish_step`], all on one thread. A vector whose inner environments are `Send`
    /// may run the inner calls of several stacks on other threads between the two halves, while
    /// every hook stays on the calling thread (`SyncVectorEnv::step_threaded`).
    pub(crate) fn begin_step(
        &mut self,
        action: E::ActionTensorLike,
    ) -> Result<E::ActionTensorLike> {
        self.lifecycle.ensure(EnvironmentOperation::Step)?;
        let mut refused = false;
        match error::catch_provider_call(EnvironmentOperation::Step, || {
            self.wrap_step_action(action, &mut refused)
        }) {
            Ok(action) => Ok(action),
            // An action or pre-step hook refused the step and says nothing changed; the hooks
            // that already ran only validate, so the stack is as healthy as before.
            Err(source) if refused => Err(source),
            Err(source) => self.lifecycle.fail(EnvironmentOperation::Step, source),
        }
    }

    fn wrap_step_action(
        &mut self,
        mut action: E::ActionTensorLike,
        refused: &mut bool,
    ) -> Result<E::ActionTensorLike> {
        // The last-added wrapper faces the caller: its action space is the one published, so the
        // action passes through the wrappers from the outermost inward, as nested Gymnasium
        // wrappers would transform it. Outputs then travel back out from the innermost.
        // An action hook must not change the provider, so its failure refuses the step like the
        // environment's own `Unchanged` refusal, as does a pre-step hook that reports `Unchanged`:
        // the inner step never ran, and the hooks that already ran only validate (see
        // `Wrapper::pre_step`).
        let mut refuse = |error: GymnasiumError| {
            *refused = error::reports_unchanged(&error);
            error
        };
        for wrapper in self.wrappers.iter_mut().rev() {
            wrapper
                .wrap_action(&self.env, &mut action)
                .map_err(|error| refuse(lifecycle::action_hook_error(error)))?;
            wrapper.pre_step(&self.env).map_err(&mut refuse)?;
        }
        Ok(action)
    }

    /// The inner environment, for a vector that runs the inner call of [`Self::step`] between
    /// [`Self::begin_step`] and [`Self::finish_step`].
    pub(crate) const fn inner_mut_for_step(&mut self) -> &mut E {
        &mut self.env
    }

    /// The part of [`Self::step`] after the inner call: `inner` is the inner [`Env::step`]'s
    /// result under [`error::catch_provider_call`]. An inner refusal reporting
    /// [`MutationDisposition::Unchanged`] is returned as-is; otherwise every wrapper's post-step
    /// and output hooks run, innermost first, and any failure requires a reset.
    pub(crate) fn finish_step(&mut self, inner: Result<StepReturn<E>>) -> Result<StepReturn<E>> {
        let result = match inner {
            Ok(step_return) => error::catch_provider_call(EnvironmentOperation::Step, || {
                self.wrap_step_outputs(step_return)
            }),
            // The environment refused the step and says nothing changed; the pre-step hooks only
            // validate, so the stack is as healthy as before.
            Err(source) if error::reports_unchanged(&source) => return Err(source),
            Err(source) => Err(source),
        };
        result.or_else(|source| self.lifecycle.fail(EnvironmentOperation::Step, source))
    }

    fn wrap_step_outputs(&mut self, mut step_return: StepReturn<E>) -> Result<StepReturn<E>> {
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
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Reset`] with [`MutationDisposition::Closed`] after
    /// close has started. A refusal reporting [`MutationDisposition::Unchanged`]
    /// (or [`GymnasiumError::UnsupportedResetOptions`]) raised before the inner
    /// reset completes is returned as-is; any other error from a reset hook or
    /// [`Env::reset`], including a caught panic, is wrapped with
    /// [`MutationDisposition::ProviderUnknown`].
    pub fn reset(&mut self) -> Result<ResetReturn<E>> {
        self.lifecycle.ensure(EnvironmentOperation::Reset)?;
        let mut inner_reset_completed = false;
        match error::catch_provider_call(EnvironmentOperation::Reset, || {
            self.reset_inner(None, &mut inner_reset_completed)
        }) {
            Ok(reset_return) => {
                self.lifecycle.reset_succeeded();
                Ok(reset_return)
            }
            Err(source) => self.lifecycle.fail_reset(source, inner_reset_completed),
        }
    }

    fn reset_inner(
        &mut self,
        options: Option<ResetOptions>,
        inner_reset_completed: &mut bool,
    ) -> Result<ResetReturn<E>> {
        for wrapper in &mut self.wrappers {
            wrapper.pre_reset(&self.env)?;
        }

        let mut reset_return = match options {
            Some(options) => self.env.reset_with(options)?,
            None => self.env.reset()?,
        };
        *inner_reset_completed = true;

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
    ///
    /// # Errors
    ///
    /// Same as [`Self::reset`], with errors from [`Env::reset_with`] in place of
    /// [`Env::reset`].
    pub fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<E>> {
        self.lifecycle.ensure(EnvironmentOperation::Reset)?;
        let mut inner_reset_completed = false;
        match error::catch_provider_call(EnvironmentOperation::Reset, || {
            self.reset_inner(Some(options), &mut inner_reset_completed)
        }) {
            Ok(reset_return) => {
                self.lifecycle.reset_succeeded();
                Ok(reset_return)
            }
            Err(source) => self.lifecycle.fail_reset(source, inner_reset_completed),
        }
    }

    /// Wrapper for [`Env::render()`] that applies all [`Wrapper`] instances in sequence.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Render`] with [`MutationDisposition::Closed`] after
    /// close has started, or with the current disposition while the provider state
    /// is unknown. Any error from a render hook or [`Env::render`], including a
    /// caught panic, is wrapped with [`MutationDisposition::ProviderUnknown`].
    pub fn render(&mut self) -> Result<RenderOutput> {
        self.lifecycle.ensure(EnvironmentOperation::Render)?;
        match error::catch_provider_call(EnvironmentOperation::Render, || self.render_inner()) {
            Ok(render_output) => Ok(render_output),
            Err(source) => self.lifecycle.fail(EnvironmentOperation::Render, source),
        }
    }

    fn render_inner(&mut self) -> Result<RenderOutput> {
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
    ///
    /// # Errors
    ///
    /// The first call attempts every `pre_close` hook, [`Env::close`], and every
    /// `post_close` hook even after a failure. One failing stage is reported as
    /// [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Close`] with
    /// [`MutationDisposition::ProviderUnknown`] and a
    /// [`GymnasiumError::DependencyError`] source naming the stage; several are
    /// reported as [`GymnasiumError::PrimaryAndCleanupError`]. Closing again
    /// returns `Ok(())` after a clean close and an
    /// [`GymnasiumError::EnvironmentOperationError`] with
    /// [`MutationDisposition::Closed`] after a failed one.
    pub fn close(&mut self) -> Result<()> {
        // Every push registers its close stages, so no wrapper can be skipped below.
        debug_assert_eq!(
            self.wrappers.len(),
            self.lifecycle.wrapper_count(),
            "internal wrapper lifecycle bookkeeping lost a registered wrapper"
        );
        let mut stack = (&mut self.wrappers, &mut self.env);
        self.lifecycle.run_close(
            &mut stack,
            |(wrappers, env), wrapper_index| wrappers[wrapper_index].pre_close(env),
            |(_, env)| env.close(),
            |(wrappers, env), wrapper_index| wrappers[wrapper_index].post_close(env),
        )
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
        let step = Self::step(self, action)?;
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
        let reset = Self::reset(self)?;
        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        let reset = Self::reset_with(self, options)?;
        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> Result<()> {
        self.lifecycle.ensure(EnvironmentOperation::Reset)?;
        self.env.preflight_reset_with(options)
    }

    fn render(&mut self) -> Result<RenderOutput> {
        Self::render(self)
    }

    fn render_fps(&self) -> Option<u32> {
        self.env.render_fps()
    }

    fn close(&mut self) -> Result<()> {
        Self::close(self)
    }
}

impl<E: Env + ParameterizedEnv> WrappedEnv<E> {
    /// Install `params` under the wrapper lifecycle.
    ///
    /// A write is refused after close. While the provider state is unknown it is still accepted,
    /// like a reset: a write only stages the parameters the recovering reset will use, and
    /// [`crate::VectorDomainRandomization`] installs a level before the worker reset that
    /// recovers it. A candidate the environment refuses to validate reports
    /// [`MutationDisposition::Unchanged`]; a failure while installing a validated candidate leaves
    /// the provider state unknown until a reset succeeds.
    fn set_params_checked(&mut self, params: impl FnOnce(&E) -> Result<E::Params>) -> Result<()> {
        self.lifecycle
            .ensure_not_closed(EnvironmentOperation::SetParams)?;
        let params =
            error::catch_provider_call(EnvironmentOperation::SetParams, || params(&self.env))
                .and_then(|params| {
                    error::catch_provider_call(EnvironmentOperation::SetParams, || {
                        self.env.validate_params(&params)
                    })
                    .map(|()| params)
                })
                .map_err(|source| {
                    if error::reports_unchanged(&source) {
                        source
                    } else {
                        error::environment_operation_error(
                            EnvironmentOperation::SetParams,
                            MutationDisposition::Unchanged,
                            source,
                        )
                    }
                })?;
        match error::catch_provider_call(EnvironmentOperation::SetParams, || {
            self.env.set_params(params)
        }) {
            Ok(()) => Ok(()),
            Err(source) if error::reports_unchanged(&source) => Err(source),
            Err(source) => self.lifecycle.fail(EnvironmentOperation::SetParams, source),
        }
    }
}

/// Parameters pass through a wrapper stack.
///
/// A wrapper changes what an environment's transitions look like, not which environment it is, so
/// a randomizer or a level driver holding a wrapped environment reaches the same parameters it
/// would reach unwrapped. Wrappers that need to observe parameter changes do so by reading them,
/// not by intercepting the write. Writes still follow the wrapper lifecycle: they are refused
/// after close (and accepted while the provider state is unknown, to stage the recovering
/// reset), and a refused candidate reports [`MutationDisposition::Unchanged`].
impl<E: Env + ParameterizedEnv> ParameterizedEnv for WrappedEnv<E> {
    type Params = E::Params;

    fn params(&self) -> &Self::Params {
        self.env.params()
    }

    fn validate_params(&self, params: &Self::Params) -> Result<()> {
        self.env.validate_params(params)
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> Result<()> {
        self.env.validate_reset_candidate(params, initial_state)
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.set_params_checked(|_| Ok(params))
    }

    fn set_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> Result<()> {
        use crate::ParamWritePolicy;

        use crate::EnvParams as _;

        self.set_params_checked(|env| {
            let mut params = env.params().clone();
            params.apply_map(map, ParamWritePolicy::DynamicOnly)?;
            Ok(params)
        })
    }

    fn set_params_text(&mut self, text: &str) -> Result<()> {
        use crate::EnvParams as _;

        self.set_params_checked(|env| {
            let mut params = env.params().clone();
            params.apply_text(text, true)?;
            Ok(params)
        })
    }
}

#[cfg(all(test, feature = "ndarray"))]
mod tests {
    use super::*;
    use crate::space::{BoxBounds, BoxSpace};
    use crate::{EnvConfig, Space};

    type Tensor = ndarray::Array<f32, ndarray::IxDyn>;

    #[derive(Clone)]
    struct Config;
    impl EnvConfig for Config {}

    struct TestEnv {
        action_space: BoxSpace<f32>,
        observation_space: BoxSpace<f32>,
    }

    impl Env for TestEnv {
        type DType = f32;
        type TensorLike = Tensor;
        type ActionDType = f32;
        type ActionTensorLike = Tensor;
        type Config = Config;
        type ActionSpace = BoxSpace<f32>;
        type ObservationSpace = BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = ();

        fn action_space(&self) -> &Self::ActionSpace {
            &self.action_space
        }
        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.observation_space
        }
        fn new(_: Config) -> Result<Self> {
            Ok(Self {
                action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
                observation_space: BoxSpace::new_identical_bounds(vec![1], -10.0, 10.0)?,
            })
        }
        fn step(&mut self, action: Tensor) -> Result<StepReturn<Self>> {
            Ok(StepReturn {
                observation: action,
                reward: 0.0,
                terminated: false,
                truncated: false,
                info: (),
            })
        }
        fn reset(&mut self) -> Result<ResetReturn<Self>> {
            Ok(ResetReturn {
                observation: Tensor::zeros(ndarray::IxDyn(&[1])),
                info: (),
            })
        }
    }

    /// Shrinks the action space, then panics while publishing its observation space.
    struct PanickingObservationSpaceWrapper;

    impl Wrapper<TestEnv> for PanickingObservationSpaceWrapper {
        fn action_space<'env>(
            &self,
            _env: &'env TestEnv,
            _space: Cow<'env, BoxSpace<f32>>,
        ) -> Cow<'env, BoxSpace<f32>> {
            Cow::Owned(
                BoxSpace::new_identical_bounds(vec![1], -0.5, 0.5)
                    .expect("valid panicking-wrapper action bounds"),
            )
        }

        fn observation_space<'env>(
            &self,
            _env: &'env TestEnv,
            _space: Cow<'env, BoxSpace<f32>>,
        ) -> Cow<'env, BoxSpace<f32>> {
            panic!("injected observation-space panic");
        }
    }

    /// Shrinks both spaces without failing.
    struct ShrinkingWrapper;

    impl Wrapper<TestEnv> for ShrinkingWrapper {
        fn action_space<'env>(
            &self,
            _env: &'env TestEnv,
            _space: Cow<'env, BoxSpace<f32>>,
        ) -> Cow<'env, BoxSpace<f32>> {
            Cow::Owned(
                BoxSpace::new_identical_bounds(vec![1], -0.25, 0.25)
                    .expect("valid shrinking-wrapper action bounds"),
            )
        }

        fn observation_space<'env>(
            &self,
            _env: &'env TestEnv,
            _space: Cow<'env, BoxSpace<f32>>,
        ) -> Cow<'env, BoxSpace<f32>> {
            Cow::Owned(
                BoxSpace::new_identical_bounds(vec![1], -2.0, 2.0)
                    .expect("valid shrinking-wrapper observation bounds"),
            )
        }
    }

    fn bounds(space: &BoxSpace<f32>) -> (f32, f32) {
        match space.bounds() {
            BoxBounds::Identical(bounds) => *bounds,
            BoxBounds::Independent(_) => panic!("expected identical bounds"),
        }
    }

    #[test]
    fn panicking_observation_space_hook_installs_nothing() {
        use std::panic::{self, AssertUnwindSafe};
        let mut env = WrappedEnv::new(TestEnv::new(Config).expect("valid test environment config"));
        let caught = panic::catch_unwind(AssertUnwindSafe(|| {
            env.try_add_wrapper(PanickingObservationSpaceWrapper)
        }));
        assert!(caught.is_err(), "the observation-space hook must panic");

        // Neither space, the wrapper list, nor the registered close stages moved.
        assert_eq!(bounds(env.action_space()), (-1.0, 1.0));
        assert_eq!(bounds(env.observation_space()), (-10.0, 10.0));
        assert_eq!(env.wrappers.len(), 0);
        assert_eq!(env.lifecycle.wrapper_count(), 0);
        assert_eq!(env.disposition(), MutationDisposition::Unchanged);

        // The stack stays usable: a later wrapper installs both of its spaces and runs.
        env.try_add_wrapper(ShrinkingWrapper)
            .expect("shrinking wrapper installs successfully");
        assert_eq!(bounds(env.action_space()), (-0.25, 0.25));
        assert_eq!(bounds(env.observation_space()), (-2.0, 2.0));
        assert_eq!(env.wrappers.len(), 1);
        assert_eq!(env.lifecycle.wrapper_count(), 1);
        let reset = env
            .reset()
            .expect("reset succeeds after wrapper installation")
            .observation;
        assert!(env.observation_space().contains(&reset));
        env.step(Tensor::zeros(ndarray::IxDyn(&[1])))
            .expect("step succeeds after reset");
        env.close().expect("close succeeds");
    }
}
