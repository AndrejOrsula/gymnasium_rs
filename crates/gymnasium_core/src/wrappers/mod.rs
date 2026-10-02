use std::borrow::Cow;

use crate::{
    EnvironmentOperation, GymnasiumError, MutationDisposition, Result,
    env::{Env, RenderOutput, ResetOptions, ResetReturn, StepReturn},
    utils::error::{catch_provider_call, reports_unchanged},
};

fn provider_unknown(operation: EnvironmentOperation, source: GymnasiumError) -> GymnasiumError {
    environment_operation_error(operation, MutationDisposition::ProviderUnknown, source)
}

fn environment_operation_error(
    operation: EnvironmentOperation,
    disposition: MutationDisposition,
    source: GymnasiumError,
) -> GymnasiumError {
    GymnasiumError::EnvironmentOperationError {
        operation,
        disposition,
        source: Box::new(source),
    }
}

/// Tracks the independent stages of a wrapper close operation.
///
/// The stage flags are set before provider or wrapper code runs. This makes a close operation
/// terminal even when a stage reports an error (or unwinds before later stages can run).
pub(super) struct CloseState {
    started: bool,
    pre_attempted: Vec<bool>,
    inner_attempted: bool,
    post_attempted: Vec<bool>,
    failed: bool,
}

impl CloseState {
    pub(super) fn new(wrapper_count: usize) -> Self {
        Self {
            started: false,
            pre_attempted: vec![false; wrapper_count],
            inner_attempted: false,
            post_attempted: vec![false; wrapper_count],
            failed: false,
        }
    }

    pub(super) fn add_wrapper(&mut self) {
        self.pre_attempted.push(false);
        self.post_attempted.push(false);
    }
}

/// Return close failures in deterministic stage order, preserving the existing provider-unknown
/// close error for one failure and pairing the first failure with a labelled aggregate for later
/// failures.
pub(super) fn finish_close(failures: Vec<(String, GymnasiumError)>) -> Result<()> {
    let mut failures = failures.into_iter();
    let Some((first_stage, first_source)) = failures.next() else {
        return Ok(());
    };
    let primary = provider_unknown(
        EnvironmentOperation::Close,
        GymnasiumError::DependencyError(format!("{first_stage}: {first_source}")),
    );
    let additional = failures
        .map(|(stage, source)| format!("{stage}: {source}"))
        .collect::<Vec<_>>();
    if additional.is_empty() {
        Err(primary)
    } else {
        let cleanup = provider_unknown(
            EnvironmentOperation::Close,
            GymnasiumError::DependencyError(additional.join("; ")),
        );
        Err(GymnasiumError::PrimaryAndCleanupError {
            primary: Box::new(primary),
            cleanup: Box::new(cleanup),
        })
    }
}

pub(super) fn close_already_attempted() -> GymnasiumError {
    GymnasiumError::EnvironmentOperationError {
        operation: EnvironmentOperation::Close,
        disposition: MutationDisposition::Closed,
        source: Box::new(GymnasiumError::EnvLifecycleError(
            "close was already attempted and is terminal".to_string(),
        )),
    }
}

pub mod action_repeat;
pub mod clipping;
pub mod domain_randomization;
pub mod normalize;
pub mod normalize_reward;
pub mod param_sampler;
pub mod record_episode_statistics;
mod stats;
pub mod time_limit;
pub mod vector;
pub mod vector_domain_randomization;
pub mod vector_normalize;
pub mod vector_normalize_reward;
pub mod vector_record_episode_statistics;

/// Abstraction for wrapping [`Env`] instances with additional functionality.
pub trait Wrapper<E: Env> {
    /// In-place modification of the input [`Env::ActionSpace`] used by [`Env::step()`].
    /// This wrapper is applied before [`Wrapper::pre_step()`]. Actions pass through the wrapper
    /// sequence in reverse, from the last-added wrapper (whose action space is published) to the
    /// first, which hands the action to the environment.
    fn wrap_action(&self, _env: &E, _action: &mut E::ActionTensorLike) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`Env::step()`], made in the same reverse order as
    /// [`Wrapper::wrap_action()`].
    ///
    /// If the environment then refuses the step and reports
    /// [`MutationDisposition::Unchanged`], the refusal is
    /// returned as-is and the wrapped environment stays usable, so this hook must not commit state
    /// that assumes the step happened; the same holds for the reset hook.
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
    close_state: CloseState,
    disposition: MutationDisposition,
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
            close_state: CloseState::new(0),
            disposition: MutationDisposition::Unchanged,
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
        self.disposition
    }

    fn ensure_operation_allowed(&self, operation: EnvironmentOperation) -> Result<()> {
        if self.close_state.started {
            return Err(environment_operation_error(
                operation,
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError(format!("{operation} called after close")),
            ));
        }
        if !matches!(self.disposition, MutationDisposition::Unchanged)
            && !matches!(operation, EnvironmentOperation::Reset)
        {
            return Err(environment_operation_error(
                operation,
                self.disposition,
                GymnasiumError::EnvLifecycleError(format!(
                    "{operation} called while wrapped provider state is unknown; call reset first"
                )),
            ));
        }
        Ok(())
    }

    fn fail_operation<T>(
        &mut self,
        operation: EnvironmentOperation,
        source: GymnasiumError,
    ) -> Result<T> {
        self.disposition = MutationDisposition::ProviderUnknown;
        Err(provider_unknown(operation, source))
    }

    fn try_add_wrapper_inner(&mut self, wrapper: impl Wrapper<E> + 'static) -> Result<()> {
        if self.close_state.started {
            return Err(GymnasiumError::EnvLifecycleError(
                "add_wrapper called after close".to_string(),
            ));
        }
        if !matches!(self.disposition, MutationDisposition::Unchanged) {
            return Err(GymnasiumError::EnvLifecycleError(
                "add_wrapper called while wrapped provider state is unknown; call reset first"
                    .to_string(),
            ));
        }
        self.action_space = wrapper
            .action_space(&self.env, Cow::Borrowed(&self.action_space))
            .into_owned();
        self.observation_space = wrapper
            .observation_space(&self.env, Cow::Borrowed(&self.observation_space))
            .into_owned();
        self.close_state.add_wrapper();
        self.wrappers.push(Box::new(wrapper));
        Ok(())
    }

    /// Fallibly add one wrapper, refusing mutation after close or an unknown provider failure.
    pub fn try_add_wrapper(&mut self, wrapper: impl Wrapper<E> + 'static) -> Result<()> {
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
    pub fn add_wrapper(&mut self, wrapper: impl Wrapper<E> + 'static) {
        self.try_add_wrapper(wrapper)
            .expect("WrappedEnv::add_wrapper called on a closed or unknown provider");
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
    pub fn step(&mut self, action: E::ActionTensorLike) -> Result<StepReturn<E>> {
        self.ensure_operation_allowed(EnvironmentOperation::Step)?;
        let mut inner_refused = false;
        match catch_provider_call(EnvironmentOperation::Step, || {
            self.step_inner(action, &mut inner_refused)
        }) {
            Ok(step_return) => Ok(step_return),
            // The environment refused the step and says nothing changed; the pre-step hooks only
            // validate, so the stack is as healthy as before.
            Err(source) if inner_refused => Err(source),
            Err(source) => self.fail_operation(EnvironmentOperation::Step, source),
        }
    }

    fn step_inner(
        &mut self,
        mut action: E::ActionTensorLike,
        inner_refused: &mut bool,
    ) -> Result<StepReturn<E>> {
        // The last-added wrapper faces the caller: its action space is the one published, so the
        // action passes through the wrappers from the outermost inward, as nested Gymnasium
        // wrappers would transform it. Outputs then travel back out from the innermost.
        for wrapper in self.wrappers.iter_mut().rev() {
            wrapper.wrap_action(&self.env, &mut action)?;
            wrapper.pre_step(&self.env)?;
        }

        let mut step_return = self.env.step(action).inspect_err(|error| {
            *inner_refused = reports_unchanged(error);
        })?;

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
        self.ensure_operation_allowed(EnvironmentOperation::Reset)?;
        let mut inner_reset_completed = false;
        match catch_provider_call(EnvironmentOperation::Reset, || {
            self.reset_inner(None, &mut inner_reset_completed)
        }) {
            Ok(reset_return) => {
                self.disposition = MutationDisposition::Unchanged;
                Ok(reset_return)
            }
            Err(source) => self.fail_reset(source, inner_reset_completed),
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

    fn fail_reset<T>(&mut self, source: GymnasiumError, inner_reset_completed: bool) -> Result<T> {
        // A post-reset hook can return the same error variant as option admission. The provider
        // has already reset at that point, so an unpublished result cannot preserve old health.
        if !inner_reset_completed && reports_unchanged(&source) {
            return Err(source);
        }
        self.fail_operation(EnvironmentOperation::Reset, source)
    }

    /// Wrapper for [`Env::reset_with()`] that applies all [`Wrapper`] instances in sequence,
    /// forwarding `options` to the inner [`Env`] instead of dropping them.
    pub fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<E>> {
        self.ensure_operation_allowed(EnvironmentOperation::Reset)?;
        let mut inner_reset_completed = false;
        match catch_provider_call(EnvironmentOperation::Reset, || {
            self.reset_inner(Some(options), &mut inner_reset_completed)
        }) {
            Ok(reset_return) => {
                self.disposition = MutationDisposition::Unchanged;
                Ok(reset_return)
            }
            Err(source) => self.fail_reset(source, inner_reset_completed),
        }
    }

    /// Wrapper for [`Env::render()`] that applies all [`Wrapper`] instances in sequence.
    pub fn render(&mut self) -> Result<RenderOutput> {
        self.ensure_operation_allowed(EnvironmentOperation::Render)?;
        match catch_provider_call(EnvironmentOperation::Render, || self.render_inner()) {
            Ok(render_output) => Ok(render_output),
            Err(source) => self.fail_operation(EnvironmentOperation::Render, source),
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
    pub fn close(&mut self) -> Result<()> {
        if self.close_state.started {
            return if self.close_state.failed {
                Err(close_already_attempted())
            } else {
                Ok(())
            };
        }
        self.close_state.started = true;
        // A panic in any stage leaves close terminal and unsuccessful. A normal completion below
        // clears this pessimistic value after every stage has been attempted.
        self.close_state.failed = true;
        self.disposition = MutationDisposition::Closed;

        let mut failures = Vec::new();
        for (wrapper_index, wrapper) in self.wrappers.iter_mut().enumerate() {
            self.close_state.pre_attempted[wrapper_index] = true;
            if let Err(source) =
                catch_provider_call(EnvironmentOperation::Close, || wrapper.pre_close(&self.env))
            {
                failures.push((format!("pre_close[{wrapper_index}]"), source));
            }
        }

        self.close_state.inner_attempted = true;
        if let Err(source) = catch_provider_call(EnvironmentOperation::Close, || self.env.close()) {
            failures.push(("inner_close".to_string(), source));
        }

        for (wrapper_index, wrapper) in self.wrappers.iter_mut().enumerate() {
            self.close_state.post_attempted[wrapper_index] = true;
            if let Err(source) = catch_provider_call(EnvironmentOperation::Close, || {
                wrapper.post_close(&self.env)
            }) {
                failures.push((format!("post_close[{wrapper_index}]"), source));
            }
        }

        if failures.is_empty() {
            self.close_state.failed = false;
            Ok(())
        } else {
            finish_close(failures)
        }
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

    fn preflight_reset_with(&self, options: &ResetOptions) -> Result<()> {
        self.ensure_operation_allowed(EnvironmentOperation::Reset)?;
        self.env.preflight_reset_with(options)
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

impl<E: Env + crate::ParameterizedEnv> WrappedEnv<E> {
    /// Install `params` under the wrapper lifecycle.
    ///
    /// A write is refused after close. While the provider state is unknown it is still accepted,
    /// like a reset: a write only stages the parameters the recovering reset will use, and
    /// [`crate::VectorDomainRandomization`] installs a level before the worker reset that
    /// recovers it. A candidate the environment refuses to validate reports
    /// [`MutationDisposition::Unchanged`]; a failure while installing a validated candidate leaves
    /// the provider state unknown until a reset succeeds.
    fn set_params_checked(&mut self, params: impl FnOnce(&E) -> Result<E::Params>) -> Result<()> {
        if self.close_state.started {
            return Err(environment_operation_error(
                EnvironmentOperation::SetParams,
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError(format!(
                    "{} called after close",
                    EnvironmentOperation::SetParams
                )),
            ));
        }
        let params = catch_provider_call(EnvironmentOperation::SetParams, || params(&self.env))
            .and_then(|params| {
                catch_provider_call(EnvironmentOperation::SetParams, || {
                    self.env.validate_params(&params)
                })
                .map(|()| params)
            })
            .map_err(|source| {
                if reports_unchanged(&source) {
                    source
                } else {
                    environment_operation_error(
                        EnvironmentOperation::SetParams,
                        MutationDisposition::Unchanged,
                        source,
                    )
                }
            })?;
        match catch_provider_call(EnvironmentOperation::SetParams, || {
            self.env.set_params(params)
        }) {
            Ok(()) => Ok(()),
            Err(source) if reports_unchanged(&source) => Err(source),
            Err(source) => self.fail_operation(EnvironmentOperation::SetParams, source),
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
impl<E: Env + crate::ParameterizedEnv> crate::ParameterizedEnv for WrappedEnv<E> {
    type Params = E::Params;

    fn params(&self) -> &Self::Params {
        self.env.params()
    }

    fn validate_params(&self, params: &Self::Params) -> crate::Result<()> {
        self.env.validate_params(params)
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> crate::Result<()> {
        self.env.validate_reset_candidate(params, initial_state)
    }

    fn set_params(&mut self, params: Self::Params) -> crate::utils::result::GymnasiumResult<()> {
        self.set_params_checked(|_| Ok(params))
    }

    fn set_params_map(
        &mut self,
        map: &std::collections::BTreeMap<String, crate::InfoValue>,
    ) -> Result<()> {
        use crate::EnvParams as _;

        self.set_params_checked(|env| {
            let mut params = env.params().clone();
            params.apply_map(map, true)?;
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
