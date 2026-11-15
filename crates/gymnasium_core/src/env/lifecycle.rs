use super::{Env, RenderOutput, ResetOptions, ResetReturn, StepReturn};
use crate::utils::error;
use crate::{EnvironmentOperation, GymnasiumError, MutationDisposition, ParameterizedEnv, Result};

/// Public lifecycle state tracked by [`CheckedEnv`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EnvLifecycleState {
    /// The environment has been constructed or an episode ended and [`Env::reset`] must be called
    /// before the next [`Env::step`].
    NeedsReset,
    /// The environment has been reset and may accept [`Env::step`] calls.
    Ready,
    /// The last [`Env::step`] returned `terminated` or `truncated`; reset is required.
    EpisodeDone {
        /// Whether the ending step terminated the episode.
        terminated: bool,
        /// Whether the ending step truncated the episode.
        truncated: bool,
    },
    /// The environment has been closed and lifecycle methods must not be used again.
    Closed,
}

impl EnvLifecycleState {
    /// Reports whether a reset is required before another step.
    #[must_use]
    pub const fn needs_reset(self) -> bool {
        matches!(self, Self::NeedsReset | Self::EpisodeDone { .. })
    }

    /// Reports whether the environment has reached its terminal closed state.
    #[must_use]
    pub const fn is_closed(self) -> bool {
        matches!(self, Self::Closed)
    }
}

/// Environment wrapper that enforces Gymnasium-compatible reset/step/close ordering.
#[derive(Debug)]
pub struct CheckedEnv<E: Env> {
    env: E,
    state: EnvLifecycleState,
    /// Last known mutation health. A non-unchanged value blocks ordinary use until a successful
    /// reset completes. `Closed` is the owner's terminal disposition after close is attempted,
    /// including a failed attempt; that first failed call reports `ProviderUnknown` once for the
    /// underlying provider outcome, while later calls report `Closed`.
    disposition: MutationDisposition,
    close_attempted: bool,
    close_failed: bool,
}

impl<E: Env> CheckedEnv<E> {
    /// Wrap an environment and require an explicit reset before the first step.
    #[must_use]
    pub const fn new(env: E) -> Self {
        Self {
            env,
            state: EnvLifecycleState::NeedsReset,
            disposition: MutationDisposition::Unchanged,
            close_attempted: false,
            close_failed: false,
        }
    }

    /// Returns the lifecycle state currently enforced by this wrapper.
    #[must_use]
    pub const fn state(&self) -> EnvLifecycleState {
        self.state
    }

    /// Returns the last known mutation disposition of this checked environment.
    ///
    /// After close, ordinary `step`, `reset`, and `render` calls retain their raw lifecycle
    /// preflight errors; this value reports the terminal `Closed` disposition. The fallible
    /// [`Self::try_inner_mut`] accessor reports a typed `Closed` operation error instead.
    #[must_use]
    pub const fn disposition(&self) -> MutationDisposition {
        self.disposition
    }

    /// Borrows the wrapped environment without changing lifecycle tracking.
    #[must_use]
    pub const fn inner(&self) -> &E {
        &self.env
    }

    /// Borrows the inner environment mutably and invalidates this owner's lifecycle knowledge.
    /// Call [`Env::reset`] through this wrapper before normal use after the borrow.
    ///
    /// # Panics
    ///
    /// Panics with `CheckedEnv::inner_mut called after close; use try_inner_mut` after this
    /// wrapper has attempted close. Use [`Self::try_inner_mut`] when the terminal case must be
    /// handled without a panic.
    #[must_use]
    pub fn inner_mut(&mut self) -> &mut E {
        assert!(
            !self.close_attempted,
            "CheckedEnv::inner_mut called after close; use try_inner_mut"
        );
        self.invalidate_inner_mut();
        &mut self.env
    }

    /// Fallibly borrows the inner environment mutably.
    ///
    /// Before close, the escape invalidates this owner's lifecycle knowledge and requires a
    /// successful reset before normal use. After close has been attempted, it returns an
    /// [`EnvironmentOperationError`](GymnasiumError::EnvironmentOperationError) with
    /// [`MutationDisposition::Closed`] without touching the provider.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] with
    /// [`MutationDisposition::Closed`] once close has been attempted.
    pub fn try_inner_mut(&mut self) -> Result<&mut E> {
        if self.close_attempted {
            return Err(error::environment_operation_error(
                EnvironmentOperation::InnerMut,
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError(
                    "inner_mut called after close; use the closed owner".to_string(),
                ),
            ));
        }

        self.invalidate_inner_mut();
        Ok(&mut self.env)
    }

    /// Consumes this checked owner and returns the inner provider, ending lifecycle enforcement.
    /// The returned provider is no longer guarded by this wrapper's state or disposition.
    #[must_use]
    pub fn into_inner(self) -> E {
        self.env
    }

    fn ensure_not_closed(&self, operation: &str) -> Result<()> {
        if self.close_attempted {
            Err(GymnasiumError::EnvLifecycleError(format!(
                "{operation} called after close"
            )))
        } else {
            Ok(())
        }
    }

    fn ensure_can_step(&self) -> Result<()> {
        if self.close_attempted {
            return Err(GymnasiumError::EnvLifecycleError(
                "step called after close".to_string(),
            ));
        }
        if !matches!(self.disposition, MutationDisposition::Unchanged) {
            return Err(error::environment_operation_error(
                EnvironmentOperation::Step,
                self.disposition,
                GymnasiumError::EnvLifecycleError(
                    "step called while environment provider state is unknown; call reset first"
                        .to_string(),
                ),
            ));
        }
        match self.state {
            EnvLifecycleState::Ready => Ok(()),
            EnvLifecycleState::NeedsReset => Err(GymnasiumError::EnvLifecycleError(
                "step called before reset".to_string(),
            )),
            EnvLifecycleState::EpisodeDone {
                terminated,
                truncated,
            } => Err(GymnasiumError::EnvLifecycleError(format!(
                "step called after episode ended (terminated={terminated}, \
                 truncated={truncated}); call reset first"
            ))),
            EnvLifecycleState::Closed => Err(GymnasiumError::EnvLifecycleError(
                "step called after close".to_string(),
            )),
        }
    }

    fn poison(&mut self) {
        self.disposition = MutationDisposition::ProviderUnknown;
        self.state = EnvLifecycleState::NeedsReset;
    }

    fn reset_succeeded(&mut self) {
        self.disposition = MutationDisposition::Unchanged;
        self.state = EnvLifecycleState::Ready;
    }

    fn invalidate_inner_mut(&mut self) {
        // A mutable escape can change provider state without giving this owner a chance to
        // refresh its lifecycle knowledge. Force recovery through a completed reset.
        self.disposition = MutationDisposition::ProviderUnknown;
        self.state = EnvLifecycleState::NeedsReset;
    }
}

impl<E: Env> Env for CheckedEnv<E> {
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
        self.ensure_can_step()?;

        let step = match error::catch_provider_call(EnvironmentOperation::Step, || {
            self.env.step(action)
        }) {
            Ok(step) => step,
            // The environment refused the step and says nothing changed: the episode goes on.
            Err(source) if error::reports_unchanged(&source) => return Err(source),
            Err(source) => {
                self.poison();
                return Err(error::environment_operation_error(
                    EnvironmentOperation::Step,
                    MutationDisposition::ProviderUnknown,
                    source,
                ));
            }
        };
        self.state = if step.terminated || step.truncated {
            EnvLifecycleState::EpisodeDone {
                terminated: step.terminated,
                truncated: step.truncated,
            }
        } else {
            EnvLifecycleState::Ready
        };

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
        self.ensure_not_closed("reset")?;

        let reset =
            match error::catch_provider_call(EnvironmentOperation::Reset, || self.env.reset()) {
                Ok(reset) => reset,
                Err(source) if error::reports_unchanged(&source) => return Err(source),
                Err(source) => {
                    self.poison();
                    return Err(error::environment_operation_error(
                        EnvironmentOperation::Reset,
                        MutationDisposition::ProviderUnknown,
                        source,
                    ));
                }
            };
        self.reset_succeeded();

        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.ensure_not_closed("reset")?;

        let reset = match error::catch_provider_call(EnvironmentOperation::Reset, || {
            self.env.reset_with(options)
        }) {
            Ok(reset) => reset,
            Err(source) if error::reports_unchanged(&source) => return Err(source),
            Err(source) => {
                self.poison();
                return Err(error::environment_operation_error(
                    EnvironmentOperation::Reset,
                    MutationDisposition::ProviderUnknown,
                    source,
                ));
            }
        };
        self.reset_succeeded();

        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> Result<()> {
        self.ensure_not_closed("reset")?;
        self.env.preflight_reset_with(options)
    }

    fn render(&mut self) -> Result<RenderOutput> {
        self.ensure_not_closed("render")?;
        if !matches!(self.disposition, MutationDisposition::Unchanged) {
            return Err(error::environment_operation_error(
                EnvironmentOperation::Render,
                self.disposition,
                GymnasiumError::EnvLifecycleError(
                    "render called while environment provider state is unknown; call reset first"
                        .to_string(),
                ),
            ));
        }
        match error::catch_provider_call(EnvironmentOperation::Render, || self.env.render()) {
            Ok(render) => Ok(render),
            Err(source) => {
                self.poison();
                Err(error::environment_operation_error(
                    EnvironmentOperation::Render,
                    MutationDisposition::ProviderUnknown,
                    source,
                ))
            }
        }
    }

    fn render_fps(&self) -> Option<u32> {
        self.env.render_fps()
    }

    fn close(&mut self) -> Result<()> {
        if self.close_attempted {
            if self.close_failed {
                return Err(error::environment_operation_error(
                    EnvironmentOperation::Close,
                    MutationDisposition::Closed,
                    GymnasiumError::EnvLifecycleError(
                        "close called after a failed close attempt".to_string(),
                    ),
                ));
            }
            return Ok(());
        }

        // Publish the owner-terminal state before calling the provider. A failed first call
        // reports ProviderUnknown for that provider outcome, but the owner remains Closed and
        // never retries the provider.
        self.close_attempted = true;
        self.state = EnvLifecycleState::Closed;
        self.disposition = MutationDisposition::Closed;

        match error::catch_provider_call(EnvironmentOperation::Close, || self.env.close()) {
            Ok(()) => Ok(()),
            Err(source) => {
                self.close_failed = true;
                Err(error::environment_operation_error(
                    EnvironmentOperation::Close,
                    MutationDisposition::ProviderUnknown,
                    source,
                ))
            }
        }
    }
}

/// Extension trait for creating a [`CheckedEnv`] without naming the wrapper type.
pub trait EnvExt: Env + Sized {
    /// Wraps this environment with reset/step/close lifecycle checks.
    #[must_use]
    fn checked(self) -> CheckedEnv<Self> {
        CheckedEnv::new(self)
    }
}

impl<E: Env> EnvExt for E {}

/// Parameters pass through the lifecycle checker unchanged.
///
/// Setting a parameter is not a lifecycle event: it touches neither the environment's state nor
/// its reset-before-step obligation, so [`CheckedEnv`] forwards it without consulting or
/// advancing [`EnvLifecycleState`]. Doing otherwise would make a randomizer's write look like a
/// misuse of the environment.
impl<E: Env + ParameterizedEnv> ParameterizedEnv for CheckedEnv<E> {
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

    fn set_params(&mut self, params: Self::Params) -> Result<()> {
        self.env.set_params(params)
    }
}
