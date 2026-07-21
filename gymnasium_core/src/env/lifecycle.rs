use super::{Env, RenderOutput, ResetOptions, ResetReturn, StepReturn};
use crate::{GymnasiumError, Result};

/// Public lifecycle state tracked by [`CheckedEnv`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EnvLifecycleState {
    /// The environment has been constructed or an episode ended and [`Env::reset`] must be called
    /// before the next [`Env::step`].
    NeedsReset,
    /// The environment has been reset and may accept [`Env::step`] calls.
    Ready,
    /// The last [`Env::step`] returned `terminated` or `truncated`; reset is required.
    EpisodeDone { terminated: bool, truncated: bool },
    /// The environment has been closed and lifecycle methods must not be used again.
    Closed,
}

impl EnvLifecycleState {
    #[must_use]
    pub const fn needs_reset(self) -> bool {
        matches!(self, Self::NeedsReset | Self::EpisodeDone { .. })
    }

    #[must_use]
    pub const fn is_closed(self) -> bool {
        matches!(self, Self::Closed)
    }
}

/// Environment wrapper that enforces Gymnasium-compatible reset/step/close ordering.
pub struct CheckedEnv<E: Env> {
    env: E,
    state: EnvLifecycleState,
}

impl<E: Env> CheckedEnv<E> {
    /// Wrap an environment and require an explicit reset before the first step.
    #[must_use]
    pub const fn new(env: E) -> Self {
        Self {
            env,
            state: EnvLifecycleState::NeedsReset,
        }
    }

    #[must_use]
    pub const fn state(&self) -> EnvLifecycleState {
        self.state
    }

    #[must_use]
    pub const fn inner(&self) -> &E {
        &self.env
    }

    #[must_use]
    pub fn inner_mut(&mut self) -> &mut E {
        &mut self.env
    }

    #[must_use]
    pub fn into_inner(self) -> E {
        self.env
    }

    fn ensure_not_closed(&self, operation: &str) -> Result<()> {
        if self.state.is_closed() {
            Err(GymnasiumError::EnvLifecycleError(format!(
                "{operation} called after close"
            )))
        } else {
            Ok(())
        }
    }

    fn ensure_can_step(&self) -> Result<()> {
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

        let step = self.env.step(action)?;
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

        let reset = self.env.reset()?;
        self.state = EnvLifecycleState::Ready;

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

        let reset = self.env.reset_with(options)?;
        self.state = EnvLifecycleState::Ready;

        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        self.ensure_not_closed("render")?;
        self.env.render()
    }

    fn render_fps(&self) -> Option<u32> {
        self.env.render_fps()
    }

    fn close(&mut self) -> Result<()> {
        if self.state.is_closed() {
            return Ok(());
        }

        self.env.close()?;
        self.state = EnvLifecycleState::Closed;
        Ok(())
    }
}

/// Extension trait for creating a [`CheckedEnv`] without naming the wrapper type.
pub trait EnvExt: Env + Sized {
    #[must_use]
    fn checked(self) -> CheckedEnv<Self> {
        CheckedEnv::new(self)
    }
}

impl<E: Env> EnvExt for E {}
