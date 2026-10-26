use std::fmt;

use super::Env;

/// The return type of [`Env::step()`].
pub struct StepReturn<E: Env> {
    /// The observation of the environment after taking an action.
    pub observation: E::TensorLike,
    /// The reward after taking an action.
    pub reward: E::RewardType,
    /// Indication that the agent has reached a terminal state after taking an action, as defined by the task formulation.
    /// If true, [`Env::reset()`] must be called to restart the environment.
    pub terminated: bool,
    /// Indication that the agent has reached a truncation condition after taking an action, which is outside the scope of the task formulation.
    /// If true, [`Env::reset()`] must be called to restart the environment.
    pub truncated: bool,
    /// Additional information from the environment after taking an action.
    pub info: E::InfoType,
}

// Manual impls bound only the stored associated types, not the environment itself.
impl<E: Env> fmt::Debug for StepReturn<E>
where
    E::TensorLike: fmt::Debug,
    E::RewardType: fmt::Debug,
    E::InfoType: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StepReturn")
            .field("observation", &self.observation)
            .field("reward", &self.reward)
            .field("terminated", &self.terminated)
            .field("truncated", &self.truncated)
            .field("info", &self.info)
            .finish()
    }
}

/// [`StepReturn`] represented as a tuple.
type StepReturnTuple<E> = (
    <E as Env>::TensorLike,
    <E as Env>::RewardType,
    bool,
    bool,
    <E as Env>::InfoType,
);

impl<E: Env> From<StepReturn<E>> for StepReturnTuple<E> {
    fn from(value: StepReturn<E>) -> Self {
        (
            value.observation,
            value.reward,
            value.terminated,
            value.truncated,
            value.info,
        )
    }
}

impl<E: Env> From<StepReturnTuple<E>> for StepReturn<E> {
    fn from(value: StepReturnTuple<E>) -> Self {
        let (observation, reward, terminated, truncated, info) = value;
        Self {
            observation,
            reward,
            terminated,
            truncated,
            info,
        }
    }
}

/// The return type of [`Env::reset()`].
pub struct ResetReturn<E: Env> {
    /// The initial observation of the environment after the reset.
    pub observation: E::TensorLike,
    /// Additional initial information from the environment after the reset.
    pub info: E::InfoType,
}

impl<E: Env> fmt::Debug for ResetReturn<E>
where
    E::TensorLike: fmt::Debug,
    E::InfoType: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResetReturn")
            .field("observation", &self.observation)
            .field("info", &self.info)
            .finish()
    }
}

/// [`ResetReturn`] represented as a tuple.
type ResetReturnTuple<E> = (<E as Env>::TensorLike, <E as Env>::InfoType);

impl<E: Env> From<ResetReturn<E>> for ResetReturnTuple<E> {
    fn from(value: ResetReturn<E>) -> Self {
        (value.observation, value.info)
    }
}

impl<E: Env> From<ResetReturnTuple<E>> for ResetReturn<E> {
    fn from(value: ResetReturnTuple<E>) -> Self {
        let (observation, info) = value;
        Self { observation, info }
    }
}
