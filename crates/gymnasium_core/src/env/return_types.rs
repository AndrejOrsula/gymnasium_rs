use std::fmt;

use super::Env;

/// Observation, reward, termination flags, and info from one [`Env::step`] call.
pub struct StepReturn<E: Env> {
    /// Observation after the action.
    pub observation: E::TensorLike,
    /// Reward for the action.
    pub reward: E::RewardType,
    /// Whether the action ended the task-defined episode. Call [`Env::reset`] before stepping
    /// again when this is `true`.
    pub terminated: bool,
    /// Whether the episode ended because of a condition outside the task definition. Call
    /// [`Env::reset`] before stepping again when this is `true`.
    pub truncated: bool,
    /// Additional info from the environment.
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

/// Initial observation and info from one [`Env::reset`] call.
pub struct ResetReturn<E: Env> {
    /// Initial observation after reset.
    pub observation: E::TensorLike,
    /// Additional info from the reset.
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
