//! Closure-based scalar and vector transforms.

use std::borrow::Cow;
use std::fmt;
use std::marker::PhantomData;

use crate::{Env, Result, VectorEnv, VectorWrapper, Wrapper};

/// Apply a caller-supplied in-place action transform and publish its replacement action space.
pub struct TransformAction<E: Env, F> {
    action_space: E::ActionSpace,
    transform: F,
    marker: PhantomData<fn() -> E>,
}

// The transform is usually a closure, so it is omitted rather than required to be `Debug`.
impl<E: Env, F> fmt::Debug for TransformAction<E, F>
where
    E::ActionSpace: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransformAction")
            .field("action_space", &self.action_space)
            .finish_non_exhaustive()
    }
}

impl<E: Env, F> TransformAction<E, F> {
    /// Create a transform with the action space accepted by the caller-facing policy.
    #[must_use]
    pub const fn new(action_space: E::ActionSpace, transform: F) -> Self {
        Self {
            action_space,
            transform,
            marker: PhantomData,
        }
    }
}

impl<E: Env, F> Wrapper<E> for TransformAction<E, F>
where
    F: Fn(&mut E::ActionTensorLike),
{
    fn action_space<'env>(
        &self,
        _env: &'env E,
        _space: Cow<'env, E::ActionSpace>,
    ) -> Cow<'env, E::ActionSpace>
    where
        E::ActionSpace: Clone,
    {
        Cow::Owned(self.action_space.clone())
    }

    fn wrap_action(&self, _env: &E, action: &mut E::ActionTensorLike) -> Result<()> {
        (self.transform)(action);
        Ok(())
    }
}

/// Apply a caller-supplied in-place observation transform to scalar observations.
///
/// The closure must preserve observation shape. Without an explicit replacement space it must
/// also keep values within the inner environment's declared space; use
/// [`TransformObservation::with_observation_space`] when the transform changes that domain.
pub struct TransformObservation<E: Env, F> {
    transform: F,
    observation_space: Option<E::ObservationSpace>,
    marker: PhantomData<fn() -> E>,
}

impl<E: Env, F> fmt::Debug for TransformObservation<E, F>
where
    E::ObservationSpace: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransformObservation")
            .field("observation_space", &self.observation_space)
            .finish_non_exhaustive()
    }
}

impl<E: Env, F> TransformObservation<E, F> {
    /// Create a transform. The closure runs after each reset and step observation.
    #[must_use]
    pub const fn new(transform: F) -> Self {
        Self {
            transform,
            observation_space: None,
            marker: PhantomData,
        }
    }

    /// Declare the observation space produced by this transform.
    ///
    /// Supply this when transformed observations no longer belong to the inner environment's
    /// declared space. Without an override, the inner observation space is preserved.
    #[must_use]
    pub fn with_observation_space(mut self, space: E::ObservationSpace) -> Self {
        self.observation_space = Some(space);
        self
    }
}

impl<E: Env, F> Wrapper<E> for TransformObservation<E, F>
where
    F: FnMut(&mut E::TensorLike),
{
    fn wrap_observation(&mut self, _env: &E, observation: &mut E::TensorLike) -> Result<()> {
        (self.transform)(observation);
        Ok(())
    }

    fn observation_space<'env>(
        &self,
        _env: &'env E,
        space: Cow<'env, E::ObservationSpace>,
    ) -> Cow<'env, E::ObservationSpace>
    where
        E::ObservationSpace: Clone,
    {
        self.observation_space
            .as_ref()
            .map_or(space, |space| Cow::Owned(space.clone()))
    }
}

/// Apply a caller-supplied reward transform to scalar rewards.
pub struct TransformReward<E: Env, F> {
    transform: F,
    marker: PhantomData<fn() -> E>,
}

impl<E: Env, F> fmt::Debug for TransformReward<E, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransformReward").finish_non_exhaustive()
    }
}

impl<E: Env, F> TransformReward<E, F> {
    /// Create a transform applied once to every scalar step reward.
    #[must_use]
    pub const fn new(transform: F) -> Self {
        Self {
            transform,
            marker: PhantomData,
        }
    }
}

impl<E: Env, F> Wrapper<E> for TransformReward<E, F>
where
    F: FnMut(E::RewardType) -> E::RewardType,
{
    fn wrap_reward(&mut self, _env: &E, reward: &mut E::RewardType) -> Result<()> {
        *reward = (self.transform)(*reward);
        Ok(())
    }
}

/// Apply a caller-supplied transform to a vector batch observation.
///
/// The closure must preserve the batched observation shape and declared per-worker space. It
/// receives `None` for step/reset observations and the final-observation mask when called on
/// terminal observations, so it can leave unselected workers unchanged.
pub struct VectorTransformObservation<V: VectorEnv, F> {
    transform: F,
    marker: PhantomData<fn() -> V>,
}

impl<V: VectorEnv, F> fmt::Debug for VectorTransformObservation<V, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VectorTransformObservation")
            .finish_non_exhaustive()
    }
}

impl<V: VectorEnv, F> VectorTransformObservation<V, F> {
    /// Create a transform applied to every batched step/reset observation.
    #[must_use]
    pub const fn new(transform: F) -> Self {
        Self {
            transform,
            marker: PhantomData,
        }
    }
}

impl<V: VectorEnv, F> VectorWrapper<V> for VectorTransformObservation<V, F>
where
    F: FnMut(&mut V::BatchedTensorLike, Option<&[bool]>),
{
    fn wrap_batched_observation(
        &mut self,
        _env: &V,
        observations: &mut V::BatchedTensorLike,
    ) -> Result<()> {
        (self.transform)(observations, None);
        Ok(())
    }

    fn wrap_final_observations(
        &mut self,
        _env: &V,
        observations: &mut V::BatchedTensorLike,
        mask: &[bool],
    ) -> Result<()> {
        (self.transform)(observations, Some(mask));
        Ok(())
    }
}

/// Apply a caller-supplied transform to the complete vector reward batch.
pub struct VectorTransformReward<V: VectorEnv, F> {
    transform: F,
    marker: PhantomData<fn() -> V>,
}

impl<V: VectorEnv, F> fmt::Debug for VectorTransformReward<V, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VectorTransformReward")
            .finish_non_exhaustive()
    }
}

impl<V: VectorEnv, F> VectorTransformReward<V, F> {
    /// Create a transform applied once to every vector step reward batch.
    #[must_use]
    pub const fn new(transform: F) -> Self {
        Self {
            transform,
            marker: PhantomData,
        }
    }
}

impl<V: VectorEnv, F> VectorWrapper<V> for VectorTransformReward<V, F>
where
    F: FnMut(&mut Vec<V::RewardType>),
{
    fn wrap_rewards(&mut self, _env: &V, rewards: &mut Vec<V::RewardType>) -> Result<()> {
        (self.transform)(rewards);
        Ok(())
    }
}
