//! [`AnyNativeBatchEnv`]: a host batch of any roster row, behind one type.

use std::collections::BTreeMap;

use gymnasium_core::{
    EnvSpec, GymnasiumError, GymnasiumResult, InfoValue, ParamSchema, Scene, VectorAutoResetMode,
};

use super::AnyNativeBatchEnvInner;
use crate::catalog::NativeActionKind;
use crate::catalog::unsupported_capability;

/// A [`HostBatchEnv`](crate::classic_control::batch::HostBatchEnv) of any catalog row, built by
/// [`NativeEnvCatalog::make_batch`](crate::catalog::NativeEnvCatalog::make_batch).
///
/// Every method forwards to the typed batch; see its documentation for the stepping, autoreset
/// and failure contracts. The two step doors are the only family-typed calls: each refuses a row
/// of the other action family with
/// [`GymnasiumError::UnsupportedEnvironmentCapability`] and changes nothing.
#[derive(Debug)]
pub struct AnyNativeBatchEnv {
    spec: EnvSpec,
    inner: AnyNativeBatchEnvInner,
}

impl AnyNativeBatchEnv {
    pub(in crate::catalog) const fn from_parts(
        spec: EnvSpec,
        inner: AnyNativeBatchEnvInner,
    ) -> Self {
        Self { spec, inner }
    }

    /// The row's registered spec. Lanes may carry different parameters, so the spec describes
    /// the row, not any one lane: [`Self::lane_frame_rate`] is the per-lane display rate.
    #[must_use]
    pub const fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    /// Return the canonical ID of the constructed row.
    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    /// Return the action family accepted by this batch.
    #[must_use]
    pub const fn action_kind(&self) -> NativeActionKind {
        self.inner.action_kind()
    }

    /// Return the number of lanes in the batch.
    #[must_use]
    pub fn num_envs(&self) -> usize {
        dispatch_batch!(&self.inner, batch => batch.num_envs())
    }

    /// Return the fixed shape of one lane's observation.
    #[must_use]
    pub fn observation_shape(&self) -> &'static [usize] {
        dispatch_batch!(&self.inner, batch => batch.observation_shape())
    }

    /// Return the number of observation elements in one lane.
    #[must_use]
    pub fn observation_len(&self) -> usize {
        dispatch_batch!(&self.inner, batch => batch.observation_len())
    }

    /// Action elements per lane.
    #[must_use]
    pub fn action_dim(&self) -> usize {
        dispatch_batch!(&self.inner, batch => batch.action_dim())
    }

    /// Return the autoreset policy applied to completed lanes.
    #[must_use]
    pub fn auto_reset_mode(&self) -> VectorAutoResetMode {
        dispatch_batch!(&self.inner, batch => batch.auto_reset_mode())
    }

    /// Return the registered episode-step limit, if one exists.
    #[must_use]
    pub fn max_episode_steps(&self) -> Option<u64> {
        dispatch_batch!(&self.inner, batch => batch.max_episode_steps())
    }

    /// Whether the batch has completed its initial reset.
    #[must_use]
    pub fn is_reset(&self) -> bool {
        dispatch_batch!(&self.inner, batch => batch.is_reset())
    }

    /// Resets every lane; see
    /// [`HostBatchEnv::reset`](crate::classic_control::batch::HostBatchEnv::reset).
    ///
    /// # Errors
    ///
    /// Never returns an error: every lane's reset draw is infallible.
    pub fn reset(&mut self) -> GymnasiumResult<()> {
        dispatch_batch!(&mut self.inner, batch => batch.reset())
    }

    /// Resets one lane, reseeding it first when `seed` is given; see
    /// [`HostBatchEnv::reset_lane`](crate::classic_control::batch::HostBatchEnv::reset_lane).
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvLifecycleError`] if called before [`Self::reset`], or
    /// [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`].
    pub fn reset_lane(&mut self, lane: usize, seed: Option<u64>) -> GymnasiumResult<()> {
        dispatch_batch!(&mut self.inner, batch => batch.reset_lane(lane, seed))
    }

    /// Step a discrete-action row; `actions` holds one index per lane.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::UnsupportedEnvironmentCapability`] for a continuous-action row,
    /// and otherwise the errors of
    /// [`HostBatchEnv::step`](crate::classic_control::batch::HostBatchEnv::step): an
    /// [`GymnasiumError::EnvLifecycleError`] before [`Self::reset`], for an ended lane under
    /// [`VectorAutoResetMode::Disabled`], or when a lane's dynamics produce a state its scalar
    /// environment rejects, and a [`GymnasiumError::ValueError`] for a wrong action count or an
    /// index outside the action space. Nothing changes on error.
    pub fn step_discrete(&mut self, actions: &[usize]) -> GymnasiumResult<()> {
        self.inner
            .step_discrete(actions)
            .unwrap_or_else(|| Err(self.wrong_family("discrete-action batch step")))
    }

    /// Step a continuous-action row; `actions` is lane-major, [`Self::action_dim`] per lane.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::UnsupportedEnvironmentCapability`] for a discrete-action row,
    /// and otherwise the errors of
    /// [`HostBatchEnv::step`](crate::classic_control::batch::HostBatchEnv::step): an
    /// [`GymnasiumError::EnvLifecycleError`] before [`Self::reset`], for an ended lane under
    /// [`VectorAutoResetMode::Disabled`], or when a lane's dynamics produce a state its scalar
    /// environment rejects, and a [`GymnasiumError::ValueError`] for a wrong element count or a
    /// non-finite element. Nothing changes on error.
    pub fn step_continuous(&mut self, actions: &[f32]) -> GymnasiumResult<()> {
        self.inner
            .step_continuous(actions)
            .unwrap_or_else(|| Err(self.wrong_family("continuous-action batch step")))
    }

    /// Return the current observations in lane-major order.
    #[must_use]
    pub fn observations(&self) -> &[f32] {
        dispatch_batch!(&self.inner, batch => batch.observations())
    }

    /// One lane's current observation, or `None` out of range.
    #[must_use]
    pub fn lane_observation(&self, lane: usize) -> Option<&[f32]> {
        (lane < self.num_envs())
            .then(|| dispatch_batch!(&self.inner, batch => batch.lane_observation(lane)))
    }

    /// Return the final observations from lanes that ended on the previous step.
    #[must_use]
    pub fn final_observations(&self) -> &[f32] {
        dispatch_batch!(&self.inner, batch => batch.final_observations())
    }

    /// Return the rewards from the previous step, one per lane.
    #[must_use]
    pub fn rewards(&self) -> &[f32] {
        dispatch_batch!(&self.inner, batch => batch.rewards())
    }

    /// Return the termination flags from the previous step, one per lane.
    #[must_use]
    pub fn terminations(&self) -> &[bool] {
        dispatch_batch!(&self.inner, batch => batch.terminations())
    }

    /// Return the time-limit truncation flags from the previous step, one per lane.
    #[must_use]
    pub fn truncations(&self) -> &[bool] {
        dispatch_batch!(&self.inner, batch => batch.truncations())
    }

    /// Return the lane mask indicating which observations were reset after the previous step.
    #[must_use]
    pub fn reset_mask(&self) -> &[bool] {
        dispatch_batch!(&self.inner, batch => batch.reset_mask())
    }

    /// Steps lane `lane` has taken since its last reset.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`].
    pub fn elapsed_steps(&self, lane: usize) -> GymnasiumResult<u64> {
        dispatch_batch!(&self.inner, batch => batch.elapsed_steps(lane))
    }

    /// Return the parameter schema shared by all lanes.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        dispatch_batch!(&self.inner, batch => batch.params_schema())
    }

    /// One lane's parameters as a map keyed by canonical name.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`].
    pub fn lane_params_map(&self, lane: usize) -> GymnasiumResult<BTreeMap<String, InfoValue>> {
        dispatch_batch!(&self.inner, batch => batch.lane_params_map(lane))
    }

    /// Applies a partial map of `Dynamic` parameters to one lane; see
    /// [`HostBatchEnv::set_lane_params_map`](crate::classic_control::batch::HostBatchEnv::set_lane_params_map).
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`] or if
    /// `map` has an unknown name, a `Static` field, or a value outside its field's kind or
    /// domain, and the parameter set's validation error (a
    /// [`GymnasiumError::InvalidConfigError`] for the classic-control families) if the merged
    /// set fails a cross-field rule. On error the lane keeps its parameters.
    pub fn set_lane_params_map(
        &mut self,
        lane: usize,
        map: &BTreeMap<String, InfoValue>,
    ) -> GymnasiumResult<()> {
        dispatch_batch!(&mut self.inner, batch => batch.set_lane_params_map(lane, map))
    }

    /// The drawable scene of one lane's current state.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvLifecycleError`] if called before [`Self::reset`], or
    /// [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`].
    pub fn lane_scene(&self, lane: usize) -> GymnasiumResult<Scene> {
        dispatch_batch!(&self.inner, batch => batch.lane_scene(lane))
    }

    /// Frames per second for real-time display of one lane under its parameters.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`].
    pub fn lane_frame_rate(&self, lane: usize) -> GymnasiumResult<u32> {
        dispatch_batch!(&self.inner, batch => batch.lane_frame_rate(lane))
    }

    fn wrong_family(&self, capability: &'static str) -> GymnasiumError {
        unsupported_capability(self.spec.id(), capability)
    }
}
