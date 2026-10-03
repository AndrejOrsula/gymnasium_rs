//! [`AnyNativeBatchEnv`]: a host batch of any roster row, behind one type.

use std::collections::BTreeMap;

use gymnasium_core::{
    EnvSpec, GymnasiumError, GymnasiumResult, InfoValue, ParamSchema, Scene, VectorAutoResetMode,
};

use super::AnyNativeBatchEnvInner;
use crate::catalog::NativeActionKind;

/// A [`HostBatchEnv`](crate::classic_control::batch::HostBatchEnv) of any catalog row, built by
/// [`NativeEnvCatalog::make_batch`](crate::catalog::NativeEnvCatalog::make_batch).
///
/// Every method forwards to the typed batch; see its documentation for the stepping, autoreset
/// and failure contracts. The two step doors are the only family-typed calls: each refuses a row
/// of the other action family with
/// [`GymnasiumError::UnsupportedEnvironmentCapability`] and changes nothing.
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

    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    #[must_use]
    pub const fn action_kind(&self) -> NativeActionKind {
        self.inner.action_kind()
    }

    #[must_use]
    pub fn num_envs(&self) -> usize {
        dispatch_batch!(&self.inner, batch => batch.num_envs())
    }

    #[must_use]
    pub fn observation_shape(&self) -> &'static [usize] {
        dispatch_batch!(&self.inner, batch => batch.observation_shape())
    }

    #[must_use]
    pub fn observation_len(&self) -> usize {
        dispatch_batch!(&self.inner, batch => batch.observation_len())
    }

    /// Action elements per lane.
    #[must_use]
    pub fn action_dim(&self) -> usize {
        dispatch_batch!(&self.inner, batch => batch.action_dim())
    }

    #[must_use]
    pub fn auto_reset_mode(&self) -> VectorAutoResetMode {
        dispatch_batch!(&self.inner, batch => batch.auto_reset_mode())
    }

    #[must_use]
    pub fn max_episode_steps(&self) -> Option<u64> {
        dispatch_batch!(&self.inner, batch => batch.max_episode_steps())
    }

    #[must_use]
    pub fn is_reset(&self) -> bool {
        dispatch_batch!(&self.inner, batch => batch.is_reset())
    }

    pub fn reset(&mut self) -> GymnasiumResult<()> {
        dispatch_batch!(&mut self.inner, batch => batch.reset())
    }

    pub fn reset_lane(&mut self, lane: usize, seed: Option<u64>) -> GymnasiumResult<()> {
        dispatch_batch!(&mut self.inner, batch => batch.reset_lane(lane, seed))
    }

    /// Step a discrete-action row; `actions` holds one index per lane.
    pub fn step_discrete(&mut self, actions: &[usize]) -> GymnasiumResult<()> {
        self.inner
            .step_discrete(actions)
            .unwrap_or_else(|| Err(self.wrong_family("discrete-action batch step")))
    }

    /// Step a continuous-action row; `actions` is lane-major, [`Self::action_dim`] per lane.
    pub fn step_continuous(&mut self, actions: &[f32]) -> GymnasiumResult<()> {
        self.inner
            .step_continuous(actions)
            .unwrap_or_else(|| Err(self.wrong_family("continuous-action batch step")))
    }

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

    #[must_use]
    pub fn final_observations(&self) -> &[f32] {
        dispatch_batch!(&self.inner, batch => batch.final_observations())
    }

    #[must_use]
    pub fn rewards(&self) -> &[f32] {
        dispatch_batch!(&self.inner, batch => batch.rewards())
    }

    #[must_use]
    pub fn terminations(&self) -> &[bool] {
        dispatch_batch!(&self.inner, batch => batch.terminations())
    }

    #[must_use]
    pub fn truncations(&self) -> &[bool] {
        dispatch_batch!(&self.inner, batch => batch.truncations())
    }

    #[must_use]
    pub fn reset_mask(&self) -> &[bool] {
        dispatch_batch!(&self.inner, batch => batch.reset_mask())
    }

    pub fn elapsed_steps(&self, lane: usize) -> GymnasiumResult<u64> {
        dispatch_batch!(&self.inner, batch => batch.elapsed_steps(lane))
    }

    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        dispatch_batch!(&self.inner, batch => batch.params_schema())
    }

    pub fn lane_params_map(&self, lane: usize) -> GymnasiumResult<BTreeMap<String, InfoValue>> {
        dispatch_batch!(&self.inner, batch => batch.lane_params_map(lane))
    }

    pub fn set_lane_params_map(
        &mut self,
        lane: usize,
        map: &BTreeMap<String, InfoValue>,
    ) -> GymnasiumResult<()> {
        dispatch_batch!(&mut self.inner, batch => batch.set_lane_params_map(lane, map))
    }

    pub fn lane_scene(&self, lane: usize) -> GymnasiumResult<Scene> {
        dispatch_batch!(&self.inner, batch => batch.lane_scene(lane))
    }

    pub fn lane_frame_rate(&self, lane: usize) -> GymnasiumResult<u32> {
        dispatch_batch!(&self.inner, batch => batch.lane_frame_rate(lane))
    }

    fn wrong_family(&self, capability: &'static str) -> GymnasiumError {
        crate::catalog::unsupported_capability(self.spec.id(), capability)
    }
}
