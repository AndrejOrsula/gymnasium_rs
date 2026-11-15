//! Wrapper abstraction for [`VectorEnv`] instances.
//!
//! [`Wrapper`](crate::wrappers::Wrapper) operates on the scalar `E::TensorLike`/`E::RewardType`
//! types a single [`Env`](crate::env::Env) produces, so it cannot be reused directly for
//! vectorized environments: [`VectorEnv`] steps/resets return *batched* types
//! (`V::BatchedTensorLike`, `Vec<V::RewardType>`, [`VectorInfo`]) shaped across `num_envs`
//! workers at once. [`VectorWrapper`] mirrors [`Wrapper`](crate::wrappers::Wrapper)'s hook shape
//! over those batched types instead.
//!
//! # Scope
//!
//! This module provides the trait and the [`WrappedVectorEnv`] adapter shell that threads its
//! hooks through a real [`VectorEnv`]. The concrete vector wrappers built on it live in sibling
//! modules:
//!
//! - [`VectorNormalizeObservation`](super::vector_normalize::VectorNormalizeObservation) —
//!   observation normalization against **one** per-dimension running mean/variance estimator
//!   shared across every worker lane.
//! - [`VectorNormalizeReward`](super::vector_normalize_reward::VectorNormalizeReward) — scale-only
//!   reward normalization against one shared running estimator of the discounted return, with a
//!   per-lane discounted-return accumulator.
//! - [`VectorRecordEpisodeStatistics`](super::vector_record_episode_statistics::VectorRecordEpisodeStatistics)
//!   — per-lane episode return/length, emitted as a nested `"episode"` info entry with `"r"`/`"l"`.
//!
//! Sharing statistics is the entire reason these exist as vector wrappers rather than as the
//! scalar [`Wrapper`](crate::wrappers::Wrapper) normalizers attached inside each worker of a
//! [`SyncVectorEnv`](crate::env::SyncVectorEnv): a per-worker estimator would only ever see
//! `1/num_envs` of the trajectory stream instead of folding statistics across every worker.
//! [`VectorWrapper::wrap_rewards`]/[`VectorWrapper::wrap_batched_observation`]/
//! [`VectorWrapper::wrap_step_return`] receive the *entire* per-step batch in one call precisely
//! so a single shared estimator can be maintained. Each concrete normalizer documents its
//! update order.
//!
//! # Batch and autoreset semantics
//!
//! Observation and reward normalizers use different update orders:
//!
//! - **Observation statistics.** Within one batch, *all* `num_envs` rows update the shared
//!   estimator first (in worker order), and only then is every row transformed with the resulting
//!   statistics — so all lanes of one batch see the same statistics, rather than lane `i` being
//!   normalized before lane `i + 1` has been folded in.
//! - **Reward statistics.** Real transitions update the shared estimator and scale their
//!   reward one lane at a time, in ascending worker order. Later lanes include earlier lanes'
//!   updates, as documented by [`VectorNormalizeReward`](super::vector_normalize_reward::VectorNormalizeReward).
//! - **Final observations are transform-only.** [`VectorWrapper::wrap_final_observations`]
//!   normalizes the masked rows with the statistics as of *after* the primary batch update but
//!   contributes no update of its own: a final observation was already counted when it was that
//!   worker's primary observation.
//!
//! Lane classification goes through
//! [`VectorStepReturn::worker_step`](crate::env::VectorStepReturn::worker_step). Under
//! [`VectorAutoResetMode::NextStep`] a lane that ended on the *previous* step contributes a
//! synthetic reset entry carrying a placeholder reward that never existed in the environment
//! ([`VectorWorkerStepKind::NextStepAutoReset`](crate::env::VectorWorkerStepKind::NextStepAutoReset),
//! i.e. `!VectorWorkerStep::records_transition()`); such lanes advance no reward or episode
//! statistics and their reward is passed through untouched. Their reset observations still
//! contribute to observation statistics. A [`SameStepAutoReset`](crate::env::VectorWorkerStepKind::SameStepAutoReset) lane
//! carries a *real* terminal reward and is processed normally.
//!
//! ## Divergence from Gymnasium
//!
//! Gymnasium's vector `NormalizeReward` zeroes a lane's discounted-return accumulator on
//! `terminated[i]` only. [`VectorNormalizeReward`](super::vector_normalize_reward::VectorNormalizeReward)
//! zeroes it on `terminated[i] || truncated[i]`, matching the scalar
//! [`NormalizeReward`](super::normalize_reward::NormalizeReward), whose accumulator is zeroed by
//! [`Wrapper::post_reset`](crate::wrappers::Wrapper::post_reset) and therefore restarts after a
//! truncation just as it does after a termination. The zeroing happens *after* the ending lane's
//! reward has been scaled, so that reward is still scaled by statistics that include its own
//! return.
//!
//! # Recommended stack order
//!
//! [`WrappedVectorEnv`] carries exactly one statically-typed wrapper; stacks are built by nesting
//! through [`WrappedVectorEnv::wrap`], where the *first* wrapper applied is closest to the
//! environment and therefore runs first on the way out of
//! [`VectorEnv::step`]. The recommended order is
//!
//! ```text
//! env
//!   -> VectorRecordEpisodeStatistics   (innermost: records RAW environment rewards)
//!   -> VectorNormalizeReward           (rescales the rewards the agent sees)
//!   -> VectorNormalizeObservation      (outermost)
//! ```
//!
//! with the statistics wrapper innermost so reported episode returns stay in the environment's
//! own reward units and remain comparable across runs, while the agent still receives normalized
//! rewards. Stacking it outside
//! [`VectorNormalizeReward`](super::vector_normalize_reward::VectorNormalizeReward) instead
//! records normalized returns; neither is wrong, but the reported number then depends on the
//! normalizer's running statistics.

use std::borrow::Cow;

use super::lifecycle::{StackLifecycle, action_hook_error};
use crate::env::{
    RenderOutput, VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions,
    VectorResetReturn, VectorStepReturn,
};
use crate::utils::error::{catch_provider_call, environment_operation_error, reports_unchanged};
use crate::{EnvironmentOperation, GymnasiumError, MutationDisposition, Result};

/// Abstraction for wrapping [`VectorEnv`] instances with additional functionality.
///
/// Every hook is a default no-op, mirroring [`Wrapper`](crate::wrappers::Wrapper): a
/// [`VectorWrapper`] stack made entirely of default implementors leaves the wrapped
/// [`VectorEnv`] observably unchanged.
pub trait VectorWrapper<V: VectorEnv> {
    /// In-place modification of the batched actions used by [`VectorEnv::step()`]. Applied
    /// before [`VectorWrapper::pre_step()`].
    ///
    /// As with [`Wrapper::wrap_action`](crate::Wrapper::wrap_action), this hook must not change
    /// the provider: [`WrappedVectorEnv`] reports its error as a refusal with
    /// [`MutationDisposition::Unchanged`] (an error that already carries a disposition keeps it)
    /// and stays usable, so a masked reset remains available.
    ///
    /// # Errors
    ///
    /// Return an error to refuse the actions; [`WrappedVectorEnv::step`] reports it
    /// as described above. The default implementation never fails.
    fn wrap_actions(&self, _env: &V, _actions: &mut V::BatchedActionTensorLike) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`VectorEnv::step()`].
    ///
    /// If the environment then refuses the step and reports
    /// [`MutationDisposition::Unchanged`], the refusal is
    /// returned as-is and the wrapped environment stays usable, so this hook must not commit state
    /// that assumes the step happened; the same holds for the reset hook.
    ///
    /// # Errors
    ///
    /// Return an error to abort the step before [`VectorEnv::step()`] runs.
    /// [`WrappedVectorEnv::step`] returns an error reporting
    /// [`MutationDisposition::Unchanged`] as-is and reports any other with
    /// [`MutationDisposition::ProviderUnknown`]. The default implementation never
    /// fails.
    fn pre_step(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`VectorEnv::step()`].
    ///
    /// # Errors
    ///
    /// Return an error to fail the step after [`VectorEnv::step()`] ran;
    /// [`WrappedVectorEnv::step`] reports it with
    /// [`MutationDisposition::ProviderUnknown`]. The default implementation never
    /// fails.
    fn post_step(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the entire [`VectorStepReturn`] returned by
    /// [`VectorEnv::step()`]. Applied after [`VectorWrapper::post_step()`].
    ///
    /// Takes `&mut self` so a wrapper can carry running state updated from the *whole* step
    /// return. This is the only hook that sees `rewards` alongside
    /// `terminations`/`truncations`/`auto_reset_mask`, which a reward normalizer needs in order to
    /// tell a real transition from a synthetic autoreset entry and to know when a per-lane
    /// accumulator must restart; [`VectorWrapper::wrap_rewards`] sees the rewards alone.
    ///
    /// # Errors
    ///
    /// Same contract as [`VectorWrapper::post_step()`]. The default implementation
    /// never fails.
    fn wrap_step_return(&mut self, _env: &V, _step_return: &mut VectorStepReturn<V>) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`VectorEnv::reset()`].
    ///
    /// # Errors
    ///
    /// Return an error to abort the reset before [`VectorEnv::reset()`] runs.
    /// [`WrappedVectorEnv::reset`] returns an error reporting
    /// [`MutationDisposition::Unchanged`] as-is and reports any other with
    /// [`MutationDisposition::ProviderUnknown`]. The default implementation never
    /// fails.
    fn pre_reset(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`VectorEnv::reset()`].
    ///
    /// # Errors
    ///
    /// Return an error to fail the reset after [`VectorEnv::reset()`] ran;
    /// [`WrappedVectorEnv::reset`] reports it with
    /// [`MutationDisposition::ProviderUnknown`]. The default implementation never
    /// fails.
    fn post_reset(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the entire [`VectorResetReturn`] returned by
    /// [`VectorEnv::reset()`]. Applied after [`VectorWrapper::post_reset()`].
    ///
    /// Takes `&mut self` so a wrapper can carry running state; it is the only reset-side hook that
    /// sees [`VectorResetReturn::reset_mask`], i.e. which workers a (possibly partial) reset
    /// actually touched.
    ///
    /// # Errors
    ///
    /// Same contract as [`VectorWrapper::post_reset()`]. The default
    /// implementation never fails.
    fn wrap_reset_return(
        &mut self,
        _env: &V,
        _reset_return: &mut VectorResetReturn<V>,
    ) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the batched output observations contained in
    /// [`VectorStepReturn::observations`] and [`VectorResetReturn::observations`]. Applied after
    /// [`VectorWrapper::wrap_step_return()`]/[`VectorWrapper::wrap_reset_return()`].
    ///
    /// Takes `&mut self` so a wrapper can carry running state (e.g. a shared running
    /// mean/variance estimator, see the module-level docs). Note this does **not** touch
    /// [`VectorStepReturn::final_observations`]; see [`VectorWrapper::wrap_final_observations`]
    /// for that.
    ///
    /// # Errors
    ///
    /// Return an error to fail the enclosing step or reset; [`WrappedVectorEnv`]
    /// reports it with [`MutationDisposition::ProviderUnknown`]. The default
    /// implementation never fails.
    fn wrap_batched_observation(
        &mut self,
        _env: &V,
        _observations: &mut V::BatchedTensorLike,
    ) -> Result<()> {
        Ok(())
    }

    /// In-place modification of [`VectorStepReturn::final_observations`], when present. Called
    /// only when `step_return.final_observations.is_some()`, e.g. under
    /// [`VectorAutoResetMode::SameStep`] for workers
    /// that terminated/truncated this step. `mask` is
    /// [`VectorStepReturn::final_observation_mask`], marking which workers contributed a final
    /// observation.
    ///
    /// This is applied after [`VectorWrapper::wrap_batched_observation()`], as a separate hook:
    /// a final observation belongs to the episode that just ended, not the freshly reset one
    /// carried in [`VectorStepReturn::observations`].
    ///
    /// Implementations must be transform-only here and must not advance running statistics
    /// (e.g. a running mean/variance estimator) from final observations, to keep stat updates
    /// consistent with the scalar wrapper equivalence documented on such wrappers.
    ///
    /// # Errors
    ///
    /// Same contract as [`VectorWrapper::post_step()`]. The default implementation
    /// never fails.
    fn wrap_final_observations(
        &mut self,
        _env: &V,
        _observations: &mut V::BatchedTensorLike,
        _mask: &[bool],
    ) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the entire per-worker reward vector contained in
    /// [`VectorStepReturn::rewards`]. Applied after [`VectorWrapper::wrap_step_return()`].
    ///
    /// Unlike [`Wrapper::wrap_reward`](crate::wrappers::Wrapper::wrap_reward), which is called
    /// once per scalar reward, this is called once per [`VectorEnv::step()`] with every worker's
    /// reward for that step. Takes `&mut self` so a wrapper can carry running state that is
    /// properly shared across all workers instead of duplicated per-worker.
    ///
    /// # Errors
    ///
    /// Same contract as [`VectorWrapper::post_step()`]. The default implementation
    /// never fails.
    fn wrap_rewards(&mut self, _env: &V, _rewards: &mut Vec<V::RewardType>) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the output information contained in
    /// [`VectorStepReturn::infos`]/[`VectorStepReturn::final_infos`] and
    /// [`VectorResetReturn::infos`]. Applied after [`VectorWrapper::wrap_step_return()`]/
    /// [`VectorWrapper::wrap_reset_return()`].
    ///
    /// # Errors
    ///
    /// Same contract as [`VectorWrapper::wrap_batched_observation()`]. The default
    /// implementation never fails.
    fn wrap_infos(&self, _env: &V, _infos: &mut VectorInfo) -> Result<()> {
        Ok(())
    }

    /// Override the per-worker observation space reported for the wrapped vector env, mirroring
    /// [`Wrapper::observation_space`](crate::wrappers::Wrapper::observation_space): the space
    /// computed so far (`space`, starting from the inner env's actual
    /// [`VectorEnv::observation_space`]) is threaded through, and the default no-op returns it
    /// unchanged, so wrapper stacks made entirely of default implementers are unaffected.
    ///
    /// Override this when a wrapper changes the shape/bounds of the observations it produces
    /// (e.g. [`VectorNormalizeObservation`](super::vector_normalize::VectorNormalizeObservation),
    /// whose rescaled values need not inhabit the inner env's bounded box). Evaluated once when
    /// [`WrappedVectorEnv::new`] is constructed, so implementations must derive the override from
    /// immutable wrapper configuration, not runtime state changed by lifecycle hooks.
    #[must_use]
    fn observation_space<'env>(
        &self,
        _env: &'env V,
        space: Cow<'env, V::ObservationSpace>,
    ) -> Cow<'env, V::ObservationSpace>
    where
        V::ObservationSpace: Clone,
    {
        space
    }

    /// Batched counterpart of [`VectorWrapper::observation_space`]: overrides the space reported
    /// by [`VectorEnv::batched_observation_space`] on the wrapped env. An overriding wrapper must
    /// keep the two consistent (the batched space is the per-worker space repeated across the
    /// leading `num_envs` dimension). [`WrappedVectorEnv`] also proves post-wrap step/reset
    /// observations against this declared space instead of the inner env's own, so a transforming
    /// wrapper's output is validated against the space it declares.
    #[must_use]
    fn batched_observation_space<'env>(
        &self,
        _env: &'env V,
        space: Cow<'env, V::BatchedObservationSpace>,
    ) -> Cow<'env, V::BatchedObservationSpace>
    where
        V::BatchedObservationSpace: Clone,
    {
        space
    }

    /// Custom call before [`VectorEnv::render()`].
    ///
    /// # Errors
    ///
    /// Return an error to fail the render; [`WrappedVectorEnv::render`] reports it
    /// with [`MutationDisposition::ProviderUnknown`]. The default implementation
    /// never fails.
    fn pre_render(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`VectorEnv::render()`].
    ///
    /// # Errors
    ///
    /// Same contract as [`VectorWrapper::pre_render()`]. The default
    /// implementation never fails.
    fn post_render(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the per-worker render output.
    ///
    /// # Errors
    ///
    /// Same contract as [`VectorWrapper::pre_render()`]. The default
    /// implementation never fails.
    fn wrap_render_output(&self, _env: &V, _render_output: &mut [RenderOutput]) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`VectorEnv::close()`].
    ///
    /// # Errors
    ///
    /// An error is recorded as a failed close stage; [`WrappedVectorEnv::close`]
    /// still runs the inner close and `post_close`, then reports all failures. The
    /// default implementation never fails.
    fn pre_close(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`VectorEnv::close()`].
    ///
    /// # Errors
    ///
    /// Same contract as [`VectorWrapper::pre_close()`]. The default implementation
    /// never fails.
    fn post_close(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }
}

/// Reject a provider whose worker count drifted after `wrapper` sized its per-lane state to
/// `established` lanes (`0`: not sized yet), before the provider can mutate.
pub(super) fn check_lane_width(wrapper: &str, established: usize, num_envs: usize) -> Result<()> {
    if established != 0 && established != num_envs {
        return Err(GymnasiumError::ValueError(format!(
            "{wrapper} is established for {established} vector worker(s), got {num_envs}"
        )));
    }
    Ok(())
}

/// Reject restoring a snapshot of `restored` per-lane entries (counted in `unit`) into a wrapper
/// whose per-lane state is sized to `established` lanes (`0`: not sized yet): a snapshot of another
/// width would mis-attribute every lane.
pub(super) fn check_restored_lane_width(
    wrapper: &str,
    established: usize,
    restored: usize,
    unit: &str,
) -> Result<()> {
    if established != 0 && established != restored {
        return Err(GymnasiumError::ValueError(format!(
            "{wrapper} state has {restored} {unit} but this wrapper is established for \
             {established} vector worker(s)"
        )));
    }
    Ok(())
}

/// Implementation of a wrapped [`VectorEnv`] with a single [`VectorWrapper`] instance.
///
/// Unlike [`WrappedEnv`](crate::wrappers::WrappedEnv), which carries an ordered `Vec` of
/// dynamically-dispatched wrappers, [`WrappedVectorEnv`] carries exactly one statically-typed
/// [`VectorWrapper`]; stacking multiple behaviors is left to composing `W` (e.g. a tuple-struct
/// wrapper that itself forwards to further wrappers) rather than baking dynamic dispatch into
/// this minimal adapter shell.
#[derive(Debug)]
pub struct WrappedVectorEnv<V: VectorEnv, W: VectorWrapper<V>> {
    /// Inner [`VectorEnv`] instance.
    ///
    /// This field remains public for compatibility. Direct replacement or mutation cannot update
    /// this adapter's cached spaces or close bookkeeping, and lifecycle calls made directly on
    /// the field bypass this adapter. Use [`Self::env_mut`] or [`Self::with_env_mut`] for a
    /// pessimistically tracked mutable escape; once `close` starts, treat the wrapper as terminal
    /// and use its lifecycle result as authoritative.
    pub env: V,
    /// The single [`VectorWrapper`] instance applied around [`WrappedVectorEnv::env`]. Direct
    /// replacement remains supported for compatibility but does not recompute cached spaces or
    /// update this adapter's health. Use [`Self::wrapper_mut`] or [`Self::with_wrapper_mut`] when
    /// possible.
    pub wrapper: W,
    /// The per-worker observation space after applying the wrapper's
    /// [`VectorWrapper::observation_space`] override, evaluated once at construction (mirroring
    /// [`WrappedEnv::add_wrapper`](crate::wrappers::WrappedEnv::add_wrapper)).
    observation_space: V::ObservationSpace,
    /// The batched counterpart, from [`VectorWrapper::batched_observation_space`]; post-wrap
    /// step/reset observations are proved against this declared space.
    batched_observation_space: V::BatchedObservationSpace,
    lifecycle: StackLifecycle,
}

impl<V: VectorEnv, W: VectorWrapper<V>> WrappedVectorEnv<V, W> {
    /// Create a new [`WrappedVectorEnv`] around the given [`VectorEnv`] and [`VectorWrapper`].
    ///
    /// The wrapper's observation-space overrides are evaluated once here (mirroring
    /// [`WrappedEnv::add_wrapper`](crate::wrappers::WrappedEnv::add_wrapper)), so implementations
    /// must derive them from immutable wrapper configuration, not runtime state changed by
    /// lifecycle hooks.
    #[must_use]
    pub fn new(env: V, wrapper: W) -> Self
    where
        V::ObservationSpace: Clone,
        V::BatchedObservationSpace: Clone,
    {
        let observation_space = wrapper
            .observation_space(&env, Cow::Borrowed(env.observation_space()))
            .into_owned();
        let batched_observation_space = wrapper
            .batched_observation_space(&env, Cow::Borrowed(env.batched_observation_space()))
            .into_owned();
        Self {
            env,
            wrapper,
            observation_space,
            batched_observation_space,
            lifecycle: StackLifecycle::new(1),
        }
    }

    /// Stack another [`VectorWrapper`] outside this one.
    ///
    /// [`WrappedVectorEnv<V, W>`] already implements [`VectorEnv`], so wrapping it again with
    /// `wrapper2` produces a [`WrappedVectorEnv<WrappedVectorEnv<V, W>, OW>`] whose hooks run
    /// after (for actions/pre-hooks: before) `W`'s, i.e. `wrapper2` is the outermost layer. This
    /// is the documented way to compose more than one [`VectorWrapper`] around a [`VectorEnv`],
    /// mirroring nesting `WrappedEnv` for the scalar [`Wrapper`](crate::wrappers::Wrapper) case.
    /// Space overrides compose the same way: `wrapper2`'s hooks receive the space this layer
    /// already declares.
    #[must_use]
    pub fn wrap<OW: VectorWrapper<Self>>(self, wrapper2: OW) -> WrappedVectorEnv<Self, OW>
    where
        V::ObservationSpace: Clone,
        V::BatchedObservationSpace: Clone,
    {
        WrappedVectorEnv::new(self, wrapper2)
    }

    /// Returns the last known provider mutation disposition.
    ///
    /// A failed inner call, wrapper hook, or return validation makes the provider state unknown
    /// until a successful full reset. A close attempt is terminal and reports
    /// [`MutationDisposition::Closed`].
    #[must_use]
    pub const fn disposition(&self) -> MutationDisposition {
        self.lifecycle.disposition()
    }

    fn ensure_mutable_access_allowed(&self) -> Result<()> {
        if self.lifecycle.close_started() {
            return Err(environment_operation_error(
                EnvironmentOperation::InnerMut,
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError(
                    "mutable vector access called after close".to_string(),
                ),
            ));
        }
        Ok(())
    }

    fn ensure_reset_allowed(&self, options: &VectorResetOptions) -> Result<()> {
        self.lifecycle.ensure(EnvironmentOperation::Reset)?;
        let disposition = self.lifecycle.disposition();
        if matches!(disposition, MutationDisposition::Unchanged) {
            return Ok(());
        }

        let plan = options
            .clone()
            .resolve(self.env.num_envs())
            .map_err(|source| {
                environment_operation_error(EnvironmentOperation::Reset, disposition, source)
            })?;
        if !plan.reset_mask().iter().all(|reset| *reset) {
            return Err(environment_operation_error(
                EnvironmentOperation::Reset,
                disposition,
                GymnasiumError::EnvLifecycleError(
                    "unknown wrapped vector state requires a full-worker reset".to_string(),
                ),
            ));
        }
        Ok(())
    }

    /// Mutably access the inner vector through a lifecycle-aware door.
    ///
    /// The returned borrow pessimistically invalidates this wrapper's provider knowledge. Call
    /// a full `reset` before the next step or render. Direct access through the legacy public `env`
    /// field cannot be observed by this adapter; use this method when possible.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::InnerMut`] with [`MutationDisposition::Closed`] if
    /// close has started.
    pub fn env_mut(&mut self) -> Result<&mut V> {
        self.ensure_mutable_access_allowed()?;
        self.lifecycle.invalidate();
        Ok(&mut self.env)
    }

    /// Mutably access the wrapper through a lifecycle-aware door.
    ///
    /// Wrapper state may affect output semantics, so this door also requires a successful full
    /// reset before ordinary use. Direct access through the legacy public `wrapper` field cannot be
    /// observed by this adapter; use this method when possible.
    ///
    /// # Errors
    ///
    /// Same as [`Self::env_mut`].
    pub fn wrapper_mut(&mut self) -> Result<&mut W> {
        self.ensure_mutable_access_allowed()?;
        self.lifecycle.invalidate();
        Ok(&mut self.wrapper)
    }

    /// Mutate the inner vector and then refresh the cached wrapper spaces.
    ///
    /// A mutable escape remains pessimistically unknown even after metadata refresh; callers must
    /// full reset before stepping. The closure is not run after close has started.
    ///
    /// # Errors
    ///
    /// Same as [`Self::env_mut`]; the closure does not run in that case.
    pub fn with_env_mut<R>(&mut self, mutate: impl FnOnce(&mut V) -> R) -> Result<R>
    where
        V::ObservationSpace: Clone,
        V::BatchedObservationSpace: Clone,
    {
        self.ensure_mutable_access_allowed()?;
        self.lifecycle.invalidate();
        let result = mutate(&mut self.env);
        self.refresh_spaces()?;
        Ok(result)
    }

    /// Mutate the wrapper and refresh its cached observation spaces.
    ///
    /// The mutable escape remains pessimistically unknown; call a full `reset` before ordinary use.
    ///
    /// # Errors
    ///
    /// Same as [`Self::env_mut`]; the closure does not run in that case.
    pub fn with_wrapper_mut<R>(&mut self, mutate: impl FnOnce(&mut W) -> R) -> Result<R>
    where
        V::ObservationSpace: Clone,
        V::BatchedObservationSpace: Clone,
    {
        self.ensure_mutable_access_allowed()?;
        self.lifecycle.invalidate();
        let result = mutate(&mut self.wrapper);
        self.refresh_spaces()?;
        Ok(result)
    }

    /// Recompute cached observation spaces after legacy direct field mutation.
    ///
    /// The provider remains pessimistically unknown because direct replacement can also alter its
    /// lifecycle state. A successful full reset is required before stepping. Both space hooks run
    /// before either cached space changes, so a hook that panics leaves the previous pair in place.
    ///
    /// # Errors
    ///
    /// Same as [`Self::env_mut`].
    pub fn refresh_spaces(&mut self) -> Result<()>
    where
        V::ObservationSpace: Clone,
        V::BatchedObservationSpace: Clone,
    {
        self.ensure_mutable_access_allowed()?;
        // The caller has already mutated the wrapper, so the stack is unknown even if a hook
        // below panics; compute both spaces before committing either.
        self.lifecycle.invalidate();
        let observation_space = self
            .wrapper
            .observation_space(&self.env, Cow::Borrowed(self.env.observation_space()))
            .into_owned();
        let batched_observation_space = self
            .wrapper
            .batched_observation_space(
                &self.env,
                Cow::Borrowed(self.env.batched_observation_space()),
            )
            .into_owned();
        self.observation_space = observation_space;
        self.batched_observation_space = batched_observation_space;
        Ok(())
    }

    /// Wrapper for [`VectorEnv::step()`] that applies the [`VectorWrapper`] hooks in sequence.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Step`] with [`MutationDisposition::Closed`] after
    /// close has started, or with the current disposition while the provider state
    /// is unknown. A refusal reporting [`MutationDisposition::Unchanged`] from the
    /// inner [`VectorEnv::step`], [`VectorWrapper::pre_step`], or
    /// [`VectorWrapper::wrap_actions`] (whose plain errors are classified as
    /// `Unchanged`) is returned as-is and leaves the wrapper usable. Any other
    /// error, including a hook failure, a [`VectorStepReturn::validate_for`]
    /// failure on the inner or post-wrap return, or a caught panic (reported as
    /// [`GymnasiumError::ValueError`]), is wrapped with
    /// [`MutationDisposition::ProviderUnknown`] and requires a full reset.
    pub fn step(&mut self, actions: V::BatchedActionTensorLike) -> Result<VectorStepReturn<V>>
    where
        V: Sized,
    {
        self.lifecycle.ensure(EnvironmentOperation::Step)?;
        let mut inner_refused = false;
        match catch_provider_call(EnvironmentOperation::Step, || {
            self.step_inner(actions, &mut inner_refused)
        }) {
            Ok(step_return) => Ok(step_return),
            // The vector or an action hook refused the step and says nothing changed; the
            // pre-step hook only validates, so the wrapper is as healthy as before and a masked
            // reset stays valid.
            Err(source) if inner_refused => Err(source),
            Err(source) => self.lifecycle.fail(EnvironmentOperation::Step, source),
        }
    }

    fn step_inner(
        &mut self,
        mut actions: V::BatchedActionTensorLike,
        inner_refused: &mut bool,
    ) -> Result<VectorStepReturn<V>>
    where
        V: Sized,
    {
        // An action hook must not change the provider, so its failure refuses the step like the
        // vector's own `Unchanged` refusal, as does a pre-step hook that reports `Unchanged`:
        // nothing has reached a worker yet.
        let mut refuse = |error: GymnasiumError| {
            *inner_refused = reports_unchanged(&error);
            error
        };
        self.wrapper
            .wrap_actions(&self.env, &mut actions)
            .map_err(|error| refuse(action_hook_error(error)))?;
        self.wrapper.pre_step(&self.env).map_err(&mut refuse)?;

        let mut step_return = self.env.step(actions).inspect_err(|error| {
            *inner_refused = reports_unchanged(error);
        })?;
        step_return.validate_for(&self.env)?;

        self.wrapper.post_step(&self.env)?;
        self.wrapper.wrap_step_return(&self.env, &mut step_return)?;
        self.wrapper
            .wrap_batched_observation(&self.env, &mut step_return.observations)?;
        if let Some(final_observations) = step_return.final_observations.as_mut() {
            self.wrapper.wrap_final_observations(
                &self.env,
                final_observations,
                &step_return.final_observation_mask,
            )?;
        }
        self.wrapper
            .wrap_rewards(&self.env, &mut step_return.rewards)?;
        self.wrapper.wrap_infos(&self.env, &mut step_return.infos)?;
        self.wrapper
            .wrap_infos(&self.env, &mut step_return.final_infos)?;
        // Post-wrap, the observations must inhabit the space the WRAPPER declares (the inner
        // env's own space may legally reject them, e.g. after normalization).
        step_return.validate_for_with_space(&self.env, &self.batched_observation_space)?;

        Ok(step_return)
    }

    /// Wrapper for [`VectorEnv::reset()`] that applies the [`VectorWrapper`] hooks in sequence.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Reset`] with [`MutationDisposition::Closed`] after
    /// close has started. While the provider state is unknown it is returned with
    /// that disposition if `options` cannot be resolved for this vector's worker
    /// count or does not reset every worker. A refusal reporting
    /// [`MutationDisposition::Unchanged`] (or
    /// [`GymnasiumError::UnsupportedResetOptions`]) raised before the inner reset
    /// completes is returned as-is; any other hook, inner,
    /// [`VectorResetReturn::validate_for`], or caught-panic error is wrapped with
    /// [`MutationDisposition::ProviderUnknown`].
    pub fn reset(&mut self, options: VectorResetOptions) -> Result<VectorResetReturn<V>>
    where
        V: Sized,
    {
        self.ensure_reset_allowed(&options)?;
        let mut inner_reset_completed = false;
        match catch_provider_call(EnvironmentOperation::Reset, || {
            self.reset_inner(options, &mut inner_reset_completed)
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
        options: VectorResetOptions,
        inner_reset_completed: &mut bool,
    ) -> Result<VectorResetReturn<V>>
    where
        V: Sized,
    {
        self.wrapper.pre_reset(&self.env)?;

        let mut reset_return = self.env.reset(options)?;
        *inner_reset_completed = true;
        reset_return.validate_for(&self.env)?;

        self.wrapper.post_reset(&self.env)?;
        self.wrapper
            .wrap_reset_return(&self.env, &mut reset_return)?;
        self.wrapper
            .wrap_batched_observation(&self.env, &mut reset_return.observations)?;
        self.wrapper
            .wrap_infos(&self.env, &mut reset_return.infos)?;
        // Post-wrap, the observations must inhabit the space the WRAPPER declares (the inner
        // env's own space may legally reject them, e.g. after normalization).
        reset_return.validate_for_with_space(&self.env, &self.batched_observation_space)?;

        Ok(reset_return)
    }

    /// Wrapper for [`VectorEnv::render()`] that applies the [`VectorWrapper`] hooks in sequence.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Render`] with [`MutationDisposition::Closed`] after
    /// close has started, or with the current disposition while the provider state
    /// is unknown. Any error from a render hook or [`VectorEnv::render`],
    /// including a caught panic, is wrapped with
    /// [`MutationDisposition::ProviderUnknown`].
    pub fn render(&mut self) -> Result<Vec<RenderOutput>> {
        self.lifecycle.ensure(EnvironmentOperation::Render)?;
        match catch_provider_call(EnvironmentOperation::Render, || self.render_inner()) {
            Ok(render_output) => Ok(render_output),
            Err(source) => self.lifecycle.fail(EnvironmentOperation::Render, source),
        }
    }

    fn render_inner(&mut self) -> Result<Vec<RenderOutput>> {
        self.wrapper.pre_render(&self.env)?;
        let mut render_output = self.env.render()?;
        self.wrapper.post_render(&self.env)?;
        self.wrapper
            .wrap_render_output(&self.env, &mut render_output)?;
        Ok(render_output)
    }

    /// Wrapper for [`VectorEnv::close()`] that applies the [`VectorWrapper`] hooks in sequence.
    ///
    /// # Errors
    ///
    /// The first call attempts [`VectorWrapper::pre_close`], [`VectorEnv::close`],
    /// and [`VectorWrapper::post_close`] even after a failure. One failing stage
    /// is reported as [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Close`] with
    /// [`MutationDisposition::ProviderUnknown`] and a
    /// [`GymnasiumError::DependencyError`] source naming the stage; several are
    /// reported as [`GymnasiumError::PrimaryAndCleanupError`]. Closing again
    /// returns `Ok(())` after a clean close and an
    /// [`GymnasiumError::EnvironmentOperationError`] with
    /// [`MutationDisposition::Closed`] after a failed one.
    pub fn close(&mut self) -> Result<()> {
        let mut stack = (&mut self.wrapper, &mut self.env);
        self.lifecycle.run_close(
            &mut stack,
            |(wrapper, env), _| wrapper.pre_close(env),
            |(_, env)| env.close(),
            |(wrapper, env), _| wrapper.post_close(env),
        )
    }
}

impl<V: VectorEnv, W: VectorWrapper<V>> VectorEnv for WrappedVectorEnv<V, W> {
    type DType = V::DType;
    type TensorLike = V::TensorLike;
    type BatchedTensorLike = V::BatchedTensorLike;
    type ActionDType = V::ActionDType;
    type ActionTensorLike = V::ActionTensorLike;
    type BatchedActionTensorLike = V::BatchedActionTensorLike;
    type ActionSpace = V::ActionSpace;
    type ObservationSpace = V::ObservationSpace;
    type BatchedActionSpace = V::BatchedActionSpace;
    type BatchedObservationSpace = V::BatchedObservationSpace;
    type RewardType = V::RewardType;

    fn num_envs(&self) -> usize {
        self.env.num_envs()
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.env.auto_reset_mode()
    }

    fn action_space(&self) -> &Self::ActionSpace {
        self.env.action_space()
    }

    /// The per-worker observation space after the wrapper's
    /// [`VectorWrapper::observation_space`] override (identical to the inner env's for the
    /// default no-op).
    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        self.env.batched_action_space()
    }

    /// The batched observation space after the wrapper's
    /// [`VectorWrapper::batched_observation_space`] override (identical to the inner env's for
    /// the default no-op).
    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        &self.batched_observation_space
    }

    fn reset(&mut self, options: VectorResetOptions) -> Result<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        let reset = Self::reset(self, options)?;
        Ok(VectorResetReturn {
            observations: reset.observations,
            infos: reset.infos,
            reset_mask: reset.reset_mask,
        })
    }

    fn step(&mut self, actions: Self::BatchedActionTensorLike) -> Result<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        let step = Self::step(self, actions)?;
        Ok(VectorStepReturn {
            observations: step.observations,
            rewards: step.rewards,
            terminations: step.terminations,
            truncations: step.truncations,
            infos: step.infos,
            auto_reset_mask: step.auto_reset_mask,
            final_observation_mask: step.final_observation_mask,
            final_observations: step.final_observations,
            final_infos: step.final_infos,
        })
    }

    fn render(&mut self) -> Result<Vec<RenderOutput>> {
        Self::render(self)
    }

    fn close(&mut self) -> Result<()> {
        Self::close(self)
    }
}

#[cfg(all(test, feature = "ndarray"))]
mod tests {
    use super::*;
    use crate::env::{Env, EnvConfig, Info, ResetReturn, StepReturn, SyncVectorEnv};
    use crate::space::{BoxSpace, DiscreteSpace};

    type Obs = ndarray::Array<f32, ndarray::IxDyn>;
    type Act = ndarray::Array<usize, ndarray::IxDyn>;

    #[derive(Clone, Copy)]
    struct TestEnvConfig {
        terminal_at: usize,
    }

    impl EnvConfig for TestEnvConfig {}

    /// Minimal [`Env`] used to exercise [`WrappedVectorEnv`] end to end through the real
    /// [`SyncVectorEnv`] vectorization adapter: rewards count up by 1 each step and the episode
    /// terminates after `terminal_at` steps.
    struct TestEnv {
        terminal_at: usize,
        action_space: DiscreteSpace,
        observation_space: BoxSpace<f32>,
        state: Option<usize>,
    }

    impl Env for TestEnv {
        type DType = f32;
        type TensorLike = Obs;
        type ActionDType = usize;
        type ActionTensorLike = Act;
        type Config = TestEnvConfig;
        type ActionSpace = DiscreteSpace;
        type ObservationSpace = BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = Info;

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
            Ok(Self {
                terminal_at: cfg.terminal_at,
                action_space: DiscreteSpace::new(2)?,
                observation_space: BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0)?,
                state: None,
            })
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
        where
            Self: Sized,
        {
            let state = self
                .state
                .as_mut()
                .expect("TestEnv::step called before reset");
            *state += 1;
            let terminated = *state >= self.terminal_at;
            Ok(StepReturn {
                observation: obs(*state),
                reward: 1.0,
                terminated,
                truncated: false,
                info: Info::new(),
            })
        }

        fn reset(&mut self) -> Result<ResetReturn<Self>>
        where
            Self: Sized,
        {
            self.state = Some(0);
            Ok(ResetReturn {
                observation: obs(0),
                info: Info::new(),
            })
        }
    }

    fn obs(state: usize) -> Obs {
        Obs::from_shape_vec(ndarray::IxDyn(&[1]), vec![state as f32])
            .expect("single-worker observation fixture shape matches its value")
    }

    /// Batched observation with `state` repeated across both workers, matching the shape
    /// [`SyncVectorEnv`] stacks per-worker observations into.
    fn batched_obs(state: usize) -> Obs {
        Obs::from_shape_vec(ndarray::IxDyn(&[2, 1]), vec![state as f32; 2])
            .expect("two-worker observation fixture shape matches its values")
    }

    fn actions(values: &[usize]) -> Act {
        Act::from_shape_vec(ndarray::IxDyn(&[values.len(), 1]), values.to_vec())
            .expect("action fixture shape matches its worker values")
    }

    fn sync_env(terminal_at: usize) -> SyncVectorEnv<TestEnv> {
        sync_env_with_mode(terminal_at, VectorAutoResetMode::Disabled)
    }

    fn sync_env_with_mode(
        terminal_at: usize,
        auto_reset_mode: VectorAutoResetMode,
    ) -> SyncVectorEnv<TestEnv> {
        SyncVectorEnv::from_envs(
            vec![
                TestEnv::new(TestEnvConfig { terminal_at })
                    .expect("test environment configuration is valid"),
                TestEnv::new(TestEnvConfig { terminal_at })
                    .expect("test environment configuration is valid"),
            ],
            auto_reset_mode,
        )
        .expect("two test environments form a synchronous vector environment")
    }

    /// A trivial batch-aware [`VectorWrapper`] that rescales every worker's reward by a fixed
    /// factor, proving [`VectorWrapper::wrap_rewards`] is threaded through [`WrappedVectorEnv`].
    struct RewardScale {
        factor: f32,
        calls: usize,
    }

    struct StampInfos(&'static str);

    impl<V: VectorEnv> VectorWrapper<V> for StampInfos {
        fn wrap_infos(&self, env: &V, infos: &mut VectorInfo) -> Result<()> {
            infos.insert_column(
                self.0,
                vec![Some(crate::InfoValue::Bool(true)); env.num_envs()],
            )?;
            Ok(())
        }
    }

    impl<V: VectorEnv<RewardType = f32>> VectorWrapper<V> for RewardScale {
        fn wrap_rewards(&mut self, _env: &V, rewards: &mut Vec<V::RewardType>) -> Result<()> {
            self.calls += 1;
            for reward in rewards.iter_mut() {
                *reward *= self.factor;
            }
            Ok(())
        }
    }

    #[test]
    fn wrapped_vector_env_scales_rewards_through_a_real_vector_env() {
        let mut wrapped = WrappedVectorEnv::new(
            sync_env(10),
            RewardScale {
                factor: 10.0,
                calls: 0,
            },
        );

        wrapped
            .reset(VectorResetOptions::new())
            .expect("vector wrapper reset succeeds before reward scaling");
        let step = wrapped
            .step(actions(&[0, 1]))
            .expect("vector wrapper step reaches the reward hook");

        assert_eq!(
            step.rewards,
            vec![10.0, 10.0],
            "reward hook scaled every worker's reward"
        );
        assert_eq!(wrapped.wrapper.calls, 1);

        let step = wrapped
            .step(actions(&[0, 1]))
            .expect("second vector wrapper step reaches the reward hook");
        assert_eq!(step.rewards, vec![10.0, 10.0]);
        assert_eq!(wrapped.wrapper.calls, 2);
    }

    #[test]
    fn wrapped_vector_env_delegates_spaces_and_num_envs_unchanged() {
        let wrapped = WrappedVectorEnv::new(
            sync_env(10),
            RewardScale {
                factor: 1.0,
                calls: 0,
            },
        );

        assert_eq!(wrapped.num_envs(), 2);
        assert_eq!(
            wrapped.batched_action_space().num_envs(),
            wrapped.env.batched_action_space().num_envs()
        );
        assert_eq!(
            wrapped.batched_observation_space().num_envs(),
            wrapped.env.batched_observation_space().num_envs()
        );
    }

    /// A batch-aware [`VectorWrapper`] that negates every worker's observation in-place, applied
    /// both to [`VectorWrapper::wrap_batched_observation`] and
    /// [`VectorWrapper::wrap_final_observations`] so the two hooks can be told apart by whether
    /// `final_observations` also comes out negated.
    struct NegateObservations {
        final_observation_calls: usize,
    }

    impl<V> VectorWrapper<V> for NegateObservations
    where
        V: VectorEnv<BatchedTensorLike = Obs>,
    {
        fn wrap_batched_observation(
            &mut self,
            _env: &V,
            observations: &mut V::BatchedTensorLike,
        ) -> Result<()> {
            observations.mapv_inplace(|value| -value);
            Ok(())
        }

        fn wrap_final_observations(
            &mut self,
            _env: &V,
            observations: &mut V::BatchedTensorLike,
            _mask: &[bool],
        ) -> Result<()> {
            self.final_observation_calls += 1;
            observations.mapv_inplace(|value| -value);
            Ok(())
        }
    }

    #[test]
    fn wrapped_vector_env_wraps_same_step_final_observations() {
        let mut wrapped = WrappedVectorEnv::new(
            sync_env_with_mode(1, VectorAutoResetMode::SameStep),
            NegateObservations {
                final_observation_calls: 0,
            },
        );

        wrapped
            .reset(VectorResetOptions::new())
            .expect("vector reset starts the same-step autoreset test");
        // `terminal_at == 1`, so both workers terminate on the very first step and, under
        // `SameStep` autoreset, are reset within the same call: `observations` carries the
        // (negated) reset observation while `final_observations` carries the (negated) terminal
        // observation.
        let step = wrapped
            .step(actions(&[0, 1]))
            .expect("terminal vector step performs same-step autoreset");

        assert_eq!(
            wrapped.wrapper.final_observation_calls, 1,
            "wrap_final_observations was called exactly once for the step"
        );
        assert_eq!(
            step.final_observation_mask,
            vec![true, true],
            "both workers terminated on the first step"
        );
        let final_observations = step
            .final_observations
            .as_ref()
            .expect("SameStep autoreset carries final_observations");
        assert_eq!(
            final_observations,
            &batched_obs(1).mapv(|value| -value),
            "final observation was negated by wrap_final_observations"
        );
        assert_eq!(
            step.observations,
            batched_obs(0).mapv(|value| -value),
            "reset observation was negated by wrap_batched_observation, independently"
        );
    }

    #[test]
    fn nested_wrappers_transform_primary_reset_and_final_infos() {
        let mut wrapped = WrappedVectorEnv::new(
            sync_env_with_mode(1, VectorAutoResetMode::SameStep),
            StampInfos("inner"),
        )
        .wrap(StampInfos("outer"));

        let reset = wrapped
            .reset(VectorResetOptions::new())
            .expect("nested wrapper reset produces infos");
        assert!(reset.infos.get("inner").is_some());
        assert!(reset.infos.get("outer").is_some());

        let step = wrapped
            .step(actions(&[0, 1]))
            .expect("nested wrapper step produces primary and final infos");
        for infos in [&step.infos, &step.final_infos] {
            assert!(infos.get("inner").is_some());
            assert!(infos.get("outer").is_some());
        }
    }

    #[test]
    fn wrapped_vector_env_as_vector_env_round_trips_step_and_reset() {
        let mut wrapped: WrappedVectorEnv<SyncVectorEnv<TestEnv>, RewardScale> =
            WrappedVectorEnv::new(
                sync_env(10),
                RewardScale {
                    factor: 2.0,
                    calls: 0,
                },
            );

        let reset = VectorEnv::reset(&mut wrapped, VectorResetOptions::new())
            .expect("wrapped vector environment reset succeeds through the trait");
        assert_eq!(reset.observations.shape(), &[2, 1]);

        let step = VectorEnv::step(&mut wrapped, actions(&[0, 1]))
            .expect("wrapped vector environment step succeeds through the trait");
        assert_eq!(step.rewards, vec![2.0, 2.0]);
    }

    /// Rescales the observation bounds and can be told to panic in the batched space hook, so a
    /// refresh that dies between the two space hooks is observable.
    struct ScaledSpaces {
        high: f32,
        panic_in_batched_hook: bool,
    }

    impl VectorWrapper<SyncVectorEnv<TestEnv>> for ScaledSpaces {
        fn observation_space<'env>(
            &self,
            _env: &'env SyncVectorEnv<TestEnv>,
            _space: Cow<'env, BoxSpace<f32>>,
        ) -> Cow<'env, BoxSpace<f32>> {
            Cow::Owned(
                BoxSpace::new_identical_bounds(vec![1], -self.high, self.high)
                    .expect("scaled observation bounds are valid"),
            )
        }

        fn batched_observation_space<'env>(
            &self,
            _env: &'env SyncVectorEnv<TestEnv>,
            space: Cow<'env, <SyncVectorEnv<TestEnv> as VectorEnv>::BatchedObservationSpace>,
        ) -> Cow<'env, <SyncVectorEnv<TestEnv> as VectorEnv>::BatchedObservationSpace> {
            assert!(!self.panic_in_batched_hook, "batched space hook failed");
            space
        }
    }

    #[test]
    fn refresh_spaces_commits_both_spaces_or_neither() {
        use std::panic::{self, AssertUnwindSafe};

        let mut wrapped = WrappedVectorEnv::new(
            sync_env(10),
            ScaledSpaces {
                high: 1.0,
                panic_in_batched_hook: false,
            },
        );
        let bounds = wrapped.observation_space().bounds().clone();
        let batched_bounds = wrapped
            .batched_observation_space()
            .single_space()
            .bounds()
            .clone();

        let refresh = panic::catch_unwind(AssertUnwindSafe(|| {
            wrapped.with_wrapper_mut(|wrapper| {
                wrapper.high = 2.0;
                wrapper.panic_in_batched_hook = true;
            })
        }));
        assert!(refresh.is_err(), "the batched space hook should panic");
        assert_eq!(
            wrapped.observation_space().bounds(),
            &bounds,
            "a refresh that panicked must not commit the observation space alone"
        );
        assert_eq!(
            wrapped.batched_observation_space().single_space().bounds(),
            &batched_bounds
        );

        wrapped.wrapper.panic_in_batched_hook = false;
        wrapped
            .refresh_spaces()
            .expect("space refresh succeeds after disabling the panicking hook");
        assert_ne!(wrapped.observation_space().bounds(), &bounds);
    }
}
