use core::future;
use std::any;

use super::lease::upload_action_lease;
use super::{
    CubeClBuffer, DeviceDType, DeviceStep, GymnasiumError, GymnasiumResult, VectorAutoResetMode,
};
runtime_generic! {
/// A device-resident CONTINUOUS-action environment whose observation is an on-device packed state
/// vector, drivable by a device action lease. The continuous sibling of [`super::ResidentPixelEnv`]: implemented by
/// each resident continuous-control env so a single generic actor-critic trainer (see oniro's
/// resident SAC/PPO/TD-MPC2) is monomorphized over any of them. Associated consts describe the
/// fixed observation width and the (symmetric) action bounds so the consumer can size its policy /
/// critic nets and scale a squashed action without a host round-trip.
pub trait ResidentContinuousEnv {
    /// Resident environments reset completed lanes on the next [`Self::step_device`] call.
    ///
    /// After a transition reports `terminated` or `truncated`, the current observation remains
    /// that transition's final observation until the next step. That next step ignores the action
    /// for completed lanes, emits their reset observation, sets `first = 1`, and reports zero
    /// reward/end flags for those lanes.
    const AUTO_RESET_MODE: VectorAutoResetMode = VectorAutoResetMode::NextStep;

    /// Observation width (elements per lane in the packed `[N, OBS_DIM]` obs buffer).
    const OBS_DIM: usize;
    /// Continuous action dimensionality.
    const ACT_DIM: usize;
    /// Per-dimension lower action bound (envs here are symmetric: `ACTION_LOW == -ACTION_HIGH`).
    const ACTION_LOW: f32;
    /// Per-dimension upper action bound; a `tanh`-squashed policy output scales by this.
    const ACTION_HIGH: f32;
    /// Per-dimension lower action bounds. Length must equal [`Self::ACT_DIM`].
    const ACTION_LOW_PER_DIM: &'static [f32];
    /// Per-dimension upper action bounds. Length must equal [`Self::ACT_DIM`].
    const ACTION_HIGH_PER_DIM: &'static [f32];
    /// The on-device autoreset step cap — the number of steps after which a non-terminating lane
    /// resets (Pendulum never self-terminates, so this is its whole episode; MountainCarContinuous
    /// also terminates at the goal). Also the natural single-episode horizon for a greedy eval.
    const MAX_EPISODE_STEPS: usize;

    /// Validated per-dimension action bounds.
    ///
    /// This makes multi-dimensional implementations fail clearly when their metadata drifts from
    /// [`Self::ACT_DIM`] or contains a non-finite/inverted interval.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `ACT_DIM` is zero, if either per-dimension bound
    /// slice's length differs from `ACT_DIM`, or if a dimension's bounds are non-finite or `low >
    /// high`.
    fn action_bounds() -> GymnasiumResult<(&'static [f32], &'static [f32])>
    where
        Self: Sized,
    {
        let low = Self::ACTION_LOW_PER_DIM;
        let high = Self::ACTION_HIGH_PER_DIM;
        if Self::ACT_DIM == 0 || low.len() != Self::ACT_DIM || high.len() != Self::ACT_DIM {
            return Err(GymnasiumError::ValueError(format!(
                "resident action bounds must each contain at least one ACT_DIM={} value, got low={} and high={}",
                Self::ACT_DIM,
                low.len(),
                high.len()
            )));
        }
        for (dimension, (&lower, &upper)) in low.iter().zip(high).enumerate() {
            if !lower.is_finite() || !upper.is_finite() || lower > upper {
                return Err(GymnasiumError::ValueError(format!(
                    "resident action bounds at dimension {dimension} must be finite and ordered, \
                     got [{lower}, {upper}]"
                )));
            }
        }
        Ok((low, high))
    }

    /// Build a resident env for `num_envs` lanes with RNG `seed`. All lanes start "done", so the
    /// first [`Self::reset`] draws a fresh on-device init state per lane.
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
    #[must_use]
    fn new(num_envs: usize, seed: u64) -> Self
    where
        Self: Sized,
    {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident environment configuration: {error}"))
    }

    /// Fallible constructor using the runtime's default device selector.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::try_new_on`].
    fn try_new(num_envs: usize, seed: u64) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Self::try_new_on(num_envs, seed, R::Device::default())
    }

    /// Fallible constructor with an explicit device selector.
    ///
    /// # Errors
    ///
    /// Returns an error if the environment cannot be built for `num_envs` lanes on `device`. The
    /// bundled implementations return [`GymnasiumError::ValueError`] if `num_envs` is zero or the
    /// lane layout overflows `usize` or the `u32` kernel-index limit, and
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while acquiring the runtime or
    /// allocating the initial buffers.
    fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self>
    where
        Self: Sized;

    /// Number of parallel lanes.
    #[must_use]
    fn num_envs(&self) -> usize;

    /// Device selector used by this environment.
    #[must_use]
    fn device(&self) -> &R::Device;

    /// Reset every lane to a fresh on-device init state (one all-lanes-done autoreset step). No
    /// host read — the next `obs_packed_buffer`/`step_device` sees the fresh states.
    ///
    /// The draw is keyed on `(seed, lane, episode)` and a reset zeroes the episode counters, so
    /// every reset replays the construction's first-episode starts; later autoresets continue
    /// the stream from there. Construct the environment with another seed for different starts.
    ///
    /// Infallible by signature: a provider failure is not reported here. The bundled
    /// implementations record it in their resident health owner so later operations fail; use
    /// [`Self::try_reset`] to see it at the reset itself.
    fn reset(&mut self);

    /// Fallible [`Self::reset`]: the same on-device all-lanes reset, returning the provider
    /// result so a generic caller can stop at the failed reset instead of at its next operation.
    ///
    /// The bundled implementations override this to return their inherent
    /// `try_reset_device` result, including the terminal gate after an earlier unknown provider
    /// failure. The provided default exists so implementors written before this method keep
    /// compiling; it calls [`Self::reset`] and returns `Ok(())`, so it CANNOT observe a failure
    /// that `reset` swallows. An implementer that can fail should override it.
    ///
    /// # Errors
    ///
    /// The provided default never returns an error. The bundled implementations return
    /// [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Reset`] wrapping a
    /// [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the environment
    /// terminally gated, or if replacing the autoreset flags or the reset launch fails; that
    /// failure is classified [`MutationDisposition::ProviderUnknown`] (or
    /// [`MutationDisposition::Poisoned`] once the launch has committed state) and gates the
    /// environment until it is reconstructed.
    ///
    /// [`EnvironmentOperation::Reset`]: gymnasium_core::EnvironmentOperation::Reset
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    fn try_reset(&mut self) -> GymnasiumResult<()> {
        self.reset();
        Ok(())
    }

    /// The CURRENT resident state packed into one row-major `[N, OBS_DIM]` `f32` device obs lease,
    /// on-device (no host read). A fresh buffer independent of the resident state, so reading it
    /// never blocks a later step.
    ///
    /// The lease carries the shape, dtype and device selector a raw CubeCL handle does not, so a
    /// consumer can check it against its own device before binding it to a kernel.
    ///
    /// # Errors
    ///
    /// Returns an error if the observation cannot be produced. The bundled implementations return
    /// [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Render`] wrapping
    /// a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the environment
    /// terminally gated, or with [`MutationDisposition::Unchanged`] wrapping a
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while packing the observation.
    ///
    /// [`EnvironmentOperation::Render`]: gymnasium_core::EnvironmentOperation::Render
    /// [`MutationDisposition::Unchanged`]: gymnasium_core::MutationDisposition::Unchanged
    fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>>;

    /// Read the packed `[N, OBS_DIM]` observation lease back and split it per lane.
    ///
    /// The split is what a per-lane host view needs: a scene is drawn from ONE lane's
    /// observation, and every consumer that reconstructs the lane boundaries itself is one
    /// more place that can get `OBS_DIM` wrong.
    /// Rejects degenerate/overflowing layouts before calling the producer, and requires
    /// the returned lease to match the exact shape, f32 dtype and environment device.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] before calling the producer if the `[num_envs,
    /// OBS_DIM]` layout is degenerate or overflows. Returns the errors of
    /// [`Self::obs_packed_buffer`]; [`GymnasiumError::ValueError`] if the returned lease's shape,
    /// dtype or device differs from the expected ones; and [`GymnasiumError::DependencyError`] if
    /// CubeCL panics while acquiring the runtime or the readback fails or returns the wrong byte
    /// count.
    fn lane_observations(&self) -> GymnasiumResult<Vec<Vec<f32>>>
    where
        Self: Sized,
    {
        let shape = [self.num_envs(), Self::OBS_DIM];
        super::runtime::validate_host_shape(&shape, DeviceDType::F32, "observation")?;
        let buffer = self.obs_packed_buffer()?;
        let values = super::read_lease_f32(&buffer, &shape, self.device(), "observation")?;
        #[allow(
            unknown_lints,
            clippy::chunks_exact_to_as_chunks,
            reason = "a generic associated constant cannot size `as_chunks`"
        )]
        let lanes = values
            .chunks_exact(Self::OBS_DIM)
            .map(<[f32]>::to_vec)
            .collect();
        Ok(lanes)
    }

    /// One checked step driven by a HOST action row (`[N, ACT_DIM]`, row-major).
    ///
    /// The host-side counterpart of [`Self::step_device`], for the same reason its pixel sibling
    /// has one: a viewer or a script holds its actions on the host, and without this door it
    /// would have to reach for CubeCL to upload them.
    /// Empty or overflowing lane/action layouts are rejected before upload.
    ///
    /// The step behind it is the blocking [`Self::step_device`], so this door is native-only; a
    /// browser caller uploads its row and awaits [`Self::step_device_async`] instead.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `actions.len()` is not `num_envs() * ACT_DIM` or
    /// that layout is degenerate or overflows, and [`GymnasiumError::DependencyError`] if CubeCL
    /// panics while uploading the row; neither reaches the environment. Otherwise returns the
    /// errors of [`Self::step_device`].
    fn step_host_actions(&mut self, actions: &[f32]) -> GymnasiumResult<DeviceStep<R>>
    where
        Self: Sized,
    {
        let shape = [self.num_envs(), Self::ACT_DIM];
        let expected = super::runtime::validate_host_shape(&shape, DeviceDType::F32, "host action")?;
        if actions.len() != expected {
            return Err(GymnasiumError::ValueError(format!(
                "a resident host action row must hold {expected} values, got {}",
                actions.len()
            )));
        }
        let lease =
            upload_action_lease(actions, shape.to_vec(), DeviceDType::F32, self.device())?;
        self.step_device(lease)
    }

    /// One checked resident step driven by a DEVICE `f32` action lease (`[N, ACT_DIM]`
    /// torque/force values, straight from an on-device policy). The action remains device-resident,
    /// but validation is synchronous: reusable validity flags are read on the host before the
    /// environment kernel launches. Thus invalid values return `Err` without mutating resident
    /// state; valid calls include that validation readback. Transition signals remain device
    /// leases, and output readback is caller-controlled.
    ///
    /// The action's shape, dtype, recorded device selector and exact per-dimension values are
    /// validated before the environment kernel launch, so an action-validation `Err` leaves
    /// resident state unchanged. Value validation uses a provider-side kernel; only its validity
    /// flags cross to the host. Browser callers must use [`Self::step_device_async`].
    ///
    /// A value outside the action bounds is refused like a non-finite one, whereas the host
    /// environments (and Gymnasium) clip it into the bounds: MountainCarContinuous and PointMass
    /// still charge their action penalty on the raw value, while Pendulum's cost uses the clipped
    /// torque. A caller whose policy output is unbounded must clip it on the device first.
    ///
    /// # Errors
    ///
    /// Returns an error if the action is refused, leaving resident state unchanged. The bundled
    /// implementations return [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Step`] in every case: with [`MutationDisposition::Unchanged`]
    /// wrapping a [`GymnasiumError::ValueError`] (wrong shape or device), a
    /// [`GymnasiumError::TypeError`] (wrong dtype) or a [`GymnasiumError::SpaceError`] (a
    /// non-finite value or one outside its dimension's bounds); wrapping a
    /// [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the environment
    /// terminally gated; with [`MutationDisposition::ProviderUnknown`] if the validation launch,
    /// its flag readback or the step launch fails; or with [`MutationDisposition::Poisoned`] if a
    /// failure follows the state commit. Provider failures gate the environment until it is
    /// reconstructed.
    ///
    /// [`EnvironmentOperation::Step`]: gymnasium_core::EnvironmentOperation::Step
    /// [`MutationDisposition::Unchanged`]: gymnasium_core::MutationDisposition::Unchanged
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    fn step_device(&mut self, action: CubeClBuffer<R>) -> GymnasiumResult<DeviceStep<R>>;

    /// One checked step with asynchronous action-value readback.
    ///
    /// The bundled implementations validate the same metadata and values as
    /// [`Self::step_device`] before advancing state. The owned action lease is retained
    /// throughout validation. Dropping the future before admission leaves simulation
    /// state and RNG unchanged; already-submitted validation readbacks retain their
    /// resources until completion. An observed provider validation/readback failure, even
    /// in a cancelled read's drain, gates later operations as `ProviderUnknown`; invalid
    /// caller actions and healthy cancellation remain recoverable. Once validation succeeds,
    /// stepping has no further
    /// await point and follows the synchronous provider health/error contract.
    ///
    /// Existing third-party implementors default to a typed unsupported-capability
    /// error. There is no synchronous fallback and no `Send` guarantee on the future.
    /// CubeCL 0.11 can still abort WASM on provider mapping/device-loss failures;
    /// this API does not claim to contain those upstream aborts.
    fn step_device_async(
        &mut self,
        _action: CubeClBuffer<R>,
    ) -> impl Future<Output = GymnasiumResult<DeviceStep<R>>> + '_ {
        future::ready(Err(GymnasiumError::UnsupportedEnvironmentCapability {
            environment_id: any::type_name::<Self>().to_string(),
            capability: "asynchronous resident stepping",
        }))
    }
}
}
